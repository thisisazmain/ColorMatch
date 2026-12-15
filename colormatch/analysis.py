"""Image analysis: measure the look of a Rec.709-like image.

Pure functions, no UI code. Input images are gamma-encoded Rec.709-like
float RGB 0..1 (see color.profile_to_rec709). Measurements that need
physical light (luma percentiles) are computed after Gamma 2.4 decoding.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from . import config
from .color import gamma24_decode, rec709_gamma_to_lab
from .masks import exclude_rectangle_mask, skin_mask

LUMA_WEIGHTS = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
HUE_BIN_NAMES = [
    "red", "orange", "yellow", "yellow-green", "green", "green-cyan",
    "cyan", "cyan-blue", "blue", "blue-purple", "purple", "magenta-red",
]


def luma(img: np.ndarray) -> np.ndarray:
    return img @ LUMA_WEIGHTS


def rgb_to_hsv(img: np.ndarray) -> np.ndarray:
    """Vectorized RGB (0..1) -> HSV (H 0..360, S 0..1, V 0..1)."""
    x = np.clip(img.astype(np.float64), 0.0, 1.0)
    mx = x.max(axis=2)
    mn = x.min(axis=2)
    diff = mx - mn
    sat = np.where(mx > 0, diff / np.maximum(mx, 1e-12), 0.0)
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    hue = np.zeros_like(mx)
    nz = diff > 1e-12
    safe_diff = np.where(nz, diff, 1.0)
    idx = nz & (mx == r)
    hue[idx] = ((60.0 * ((g - b) / safe_diff) + 360.0) % 360.0)[idx]
    idx = nz & (mx == g)
    hue[idx] = (60.0 * ((b - r) / safe_diff) + 120.0)[idx]
    idx = nz & (mx == b)
    hue[idx] = (60.0 * ((r - g) / safe_diff) + 240.0)[idx]
    return np.stack([hue, sat, mx], axis=2).astype(np.float32)


def hsv_to_rgb(hsv: np.ndarray) -> np.ndarray:
    h = (hsv[..., 0].astype(np.float64) % 360.0) / 60.0
    s = np.clip(hsv[..., 1].astype(np.float64), 0.0, 1.0)
    v = hsv[..., 2].astype(np.float64)
    c = v * s
    x = c * (1.0 - np.abs(h % 2.0 - 1.0))
    m = v - c
    z = np.zeros_like(h)
    sectors = [
        np.stack([c, x, z], 2), np.stack([x, c, z], 2),
        np.stack([z, c, x], 2), np.stack([z, x, c], 2),
        np.stack([x, z, c], 2), np.stack([c, z, x], 2),
    ]
    idx = np.minimum(h.astype(int), 5)
    out = np.empty(h.shape + (3,), dtype=np.float64)
    for i, sector in enumerate(sectors):
        sel = idx == i
        out[sel] = sector[sel]
    return (out + m[..., None]).astype(np.float32)


@dataclass
class Analysis:
    percentiles_gamma: dict[str, float] = field(default_factory=dict)
    percentiles_linear: dict[str, float] = field(default_factory=dict)
    median_luma_gamma: float = 0.0
    median_luma_linear: float = 0.0
    shadow_rgb: list[float] = field(default_factory=list)
    midtone_rgb: list[float] = field(default_factory=list)
    highlight_rgb: list[float] = field(default_factory=list)
    midtone_lab_ab: list[float] = field(default_factory=list)  # [a*, b*]
    shadow_lab_ab: list[float] = field(default_factory=list)
    highlight_lab_ab: list[float] = field(default_factory=list)
    contrast_spread: float = 0.0  # p95-p5, gamma space
    contrast_slope: float = 0.0  # (p75-p25) / (p95-p5) shape indicator
    mean_saturation: float = 0.0
    mean_chroma: float = 0.0  # Lab chroma, all kept pixels
    # Chroma among actually-colorful pixels (Lab chroma > 5, usable luma).
    # Mean chroma over all pixels mostly measures how much of the frame
    # is colorful (composition), not how colorful the colors are.
    colorful_mean_chroma: float = 0.0
    colorful_median_chroma: float = 0.0
    colorful_p75_chroma: float = 0.0
    skin_median_chroma: float = 0.0
    # Chroma-weighted mean Lab cast over usable-luma pixels: captures a
    # dominant warm/cool look even when it lives in skin-like objects.
    global_cast_lab_ab: list[float] = field(default_factory=list)
    # Fraction of kept pixels that are colorful non-skin midtones; how
    # much the classic non-skin white-balance sample can be trusted.
    midtone_colorful_fraction: float = 0.0
    hue_bins: list[dict] = field(default_factory=list)
    black_point: float = 0.0  # p1 gamma
    white_point: float = 0.0  # p99 gamma
    faded_blacks: bool = False
    clipped_highlights: bool = False
    clipped_fraction: float = 0.0
    # Fraction of pixels crushed at/near pure black (luma < 0.01) and
    # fraction with any channel clipped at white — grade-health inputs.
    crushed_fraction: float = 0.0
    channel_clipped_fraction: float = 0.0
    # Median Lab a*/b* of skin-mask pixels: skin hue/chroma health.
    skin_median_lab_ab: list[float] = field(default_factory=list)
    grain_level: float = 0.0
    glow_level: float = 0.0
    vignette_ratio: float = 1.0  # edge brightness / center brightness
    skin_fraction: float = 0.0
    skin_median_luma_gamma: float = 0.0
    skin_median_luma_linear: float = 0.0
    looks_like_log: bool = False
    # Strong positive evidence the frame is already display-ready Rec.709
    # (see config). Absence of LOG traits is NOT this: dark LOG frames are
    # ambiguous and must not trigger the profile-mismatch warning.
    strong_rec709_evidence: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


def _band_stats(img, lab, lum, keep, lo, hi, fallback=None):
    sel = keep & (lum >= lo) & (lum < hi)
    if sel.sum() < 20:
        # Fall back to the wider sample (e.g. all kept pixels when the
        # non-skin midtone sample is empty because the whole frame is
        # skin-like); median/mean of an empty slice would warn and
        # produce NaNs that poison downstream estimates.
        sel = fallback if fallback is not None else keep
    if not sel.any():
        return [0.0, 0.0, 0.0], [0.0, 0.0]
    rgb = np.median(img[sel], axis=0)
    # Chroma-weighted mean cast, not per-channel median: in a mostly
    # neutral frame the median a*/b* is exactly [0, 0] even when the
    # colored pixels in the band are strongly warm, which made shadow /
    # highlight split toning (and midtone WB) blind to the reference's
    # warmth. sqrt-chroma weighting matches global_cast_lab_ab.
    chroma = np.hypot(lab[sel][:, 1], lab[sel][:, 2])
    weights = np.sqrt(np.clip(chroma, 0.0, 36.0))
    if weights.sum() > 1e-6:
        ab = (lab[sel][:, 1:3] * weights[:, None]).sum(axis=0) / weights.sum()
    else:
        ab = np.median(lab[sel][:, 1:3], axis=0)
    return [float(v) for v in rgb], [float(v) for v in ab]


def _border_keep_mask(img: np.ndarray) -> np.ndarray:
    """Mask excluding uniform letterbox / screenshot-surround borders.

    Frames grabbed as screenshots often carry pure-black (or white) bars
    and player chrome around the actual picture. Those bars are not scene
    content: they drag the median luma down (inflating the exposure
    estimate) and crush p5 to zero (breaking the LOG heuristic). Edge
    rows/columns that are almost entirely near-black or near-white are
    trimmed, up to a quarter of each dimension, and only while a
    substantial interior remains — a genuinely dark scene keeps its
    (non-uniform) edges.
    """
    h, w = img.shape[:2]
    lum = luma(img)
    near_black = lum < 0.03
    near_white = lum > 0.97

    def _trim(frac_black: np.ndarray, frac_white: np.ndarray,
              limit: int) -> tuple[int, int]:
        uniform = (frac_black > 0.98) | (frac_white > 0.98)
        lo = 0
        while lo < limit and uniform[lo]:
            lo += 1
        hi = len(uniform)
        while hi > len(uniform) - limit and uniform[hi - 1]:
            hi -= 1
        return lo, hi

    top, bottom = _trim(near_black.mean(axis=1), near_white.mean(axis=1),
                        h // 4)
    left, right = _trim(near_black.mean(axis=0), near_white.mean(axis=0),
                        w // 4)
    keep = np.zeros((h, w), dtype=bool)
    if bottom - top >= max(h // 2, 8) and right - left >= max(w // 2, 8):
        keep[top:bottom, left:right] = True
    else:
        keep[:, :] = True
    return keep


def analyze(
    img: np.ndarray,
    exclude_rect: tuple[float, float, float, float] | None = None,
) -> Analysis:
    """Measure one Rec.709-like gamma-encoded image."""
    img = np.clip(img.astype(np.float32), 0.0, 1.0)
    h, w = img.shape[:2]
    keep = exclude_rectangle_mask((h, w), exclude_rect) & _border_keep_mask(img)
    if not keep.any():
        keep = exclude_rectangle_mask((h, w), exclude_rect)
    skin = skin_mask(img)
    lum = luma(img)
    lum_lin = luma(gamma24_decode(img))
    lab = rec709_gamma_to_lab(img)
    hsv = rgb_to_hsv(img)

    a = Analysis()
    kept_lum = lum[keep]
    kept_lin = lum_lin[keep]
    for p in config.PERCENTILES:
        a.percentiles_gamma[f"p{p}"] = float(np.percentile(kept_lum, p))
        a.percentiles_linear[f"p{p}"] = float(np.percentile(kept_lin, p))
    a.median_luma_gamma = a.percentiles_gamma["p50"]
    a.median_luma_linear = a.percentiles_linear["p50"]
    a.black_point = a.percentiles_gamma["p1"]
    a.white_point = a.percentiles_gamma["p99"]
    a.faded_blacks = a.black_point > 0.06
    a.clipped_fraction = float((kept_lum > 0.995).mean())
    a.clipped_highlights = a.white_point > 0.99 and a.clipped_fraction > 0.002
    a.crushed_fraction = float((kept_lum < 0.01).mean())
    a.channel_clipped_fraction = float(
        (np.any(img[keep] > 0.995, axis=1)).mean()) if keep.any() else 0.0
    a.contrast_spread = a.percentiles_gamma["p95"] - a.percentiles_gamma["p5"]
    denom = max(a.contrast_spread, 1e-6)
    a.contrast_slope = (
        a.percentiles_gamma["p75"] - a.percentiles_gamma["p25"]
    ) / denom

    p20 = float(np.percentile(kept_lum, 20))
    p80 = float(np.percentile(kept_lum, 80))
    a.shadow_rgb, a.shadow_lab_ab = _band_stats(img, lab, lum, keep, 0.0, p20)
    # Midtones exclude skin so faces do not skew white balance.
    a.midtone_rgb, a.midtone_lab_ab = _band_stats(
        img, lab, lum, keep & ~skin, p20, p80, fallback=keep
    )
    a.highlight_rgb, a.highlight_lab_ab = _band_stats(
        img, lab, lum, keep, p80, 1.01
    )

    chroma = np.hypot(lab[..., 1], lab[..., 2])
    a.mean_chroma = float(chroma[keep].mean())
    a.mean_saturation = float(hsv[..., 1][keep].mean())
    usable = keep & (lum > 0.03) & (lum < 0.97)
    colorful = usable & (chroma > 5.0)
    if colorful.sum() < 20:
        colorful = usable if usable.any() else keep
    kept_colorful = chroma[colorful]
    if kept_colorful.size:
        a.colorful_mean_chroma = float(kept_colorful.mean())
        a.colorful_median_chroma = float(np.median(kept_colorful))
        a.colorful_p75_chroma = float(np.percentile(kept_colorful, 75))
    # Global cast: chroma-weighted mean a*/b*. sqrt weighting lets the
    # dominant color family speak without a few saturated pixels (a neon
    # sign, a yellow collar) shouting over everything else.
    cast_sel = usable if usable.any() else keep
    weights = np.sqrt(np.clip(chroma[cast_sel], 0.0, 36.0))
    if weights.sum() > 1e-6:
        a.global_cast_lab_ab = [
            float(v) for v in
            (lab[cast_sel][:, 1:3] * weights[:, None]).sum(axis=0)
            / weights.sum()
        ]
    else:
        a.global_cast_lab_ab = list(a.midtone_lab_ab)
    midtone = keep & (lum >= p20) & (lum < p80)
    a.midtone_colorful_fraction = float(
        (midtone & ~skin & (chroma > 5.0)).sum() / max(int(keep.sum()), 1))
    a.skin_fraction = float(skin[keep].mean())
    skin_kept = skin & keep
    if skin_kept.sum() >= 20:
        a.skin_median_luma_gamma = float(np.median(lum[skin_kept]))
        a.skin_median_luma_linear = float(np.median(lum_lin[skin_kept]))
        a.skin_median_chroma = float(np.median(chroma[skin_kept]))
        a.skin_median_lab_ab = [
            float(np.median(lab[skin_kept][:, 1])),
            float(np.median(lab[skin_kept][:, 2])),
        ]

    # Per-hue bins (skin excluded).
    hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    colorful = keep & ~skin & (sat > 0.15) & (val > 0.05) & (val < 0.99)
    total = max(int(keep.sum()), 1)
    for i in range(12):
        lo, hi = i * 30.0, (i + 1) * 30.0
        sel = colorful & (hue >= lo) & (hue < hi)
        frac = float(sel.sum()) / total
        if sel.sum() >= 20:
            # Circular mean hue within the bin.
            ang = np.deg2rad(hue[sel])
            mean_hue = float(
                np.rad2deg(np.arctan2(np.sin(ang).mean(), np.cos(ang).mean()))
                % 360.0
            )
            mean_sat = float(sat[sel].mean())
            mean_chroma = float(chroma[sel].mean())
        else:
            mean_hue, mean_sat, mean_chroma = (lo + hi) / 2.0, 0.0, 0.0
        a.hue_bins.append(
            {
                "name": HUE_BIN_NAMES[i],
                "fraction": frac,
                "mean_hue": mean_hue,
                "mean_saturation": mean_sat,
                "mean_chroma": mean_chroma,
            }
        )

    # Finishing heuristics.
    gray = lum
    lap = (
        -4.0 * gray[1:-1, 1:-1]
        + gray[:-2, 1:-1] + gray[2:, 1:-1]
        + gray[1:-1, :-2] + gray[1:-1, 2:]
    )
    a.grain_level = float(np.std(lap)) if lap.size else 0.0
    highlights = gray > 0.85
    if highlights.any() and (~highlights).any():
        # Brightness just outside highlight areas vs overall: bloom proxy.
        dilated = highlights.copy()
        for _ in range(3):
            d = dilated.copy()
            d[1:, :] |= dilated[:-1, :]
            d[:-1, :] |= dilated[1:, :]
            d[:, 1:] |= dilated[:, :-1]
            d[:, :-1] |= dilated[:, 1:]
            dilated = d
        ring = dilated & ~highlights
        a.glow_level = float(gray[ring].mean()) if ring.any() else 0.0
    ch, cw = h // 4, w // 4
    center = gray[ch : h - ch or h, cw : w - cw or w]
    border = np.concatenate(
        [gray[:ch].ravel(), gray[h - ch :].ravel(),
         gray[:, :cw].ravel(), gray[:, w - cw :].ravel()]
    ) if ch and cw else gray.ravel()
    a.vignette_ratio = float(border.mean() / max(center.mean(), 1e-6))

    a.looks_like_log = bool(
        a.contrast_spread < config.LOG_MAX_SPREAD
        and a.percentiles_gamma["p5"] > config.LOG_BLACK_LIFT
        and a.mean_saturation < config.LOG_MAX_SATURATION
    )
    # Strong evidence of an already-converted, display-ready image. Note
    # what is absent: lifted blacks / flatness failing. A dark S-Log frame
    # (mostly black background, compressed highlights, low saturation)
    # satisfies none of these, so it no longer false-warns.
    a.strong_rec709_evidence = bool(
        (a.contrast_spread > config.REC709_STRONG_SPREAD
         and a.mean_saturation > config.REC709_STRONG_SATURATION)
        or (a.percentiles_gamma["p95"] > config.REC709_STRONG_HIGHLIGHT
            and a.percentiles_gamma["p5"] < config.REC709_STRONG_BLACK
            and a.mean_saturation > config.LOG_MAX_SATURATION)
        or (a.clipped_highlights
            and a.contrast_spread > 0.45
            and a.mean_saturation > 0.25)
    )
    return a
