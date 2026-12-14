"""Matching pipeline: estimate adjustments, and apply them (forward model).

The SAME parameter values drive the preview image and the recipe cards, so
what you see in the preview is what the recipe describes.

Working space: gamma-encoded Rec.709-like RGB float. Exposure and white
balance gains are applied in linear light (decode Gamma 2.4, multiply,
re-encode); contrast/saturation/hue work in gamma space like most grading
controls feel. Pure functions, no UI code.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import numpy as np

from . import config
from .analysis import Analysis, analyze, hsv_to_rgb, luma, rgb_to_hsv
from .color import gamma24_decode, gamma24_encode
from .masks import skin_mask

STEP_ORDER = [
    "exposure", "white_balance", "contrast", "highlights_shadows",
    "saturation", "color_shifts", "split_toning", "finishing",
]
STEP_LABELS = {
    "exposure": "Exposure",
    "white_balance": "White Balance",
    "contrast": "Contrast",
    "highlights_shadows": "Highlights / Shadows",
    "saturation": "Saturation",
    "color_shifts": "Color Shifts",
    "split_toning": "Split Toning",
    "finishing": "Finishing (suggestions)",
}


@dataclass
class Params:
    """One full set of adjustments. Neutral values change nothing."""

    exposure_stops: float = 0.0
    wb_gains: list[float] = field(default_factory=lambda: [1.0, 1.0, 1.0])
    wb_delta_ab: list[float] = field(default_factory=lambda: [0.0, 0.0])
    contrast_slope: float = 1.0
    contrast_pivot: float = config.RESOLVE_PIVOT_DEFAULT
    black_offset: float = 0.0
    white_gain: float = 1.0
    shadow_offset: float = 0.0
    highlight_offset: float = 0.0
    saturation_factor: float = 1.0
    hue_shifts: list[float] = field(default_factory=lambda: [0.0] * 12)
    hue_sat_factors: list[float] = field(default_factory=lambda: [1.0] * 12)
    split_shadow_tint: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    split_highlight_tint: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    finishing: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "Params":
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in data.items() if k in known})


def _angle_diff(a: float, b: float) -> float:
    """Smallest signed difference a-b in degrees, -180..180."""
    return (a - b + 180.0) % 360.0 - 180.0


def _weighted_quantile(values: list[float], weights: list[float],
                       q: float) -> float:
    order = np.argsort(values)
    v = np.asarray(values, dtype=np.float64)[order]
    w = np.asarray(weights, dtype=np.float64)[order]
    cumulative = np.cumsum(w) - 0.5 * w
    cumulative /= cumulative[-1] + 0.5 * w[-1]
    return float(np.interp(q, cumulative, v))


def estimate_exposure_stops(ref: Analysis, clip: Analysis) -> float:
    """Robust exposure estimate, in stops, moving `clip` toward `ref`.

    Several tonal anchors each imply an exposure correction: luma
    percentiles (p25/p50/p75/p90/p95, linear light) and median skin luma
    when both images have enough skin. If the clip truly is the same kind
    of scene exposed differently, every anchor implies about the same
    correction and it is applied in full. If the anchors disagree widely,
    the scenes are composed differently (bright city reference vs
    mostly-black portrait) and the median ratio mostly measures that
    composition difference — applying it in full destroys the face — so
    the correction is damped in proportion to the disagreement. Skin and
    highlight anchors additionally cap how far a positive correction may
    push them past the reference.
    """
    candidates: list[tuple[float, float, str]] = []  # (stops, weight, label)
    for pct, weight in ((25, 1.0), (50, 2.0), (75, 1.0), (90, 0.5),
                        (95, 0.5)):
        ref_lin = ref.percentiles_linear.get(f"p{pct}", 0.0)
        clip_lin = clip.percentiles_linear.get(f"p{pct}", 0.0)
        if ref_lin > 1e-5 and clip_lin > 1e-5:
            candidates.append(
                (math.log2(ref_lin / clip_lin), weight, f"p{pct}"))
    skin_stops = None
    if (ref.skin_fraction >= config.EXPOSURE_MIN_SKIN_FRACTION
            and clip.skin_fraction >= config.EXPOSURE_MIN_SKIN_FRACTION
            and ref.skin_median_luma_linear > 1e-5
            and clip.skin_median_luma_linear > 1e-5):
        skin_stops = math.log2(
            ref.skin_median_luma_linear / clip.skin_median_luma_linear)
        candidates.append((skin_stops, 2.0, "skin"))
    if not candidates:
        return 0.0

    values = [c[0] for c in candidates]
    weights = [c[1] for c in candidates]
    center = _weighted_quantile(values, weights, 0.5)
    disagreement = (_weighted_quantile(values, weights, 0.75)
                    - _weighted_quantile(values, weights, 0.25))
    excess = max(0.0, disagreement - config.EXPOSURE_AGREEMENT_TOLERANCE)
    damping = 1.0 / (1.0 + excess / config.EXPOSURE_DAMPING_SCALE)
    if center >= 0:
        stops = center * damping
        # Never push skin / highlights far past the reference anchors.
        headroom = config.EXPOSURE_ANCHOR_HEADROOM_STOPS
        caps = [v + headroom for v, _, label in candidates
                if label in ("skin", "p95")]
        if caps:
            stops = min(stops, min(caps))
        stops = max(stops, 0.0)
    else:
        # Darkening is less destructive than brightening (no noise
        # amplification), so damp it only half as much.
        stops = center * (0.5 + 0.5 * damping)
    return float(np.clip(stops, -config.MAX_EXPOSURE_STOPS,
                         config.MAX_EXPOSURE_STOPS))


def estimate_params(ref: Analysis, clip: Analysis) -> Params:
    """Estimate adjustments that move `clip` toward `ref`."""
    p = Params()

    # 1. Exposure: robust multi-anchor estimate (see estimate_exposure_stops).
    p.exposure_stops = estimate_exposure_stops(ref, clip)

    # 2. White balance from midtone Lab cast difference (skin excluded in
    #    the analysis already).
    da = ref.midtone_lab_ab[0] - clip.midtone_lab_ab[0]
    db = ref.midtone_lab_ab[1] - clip.midtone_lab_ab[1]
    p.wb_delta_ab = [float(da), float(db)]
    k = config.WB_GAIN_PER_LAB_UNIT
    p.wb_gains = [
        float(np.clip(1.0 + db * k, 0.6, 1.7)),
        float(np.clip(1.0 - da * k, 0.6, 1.7)),
        float(np.clip(1.0 - db * k, 0.6, 1.7)),
    ]

    # 3. Contrast slope from percentile spread ratio.
    if clip.contrast_spread > 1e-4:
        slope = ref.contrast_spread / clip.contrast_spread
        p.contrast_slope = float(
            np.clip(slope, config.MIN_CONTRAST_SLOPE, config.MAX_CONTRAST_SLOPE)
        )
    p.contrast_pivot = float(np.clip(clip.median_luma_gamma, 0.1, 0.9))

    # 4. Black/white points and shadow/highlight offsets.
    p.black_offset = float(np.clip(ref.black_point - clip.black_point, -0.15, 0.15))
    if clip.white_point > 0.05:
        p.white_gain = float(np.clip(ref.white_point / clip.white_point, 0.7, 1.3))
    p.shadow_offset = float(np.clip(
        (ref.percentiles_gamma["p25"] - clip.percentiles_gamma["p25"])
        * config.SHADOW_OFFSET_PER_UNIT, -0.15, 0.15))
    p.highlight_offset = float(np.clip(
        (ref.percentiles_gamma["p75"] - clip.percentiles_gamma["p75"])
        * config.HIGHLIGHT_OFFSET_PER_UNIT, -0.15, 0.15))

    # 5. Saturation from mean Lab chroma ratio.
    if clip.mean_chroma > 0.5:
        factor = ref.mean_chroma / clip.mean_chroma
        p.saturation_factor = float(np.clip(
            factor, config.MIN_SATURATION_FACTOR, config.MAX_SATURATION_FACTOR))

    # 6. Per-hue shifts where both images have enough of that hue.
    for i in range(12):
        rb, cb = ref.hue_bins[i], clip.hue_bins[i]
        if (rb["fraction"] >= config.MIN_HUE_BIN_FRACTION
                and cb["fraction"] >= config.MIN_HUE_BIN_FRACTION):
            shift = _angle_diff(rb["mean_hue"], cb["mean_hue"])
            p.hue_shifts[i] = float(np.clip(
                shift, -config.MAX_HUE_SHIFT_DEGREES, config.MAX_HUE_SHIFT_DEGREES))
            if cb["mean_chroma"] > 0.5:
                p.hue_sat_factors[i] = float(np.clip(
                    rb["mean_chroma"] / cb["mean_chroma"],
                    config.MIN_HUE_SAT_FACTOR, config.MAX_HUE_SAT_FACTOR))

    # 7. Split toning from shadow/highlight cast differences.
    def tint(ref_ab, clip_ab):
        da_ = ref_ab[0] - clip_ab[0]
        db_ = ref_ab[1] - clip_ab[1]
        s = config.SPLIT_TONE_PER_LAB_UNIT
        # a* -> magenta/green axis, b* -> yellow/blue axis, as RGB offsets.
        rgb = [db_ * s + da_ * s * 0.5, -da_ * s, -db_ * s + da_ * s * 0.5]
        return [float(np.clip(v, -config.MAX_SPLIT_TONE_OFFSET,
                               config.MAX_SPLIT_TONE_OFFSET)) for v in rgb]

    p.split_shadow_tint = tint(ref.shadow_lab_ab, clip.shadow_lab_ab)
    p.split_highlight_tint = tint(ref.highlight_lab_ab, clip.highlight_lab_ab)

    # 8. Finishing suggestions (heuristics; advice, gentle preview).
    p.finishing = {
        "grain": bool(ref.grain_level > clip.grain_level * config.GRAIN_SUGGEST_RATIO
                      and ref.grain_level > 0.01),
        "glow": bool(ref.glow_level - clip.glow_level > config.GLOW_SUGGEST_DELTA),
        "vignette": bool(clip.vignette_ratio - ref.vignette_ratio
                         > config.VIGNETTE_SUGGEST_DELTA),
        "ref_grain": ref.grain_level, "clip_grain": clip.grain_level,
        "ref_glow": ref.glow_level, "clip_glow": clip.glow_level,
        "ref_vignette_ratio": ref.vignette_ratio,
        "clip_vignette_ratio": clip.vignette_ratio,
    }
    return p


def scale_params(
    p: Params,
    global_strength: float = 1.0,
    step_strengths: dict[str, float] | None = None,
    enabled: dict[str, bool] | None = None,
) -> Params:
    """Return params interpolated toward neutral by strength settings."""
    step_strengths = step_strengths or {}
    enabled = enabled or {}

    def s(step: str) -> float:
        if not enabled.get(step, True):
            return 0.0
        return float(np.clip(global_strength, 0, 1)) * float(
            np.clip(step_strengths.get(step, 1.0), 0, 1))

    def mix(value, neutral, step):
        return neutral + (value - neutral) * s(step)

    out = Params()
    out.exposure_stops = mix(p.exposure_stops, 0.0, "exposure")
    out.wb_gains = [mix(g, 1.0, "white_balance") for g in p.wb_gains]
    out.wb_delta_ab = [v * s("white_balance") for v in p.wb_delta_ab]
    out.contrast_slope = mix(p.contrast_slope, 1.0, "contrast")
    out.contrast_pivot = p.contrast_pivot
    hs = "highlights_shadows"
    out.black_offset = mix(p.black_offset, 0.0, hs)
    out.white_gain = mix(p.white_gain, 1.0, hs)
    out.shadow_offset = mix(p.shadow_offset, 0.0, hs)
    out.highlight_offset = mix(p.highlight_offset, 0.0, hs)
    out.saturation_factor = mix(p.saturation_factor, 1.0, "saturation")
    out.hue_shifts = [v * s("color_shifts") for v in p.hue_shifts]
    out.hue_sat_factors = [mix(v, 1.0, "color_shifts") for v in p.hue_sat_factors]
    out.split_shadow_tint = [v * s("split_toning") for v in p.split_shadow_tint]
    out.split_highlight_tint = [v * s("split_toning") for v in p.split_highlight_tint]
    out.finishing = dict(p.finishing)
    out.finishing["strength"] = s("finishing")
    return out


# ---------------------------------------------------------------------------
# Forward model: apply params to an image
# ---------------------------------------------------------------------------

def _apply_exposure_wb(img, p: Params, do_exposure=True, do_wb=True):
    linear = gamma24_decode(np.clip(img, 0, 1)).astype(np.float64)
    if do_exposure:
        linear *= 2.0 ** p.exposure_stops
    if do_wb:
        linear *= np.array(p.wb_gains, dtype=np.float64)
    return gamma24_encode(np.maximum(linear, 0.0))


def _apply_contrast(img, p: Params):
    return (img - p.contrast_pivot) * p.contrast_slope + p.contrast_pivot


def _apply_highlights_shadows(img, p: Params):
    lum = luma(np.clip(img, 0, 1))[..., None]
    shadow_w = np.clip(1.0 - lum / 0.5, 0.0, 1.0) ** 2
    highlight_w = np.clip((lum - 0.5) / 0.5, 0.0, 1.0) ** 2
    out = img + p.black_offset * (1.0 - np.clip(img, 0, 1))
    out = out * p.white_gain
    out = out + p.shadow_offset * shadow_w + p.highlight_offset * highlight_w
    return out


def _apply_saturation(img, factor: float):
    lum = luma(np.clip(img, 0, 1))[..., None]
    return lum + (img - lum) * factor


def _apply_color_shifts(img, p: Params, skin_protection: bool = True):
    if all(abs(v) < 1e-6 for v in p.hue_shifts) and all(
        abs(v - 1.0) < 1e-6 for v in p.hue_sat_factors
    ):
        return img
    hsv = rgb_to_hsv(np.clip(img, 0, 1))
    hue = hsv[..., 0]
    # Smooth interpolation between bin centers (15, 45, ..., 345 degrees).
    pos = ((hue - 15.0) % 360.0) / 30.0
    i0 = np.floor(pos).astype(int) % 12
    i1 = (i0 + 1) % 12
    frac = pos - np.floor(pos)
    shifts = np.array(p.hue_shifts)
    sats = np.array(p.hue_sat_factors)
    shift_map = shifts[i0] * (1 - frac) + shifts[i1] * frac
    sat_map = sats[i0] * (1 - frac) + sats[i1] * frac
    # Only affect reasonably colorful pixels.
    weight = np.clip((hsv[..., 1] - 0.08) / 0.25, 0.0, 1.0)
    if skin_protection:
        weight = np.where(skin_mask(np.clip(img, 0, 1)), weight * 0.15, weight)
    hsv2 = hsv.copy()
    hsv2[..., 0] = (hue + shift_map * weight) % 360.0
    hsv2[..., 1] = np.clip(hsv[..., 1] * (1.0 + (sat_map - 1.0) * weight), 0, 1)
    return hsv_to_rgb(hsv2)


def _apply_split_toning(img, p: Params):
    lum = luma(np.clip(img, 0, 1))[..., None]
    shadow_w = np.clip(1.0 - lum / 0.5, 0.0, 1.0) ** 2
    highlight_w = np.clip((lum - 0.5) / 0.5, 0.0, 1.0) ** 2
    return (
        img
        + np.array(p.split_shadow_tint) * shadow_w
        + np.array(p.split_highlight_tint) * highlight_w
    )


def _apply_finishing(img, p: Params):
    strength = float(p.finishing.get("strength", 1.0))
    if strength <= 0:
        return img
    out = img.astype(np.float64)
    h, w = img.shape[:2]
    if p.finishing.get("vignette"):
        yy, xx = np.mgrid[0:h, 0:w]
        dist = np.sqrt(((xx - w / 2) / max(w / 2, 1)) ** 2
                       + ((yy - h / 2) / max(h / 2, 1)) ** 2)
        factor = 1.0 - 0.25 * strength * np.clip(dist - 0.6, 0, 1) ** 2
        out = out * factor[..., None]
    if p.finishing.get("glow"):
        # Cheap glow: blur bright areas with a box filter via cumulative sums
        # is overkill here; use downscale/upscale blur with numpy only.
        small = np.clip(out, 0, 1)[::8, ::8]
        glow = np.repeat(np.repeat(small, 8, axis=0), 8, axis=1)[:h, :w]
        glow = np.clip(glow - 0.6, 0, None) ** 2
        out = out + glow * 0.35 * strength
    if p.finishing.get("grain"):
        rng = np.random.default_rng(12345)  # deterministic preview grain
        noise = rng.normal(0.0, 0.02 * strength, (h, w, 1))
        out = out + noise
    return out.astype(np.float32)


def apply_params(
    img: np.ndarray,
    p: Params,
    skin_protection: bool = True,
    upto_step: str | None = None,
    include_finishing: bool = True,
) -> np.ndarray:
    """Apply the pipeline in order. `upto_step` stops after that step
    (used for per-step before/after previews)."""
    out = img.astype(np.float32)
    steps = STEP_ORDER if upto_step is None else STEP_ORDER[: STEP_ORDER.index(upto_step) + 1]
    for step in steps:
        if step == "exposure":
            out = _apply_exposure_wb(out, p, do_exposure=True, do_wb=False)
        elif step == "white_balance":
            out = _apply_exposure_wb(out, p, do_exposure=False, do_wb=True)
        elif step == "contrast":
            out = _apply_contrast(out, p)
        elif step == "highlights_shadows":
            out = _apply_highlights_shadows(out, p)
        elif step == "saturation":
            out = _apply_saturation(out, p.saturation_factor)
        elif step == "color_shifts":
            out = _apply_color_shifts(out, p, skin_protection)
        elif step == "split_toning":
            out = _apply_split_toning(out, p)
        elif step == "finishing" and include_finishing:
            out = _apply_finishing(out, p)
        out = np.clip(out, 0.0, 1.0).astype(np.float32)
    return out


_STEP_FIELDS = {
    "exposure": ("exposure_stops",),
    "white_balance": ("wb_gains", "wb_delta_ab"),
    "contrast": ("contrast_slope", "contrast_pivot"),
    "highlights_shadows": ("black_offset", "white_gain",
                           "shadow_offset", "highlight_offset"),
    "saturation": ("saturation_factor",),
    "color_shifts": ("hue_shifts", "hue_sat_factors"),
    "split_toning": ("split_shadow_tint", "split_highlight_tint"),
}


def estimate_params_sequential(
    ref_img: np.ndarray,
    clip_img: np.ndarray,
    exclude_rect=None,
    skin_protection: bool = True,
) -> Params:
    """Estimate step by step, applying each step before measuring the next.

    Estimating every step independently from the original clip double-counts
    (exposure changes contrast spread, contrast changes chroma, ...), which
    overshoots. Sequential estimation mirrors how a colorist works through
    the node tree and how the preview applies the params.
    """
    ref = analyze(ref_img, exclude_rect)
    current = clip_img.astype(np.float32)
    final = Params()
    for step in STEP_ORDER[:-1]:  # finishing handled from ref vs original
        est = estimate_params(ref, analyze(current, exclude_rect))
        single = Params()
        for field_name in _STEP_FIELDS[step]:
            setattr(single, field_name, getattr(est, field_name))
            setattr(final, field_name, getattr(est, field_name))
        current = apply_params(current, single, skin_protection,
                               upto_step=step, include_finishing=False)
    final.finishing = estimate_params(
        ref, analyze(clip_img, exclude_rect)).finishing
    return final
