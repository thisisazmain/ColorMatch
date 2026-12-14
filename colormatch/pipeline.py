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
from .masks import skin_mask, skin_weight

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


def estimate_saturation_factor(ref: Analysis, clip: Analysis) -> float:
    """Robust saturation factor moving `clip` toward `ref`.

    Mean-chroma ratio alone measures composition: a reference filled
    with warm objects vs a clip that is mostly neutral background gives
    a ratio above 3 even when the clip's actual colors (skin included)
    are already as chromatic as the reference's — and applying that as
    global saturation posterizes LOG-decoded 8-bit skin. So several
    chroma anchors vote in log space: overall mean (composition-aware,
    low weight), colorful-pixel mean/median/p75 (how colorful the
    colors are), and skin median chroma. Agreement = a genuine
    saturation difference, applied in full; disagreement = composition
    difference, damped toward 1.0. Hard-capped regardless (config).
    """
    candidates: list[tuple[float, float]] = []  # (log ratio, weight)
    anchors = [
        (ref.mean_chroma, clip.mean_chroma, 0.5),
        (ref.colorful_mean_chroma, clip.colorful_mean_chroma, 2.0),
        (ref.colorful_median_chroma, clip.colorful_median_chroma, 1.0),
        (ref.colorful_p75_chroma, clip.colorful_p75_chroma, 1.0),
    ]
    if (ref.skin_fraction >= config.EXPOSURE_MIN_SKIN_FRACTION
            and clip.skin_fraction >= config.EXPOSURE_MIN_SKIN_FRACTION):
        anchors.append(
            (ref.skin_median_chroma, clip.skin_median_chroma, 1.0))
    for ref_chroma, clip_chroma, weight in anchors:
        if ref_chroma > 0.5 and clip_chroma > 0.5:
            candidates.append((math.log(ref_chroma / clip_chroma), weight))
    if not candidates:
        return 1.0
    values = [c[0] for c in candidates]
    weights = [c[1] for c in candidates]
    center = _weighted_quantile(values, weights, 0.5)
    disagreement = (_weighted_quantile(values, weights, 0.75)
                    - _weighted_quantile(values, weights, 0.25))
    excess = max(0.0, disagreement - config.SATURATION_AGREEMENT_TOLERANCE)
    damping = 1.0 / (1.0 + excess / config.SATURATION_DAMPING_SCALE)
    factor = math.exp(center * damping
                      * config.SATURATION_CHROMA_CALIBRATION)
    return float(np.clip(factor, config.MIN_SATURATION_FACTOR,
                         config.MAX_SATURATION_FACTOR))


def estimate_params(ref: Analysis, clip: Analysis) -> Params:
    """Estimate adjustments that move `clip` toward `ref`."""
    p = Params()

    # 1. Exposure: robust multi-anchor estimate (see estimate_exposure_stops).
    p.exposure_stops = estimate_exposure_stops(ref, clip)

    # 2. White balance from Lab cast difference. Normally the non-skin
    #    midtone cast (faces must not skew it), but blended toward the
    #    chroma-weighted global cast when the non-skin colorful sample is
    #    too small to trust — e.g. a reference dominated by warm
    #    skin-like objects (wood, clock, tabletop) against a clip that is
    #    mostly neutral background. Without the blend the reference's
    #    warmth is invisible here and saturation tries to supply it.
    mid_da = ref.midtone_lab_ab[0] - clip.midtone_lab_ab[0]
    mid_db = ref.midtone_lab_ab[1] - clip.midtone_lab_ab[1]
    ref_cast = ref.global_cast_lab_ab or ref.midtone_lab_ab
    clip_cast = clip.global_cast_lab_ab or clip.midtone_lab_ab
    global_da = ref_cast[0] - clip_cast[0]
    global_db = ref_cast[1] - clip_cast[1]
    reliability = float(np.clip(
        min(ref.midtone_colorful_fraction,
            clip.midtone_colorful_fraction)
        / config.WB_CAST_RELIABILITY_FRACTION, 0.0, 1.0))
    da = reliability * mid_da + (1.0 - reliability) * global_da
    db = reliability * mid_db + (1.0 - reliability) * global_db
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

    # 5. Saturation: robust multi-anchor chroma estimate (see
    #    estimate_saturation_factor). Never the raw mean-chroma ratio.
    p.saturation_factor = estimate_saturation_factor(ref, clip)

    # 6. Per-hue shifts where both images have enough of that hue.
    for i in range(12):
        rb, cb = ref.hue_bins[i], clip.hue_bins[i]
        if (rb["fraction"] >= config.MIN_HUE_BIN_FRACTION
                and cb["fraction"] >= config.MIN_HUE_BIN_FRACTION):
            # Scale by how much of the frame this hue actually occupies:
            # tiny bins are mostly noise and must not get full-strength
            # shifts (they speckle dark backgrounds).
            confidence = float(np.clip(
                min(rb["fraction"], cb["fraction"])
                / config.HUE_CONFIDENCE_FRACTION, 0.0, 1.0))
            # Bins whose mean chroma is tiny are near-neutral pixels
            # sorted by noise hue; their chroma ratio is meaningless.
            confidence *= float(np.clip(
                min(rb["mean_chroma"], cb["mean_chroma"]) / 5.0, 0.0, 1.0))
            shift = _angle_diff(rb["mean_hue"], cb["mean_hue"])
            p.hue_shifts[i] = float(np.clip(
                shift, -config.MAX_HUE_SHIFT_DEGREES,
                config.MAX_HUE_SHIFT_DEGREES)) * confidence
            if cb["mean_chroma"] > 0.5:
                raw = float(np.clip(
                    rb["mean_chroma"] / cb["mean_chroma"],
                    config.MIN_HUE_SAT_FACTOR, config.MAX_HUE_SAT_FACTOR))
                p.hue_sat_factors[i] = 1.0 + (raw - 1.0) * confidence

    # 7. Split toning from shadow/highlight cast differences.
    def tint(ref_ab, clip_ab):
        da_ = ref_ab[0] - clip_ab[0]
        db_ = ref_ab[1] - clip_ab[1]
        s = config.SPLIT_TONE_PER_LAB_UNIT
        # a* -> magenta/green axis, b* -> yellow/blue axis, as RGB offsets.
        rgb = [db_ * s + da_ * s * 0.5, -da_ * s, -db_ * s + da_ * s * 0.5]
        return [float(np.clip(v, -config.MAX_SPLIT_TONE_OFFSET,
                               config.MAX_SPLIT_TONE_OFFSET)) for v in rgb]

    # Shadow cast is uninformative when both images' shadows are
    # near-black (near-black pixels carry almost no cast, so the
    # measured difference is ~0 even when the reference's low-midtones
    # and background are strongly warm and the clip's are neutral
    # gray). Blend toward the global cast in proportion to how weak
    # the shadow casts are; a genuinely teal-shadowed reference has a
    # strong shadow cast and is trusted as measured.
    shadow_strength = max(
        float(np.hypot(*ref.shadow_lab_ab)),
        float(np.hypot(*clip.shadow_lab_ab)))
    shadow_reliability = float(np.clip(
        shadow_strength / config.SPLIT_SHADOW_CAST_RELIABILITY_CHROMA,
        0.0, 1.0))

    def effective_shadow_cast(a: Analysis) -> list[float]:
        global_ab = a.global_cast_lab_ab or a.shadow_lab_ab
        return [
            shadow_reliability * a.shadow_lab_ab[i]
            + (1.0 - shadow_reliability)
            * config.SPLIT_SHADOW_GLOBAL_CAST_WEIGHT * global_ab[i]
            for i in range(2)
        ]

    p.split_shadow_tint = tint(effective_shadow_cast(ref),
                               effective_shadow_cast(clip))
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


def _tone_weights(lum: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Shadow/highlight zone weights for gamma-space luma (..., 1).

    The zones must engage on dark, low-key images too: with the old
    highlight weight (zero below luma 0.5), highlight offsets and
    highlight split toning did literally nothing on a night portrait
    whose p99 is 0.38, so the reference's warm highlights could never
    be matched. These weights overlap in the midtones like Resolve's
    Lift/Gain wheels do — Lift moves shadows most, Gain moves
    highlights most, both taper through the middle. Color-only, so
    the exported LUT matches the preview.
    """
    lum = np.clip(lum, 0.0, 1.0)
    shadow_w = np.clip(1.0 - lum / 0.45, 0.0, 1.0) ** 2
    highlight_w = np.clip((lum - 0.08) / 0.42, 0.0, 1.0) ** 1.5
    return shadow_w, highlight_w


def _apply_highlights_shadows(img, p: Params):
    lum = luma(np.clip(img, 0, 1))[..., None]
    shadow_w, highlight_w = _tone_weights(lum)
    # Black/white point moves are tonal, not global: the old model
    # multiplied the WHOLE image by white_gain, so matching a lower
    # reference white point (gain 0.82) dragged midtones and the
    # subject down 18% and undid the contrast step. Lift/Gain in
    # Resolve taper by zone; mirror that here.
    out = img + p.black_offset * shadow_w
    out = out * (1.0 + (p.white_gain - 1.0) * highlight_w)
    out = out + p.shadow_offset * shadow_w + p.highlight_offset * highlight_w
    return out


def _apply_saturation(img, factor: float, skin_protection: bool = True):
    """Saturation around luma, skin-aware and gamut-safe.

    Two safeguards against the posterized patches aggressive saturation
    produces on LOG-decoded 8-bit footage:
    - Skin-colored pixels (soft mask) receive only part of a saturation
      increase; faces band and clip first, and reference warmth should
      come from white balance/split toning, not raw chroma expansion.
    - The per-pixel factor is capped at the largest value that keeps
      every channel inside 0..1, so saturated colors roll toward the
      gamut edge instead of one channel slamming into clipping while
      the others keep moving (which shifts hue in visible patches).
    Both depend only on pixel color, so the exported LUT matches.
    """
    img = np.clip(img, 0, 1)
    lum = luma(img)[..., None]
    deviation = img - lum
    factor_map = np.full(lum.shape[:2], float(factor), dtype=np.float64)
    if skin_protection and factor > 1.0:
        protection = config.SKIN_SATURATION_PROTECTION
        factor_map = 1.0 + (factor - 1.0) * (
            1.0 - protection * skin_weight(img))
    if factor > 1.0:
        # Largest chroma scale that stays in gamut, per pixel.
        with np.errstate(divide="ignore", invalid="ignore"):
            headroom = np.where(
                deviation > 1e-9, (1.0 - lum) / np.maximum(deviation, 1e-9),
                np.where(deviation < -1e-9,
                         lum / np.maximum(-deviation, 1e-9), np.inf))
        max_factor = headroom.min(axis=2)
        factor_map = np.minimum(factor_map, np.maximum(max_factor, 1.0))
    return lum + deviation * factor_map[..., None]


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
    shadow_w, highlight_w = _tone_weights(lum)
    # Taper the shadow tint out at pure black so tinting the shadows
    # warm does not lift/fade the black point the contrast step set.
    shadow_w = shadow_w * np.clip(lum / 0.04, 0.0, 1.0)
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
            out = _apply_saturation(out, p.saturation_factor,
                                    skin_protection)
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


def _sequential_pass(ref: Analysis, current: np.ndarray, exclude_rect,
                     skin_protection: bool) -> tuple[Params, np.ndarray]:
    """One step-by-step pass; returns (params, image after the pass)."""
    final = Params()
    for step in STEP_ORDER[:-1]:  # finishing handled from ref vs original
        est = estimate_params(ref, analyze(current, exclude_rect))
        single = Params()
        for field_name in _STEP_FIELDS[step]:
            setattr(single, field_name, getattr(est, field_name))
            setattr(final, field_name, getattr(est, field_name))
        current = apply_params(current, single, skin_protection,
                               upto_step=step, include_finishing=False)
    return final, current


def _compose_residual(base: Params, residual: Params) -> Params:
    """Fold a damped residual correction into the first-pass params.

    The recipe stays one node tree with one value per control; the
    residual is composed (exposure adds, gains/slopes multiply in log
    space, offsets/tints add) and every total is re-clamped to the
    first-pass safety caps, so refinement can close the remaining gap
    to the reference but cannot reintroduce the destructive extremes
    the caps exist to prevent.
    """
    out = Params()
    out.exposure_stops = float(np.clip(
        base.exposure_stops + np.clip(
            residual.exposure_stops * config.RESIDUAL_EXPOSURE_STRENGTH,
            -config.RESIDUAL_EXPOSURE_MAX_STOPS,
            config.RESIDUAL_EXPOSURE_MAX_STOPS),
        -config.MAX_EXPOSURE_STOPS, config.MAX_EXPOSURE_STOPS))
    wb_s = config.RESIDUAL_WB_STRENGTH
    out.wb_gains = [
        float(np.clip(b * (r ** wb_s), 0.55, 1.8))
        for b, r in zip(base.wb_gains, residual.wb_gains)
    ]
    out.wb_delta_ab = [
        float(b + r * wb_s)
        for b, r in zip(base.wb_delta_ab, residual.wb_delta_ab)
    ]
    out.contrast_slope = float(np.clip(
        base.contrast_slope
        * residual.contrast_slope ** config.RESIDUAL_CONTRAST_STRENGTH,
        config.MIN_CONTRAST_SLOPE, config.MAX_CONTRAST_SLOPE))
    out.contrast_pivot = base.contrast_pivot
    hs = config.RESIDUAL_HIGHLIGHTS_SHADOWS_STRENGTH
    out.black_offset = float(np.clip(
        base.black_offset + residual.black_offset * hs, -0.15, 0.15))
    out.white_gain = float(np.clip(
        base.white_gain * residual.white_gain ** hs, 0.7, 1.3))
    out.shadow_offset = float(np.clip(
        base.shadow_offset + residual.shadow_offset * hs, -0.15, 0.15))
    out.highlight_offset = float(np.clip(
        base.highlight_offset + residual.highlight_offset * hs,
        -0.15, 0.15))
    sat_cap = min(config.MAX_SATURATION_FACTOR,
                  max(base.saturation_factor,
                      config.RESIDUAL_MAX_SATURATION_FACTOR))
    out.saturation_factor = float(np.clip(
        base.saturation_factor
        * residual.saturation_factor ** config.RESIDUAL_SATURATION_STRENGTH,
        config.MIN_SATURATION_FACTOR, sat_cap))
    hue_s = config.RESIDUAL_HUE_STRENGTH
    out.hue_shifts = [
        float(np.clip(b + r * hue_s, -config.MAX_HUE_SHIFT_DEGREES,
                      config.MAX_HUE_SHIFT_DEGREES))
        for b, r in zip(base.hue_shifts, residual.hue_shifts)
    ]
    out.hue_sat_factors = [
        float(np.clip(b * r ** hue_s, config.MIN_HUE_SAT_FACTOR,
                      config.MAX_HUE_SAT_FACTOR))
        for b, r in zip(base.hue_sat_factors, residual.hue_sat_factors)
    ]
    split_s = config.RESIDUAL_SPLIT_TONE_STRENGTH
    cap = config.RESIDUAL_MAX_SPLIT_TONE_OFFSET
    out.split_shadow_tint = [
        float(np.clip(b + r * split_s, -cap, cap))
        for b, r in zip(base.split_shadow_tint, residual.split_shadow_tint)
    ]
    out.split_highlight_tint = [
        float(np.clip(b + r * split_s, -cap, cap))
        for b, r in zip(base.split_highlight_tint,
                        residual.split_highlight_tint)
    ]
    out.finishing = dict(base.finishing)
    return out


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

    A second, damped residual pass then re-measures the predicted result
    against the reference and composes the remaining correction into the
    same params. Without it the safety damping/caps in every estimator
    compound and the match stops visibly short of the reference mood;
    with it the result closes much of the residual gap while every total
    stays inside the original safety caps.
    """
    ref = analyze(ref_img, exclude_rect)
    final, current = _sequential_pass(
        ref, clip_img.astype(np.float32), exclude_rect, skin_protection)
    residual, _ = _sequential_pass(ref, current, exclude_rect,
                                   skin_protection)
    final = _compose_residual(final, residual)
    final.finishing = estimate_params(
        ref, analyze(clip_img, exclude_rect)).finishing
    return final
