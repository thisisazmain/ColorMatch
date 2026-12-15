"""Color profile conversion: camera signal -> working space -> Rec.709.

Pure functions, no UI code. All images are float32 numpy arrays shaped
(H, W, 3), RGB order.

Two-stage model (v1.4), mirroring the Resolve node tree the recipe
describes:

    camera profile --CST In-->  DaVinci Wide Gamut primaries +
                                DaVinci Intermediate transfer
                                (the GRADING / working space; values may
                                be negative or > 1 and are NOT clipped)
                   --grade-->   same working space
                   --CST Out--> Rec.709 primaries, Gamma 2.4, with a
                                documented tone/gamut-mapping
                                approximation (soft highlight shoulder +
                                saturation compression toward luma)
                                instead of hard clipping.

Before v1.4 the app converted straight to clipped Rec.709 gamma and
graded there, while the recipe told the user to grade between CST In
and CST Out in DWG/Intermediate — different math space, so exposure /
contrast / saturation behaved differently in Resolve than in the
preview and out-of-gamut color was destroyed before grading. The
working-space model below is the fix. It is still an approximation of
Resolve's CST (Blackmagic does not publish its exact tone/gamut
mapping), and the recipe cards say which CST settings to use so the
two agree as closely as possible.

Signal assumption: input stills/frames are treated as FULL-range signals
normalized to 0..1. When ffmpeg extracts a frame to PNG it expands
limited-range video to full range, and stills exported from Resolve are
full-range images, so this matches the intended workflow. Sony's published
S-Log formulas are defined on code values normalized by 1023 (10-bit),
which is exactly a full-range 0..1 signal. (In Resolve, camera MP4s are
usually limited/video range — the recipe cards remind the user to check
Clip Attributes > Data Levels, a classic cause of "CST looks wrong".)

References for the math:
- Sony, "Technical Summary for S-Gamut3.Cine/S-Log3 and S-Gamut3/S-Log3":
  S-Log3 encode/decode formulas and S-Gamut3 / S-Gamut3.Cine primaries.
  S-Gamut (paired with S-Log2) shares the S-Gamut3 primaries.
- Sony S-Log2 technical paper: encode
    r = x * 155 / (219 * 0.9)
    y = 0.432699 * log10(r + 0.037584) + 0.646596   (y = video-normalized)
    10-bit code = 64 + 876 * y
  18% gray (x=0.18) lands at code 347, matching Sony's table.
- Blackmagic Design, "DaVinci Wide Gamut / Intermediate" specification
  (v1.1): DWG primaries R (0.8000, 0.3130), G (0.1682, 0.9877),
  B (0.0790, -0.1155), D65 white; DaVinci Intermediate transfer
    V = L * 10.44426855                          (L <= 0.00262409)
    V = (log2(L + 0.0075) + 7) * 0.07329248      (L >  0.00262409)
  Anchors: L=0.18 -> V=0.336043, L=1 -> V=0.513837, L=100 -> V=1.
  The linear toe extends to negative L, so negatives survive grading.
- Gamut matrices are derived from CIE xy primaries + D65 white point via
  the standard SMPTE RP 177 normalized-primary-matrix construction.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# ---------------------------------------------------------------------------
# Profile registry — designed so new brands/profiles can be added as data,
# without touching the conversion engine.
# ---------------------------------------------------------------------------

# CIE xy primaries (R, G, B), D65 white for all of these.
PRIMARIES = {
    "Rec.709": ((0.640, 0.330), (0.300, 0.600), (0.150, 0.060)),
    "Sony S-Gamut": ((0.730, 0.280), (0.140, 0.855), (0.100, -0.050)),
    "Sony S-Gamut3": ((0.730, 0.280), (0.140, 0.855), (0.100, -0.050)),
    "Sony S-Gamut3.Cine": ((0.766, 0.275), (0.225, 0.800), (0.089, -0.087)),
    # Blackmagic DaVinci Wide Gamut (spec v1.1). The unrealizable
    # primaries (green y near 1, blue y negative) are intentional: DWG
    # is a mathematical working basis that contains camera gamuts.
    "DaVinci Wide Gamut": ((0.8000, 0.3130), (0.1682, 0.9877),
                           (0.0790, -0.1155)),
}

WORKING_GAMUT = "DaVinci Wide Gamut"
D65_XY = (0.3127, 0.3290)


@dataclass(frozen=True)
class Profile:
    """One selectable camera input profile."""

    key: str
    label: str
    make: str  # suggested make shown in the UI (user can change it)
    gamma: str  # "S-Log2" | "S-Log3" | "Rec.709"
    gamut: str  # key into PRIMARIES
    is_log: bool
    # Exact strings to choose in Resolve's Color Space Transform node.
    resolve_input_color_space: str
    resolve_input_gamma: str


PROFILES: dict[str, Profile] = {
    "sony_slog3_cine": Profile(
        key="sony_slog3_cine",
        label="Sony S-Log3 / S-Gamut3.Cine",
        make="Sony",
        gamma="S-Log3",
        gamut="Sony S-Gamut3.Cine",
        is_log=True,
        resolve_input_color_space="Sony S-Gamut3.Cine",
        resolve_input_gamma="Sony S-Log3",
    ),
    "sony_slog3": Profile(
        key="sony_slog3",
        label="Sony S-Log3 / S-Gamut3",
        make="Sony",
        gamma="S-Log3",
        gamut="Sony S-Gamut3",
        is_log=True,
        resolve_input_color_space="Sony S-Gamut3",
        resolve_input_gamma="Sony S-Log3",
    ),
    "sony_slog2": Profile(
        key="sony_slog2",
        label="Sony S-Log2 / S-Gamut",
        make="Sony",
        gamma="S-Log2",
        gamut="Sony S-Gamut",
        is_log=True,
        resolve_input_color_space="Sony S-Gamut",
        resolve_input_gamma="Sony S-Log2",
    ),
    "iphone_normal": Profile(
        key="iphone_normal",
        label="iPhone normal (Rec.709-like)",
        make="Apple",
        gamma="Rec.709",
        gamut="Rec.709",
        is_log=False,
        resolve_input_color_space="Rec.709",
        resolve_input_gamma="Gamma 2.4",
    ),
    "android_rec709": Profile(
        key="android_rec709",
        label="Android / other normal Rec.709",
        make="Android",
        gamma="Rec.709",
        gamut="Rec.709",
        is_log=False,
        resolve_input_color_space="Rec.709",
        resolve_input_gamma="Gamma 2.4",
    ),
    "already_rec709": Profile(
        key="already_rec709",
        label="Already converted to Rec.709 (e.g. still exported after CST)",
        make="",
        gamma="Rec.709",
        gamut="Rec.709",
        is_log=False,
        resolve_input_color_space="Rec.709",
        resolve_input_gamma="Gamma 2.4",
    ),
}

DEFAULT_PROFILE_KEY = "sony_slog3_cine"


# ---------------------------------------------------------------------------
# Gamut matrices
# ---------------------------------------------------------------------------

def _xy_to_xyz(x: float, y: float) -> np.ndarray:
    return np.array([x / y, 1.0, (1.0 - x - y) / y], dtype=np.float64)


def rgb_to_xyz_matrix(gamut: str) -> np.ndarray:
    """3x3 matrix converting linear RGB in `gamut` to CIE XYZ (D65)."""
    primaries = PRIMARIES[gamut]
    cols = np.column_stack([_xy_to_xyz(x, y) for x, y in primaries])
    white = _xy_to_xyz(*D65_XY)
    scales = np.linalg.solve(cols, white)
    return cols * scales  # scale each column


def gamut_conversion_matrix(from_gamut: str, to_gamut: str) -> np.ndarray:
    """3x3 matrix converting linear RGB between two D65 gamuts."""
    if from_gamut == to_gamut:
        return np.eye(3)
    return np.linalg.inv(rgb_to_xyz_matrix(to_gamut)) @ rgb_to_xyz_matrix(from_gamut)


def apply_matrix(img: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    return (img.astype(np.float64) @ matrix.T).astype(np.float32)


# ---------------------------------------------------------------------------
# Transfer curves (per-channel)
# ---------------------------------------------------------------------------

def slog3_encode(linear: np.ndarray) -> np.ndarray:
    """Scene-linear reflection -> S-Log3 signal (0..1). Sony formula."""
    x = np.asarray(linear, dtype=np.float64)
    out = np.where(
        x >= 0.01125,
        (420.0 + np.log10(np.maximum(x + 0.01, 1e-12) / 0.19) * 261.5) / 1023.0,
        (x * (171.2102946929 - 95.0) / 0.01125 + 95.0) / 1023.0,
    )
    return out.astype(np.float32)


def slog3_decode(signal: np.ndarray) -> np.ndarray:
    """S-Log3 signal (0..1) -> scene-linear reflection. Sony formula."""
    v = np.asarray(signal, dtype=np.float64)
    out = np.where(
        v >= 171.2102946929 / 1023.0,
        (10.0 ** ((v * 1023.0 - 420.0) / 261.5)) * 0.19 - 0.01,
        (v * 1023.0 - 95.0) * 0.01125 / (171.2102946929 - 95.0),
    )
    return out.astype(np.float32)


def slog2_encode(linear: np.ndarray) -> np.ndarray:
    """Scene-linear reflection -> S-Log2 signal (0..1 full range)."""
    x = np.asarray(linear, dtype=np.float64)
    r = x * 155.0 / (219.0 * 0.9)
    y = 0.432699 * np.log10(np.maximum(r + 0.037584, 1e-12)) + 0.646596
    code = 64.0 + 876.0 * y  # 10-bit code value
    return (code / 1023.0).astype(np.float32)


def slog2_decode(signal: np.ndarray) -> np.ndarray:
    """S-Log2 signal (0..1 full range) -> scene-linear reflection."""
    v = np.asarray(signal, dtype=np.float64)
    y = (v * 1023.0 - 64.0) / 876.0
    r = 10.0 ** ((y - 0.646596) / 0.432699) - 0.037584
    x = r * (219.0 * 0.9) / 155.0
    return np.maximum(x, 0.0).astype(np.float32)


def gamma24_encode(linear: np.ndarray) -> np.ndarray:
    x = np.maximum(np.asarray(linear, dtype=np.float64), 0.0)
    return (x ** (1.0 / 2.4)).astype(np.float32)


def gamma24_decode(signal: np.ndarray) -> np.ndarray:
    x = np.maximum(np.asarray(signal, dtype=np.float64), 0.0)
    return (x ** 2.4).astype(np.float32)


# DaVinci Intermediate constants (Blackmagic DWG/Intermediate spec v1.1).
_DI_A = 0.0075
_DI_B = 7.0
_DI_C = 0.07329248
_DI_M = 10.44426855
_DI_LIN_CUT = 0.00262409
_DI_LOG_CUT = _DI_M * _DI_LIN_CUT  # 0.0274067...


def davinci_intermediate_encode(linear: np.ndarray) -> np.ndarray:
    """Scene-linear -> DaVinci Intermediate signal.

    The linear toe extends below zero, so negative linear values (which
    wide-gamut matrix conversions legitimately produce) encode to
    negative signals instead of clipping — exactly why DWG/Intermediate
    is a good grading space.
    """
    x = np.asarray(linear, dtype=np.float64)
    out = np.where(
        x <= _DI_LIN_CUT,
        x * _DI_M,
        (np.log2(np.maximum(x + _DI_A, 1e-12)) + _DI_B) * _DI_C,
    )
    return out.astype(np.float32)


def davinci_intermediate_decode(signal: np.ndarray) -> np.ndarray:
    """DaVinci Intermediate signal -> scene-linear (negatives preserved)."""
    v = np.asarray(signal, dtype=np.float64)
    out = np.where(
        v <= _DI_LOG_CUT,
        v / _DI_M,
        2.0 ** (v / _DI_C - _DI_B) - _DI_A,
    )
    return out.astype(np.float32)


_DECODERS = {
    "S-Log3": slog3_decode,
    "S-Log2": slog2_decode,
    "Rec.709": gamma24_decode,
}
_ENCODERS = {
    "S-Log3": slog3_encode,
    "S-Log2": slog2_encode,
    "Rec.709": gamma24_encode,
}


def decode_transfer(signal: np.ndarray, gamma: str) -> np.ndarray:
    return _DECODERS[gamma](signal)


def encode_transfer(linear: np.ndarray, gamma: str) -> np.ndarray:
    return _ENCODERS[gamma](linear)


# ---------------------------------------------------------------------------
# Full profile conversion
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# DaVinci tone mapping approximation (recalibrated 2026-12-15, correct
# direction)
# ---------------------------------------------------------------------------
# File labels clarified by the user 2026-12-15: the FADED clip is the
# S-Log3 original, the CONTRASTED clip is the converted Rec.709 target
# (Resolve CST In S-Gamut3.Cine/S-Log3 -> DWG/DI, CST Out -> Rec.709
# Gamma 2.4, Tone Mapping = DaVinci on BOTH nodes). The previous fit
# had input/target backwards and produced a faded, lifted base.
# Fitted per-stage curve, applied in LINEAR light at each CST:
#   1. slight desaturation toward luma (chroma x 0.973);
#   2. f(v) = GAIN * sign(v)*|v|^POWER / (1 + max(v,0)/SHOULDER)
#      — a contrast toe (dark linear values pushed toward deep black,
#      no lift) with highlight compression. Faded S-Log in,
#      contrasted Rec.709 out, matching the user's converted file at
#      MAE ~0.006 across t=0.5/2/3.5s matched frames.
# Same parameters both stages (same Resolve method). Approximation
# fitted to one scene's Resolve output, not Blackmagic's formula;
# "None" keeps the pure conversion with no tone mapping (which is
# much brighter/flatter than the user's converted file, MAE ~0.092).
TONE_MAPPING_METHODS = ("DaVinci", "None")
_DAVINCI_TM_GAIN = 6.6352
_DAVINCI_TM_POWER = 1.6140
_DAVINCI_TM_SHOULDER = 0.08793
_DAVINCI_TM_CHROMA = 0.9735
_LUMA709 = np.array([0.2126, 0.7152, 0.0722])


def davinci_tone_map_linear(img: np.ndarray) -> np.ndarray:
    """Approximate Resolve CST Tone Mapping = DaVinci, in linear light.

    Slight desaturation toward luma, then a contrast-toe /
    compressed-highlight power curve per channel. Monotonic; black
    (0) maps to 0 — deep blacks, contrasted output. Negative values
    pass through the signed power (no hard clip).
    """
    x = np.asarray(img, dtype=np.float64)
    lum = x @ _LUMA709
    x = lum[..., None] + (x - lum[..., None]) * _DAVINCI_TM_CHROMA
    return (_DAVINCI_TM_GAIN * np.sign(x) * np.abs(x) ** _DAVINCI_TM_POWER
            / (1.0 + np.maximum(x, 0.0) / _DAVINCI_TM_SHOULDER))


def _check_tone_mapping(method: str) -> str:
    if method not in TONE_MAPPING_METHODS:
        raise ValueError(
            f"tone_mapping must be one of {TONE_MAPPING_METHODS}, "
            f"got {method!r}")
    return method


def profile_to_working(img: np.ndarray, profile: Profile,
                       tone_mapping: str = "DaVinci") -> np.ndarray:
    """CST In model: camera profile -> DWG primaries / DI transfer.

    Decode the camera transfer curve to scene-linear, matrix the linear
    RGB from the camera gamut into DaVinci Wide Gamut, apply the CST
    tone mapping in linear light (default DaVinci, matching the
    user's Resolve nodes; combined with DaVinci on CST Out it gives
    the contrasted converted base with deep blacks. "None" = pure
    conversion, much brighter/flatter),
    then encode with DaVinci Intermediate. No hard clipping.
    """
    _check_tone_mapping(tone_mapping)
    linear_cam = decode_transfer(np.clip(img, 0.0, 1.0), profile.gamma)
    linear_dwg = apply_matrix(
        linear_cam, gamut_conversion_matrix(profile.gamut, WORKING_GAMUT)
    ).astype(np.float64)
    if tone_mapping == "DaVinci":
        linear_dwg = davinci_tone_map_linear(linear_dwg)
    return davinci_intermediate_encode(linear_dwg)


def rec709_to_working(img: np.ndarray) -> np.ndarray:
    """Display Rec.709 Gamma 2.4 image -> DWG/DI working space.

    Used to bring a display-referred image (e.g. a synthetic test clip
    or an already-converted still) into the grading space.
    """
    linear_709 = gamma24_decode(np.clip(img, 0.0, 1.0))
    linear_dwg = apply_matrix(
        linear_709, gamut_conversion_matrix("Rec.709", WORKING_GAMUT)
    )
    return davinci_intermediate_encode(linear_dwg)


def working_to_rec709(img: np.ndarray,
                      tone_mapping: str = "DaVinci") -> np.ndarray:
    """CST Out model: DWG/DI working space -> Rec.709 Gamma 2.4 display.

    DI-decode to linear DWG, matrix to linear Rec.709, then approximate
    Resolve's CST Out rendering (Tone Mapping = DaVinci, Gamut Mapping
    = Saturation Compression):

    - Gamut compression: colors outside Rec.709 are pulled toward
      their own luma (desaturated) just enough to fit, instead of one
      channel hard-clipping — this keeps hue stable in saturated
      highlights/shadows, which is what "unnatural color" usually is.
    - Tone mapping: a soft highlight shoulder in linear light rolls
      super-whites toward 1.0 instead of slamming them to white, and
      a gentle toe keeps slightly-negative values from crushing
      abruptly.
    - Gamma 2.4 encode, final clip to 0..1 for display/analysis.

    Blackmagic does not publish the exact DaVinci tone/gamut mapping,
    so this is a documented approximation, not a bit-exact CST. The
    recipe cards tell the user the CST settings this model assumes.
    """
    _check_tone_mapping(tone_mapping)
    linear_dwg = davinci_intermediate_decode(img)
    x = apply_matrix(
        linear_dwg, gamut_conversion_matrix(WORKING_GAMUT, "Rec.709")
    ).astype(np.float64)
    if tone_mapping == "DaVinci":
        # Resolve CST Out Tone Mapping = DaVinci, calibrated model
        # (see davinci_tone_map_linear). "None" keeps the pure
        # conversion + gamut compression/shoulder below.
        x = davinci_tone_map_linear(x)

    # --- Gamut compression toward luma (per pixel) ---
    lum = x @ np.array([0.2126, 0.7152, 0.0722])
    deviation = x - lum[..., None]
    # Largest chroma scale that keeps channels within [-0.02, 1.15]
    # linear (a little headroom so the tone shoulder, not the gamut
    # step, handles bright highlights). Only compress, never expand.
    with np.errstate(divide="ignore", invalid="ignore"):
        headroom = np.where(
            deviation > 1e-9,
            (1.15 - lum[..., None]) / np.maximum(deviation, 1e-9),
            np.where(deviation < -1e-9,
                     (lum[..., None] + 0.02) / np.maximum(-deviation, 1e-9),
                     np.inf))
    scale = np.clip(headroom.min(axis=2), 0.0, 1.0)
    # Soften the compression knee so colors near the gamut edge bend
    # gradually rather than hitting a wall (saturation-compression feel).
    scale = 1.0 - (1.0 - scale) ** 1.5
    x = lum[..., None] + deviation * scale[..., None]

    # --- Tone mapping: soft shoulder / toe in linear light ---
    hi = x > 0.85
    x = np.where(hi, 0.85 + 0.18 * (1.0 - np.exp(-(x - 0.85) / 0.18)), x)
    lo = x < 0.0
    x = np.where(lo, -0.02 * (1.0 - np.exp(x / 0.02)), x)
    encoded = gamma24_encode(np.maximum(x, 0.0))
    return np.clip(encoded, 0.0, 1.0).astype(np.float32)


def profile_to_rec709(img: np.ndarray, profile: Profile,
                      tone_mapping_in: str = "DaVinci",
                      tone_mapping_out: str = "DaVinci") -> np.ndarray:
    """Base conversion: CST In + CST Out with no grade in between.

    This is what the user sees in Resolve with only the two CST nodes
    enabled, and what the app's stage check calls "CST In+Out (no
    grade)". For an already-Rec.709 profile it is (near-)identity.
    """
    return working_to_rec709(
        profile_to_working(img, profile, tone_mapping_in),
        tone_mapping_out)


def rec709_to_profile(img: np.ndarray, profile: Profile) -> np.ndarray:
    """Inverse of profile_to_rec709 (without the highlight shoulder).

    Mainly used by tests to synthesize LOG images from known Rec.709 ones.
    """
    if profile.gamut == "Rec.709" and profile.gamma == "Rec.709":
        return np.clip(img.astype(np.float32), 0.0, 1.0)
    linear_709 = gamma24_decode(np.clip(img, 0.0, 1.0))
    linear_cam = apply_matrix(
        linear_709, gamut_conversion_matrix("Rec.709", profile.gamut)
    )
    return np.clip(encode_transfer(linear_cam, profile.gamma), 0.0, 1.0)


# ---------------------------------------------------------------------------
# Lab conversion (for color-cast measurements)
# ---------------------------------------------------------------------------

def rec709_gamma_to_lab(img: np.ndarray) -> np.ndarray:
    """Gamma 2.4-encoded Rec.709 image -> CIE Lab (D65). Returns float32."""
    linear = gamma24_decode(np.clip(img, 0.0, 1.0)).astype(np.float64)
    xyz = linear @ rgb_to_xyz_matrix("Rec.709").T
    white = _xy_to_xyz(*D65_XY)
    t = xyz / white
    delta = 6.0 / 29.0
    f = np.where(t > delta**3, np.cbrt(np.maximum(t, 0.0)),
                 t / (3 * delta**2) + 4.0 / 29.0)
    lab = np.empty_like(f)
    lab[..., 0] = 116.0 * f[..., 1] - 16.0
    lab[..., 1] = 500.0 * (f[..., 0] - f[..., 1])
    lab[..., 2] = 200.0 * (f[..., 1] - f[..., 2])
    return lab.astype(np.float32)
