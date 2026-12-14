"""Color profile conversion: camera signal -> Rec.709-like analysis space.

Pure functions, no UI code. All images are float32 numpy arrays shaped
(H, W, 3), RGB order, values nominally 0..1.

Signal assumption: input stills/frames are treated as FULL-range signals
normalized to 0..1. When ffmpeg extracts a frame to PNG it expands
limited-range video to full range, and stills exported from Resolve are
full-range images, so this matches the intended workflow. Sony's published
S-Log formulas are defined on code values normalized by 1023 (10-bit),
which is exactly a full-range 0..1 signal.

References for the math:
- Sony, "Technical Summary for S-Gamut3.Cine/S-Log3 and S-Gamut3/S-Log3":
  S-Log3 encode/decode formulas and S-Gamut3 / S-Gamut3.Cine primaries.
  S-Gamut (paired with S-Log2) shares the S-Gamut3 primaries.
- Sony S-Log2 technical paper: encode
    r = x * 155 / (219 * 0.9)
    y = 0.432699 * log10(r + 0.037584) + 0.646596   (y = video-normalized)
    10-bit code = 64 + 876 * y
  18% gray (x=0.18) lands at code 347, matching Sony's table.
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
}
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

def profile_to_rec709(img: np.ndarray, profile: Profile) -> np.ndarray:
    """Convert a camera-profile image to Rec.709 Gamma 2.4-like space.

    Steps: decode transfer curve -> linear camera gamut -> matrix to linear
    Rec.709 -> Gamma 2.4 encode -> clip to 0..1 for analysis/preview.
    Highlight values above 1.0 in linear light are soft-compressed before
    clipping so bright LOG highlights do not all slam to pure white; this is
    an approximation of the tone mapping Resolve's CST Out would do, and is
    one reason the preview is a prediction, not an exact match.
    """
    if profile.gamut == "Rec.709" and profile.gamma == "Rec.709":
        # Already Rec.709-like: pass through (clip only).
        return np.clip(img.astype(np.float32), 0.0, 1.0)
    linear_cam = decode_transfer(np.clip(img, 0.0, 1.0), profile.gamma)
    linear_709 = apply_matrix(
        linear_cam, gamut_conversion_matrix(profile.gamut, "Rec.709")
    )
    # Soft highlight shoulder above 0.85 linear, asymptote ~1.35.
    x = linear_709.astype(np.float64)
    hi = x > 0.85
    x = np.where(hi, 0.85 + 0.5 * (1.0 - np.exp(-(x - 0.85) / 0.5)), x)
    encoded = gamma24_encode(np.maximum(x, 0.0))
    return np.clip(encoded, 0.0, 1.0).astype(np.float32)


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
