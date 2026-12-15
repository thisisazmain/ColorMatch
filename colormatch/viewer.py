"""Viewer check modes: false color, clipping, skin qualifier.

Pure functions on display Rec.709 images (float 0..1). These are the
checks a colorist flips to on a monitor: exposure zones at a glance
(false color), crushed/clipped detail (clipping overlay), and exactly
which pixels the app treats as skin (qualifier view).
"""

from __future__ import annotations

import numpy as np

from .analysis import luma
from .masks import skin_weight

VIEWER_MODES = ("Final", "False color", "Clipping", "Skin qualifier")

# False-color exposure bands (luma -> color), monitor convention:
# purple/black crushed, blue shadows, teal low-mids, green mid
# (skin/key), yellow high-mids, orange near clip, red clipped.
_FALSE_COLOR_BANDS = [
    (0.02, (0.35, 0.10, 0.55)),   # crushed / near black
    (0.10, (0.10, 0.25, 0.85)),   # deep shadow
    (0.25, (0.00, 0.65, 0.70)),   # low mids
    (0.45, (0.15, 0.75, 0.25)),   # mids / skin zone
    (0.65, (0.90, 0.85, 0.15)),   # high mids
    (0.85, (0.95, 0.50, 0.10)),   # near highlight
    (0.98, (0.95, 0.15, 0.10)),   # highlight
    (1.01, (1.00, 1.00, 1.00)),   # clipped white
]

FALSE_COLOR_LEGEND = (
    "Purple = crushed black · Blue = shadow · Teal = low mids · "
    "Green = mids/skin zone · Yellow = high mids · Orange = near "
    "highlight · Red/white = clipped."
)


def false_color(img: np.ndarray) -> np.ndarray:
    """Exposure false-color rendering of a display image."""
    lum = luma(np.clip(img, 0, 1))
    out = np.zeros((*lum.shape, 3), dtype=np.float64)
    lower = 0.0
    for upper, color in _FALSE_COLOR_BANDS:
        band = (lum >= lower) & (lum < upper)
        out[band] = color
        lower = upper
    return out.astype(np.float32)


def clipping_overlay(img: np.ndarray) -> np.ndarray:
    """Dim grayscale with clipped highlights red, crushed blacks blue."""
    img = np.clip(img, 0, 1)
    gray = luma(img)[..., None] * 0.55
    out = np.repeat(gray, 3, axis=2).astype(np.float64)
    clipped = img.max(axis=2) >= 0.995
    crushed = img.min(axis=2) <= 0.005
    out[crushed] = (0.10, 0.30, 0.95)
    out[clipped] = (0.95, 0.10, 0.08)
    return out.astype(np.float32)


def skin_qualifier(img: np.ndarray) -> np.ndarray:
    """Qualifier view: skin in color over dim gray, green-tinted edge.

    Shows exactly what the skin protection / separate-skin matching
    treats as skin, so the user can judge whether faces (and only
    faces) are covered before trusting the protection strength.
    """
    img = np.clip(img, 0, 1).astype(np.float64)
    weight = skin_weight(img)[..., None].astype(np.float64)
    gray = np.repeat(luma(img)[..., None] * 0.45, 3, axis=2)
    skin_color = img * np.array([0.75, 1.05, 0.75])  # green qualifier tint
    out = gray * (1.0 - weight) + skin_color * weight
    return np.clip(out, 0, 1).astype(np.float32)


def viewer_image(img: np.ndarray, mode: str) -> np.ndarray:
    """Render `img` in the selected viewer mode (Final = unchanged)."""
    if mode == "False color":
        return false_color(img)
    if mode == "Clipping":
        return clipping_overlay(img)
    if mode == "Skin qualifier":
        return skin_qualifier(img)
    return img
