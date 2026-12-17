"""Reference-image cleanup (v3, issue I-3).

Film stills/screenshots often carry black letterbox bars or screenshot
borders that skew luma percentiles. Detect near-black uniform border
rows/columns and crop them; report a plain quality note for small or
heavily compressed references. Pure numpy, no UI.
"""
from __future__ import annotations

import numpy as np


def detect_border_crop(img: np.ndarray, thresh: float = 0.02,
                       max_frac: float = 0.35) -> tuple[int, int, int, int]:
    """Return (top, bottom, left, right) border widths to crop.

    A row/column counts as border when >98% of its pixels are near
    black. Cropping is capped at ``max_frac`` of each dimension so a
    genuinely dark scene is never eaten.
    """
    a = np.asarray(img, dtype=np.float64)
    if a.ndim == 3:
        a = a.mean(axis=2)
    if a.max() > 1.5:  # 0-255 input
        a = a / 255.0
    h, w = a.shape
    row_black = (a < thresh).mean(axis=1) > 0.98
    col_black = (a < thresh).mean(axis=0) > 0.98

    def run(flags, cap):
        n = 0
        for f in flags:
            if f and n < cap:
                n += 1
            else:
                break
        return n

    top = run(row_black, int(h * max_frac))
    bottom = run(row_black[::-1], int(h * max_frac))
    left = run(col_black, int(w * max_frac))
    right = run(col_black[::-1], int(w * max_frac))
    if top + bottom >= h - 8:
        top = bottom = 0
    if left + right >= w - 8:
        left = right = 0
    return top, bottom, left, right


def apply_crop(img: np.ndarray, crop: tuple[int, int, int, int]) -> np.ndarray:
    top, bottom, left, right = crop
    h, w = img.shape[:2]
    return img[top:h - bottom or h, left:w - right or w]


def quality_note(img: np.ndarray, file_bytes: int | None = None) -> str | None:
    """Plain note when the reference is small / heavily compressed."""
    h, w = img.shape[:2]
    notes = []
    if min(h, w) < 360 or w * h < 400_000:
        notes.append(f"small reference ({w}×{h}) — measurements are "
                     "less reliable; a larger still helps")
    if file_bytes and w * h > 0 and file_bytes / (w * h) < 0.08:
        notes.append("heavily compressed reference — colors may be "
                     "shifted by JPEG artifacts")
    return "; ".join(notes) if notes else None
