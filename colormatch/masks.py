"""Masks: skin detection, exclude rectangle, residual-grid mask advice.

Pure functions, no UI code. Masks here are for measurement and advice only;
ColorMatch cannot create masks in Resolve (free version, no scripting).
"""

from __future__ import annotations

import numpy as np

from . import config


def skin_mask(img: np.ndarray) -> np.ndarray:
    """Boolean mask of likely skin pixels (classic YCbCr range).

    `img` is gamma-encoded RGB float 0..1. This is a heuristic: it also
    catches some warm wood/leather tones, which is acceptable because the
    mask is used to *exclude* pixels from white-balance/hue statistics and
    to protect skin during per-hue shifts.
    """
    r, g, b = img[..., 0] * 255.0, img[..., 1] * 255.0, img[..., 2] * 255.0
    cb = 128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b
    cb_lo, cb_hi = config.SKIN_CB_RANGE
    cr_lo, cr_hi = config.SKIN_CR_RANGE
    return (cb >= cb_lo) & (cb <= cb_hi) & (cr >= cr_lo) & (cr <= cr_hi)


def skin_weight(img: np.ndarray) -> np.ndarray:
    """Soft 0..1 skin likelihood from distance to the YCbCr skin box.

    A hard boolean mask would create visible steps when it modulates
    saturation across a face gradient (exactly where 8-bit LOG footage
    already bands). This weight is 1 inside the classic skin box and
    falls smoothly to 0 over ~14 Cb/Cr units outside it. It depends only
    on pixel color, not position, so the same protection is representable
    in the exported .cube LUT.
    """
    r, g, b = img[..., 0] * 255.0, img[..., 1] * 255.0, img[..., 2] * 255.0
    cb = 128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b
    cb_lo, cb_hi = config.SKIN_CB_RANGE
    cr_lo, cr_hi = config.SKIN_CR_RANGE
    d_cb = np.maximum(np.maximum(cb_lo - cb, cb - cb_hi), 0.0)
    d_cr = np.maximum(np.maximum(cr_lo - cr, cr - cr_hi), 0.0)
    dist = np.hypot(d_cb, d_cr)
    t = np.clip(1.0 - dist / 14.0, 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)  # smoothstep


def exclude_rectangle_mask(
    shape: tuple[int, int],
    rect: tuple[float, float, float, float] | None,
) -> np.ndarray:
    """Boolean mask of pixels to KEEP.

    `rect` is (x0, y0, x1, y1) as fractions of width/height describing a
    region to EXCLUDE from analysis (for example a big sky). None keeps all.
    """
    h, w = shape
    keep = np.ones((h, w), dtype=bool)
    if rect is None:
        return keep
    x0, y0, x1, y1 = rect
    xa, xb = sorted((int(round(x0 * w)), int(round(x1 * w))))
    ya, yb = sorted((int(round(y0 * h)), int(round(y1 * h))))
    xa, xb = max(0, xa), min(w, xb)
    ya, yb = max(0, ya), min(h, yb)
    if xb > xa and yb > ya:
        keep[ya:yb, xa:xb] = False
    # Never exclude literally everything; that would break statistics.
    if not keep.any():
        return np.ones((h, w), dtype=bool)
    return keep


def residual_grid_advice(
    reference: np.ndarray,
    predicted: np.ndarray,
    grid: int = 4,
) -> list[str]:
    """Compare reference vs predicted on a coarse grid; return mask advice.

    Only large, localized differences produce advice, e.g. a sky that is
    much darker in the reference suggests a gradient mask from the top.
    """
    advice: list[str] = []
    h, w = reference.shape[:2]
    ref_luma = reference.mean(axis=2)
    pred_luma = predicted.mean(axis=2)
    cell_h, cell_w = max(1, h // grid), max(1, w // grid)
    diffs = np.zeros((grid, grid))
    for gy in range(grid):
        for gx in range(grid):
            ys, ye = gy * cell_h, (gy + 1) * cell_h if gy < grid - 1 else h
            xs, xe = gx * cell_w, (gx + 1) * cell_w if gx < grid - 1 else w
            diffs[gy, gx] = float(
                ref_luma[ys:ye, xs:xe].mean() - pred_luma[ys:ye, xs:xe].mean()
            )
    overall = float(np.abs(diffs).mean())
    if overall < 0.03:
        return advice
    names = {
        (0, 0): "top-left", (0, 3): "top-right",
        (3, 0): "bottom-left", (3, 3): "bottom-right",
    }
    # Row/column patterns first (gradients are the common case).
    top = diffs[0].mean() - diffs[-1].mean()
    left = diffs[:, 0].mean() - diffs[:, -1].mean()
    if top > 0.08:
        advice.append(
            "The top of the reference is brighter than your matched result "
            "(often sky). Consider a gradient mask from the top in Resolve "
            "and lift that area, or darken it if it is distracting."
        )
    elif top < -0.08:
        advice.append(
            "The top of the reference is darker than your matched result. "
            "Consider a gradient mask from the top in Resolve and pull that "
            "area down."
        )
    if left > 0.08:
        advice.append(
            "The left side of the reference is brighter than your matched "
            "result. Consider a soft window/gradient mask on the left."
        )
    elif left < -0.08:
        advice.append(
            "The left side of the reference is darker than your matched "
            "result. Consider a soft window/gradient mask on the left."
        )
    # Strongest single cell, if it stands out from the rest.
    gy, gx = np.unravel_index(int(np.argmax(np.abs(diffs))), diffs.shape)
    if abs(diffs[gy, gx]) > 0.12 and abs(diffs[gy, gx]) > 2.0 * overall:
        where = names.get((int(gy), int(gx)), f"row {gy + 1}, column {gx + 1}")
        direction = "brighter" if diffs[gy, gx] > 0 else "darker"
        advice.append(
            f"The {where} area is much {direction} in the reference than in "
            "your matched result. A local mask (power window) there will "
            "help more than another global adjustment."
        )
    return advice
