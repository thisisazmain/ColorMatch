"""33-point .cube LUT export of the pipeline.

The LUT operates in Rec.709 Gamma 2.4-like space: in Resolve, apply it in
a node AFTER 99 CST Out (or instead of the recipe nodes, still after the
CSTs), because that is the space ColorMatch measured and previewed in.
Pure functions, no UI code.
"""

from __future__ import annotations

import numpy as np

from . import config
from .pipeline import Params, apply_params


def generate_cube_lut(
    params: Params,
    size: int = config.LUT_SIZE,
    intensity: float = 1.0,
    title: str = "ColorMatch",
) -> str:
    """Return .cube file text applying `params` (finishing excluded).

    `intensity` blends the result with the identity LUT (0 = no change,
    1 = full pipeline). Grain/glow/vignette are spatial effects and cannot
    live in a LUT, so they are excluded.
    """
    axis = np.linspace(0.0, 1.0, size, dtype=np.float32)
    # .cube order: red varies fastest, then green, then blue.
    bb, gg, rr = np.meshgrid(axis, axis, axis, indexing="ij")
    grid = np.stack([rr, gg, bb], axis=-1).reshape(size, size * size, 3)
    graded = apply_params(grid, params, include_finishing=False)
    identity = grid.reshape(-1, 3)
    out = identity + (graded.reshape(-1, 3) - identity) * float(
        np.clip(intensity, 0.0, 1.0))
    out = np.clip(out, 0.0, 1.0)
    lines = [
        f'TITLE "{title}"',
        f"LUT_3D_SIZE {size}",
        "DOMAIN_MIN 0.0 0.0 0.0",
        "DOMAIN_MAX 1.0 1.0 1.0",
    ]
    lines += [f"{r:.6f} {g:.6f} {b:.6f}" for r, g, b in out]
    return "\n".join(lines) + "\n"
