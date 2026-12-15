"""33-point .cube LUT export of the pipeline.

The LUT operates in the DWG/DI working space (v1.4): in Resolve, apply
it in a node BETWEEN 01 CST In and 10 CST Out, because that is the
space ColorMatch now grades and previews in. (Before v1.4 it was a
Rec.709-space LUT applied after CST Out.) Pure functions, no UI code.
"""

from __future__ import annotations

import numpy as np

from . import config
from .pipeline import Params, apply_params_working


def generate_cube_lut(
    params: Params,
    size: int = config.LUT_SIZE,
    intensity: float = 1.0,
    title: str = "ColorMatch",
    separate_skin: bool = True,
    tone_mapping_in: str = "DaVinci",
    tone_mapping_out: str = "DaVinci",
) -> str:
    """Return .cube file text applying `params` in working space.

    `intensity` blends the result with the identity LUT (0 = no change,
    1 = full pipeline). Noise reduction, sharpening and
    grain/glow/vignette are spatial effects and cannot live in a
    color-only LUT, so they are excluded — apply them in Resolve
    per the Node 09 recipe card. Output values are
    clipped to the .cube 0..1 domain; the recipe nodes remain the
    recommended editable path for values outside it.
    """
    axis = np.linspace(0.0, 1.0, size, dtype=np.float32)
    # .cube order: red varies fastest, then green, then blue.
    bb, gg, rr = np.meshgrid(axis, axis, axis, indexing="ij")
    grid = np.stack([rr, gg, bb], axis=-1).reshape(size, size * size, 3)
    graded = apply_params_working(grid, params, separate_skin=separate_skin,
                                  tone_mapping_out=tone_mapping_out)
    identity = grid.reshape(-1, 3)
    out = identity + (graded.reshape(-1, 3) - identity) * float(
        np.clip(intensity, 0.0, 1.0))
    out = np.clip(out, 0.0, 1.0)
    lines = [
        f'TITLE "{title}"',
        f"# Apply BETWEEN CST In (Tone Mapping = {tone_mapping_in}) and "
        f"CST Out (Tone Mapping = {tone_mapping_out}); the LUT itself "
        "contains only the color grade nodes, not the CSTs and not "
        "Node 09 noise reduction/sharpening (spatial, preview-only).",
        f"LUT_3D_SIZE {size}",
        "DOMAIN_MIN 0.0 0.0 0.0",
        "DOMAIN_MAX 1.0 1.0 1.0",
    ]
    lines += [f"{r:.6f} {g:.6f} {b:.6f}" for r, g, b in out]
    return "\n".join(lines) + "\n"
