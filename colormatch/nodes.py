"""Node-wise bypass rendering — the app mirror of Resolve's node tree.

The recipe tells the user to build serial nodes in Resolve:
01 CST In -> 02 Exposure -> ... -> 09 Finishing -> 10 CST Out.
This module renders the preview through that same chain with any node
bypassed (turned off), exactly like disabling a node in Resolve, so
the user can check what each node does.

Plain-language rule (v1.5): the FINAL image the user judges is the
Rec.709 image after Node 10. The middle preview is also Rec.709
(Node 01 + Node 10 only, no grade). Only when Node 10 is turned off
does the preview stop being final Rec.709 — that state is labeled.
"""

from __future__ import annotations

import numpy as np

from .color import Profile, profile_to_working, working_to_rec709
from .pipeline import (STEP_LABELS, STEP_ORDER, Params, apply_params,
                       apply_params_working, scale_params)

# (key, node label exactly as in recipe.py, one-line plain caption)
NODE_DEFS: list[tuple[str, str, str]] = [
    ("cst_in", "Node 01 — CST In",
     "Converts your camera LOG into the grading space. "
     "Not the final look by itself."),
    ("exposure", "Node 02 — Exposure",
     "Overall brightness, in stops."),
    ("white_balance", "Node 03 — White Balance",
     "Warm/cool color balance."),
    ("contrast", "Node 04 — Contrast",
     "How punchy or flat the image is."),
    ("highlights_shadows", "Node 05 — Highlights / Shadows",
     "Bright parts, dark parts, black and white points."),
    ("saturation", "Node 06 — Saturation",
     "How colorful the image is."),
    ("color_shifts", "Node 07 — Color Shifts",
     "Individual colors moved toward the reference."),
    ("split_toning", "Node 08 — Split Toning + Skin",
     "Tint in shadows/highlights; skin matched separately."),
    ("finishing", "Node 09 — Finishing (optional)",
     "Noise reduction + sharpen, plus grain/glow/vignette."),
    ("cst_out", "Node 10 — CST Out",
     "Converts the grade to Rec.709 — the final image you judge."),
]

NODE_KEYS = [key for key, _, _ in NODE_DEFS]
GRADE_STEP_KEYS = list(STEP_ORDER)  # exposure .. finishing


def all_nodes_on() -> dict[str, bool]:
    return {key: True for key in NODE_KEYS}


def render_with_nodes(
    clip_raw: np.ndarray,
    profile: Profile,
    params: Params,
    node_enabled: dict[str, bool] | None = None,
    separate_skin: bool = True,
    tone_mapping_in: str = "DaVinci",
    tone_mapping_out: str = "DaVinci",
    clip_working: np.ndarray | None = None,
) -> tuple[np.ndarray, bool]:
    """Render the preview with the given nodes on/off.

    Returns (image, is_final_rec709). All nodes on == the normal
    predicted final Rec.709 image. Node 01 off: the grade is applied
    to the raw camera signal as-is (no input conversion), like
    bypassing CST In in Resolve. Node 10 off: the working-space
    image is shown raw (flat/gray) and is_final_rec709 is False.
    """
    enabled = all_nodes_on()
    if node_enabled:
        enabled.update(node_enabled)

    if enabled["cst_in"] and clip_working is not None:
        # v2.6: caller caches Node 01 output; toggles/sliders skip it.
        working = clip_working
    elif enabled["cst_in"]:
        working = profile_to_working(clip_raw, profile, tone_mapping_in)
    else:
        # Bypass: raw signal treated as working-space values, as-is.
        working = clip_raw.astype(np.float64)

    grade_enabled = {step: enabled.get(step, True)
                     for step in GRADE_STEP_KEYS}
    node_params = scale_params(params, 1.0, {}, grade_enabled)
    graded = apply_params_working(
        working, node_params, separate_skin,
        tone_mapping_out=tone_mapping_out)

    if enabled["cst_out"]:
        image = working_to_rec709(graded, tone_mapping_out)
        is_final = True
    else:
        image = np.clip(graded, 0.0, 1.0).astype(np.float32)
        is_final = False

    # Finishing is spatial/display-side in the model (applied after
    # CST Out when it is on; on the raw working image when bypassed,
    # so toggling Node 09 still shows its effect either way).
    if enabled.get("finishing", True):
        finishing_only = scale_params(
            node_params, 1.0, {},
            {step: step == "finishing" for step in GRADE_STEP_KEYS})
        image = apply_params(image, finishing_only, separate_skin,
                             upto_step="finishing")
    return np.clip(image, 0.0, 1.0).astype(np.float32), is_final


def base_rec709(
    clip_raw: np.ndarray,
    profile: Profile,
    tone_mapping_in: str = "DaVinci",
    tone_mapping_out: str = "DaVinci",
) -> np.ndarray:
    """Your clip in Rec.709 with NO grade: Node 01 + Node 10 only."""
    enabled = {key: key in ("cst_in", "cst_out") for key in NODE_KEYS}
    image, _ = render_with_nodes(
        clip_raw, profile, Params(), enabled,
        tone_mapping_in=tone_mapping_in,
        tone_mapping_out=tone_mapping_out)
    return image
