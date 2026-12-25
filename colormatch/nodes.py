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


def meaningful_node_keys(params: Params,
                         node_enabled: dict[str, bool] | None = None,
                         include_all: bool = False,
                         include_cst: bool = True) -> list[str]:
    """Adaptive node count (v2.8): only nodes this clip needs.

    CST In/Out are always included (LOG conversion in/out). A grade
    node is included only when its effect is meaningful (thresholds
    mirror recipe.py's skip logic) AND its toggle is on. Neutral or
    empty nodes are omitted everywhere — UI list, recipe, checklist
    and the .drx PowerGrade — and the rest renumber sequentially.
    ``include_all`` is the Advanced "show all nodes" override.
    """
    if include_all:
        keys = list(NODE_KEYS)
        return keys if include_cst else [k for k in keys
                                          if k not in ("cst_in", "cst_out")]
    enabled = all_nodes_on()
    if node_enabled:
        enabled.update(node_enabled)
    fin = params.finishing or {}

    def _amount(key: str) -> float:
        amount = fin.get(f"{key}_amount")
        if amount is None:
            amount = 25 if fin.get(key) else 0
        return float(amount or 0)

    meaningful = {
        "exposure": abs(params.exposure_stops) >= 0.05,
        "white_balance": (
            max((abs(g - 1.0) for g in params.wb_gains), default=0) >= 0.02
            or max((abs(v) for v in params.wb_delta_ab), default=0) >= 0.5),
        "contrast": (
            abs(params.contrast_slope - 1.0) >= 0.02
            or any(abs(v) >= 0.005 for v in params.curve_offsets)),
        "highlights_shadows": (
            abs(params.shadow_offset) >= 0.01
            or abs(params.highlight_offset) >= 0.01
            or abs(params.black_offset) >= 0.005
            or abs(params.white_gain - 1.0) >= 0.005),
        "saturation": abs(params.saturation_factor - 1.0) >= 0.03,
        "color_shifts": (
            any(abs(v) >= 2.0 for v in params.hue_shifts)
            or any(abs(v - 1.0) >= 0.08 for v in params.hue_sat_factors)),
        "split_toning": any(
            abs(v) > 0.004
            for tint in (params.split_shadow_tint,
                         params.split_highlight_tint, params.skin_tint)
            for v in tint),
        "finishing": (
            float(fin.get("noise_reduction", 0) or 0) >= 1
            or float(fin.get("sharpen", 0) or 0) >= 1
            or any(_amount(k) >= 1
                   for k in ("grain", "glow", "halation", "vignette"))),
    }
    # include_cst=False: project already color managed / clip already
    # has CST nodes — exporting ours would double-convert (issue I-2).
    keys = ["cst_in"] if include_cst else []
    keys += [k for k in GRADE_STEP_KEYS
             if meaningful.get(k) and enabled.get(k, True)]
    if include_cst:
        keys.append("cst_out")
    return keys


def display_node_keys(params: Params,
                      include_all: bool = False,
                      include_cst: bool = True) -> list[str]:
    """Nodes shown in the UI list (v2.9.1).

    Same adaptive set as the export, but a node the user toggled
    OFF stays visible (greyed, same position) so it can be turned
    back on — like bypassing a node in Resolve. Only neutral
    nodes are omitted (unless include_all). Export/recipe/
    PowerGrade keep using meaningful_node_keys, which omits
    disabled nodes and renumbers.
    """
    return meaningful_node_keys(params, node_enabled=None,
                                include_all=include_all,
                                include_cst=include_cst)


def node_display_name(key: str) -> str:
    """Short clear label without the fixed number, e.g. 'Exposure'."""
    label = dict((k, lbl) for k, lbl, _ in NODE_DEFS)[key]
    return label.split("—", 1)[1].strip()
