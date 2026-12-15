"""v1.5 node-toggle bypass rendering tests."""

from pathlib import Path

import numpy as np
import pytest

from colormatch.color import PROFILES, profile_to_working, working_to_rec709
from colormatch.io import load_image_bytes
from colormatch.nodes import (NODE_DEFS, NODE_KEYS, all_nodes_on,
                              base_rec709, render_with_nodes)
from colormatch.pipeline import (Params, apply_params, apply_params_working,
                                scale_params)

PROFILE = PROFILES["sony_slog3_cine"]


def _clip():
    rng = np.random.default_rng(7)
    img = rng.uniform(0.05, 0.45, size=(48, 64, 3)).astype(np.float32)
    img[..., 0] *= 1.2
    img[..., 2] *= 0.7
    return np.clip(img, 0, 1)


def _params():
    p = Params()
    p.exposure_stops = 0.6
    p.wb_gains = [1.1, 1.0, 0.9]
    p.contrast_slope = 1.3
    p.saturation_factor = 1.4
    p.split_highlight_tint = [0.03, -0.01, -0.02]
    return p


def _current_predicted(clip, params):
    """The pre-v1.5 app preview computation, replicated."""
    working = profile_to_working(clip, PROFILE, "DaVinci")  # Step 1 default
    graded = apply_params_working(working, params, True,
                                  tone_mapping_out="DaVinci")
    predicted = working_to_rec709(graded, "DaVinci")
    return apply_params(
        predicted,
        scale_params(params, 1.0, {}, {
            "exposure": False, "white_balance": False, "contrast": False,
            "highlights_shadows": False, "saturation": False,
            "color_shifts": False, "split_toning": False}),
        True, upto_step="finishing")


def test_node_list_matches_recipe_numbering():
    labels = [label for _, label, _ in NODE_DEFS]
    assert labels[0].startswith("Node 00")
    assert labels[-1].startswith("Node 99")
    assert [label.split(" — ")[0] for label in labels] == [
        "Node 00", "Node 01", "Node 02", "Node 03", "Node 04",
        "Node 05", "Node 06", "Node 07", "Node 08", "Node 99"]


def test_all_nodes_on_equals_current_predicted():
    clip, params = _clip(), _params()
    image, is_final = render_with_nodes(clip, PROFILE, params,
                                        all_nodes_on())
    assert is_final
    assert np.allclose(image, _current_predicted(clip, params),
                       atol=1e-6)


def test_cst_out_off_is_not_final_and_differs():
    clip, params = _clip(), _params()
    enabled = all_nodes_on()
    enabled["cst_out"] = False
    image, is_final = render_with_nodes(clip, PROFILE, params, enabled)
    final, _ = render_with_nodes(clip, PROFILE, params, all_nodes_on())
    assert not is_final
    assert np.abs(image - final).mean() > 0.01


def test_grade_node_off_changes_result():
    clip, params = _clip(), _params()
    final, _ = render_with_nodes(clip, PROFILE, params, all_nodes_on())
    for key in ("exposure", "saturation", "contrast"):
        enabled = all_nodes_on()
        enabled[key] = False
        image, is_final = render_with_nodes(clip, PROFILE, params,
                                            enabled)
        assert is_final
        assert np.abs(image - final).mean() > 0.001, key


def test_cst_in_off_changes_result():
    clip, params = _clip(), _params()
    enabled = all_nodes_on()
    enabled["cst_in"] = False
    image, _ = render_with_nodes(clip, PROFILE, params, enabled)
    final, _ = render_with_nodes(clip, PROFILE, params, all_nodes_on())
    assert np.abs(image - final).mean() > 0.01


def test_only_cst_nodes_on_is_base_conversion():
    clip, params = _clip(), _params()
    enabled = {key: key in ("cst_in", "cst_out") for key in NODE_KEYS}
    image, is_final = render_with_nodes(clip, PROFILE, params, enabled)
    assert is_final
    assert np.allclose(image, base_rec709(clip, PROFILE), atol=1e-6)
    # And it is NOT the graded final.
    final, _ = render_with_nodes(clip, PROFILE, params, all_nodes_on())
    assert np.abs(image - final).mean() > 0.01


def test_base_matches_resolve_cst_pair():
    """Node 00 + Node 99 only vs user's Resolve CST-only export.

    Labels clarified 2026-12-15: the faded frame (resolve-t*.png,
    old filename) is the S-Log original; the contrasted frame
    (raw-t*.png) is the converted Rec.709 target."""
    compare = (Path(__file__).resolve().parents[2]
               / "test-output" / "cst-compare")
    pairs = [(compare / f"resolve-t{t}.png", compare / f"raw-t{t}.png")
             for t in ("0.5", "2", "3.5")]
    if not all(raw.exists() and res.exists() for raw, res in pairs):
        pytest.skip("Resolve CST comparison frames not present")
    for raw_path, resolve_path in pairs:
        raw = load_image_bytes(raw_path.read_bytes(), raw_path.name)
        resolve = load_image_bytes(resolve_path.read_bytes(),
                                   resolve_path.name)
        enabled = {key: key in ("cst_in", "cst_out")
                   for key in NODE_KEYS}
        image, is_final = render_with_nodes(
            raw, PROFILE, _params(), enabled,
            tone_mapping_in="DaVinci", tone_mapping_out="DaVinci")
        assert is_final
        mae = float(np.abs(image - resolve).mean())
        assert mae < 0.01, f"{raw_path.name}: MAE {mae:.4f}"
