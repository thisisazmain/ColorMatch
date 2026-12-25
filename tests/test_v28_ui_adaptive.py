"""v2.8 modern UI + adaptive node count tests."""
import io
import zipfile
from pathlib import Path

import numpy as np

from colormatch.analysis import analyze
from colormatch.color import PROFILES
from colormatch.drx import (build_powergrade, build_powergrade_zip,
                            parse_drx_summary)
from colormatch.nodes import meaningful_node_keys
from colormatch.pipeline import Params
from colormatch.recipe import build_recipe

APP = (Path(__file__).resolve().parents[1] / "app.py").read_text()
IMG = np.zeros((64, 64, 3), dtype=np.float32)
PROFILE = PROFILES["sony_slog3_cine"]

WARM = Params(
    exposure_stops=0.4, wb_gains=[1.10, 1.0, 0.90],
    wb_delta_ab=[0.0, 2.0], contrast_slope=1.10,
    saturation_factor=1.30,
    split_shadow_tint=[0.01, 0.0, -0.01])


def _recipe(params, **kw):
    ref = analyze(np.full((32, 32, 3), 0.4, dtype=np.float32))
    clip = analyze(np.full((32, 32, 3), 0.3, dtype=np.float32))
    return build_recipe(ref, clip, params, PROFILE, "Sony", "ZV-E10",
                        **kw)


def test_modern_ui_chrome_and_cards():
    assert 'APP_VERSION = "2.10.5"' in APP
    # Streamlit chrome hidden (Deploy/menu/footer), design system.
    assert 'header[data-testid="stHeader"]' in APP
    assert "#MainMenu,footer" in APP
    assert "cm-topbar" in APP and "VERSION {APP_VERSION}" in APP
    assert "Local · Private" in APP
    assert "cm-card-badge" in APP and "cm-mini-steps" in APP
    # Three Send option cards, no giant old headings.
    for marker in ("PowerGrade node tree", "Fast LUT path (3 nodes)",
                   "Editable nodes path", "cm_send_power",
                   "cm_send_lut", "cm_send_nodes"):
        assert marker in APP
    assert "Automatic node tree — PowerGrade (recommended)" not in APP
    assert "nodes for this clip" in APP
    assert "Show all nodes" in APP


def test_neutral_grade_minimal_nodes():
    keys = meaningful_node_keys(Params())
    assert keys == ["cst_in", "cst_out"]
    recipe = _recipe(Params())
    assert recipe.active_keys == keys
    assert len(recipe.active_cards) == 2
    md = recipe.to_markdown()
    assert "Node 01 — CST In" in md and "Node 02 — CST Out" in md
    assert "Exposure" not in md.split("Node tree plan")[0]
    drx, _ = build_powergrade(Params(), PROFILE, IMG)
    summary = parse_drx_summary(drx)
    assert [n["label"] for n in summary["nodes"]] == [
        "01 CST In", "02 CST Out"]
    assert summary["connections"] == 1


def test_warm_grade_subset_renumbered_everywhere():
    keys = meaningful_node_keys(WARM)
    assert keys == ["cst_in", "exposure", "white_balance", "contrast",
                    "saturation", "split_toning", "cst_out"]
    recipe = _recipe(WARM)
    assert recipe.active_keys == keys
    md = recipe.to_markdown()
    assert "**7 nodes**" in md
    assert "Node 07 — CST Out" in md
    assert "Highlights" not in md.split("Node tree plan")[0]
    drx, _ = build_powergrade(WARM, PROFILE, IMG)
    summary = parse_drx_summary(drx)
    assert len(summary["nodes"]) == len(recipe.active_cards) == 7
    assert summary["connections"] == 6
    assert summary["nodes"][0]["label"] == "01 CST In"
    assert summary["nodes"][-1]["label"] == "07 CST Out"
    assert all(n["enabled"] for n in summary["nodes"])


def test_toggle_off_omits_and_show_all_restores():
    keys = meaningful_node_keys(WARM, {"exposure": False})
    assert "exposure" not in keys and len(keys) == 6
    assert len(meaningful_node_keys(WARM, include_all=True)) == 10
    drx, _ = build_powergrade(WARM, PROFILE, IMG,
                              node_enabled={"exposure": False})
    labels = [n["label"] for n in parse_drx_summary(drx)["nodes"]]
    assert not any("Exposure" in label for label in labels)
    assert labels[-1] == "06 CST Out"


def test_powergrade_zip_readme_lists_adaptive_nodes():
    data = build_powergrade_zip(WARM, PROFILE, IMG)
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        readme = z.read("colormatch-grade/README.txt").decode()
    assert "This grade has 7 nodes" in readme
    assert "07 CST Out" in readme
