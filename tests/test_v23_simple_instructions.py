"""v2.3 simple node instructions: clean steps, skip neutral nodes,
measured detail only under "Why these numbers?"."""

from pathlib import Path

import numpy as np

from colormatch.analysis import analyze
from colormatch.color import PROFILES
from colormatch.pipeline import Params
from colormatch.recipe import build_recipe

APP = (Path(__file__).resolve().parents[1] / "app.py").read_text(
    encoding="utf-8")


def _recipe(params):
    rng = np.random.default_rng(3)
    ref = analyze(rng.uniform(0, 0.6, size=(32, 32, 3)).astype(np.float32))
    clip = analyze(rng.uniform(0, 0.4, size=(32, 32, 3)).astype(np.float32))
    return build_recipe(ref, clip, params, PROFILES["sony_slog3_cine"],
                        "Sony", "ZV-E10")


def test_node03_simple_rows():
    card = _recipe(Params(wb_delta_ab=[11.2, 7.4],
                          wb_gains=[1.10, 0.87, 0.91])).cards[2]
    assert card.heading == "Node 03 — White Balance"
    assert card.resolve_location == "Color Wheels > Primaries"
    assert [k for k, _ in card.steps] == ["Gain R", "Gain G", "Gain B"]
    assert float(card.steps[0][1]) > 1.0 > float(card.steps[1][1])
    assert card.plain_line == "Makes the image warmer."
    assert not card.skip


def test_neutral_nodes_skip_and_cst_rows():
    recipe = _recipe(Params())
    assert recipe.cards[1].skip  # exposure 0
    assert recipe.cards[5].skip  # saturation default
    assert recipe.cards[6].skip  # no hue shifts
    cst = recipe.cards[0]
    assert not cst.skip
    assert ("Input Color Space", "Sony S-Gamut3.Cine") in cst.steps
    assert ("Tone Mapping Method", "DaVinci") in cst.steps
    out = recipe.cards[9]
    assert ("Output Color Space", "Rec.709") in out.steps
    assert ("Output Gamma", "Gamma 2.4") in out.steps
    for card in recipe.cards:
        assert card.resolve_location and card.plain_line


def test_markdown_simple_with_why_collapsed():
    md = _recipe(Params(wb_delta_ab=[11.2, 7.4],
                        wb_gains=[1.10, 0.87, 0.91])).to_markdown()
    # Adaptive: only CST In + White Balance + CST Out for this grade.
    assert "## Node 02 — White Balance" in md
    assert "In Resolve: **Color Wheels > Primaries**" in md
    assert "1. **Gain R:**" in md
    assert "2. **Gain G:**" in md
    assert "3. **Gain B:**" in md
    assert "Done. Makes the image warmer." in md
    assert "Leave at default — skip this node." not in md
    # Lab detail exists only inside the collapsed why block.
    assert md.index("a*") > md.index("Why these numbers?")


def test_app_simple_detail_panel():
    assert 'APP_VERSION = "2.10.5"' in APP
    assert "Why these numbers?" in APP
    assert "Type this in Resolve" not in APP
    assert "_render_card_simple" in APP
