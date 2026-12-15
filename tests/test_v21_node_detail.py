"""v2.1 clickable node detail: recipe cards align with NODE_DEFS order
(the detail panel indexes cards by node position), and the graph
highlights the selected node."""

import numpy as np

from colormatch.analysis import analyze
from colormatch.color import PROFILES
from colormatch.nodegraph import node_graph_png
from colormatch.nodes import NODE_DEFS, NODE_KEYS, all_nodes_on
from colormatch.pipeline import Params
from colormatch.recipe import build_recipe


def test_recipe_cards_align_with_node_defs():
    rng = np.random.default_rng(3)
    ref = analyze(rng.uniform(0, 0.6, size=(32, 32, 3)).astype(np.float32))
    clip = analyze(rng.uniform(0, 0.4, size=(32, 32, 3)).astype(np.float32))
    recipe = build_recipe(ref, clip, Params(), PROFILES["sony_slog3_cine"],
                          "Sony", "ZV-E10")
    assert len(recipe.cards) == len(NODE_DEFS) == 10
    for (key, label, _plain), card in zip(NODE_DEFS, recipe.cards):
        num = label.split("—")[0].strip().replace("Node ", "")
        assert card.node_label.startswith(num), (key, card.node_label)
    # Detail panel default selection exists and maps to card 02.
    assert NODE_KEYS.index("exposure") == 1
    assert recipe.cards[1].node_label.startswith("02")


def test_graph_selected_node_changes_render():
    a = node_graph_png(all_nodes_on(), "exposure", {"exposure": "+0.75"})
    b = node_graph_png(all_nodes_on(), "saturation", {"exposure": "+0.75"})
    assert a != b and a[:8] == b"\x89PNG\r\n\x1a\n"
