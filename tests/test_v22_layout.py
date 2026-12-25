"""v2.2 single-page layout: no tabs, node rows carry their own
toggle, hover help on node buttons, version label."""

from pathlib import Path

APP = (Path(__file__).resolve().parents[1] / "app.py").read_text(
    encoding="utf-8")


def test_no_tabs_single_page():
    assert "st.tabs" not in APP
    assert 'APP_VERSION = "2.10.5"' in APP


def test_node_row_has_toggle_and_hover():
    # Each node row: select button (hover help) + its own toggle switch.
    assert 'key=f"pill_{key}"' in APP
    assert 'key=f"node_{key}"' in APP
    assert 'help=(f"Node {num}' in APP
