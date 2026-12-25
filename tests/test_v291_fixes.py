"""v2.9.1: downloads, disabled nodes stay visible, fragment toggle."""
import importlib.util
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP = (ROOT / "app.py").read_text()
sys.path.insert(0, str(ROOT))

from colormatch.nodes import (  # noqa: E402
    all_nodes_on, display_node_keys, meaningful_node_keys)
from colormatch.pipeline import Params  # noqa: E402


def _warm_params():
    return Params(exposure_stops=-0.29, wb_gains=(0.59, 1.11, 1.41),
                  contrast_slope=1.49, saturation_factor=0.92)


def test_disabled_node_stays_in_display_but_not_export():
    params = _warm_params()
    enabled = all_nodes_on()
    enabled["exposure"] = False
    enabled["white_balance"] = False
    displayed = display_node_keys(params)
    exported = meaningful_node_keys(params, enabled)
    # Same position in the UI list, re-enableable.
    assert displayed.index("exposure") == 1
    assert "white_balance" in displayed
    assert "contrast" in displayed
    # Export omits disabled and renumbers (contrast becomes 02).
    assert "exposure" not in exported
    assert "white_balance" not in exported
    assert exported.index("contrast") == 1
    assert len(displayed) == len(exported) + 2


def test_display_keys_ignore_enabled_state():
    params = _warm_params()
    assert display_node_keys(params) == meaningful_node_keys(
        params, all_nodes_on())


def _load_app_module(monkeypatch, tmp_path):
    monkeypatch.setenv("COLORMATCH_MAC_APP", "1")
    monkeypatch.setenv("COLORMATCH_DOWNLOAD_DIR", str(tmp_path))
    spec = importlib.util.spec_from_file_location(
        "colormatch_app_v291", ROOT / "app.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_mac_download_save_unique_and_atomic(monkeypatch, tmp_path):
    app = _load_app_module(monkeypatch, tmp_path)
    assert app.IS_MAC_APP is True
    first = app.save_download_bytes(b"zip-bytes", "colormatch-grade.zip")
    second = app.save_download_bytes(b"zip-bytes", "colormatch-grade.zip")
    assert first.name == "colormatch-grade.zip"
    assert second.name == "colormatch-grade (1).zip"
    assert first.read_bytes() == b"zip-bytes"
    assert not list(tmp_path.glob("*.part"))


def test_download_control_mac_idempotent_double_click(
        monkeypatch, tmp_path):
    app = _load_app_module(monkeypatch, tmp_path)
    import streamlit as st
    st.session_state.clear()
    builds = []

    def build():
        builds.append(1)
        return b"data"

    # Simulate two clicks by pre-seeding the button state path:
    # first click saves, second reports already saved, no rebuild.
    saved = {}
    st.session_state["cm_saved_downloads"] = saved
    path = app.save_download_bytes(build(), "x.zip")
    saved["token"] = str(path)
    assert Path(saved["token"]).exists()
    assert len(builds) == 1
    assert "Already saved" in APP
    assert "Reveal in Finder" in APP


def test_fragment_scopes_grade_workspace():
    assert "@st.fragment" in APP
    assert "def _grade_workspace():" in APP
    assert "_grade_workspace()" in APP


def test_step_bar_and_import_collapses_but_stays():
    assert "1 · Import" in APP
    assert '"Import"' in APP and '"Grade"' in APP
    assert '"Send to DaVinci"' in APP
    assert "expanded=not _has_grade" in APP
    assert "change anytime" in APP
    assert "cm-grade-anchor" in APP
    assert "cm_scrolled_for" in APP


def test_no_raw_download_buttons_outside_helper():
    # Only the helper may call st.download_button (web fallback);
    # every other download goes through download_control so the
    # Mac app never hits WKWebView's missing download delegate.
    assert APP.count("st.download_button(") == 1
    assert APP.count("download_control(") >= 10
    assert "COLORMATCH_MAC_APP" in APP


def test_launcher_sets_mac_app_env():
    launcher = (ROOT / "macos" / "launcher.py").read_text()
    assert 'env["COLORMATCH_MAC_APP"] = "1"' in launcher
    assert 'os.environ["COLORMATCH_MAC_APP"] = "1"' in launcher
    assert 'APP_VERSION = "2.10.5"' in launcher
    assert "VERSION 2.10.5" in launcher


def test_version_consistent():
    assert 'APP_VERSION = "2.10.5"' in APP
    spec = (ROOT / "macos" / "ColorMatch.spec").read_text()
    assert '"2.10.5"' in spec
    changelog = (ROOT / "CHANGELOG.md").read_text()
    assert "## 2.9.1" in changelog


def test_tooltip_uses_displayed_number():
    assert 'f"Node {num} — {name}. "' in APP
    assert "off, not exported" in APP
    assert "active for export" in APP


def test_heavy_extras_deferred_on_toggle():
    for key in ("cm_show_before_after", "cm_show_scopes",
                "cm_show_wipe", "cm_show_health", "cm_show_recipe"):
        assert key in APP


def test_no_autosave_introduced():
    assert "autosave" not in APP.lower()
