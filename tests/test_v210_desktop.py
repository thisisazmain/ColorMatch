"""v2.10.4 desktop redesign: backend API, toggle, export, frontend."""

import base64
import io
import json
import threading
import urllib.request
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import desktop_server as ds

ROOT = Path(__file__).resolve().parent.parent


def _jpeg(arr) -> str:
    buf = io.BytesIO()
    Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8)) \
        .save(buf, format="JPEG")
    return base64.b64encode(buf.getvalue()).decode()


@pytest.fixture()
def session(tmp_path, monkeypatch):
    monkeypatch.setenv("COLORMATCH_DOWNLOAD_DIR", str(tmp_path))
    rng = np.random.default_rng(7)
    ref = np.zeros((180, 320, 3), dtype=np.float32)
    ref[:] = (0.05, 0.25, 0.35)          # teal reference
    ref[40:140, 100:220] = (0.45, 0.32, 0.22)
    ref += rng.normal(0, 0.01, ref.shape).astype(np.float32)
    clip = np.zeros((180, 320, 3), dtype=np.float32)
    clip[:] = (0.32, 0.30, 0.28)         # flat LOG-ish clip
    clip[40:140, 100:220] = (0.42, 0.38, 0.34)
    clip += rng.normal(0, 0.01, clip.shape).astype(np.float32)
    s = ds.Session()
    state = s.import_grade({
        "reference": {"name": "ref.jpg", "data_b64": _jpeg(ref)},
        "clip": {"name": "clip.jpg", "data_b64": _jpeg(clip),
                 "kind": "still"},
        "settings": {"profile": "sony_slog3_cine", "make": "Sony",
                     "model": "ZV-E10"},
        "controls": {},
    })
    return s, state, tmp_path


def test_import_returns_preview_nodes_and_cards(session):
    _, state, _ = session
    assert state["preview"].startswith("data:image/jpeg;base64,")
    assert state["reference"].startswith("data:image/jpeg")
    assert state["converted"].startswith("data:image/jpeg")
    assert state["nodes"], "node list must not be empty"
    assert state["export_count"] >= 2
    assert set(state["cards"]) == set(ds.NODE_KEYS)
    assert state["edit_defaults"]["exposure"] is not None


def test_toggle_off_keeps_node_visible_and_changes_preview(session):
    s, state, _ = session
    keys_before = [n["key"] for n in state["nodes"]]
    target = "exposure" if "exposure" in keys_before else keys_before[1]
    controls = {"edits": state["edit_defaults"],
                "node_enabled": {target: False}}
    after = s.public_state(controls)
    keys_after = [n["key"] for n in after["nodes"]]
    assert keys_after == keys_before          # stays, same position
    row = after["nodes"][keys_after.index(target)]
    assert row["enabled"] is False
    assert row["exported"] is False
    assert after["preview"] != state["preview"]
    assert after["export_count"] == state["export_count"] - 1
    # back on restores
    controls["node_enabled"] = {target: True}
    restored = s.public_state(controls)
    assert restored["export_count"] == state["export_count"]


def test_slider_update_changes_preview(session):
    s, state, _ = session
    edits = dict(state["edit_defaults"])
    edits["exposure"] = edits["exposure"] + 1.0
    after = s.public_state({"edits": edits})
    assert after["preview"] != state["preview"]


def test_export_powergrade_double_click_idempotent(session):
    s, state, tmp_path = session
    controls = {"edits": state["edit_defaults"]}
    first = s.export("powergrade", controls)
    second = s.export("powergrade", controls)
    assert first["already_saved"] is False
    assert second["already_saved"] is True
    assert first["path"] == second["path"]
    assert Path(first["path"]).is_file()
    assert len(list(tmp_path.glob("colormatch-grade*.zip"))) == 1


def test_export_lut_and_recipe(session):
    s, state, tmp_path = session
    controls = {"edits": state["edit_defaults"]}
    lut = s.export("lut", controls)
    assert Path(lut["path"]).read_text().startswith("TITLE") or \
        "LUT_3D_SIZE" in Path(lut["path"]).read_text()
    md = s.export("recipe_md", controls)
    assert Path(md["path"]).is_file()


def test_http_api_health_bootstrap_and_auth(session):
    server = ds.ThreadingHTTPServer(("127.0.0.1", 0),
                                     ds.make_handler("secret-token"))
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with urllib.request.urlopen(
                f"http://127.0.0.1:{port}/api/health") as r:
            assert json.loads(r.read())["version"] == "2.10.5"
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/bootstrap")
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(req)
        assert exc.value.code == 401
        req.add_header("X-ColorMatch-Token", "secret-token")
        with urllib.request.urlopen(req) as r:
            data = json.loads(r.read())
        assert data["profiles"]
        assert data["default_profile"] == "sony_slog3_cine"
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/") as r:
            html = r.read().decode()
        assert "Save PowerGrade ZIP" in html
    finally:
        server.shutdown()


def test_frontend_single_window_no_page_scroll():
    html = (ROOT / "desktop" / "index.html").read_text()
    assert "overflow:hidden" in html            # page never scrolls
    assert 'id="bottombar"' in html             # export always visible
    assert 'id="save-powergrade"' in html
    assert "object-fit:contain" in html         # preview correct aspect
    assert "-apple-system" in html              # native Mac typography
    for step in ("2 · Grade", "3 · Export to DaVinci"):  # Import lives in left sidebar (v2.10.4)
        assert step in html
    # node rows: single border, switch aligned right
    assert ".node{" in html and "border:1px solid var(--line)" in html
    # toggle updates preview image only (no reload call)
    assert "location.reload" not in html


def test_packaging_bundles_frontend_and_version():
    spec = (ROOT / "macos" / "ColorMatch.spec").read_text()
    assert '"desktop"' in spec and "desktop_server.py" in spec
    assert '"2.10.5"' in spec
    launcher = (ROOT / "macos" / "launcher.py").read_text()
    assert 'APP_VERSION = "2.10.5"' in launcher
    assert "--desktop-server" in launcher
    build = (ROOT / "macos" / "build_mac_app.sh").read_text()
    assert "desktop/index.html" in build
    assert "VERSION 2.10.5" in build
    changelog = (ROOT / "CHANGELOG.md").read_text()
    assert "## 2.10.5" in changelog
    # emergency web fallback still present
    assert (ROOT / "app.py").is_file() and (ROOT / "run.sh").is_file()
