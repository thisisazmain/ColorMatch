"""v2.10.4: left sidebar owns import/sources, right is adjustments only."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HTML = (ROOT / "desktop" / "index.html").read_text()


def _sidebar():
    return HTML.split('<aside id="sidebar">')[1].split("</aside>")[0]


def _panel():
    return HTML.split('<aside id="panel">')[1].split("</aside>")[0]


def test_import_and_grade_button_live_in_left_sidebar():
    side = _sidebar()
    for element_id in ("drop-ref", "drop-clip", "change-ref", "change-clip",
                       "clip-kind", "frame-picker", "make", "model",
                       "profile", "calib-badge", "auto-crop",
                       "already-managed", "tm-in", "tm-out", "use-exclude",
                       "grade-btn", "import-notes"):
        assert f'id="{element_id}"' in side, element_id
    assert "Grade my clip" in side
    assert "grade-wrap" in side  # sticky, always reachable


def test_right_panel_is_adjustments_and_export_only():
    panel = _panel()
    assert 'id="page-import"' not in HTML
    for element_id in ("drop-ref", "drop-clip", "make", "model",
                       "profile", "grade-btn"):
        assert f'id="{element_id}"' not in panel, element_id
    for element_id in ("page-waiting", "page-grade", "page-export",
                       "separate-skin", "strength", "node-list",
                       "node-detail", "export-powergrade", "checklist"):
        assert f'id="{element_id}"' in panel, element_id


def test_thumbnails_show_full_image_uncropped():
    assert ".thumb img{width:100%;height:118px;object-fit:contain" in HTML
    assert ".source img{width:100%;height:96px;object-fit:contain" in HTML
    assert ".ba img{width:100%;height:110px;object-fit:contain" in HTML
    assert "object-fit:cover" not in HTML
    # main preview keeps correct aspect too
    assert "#preview-img{width:100%;height:100%;object-fit:contain" in HTML


def test_version_2103():
    assert 'APP_VERSION = "2.10.5"' in (ROOT / "desktop_server.py").read_text()
    assert "## 2.10.5" in (ROOT / "CHANGELOG.md").read_text()
