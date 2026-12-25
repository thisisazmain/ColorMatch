"""v2.9 safety fixes merged into v2.8 amber UI (no autosave)."""
import io
import pathlib
import zipfile

import numpy as np

from colormatch import config
from colormatch.drx import build_selftest_zip
from colormatch.nodes import meaningful_node_keys
from colormatch.pipeline import Params
from colormatch.reference import (apply_crop, detect_border_crop,
                                  quality_note)

APP = pathlib.Path(__file__).resolve().parents[1].joinpath(
    "app.py").read_text(encoding="utf-8")


def test_letterbox_crop_detected_and_capped():
    img = np.zeros((1000, 1600, 3), dtype=np.float32)
    img[120:880] = 0.5
    assert detect_border_crop(img) == (120, 120, 0, 0)
    assert apply_crop(img, (120, 120, 0, 0)).shape == (760, 1600, 3)
    dark = np.full((400, 600, 3), 0.01, dtype=np.float32)
    top, bottom, left, right = detect_border_crop(dark)
    assert top + bottom < 400  # never eats a dark scene whole


def test_quality_note_small_reference():
    assert quality_note(np.zeros((200, 300, 3))) is not None
    assert quality_note(np.zeros((1080, 1920, 3))) is None


def test_already_managed_skips_cst():
    keys = meaningful_node_keys(Params(exposure_stops=0.5),
                                include_cst=False)
    assert "cst_in" not in keys and "cst_out" not in keys
    assert "exposure" in keys
    keys_all = meaningful_node_keys(Params(), include_all=True,
                                    include_cst=False)
    assert len(keys_all) == 8


def test_tested_versions_and_badges():
    assert config.RESOLVE_TESTED_VERSIONS == ("21.2.1",)
    assert config.PROFILE_CALIBRATION_STATUS["sony_slog3_cine"] == "Calibrated"
    assert config.PROFILE_CALIBRATION_STATUS["iphone_normal"] == "Estimated"
    assert config.PROFILE_CALIBRATION_STATUS["android_rec709"] == "Estimated"


def test_selftest_zip_pair():
    z = zipfile.ZipFile(io.BytesIO(build_selftest_zip()))
    names = z.namelist()
    assert any(n.endswith(".drx") for n in names)
    assert any(n.endswith(".dpx") for n in names)
    readme = z.read("colormatch-grade/README.txt").decode()
    assert "21.2.1" in readme


def test_amber_ui_kept_no_cdn_no_autosave():
    assert "fonts.googleapis" not in APP
    assert "--cm-accent:#e8a33d" in APP  # v2.8 amber design kept
    assert "#4C8DFF" not in APP  # no neutral v3 UI
    assert 'APP_VERSION = "2.10.5"' in APP
    assert "session recovery" not in APP.lower()
    assert "already color managed" in APP
    assert "Auto-crop black bars" in APP
    assert "HDR (HLG" in APP
    assert "Partly manual" in APP
    assert "Self-test" in APP
