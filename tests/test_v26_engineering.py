"""v2.6 engineering fixes: speed, undo, guidance, confidence.

No autosave/project persistence by explicit user decision.
"""
import pathlib

import numpy as np

from colormatch import config
from colormatch.analysis import analyze
from colormatch.diagnostics import match_confidence
from colormatch.pipeline import estimate_params_sequential
from colormatch.color import PROFILES, profile_to_working

APP = pathlib.Path(__file__).resolve().parents[1].joinpath(
    "app.py").read_text(encoding="utf-8")


def test_version_and_no_autosave():
    assert 'APP_VERSION = "2.6"' in APP
    assert "autosave" not in APP.lower()
    assert "cm_undo" in APP and "cm_redo" in APP
    assert "Start here" in APP
    assert "What's new" in APP
    assert "Previous node" in APP and "Next node" in APP
    assert "Preview quality" in APP


def test_estimation_downscale_config():
    assert config.ESTIMATION_MAX_DIM == 480
    assert config.PREVIEW_FAST_MAX_DIM == 640


def test_confidence_high_for_similar():
    img = np.full((80, 120, 3), 0.35, dtype=np.float32)
    img[:, :, 0] = 0.45
    a = analyze(img)
    assert match_confidence(a, a).level == "high"


def test_confidence_warns_dissimilar():
    ref = np.full((80, 120, 3), 0.85, dtype=np.float32)
    ref[:, :, 0] = 0.95
    clip = np.full((80, 120, 3), 0.08, dtype=np.float32)
    conf = match_confidence(analyze(ref), analyze(clip))
    assert conf.level in ("medium", "low")
    assert "Strength" in conf.suggestion


def test_estimation_still_recovers_exposure():
    rng = np.random.default_rng(3)
    ref = np.clip(rng.normal(0.45, 0.12, (240, 360, 3)), 0, 1).astype(np.float32)
    profile = PROFILES["already_rec709"] if "already_rec709" in PROFILES else list(PROFILES.values())[-1]
    working = profile_to_working(np.clip(ref * 0.5, 0, 1), profile)
    params = estimate_params_sequential(ref, working)
    assert params.exposure_stops > 0.3


def test_send_to_davinci_paths():
    assert "Send to DaVinci" in APP
    assert "Fast LUT path (3 nodes)" in APP
    assert "Editable nodes path" in APP
    assert "colormatch_package.zip" in APP
    assert "cannot auto-create" in APP or "does not let" in APP
