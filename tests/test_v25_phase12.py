"""v2.5 Phase 1+2: editable sliders, versions, viewer modes,
curves, film finishing, skin protection strength."""

from pathlib import Path

import numpy as np

from colormatch.pipeline import (Params, _apply_finishing, apply_params,
                                estimate_params, scale_params)
from colormatch.analysis import analyze
from colormatch.viewer import (clipping_overlay, false_color,
                               skin_qualifier, viewer_image)

APP = Path("app.py").read_text(encoding="utf-8")


def _img():
    rng = np.random.default_rng(7)
    img = rng.uniform(0.05, 0.6, (48, 64, 3)).astype(np.float32)
    img[10:30, 20:40] = (0.72, 0.50, 0.38)   # skin-like patch
    img[0:4, :] = 1.0                        # clipped highlights
    img[-4:, :] = 0.0                        # crushed blacks
    return img


def test_viewer_modes():
    img = _img()
    fc = false_color(img)
    assert fc.shape == img.shape
    assert np.allclose(fc[0, 0], (1, 1, 1), atol=0.01)      # clipped
    clip = clipping_overlay(img)
    assert clip[0, 0, 0] > 0.9 and clip[-1, 0, 2] > 0.9     # red/blue
    qual = skin_qualifier(img)
    # Skin patch keeps color (green tint), gray background is neutral.
    assert qual[20, 30, 1] > qual[20, 30, 2]
    assert np.allclose(viewer_image(img, "Final"), img)


def test_curve_offsets_move_tones_and_scale():
    img = np.full((16, 16, 3), 0.5, dtype=np.float32)
    p = Params(curve_offsets=[0, 0, 0.08, 0, 0])
    out = apply_params(img, p, include_finishing=False)
    assert out.mean() > 0.55
    scaled = scale_params(p, 0.5, {}, {})
    assert scaled.curve_offsets[2] == 0.04


def test_curve_auto_estimated_gently():
    ref = analyze(np.clip(_img() * 1.25, 0, 1))
    clip = analyze(_img())
    p = estimate_params(ref, clip)
    assert len(p.curve_offsets) == 5
    assert all(abs(v) <= 0.06 for v in p.curve_offsets)
    assert any(v > 0 for v in p.curve_offsets)  # brighter ref lifts


def test_film_finishing_amounts():
    img = _img()
    base = Params(finishing={"strength": 1.0})
    assert np.allclose(_apply_finishing(img, base), img, atol=1e-6)
    for name in ("grain", "glow", "halation", "vignette"):
        p = Params(finishing={"strength": 1.0, f"{name}_amount": 80})
        out = _apply_finishing(img, p)
        assert not np.allclose(out, img), name
    # Halation adds red more than blue around highlights.
    p = Params(finishing={"strength": 1.0, "halation_amount": 100})
    out = _apply_finishing(img, p)
    assert (out[..., 0] - img[..., 0]).mean() > \
        (out[..., 2] - img[..., 2]).mean()


def test_skin_protection_strength():
    img = np.tile(np.array([0.72, 0.50, 0.38], dtype=np.float32), (16, 16, 1))
    weak = apply_params(img, Params(saturation_factor=1.5,
                                    skin_protection=0.0),
                        include_finishing=False)
    strong = apply_params(img, Params(saturation_factor=1.5,
                                      skin_protection=0.95),
                          include_finishing=False)
    spread = lambda x: float(x.max() - x.min())
    assert spread(strong) < spread(weak)


def test_app_phase12_wiring():
    assert 'APP_VERSION = "2.10.5"' in APP
    for token in ("cm_edit_exposure", "cm_edit_temperature",
                  "cm_edit_curve_0", "cm_edit_halation",
                  "save_version_", "load_version_", "reset_all",
                  "cm_skin_protection", "cm_viewer_mode",
                  "Skin qualifier", "False color"):
        assert token in APP, token
