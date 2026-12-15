"""v1.6: Node 09 noise reduction + sharpen (preview-only spatial ops)."""
import cv2
import numpy as np

from colormatch.color import PROFILES
from colormatch.nodes import render_with_nodes
from colormatch.pipeline import Params, _apply_finishing, _noise_reduce, _sharpen


def _hf_std(img):
    gray = img.mean(axis=-1).astype(np.float32)
    return float((gray - cv2.GaussianBlur(gray, (0, 0), 1.0)).std())


def test_noise_reduction_reduces_synthetic_noise():
    rng = np.random.default_rng(7)
    clean = np.full((128, 128, 3), 0.4, np.float32)
    clean[32:96, 32:96] = 0.6
    noisy = np.clip(clean + rng.normal(0, 0.05, clean.shape), 0, 1).astype(np.float32)
    cleaned = _noise_reduce(noisy, 0.35)
    assert _hf_std(cleaned) < _hf_std(noisy) * 0.75
    # Edge survives: block contrast mostly preserved.
    assert cleaned[64, 64].mean() - cleaned[8, 8].mean() > 0.15


def test_sharpen_increases_edge_energy_without_touching_flat():
    img = np.full((128, 128, 3), 0.4, np.float32)
    img[:, 64:] = 0.6
    out = _sharpen(img, 0.25)
    edge_before = abs(float(img[64, 64].mean() - img[64, 63].mean()))
    edge_after = abs(float(out[64, 64].mean() - out[64, 63].mean()))
    assert edge_after > edge_before
    assert abs(float(out[10, 10].mean()) - 0.4) < 0.01  # flat area untouched


def test_node08_off_means_no_nr_or_sharpen():
    rng = np.random.default_rng(3)
    raw = np.clip(0.35 + rng.normal(0, 0.04, (96, 96, 3)), 0, 1).astype(np.float32)
    params = Params()
    params.finishing = {"noise_reduction": 80, "sharpen": 60, "strength": 1.0}
    profile = PROFILES["sony_slog3_cine"]
    on, _ = render_with_nodes(raw, profile, params, {"finishing": True})
    off, _ = render_with_nodes(raw, profile, params, {"finishing": False})
    assert not np.allclose(on, off)
    # Off == finishing params zeroed.
    params2 = Params()
    params2.finishing = {"noise_reduction": 0, "sharpen": 0, "strength": 1.0}
    zeroed, _ = render_with_nodes(raw, profile, params2, {"finishing": True})
    assert np.allclose(off, zeroed, atol=1e-5)


def test_finishing_defaults_present():
    out = _apply_finishing(
        np.full((32, 32, 3), 0.5, np.float32),
        Params(finishing={"noise_reduction": 35, "sharpen": 25,
                          "strength": 1.0}))
    assert out.shape == (32, 32, 3)
    assert np.allclose(out, 0.5, atol=0.02)
