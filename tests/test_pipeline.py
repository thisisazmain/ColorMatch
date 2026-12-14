"""Synthetic-image tests: apply a known change, check the engine recovers it."""

import numpy as np
import pytest

from colormatch.analysis import analyze
from colormatch.pipeline import (Params, apply_params, estimate_params,
                                 estimate_params_sequential, scale_params)


def synthetic_image(seed=3, size=128):
    """Colorful, mid-range image with no clipping (values ~0.15-0.8)."""
    rng = np.random.default_rng(seed)
    base = rng.uniform(0.2, 0.7, (size, size, 3)).astype(np.float32)
    # Smooth it a little so statistics behave like a photo, not noise.
    kernel = np.ones((5, 5), dtype=np.float32) / 25.0
    out = np.empty_like(base)
    for ch in range(3):
        padded = np.pad(base[..., ch], 2, mode="reflect")
        out[..., ch] = sum(
            padded[i:i + size, j:j + size] * kernel[i, j]
            for i in range(5) for j in range(5)
        )
    return np.clip(out, 0.05, 0.95)


def recover(changed_params: Params):
    clip = synthetic_image()
    ref = apply_params(clip, changed_params, include_finishing=False)
    return estimate_params(analyze(ref), analyze(clip))


def test_recovers_exposure():
    est = recover(Params(exposure_stops=1.0))
    assert est.exposure_stops == pytest.approx(1.0, abs=0.15)


def test_recovers_negative_exposure():
    est = recover(Params(exposure_stops=-0.7))
    assert est.exposure_stops == pytest.approx(-0.7, abs=0.15)


def test_recovers_strong_same_scene_exposure():
    # Anchors agree for a true exposure change, so damping must not
    # shrink a genuine large correction.
    est = recover(Params(exposure_stops=1.5))
    assert est.exposure_stops == pytest.approx(1.5, abs=0.2)


def test_dark_clip_vs_bright_reference_exposure_is_not_destructive():
    """Regression: first real test (dark S-Log portrait, mostly black
    background, vs a bright teal city reference) produced a blown-out,
    noisy preview because the median-luma ratio measured composition,
    not exposure. The multi-anchor estimator must stay at or below
    +1 stop here: beyond that (>2x linear gain, before contrast and
    saturation amplify it further) faces clip and 8-bit shadow noise
    explodes, while the reference's brightness mostly comes from
    background lights the clip does not have."""
    h = w = 160
    clip = np.tile(np.array([0.02, 0.025, 0.03], dtype=np.float32),
                   (h, w, 1))
    clip[45:115, 95:140] = [0.34, 0.23, 0.17]      # face
    clip[115:160, 80:155] = [0.05, 0.05, 0.05]     # dark clothing
    clip[130:145, 95:140] = [0.45, 0.35, 0.08]     # yellow collar

    yy, xx = np.mgrid[0:h, 0:w]
    ref = np.stack([0.05 + 0.25 * xx / w,
                    0.25 + 0.35 * (1 - yy / h),
                    0.35 + 0.30 * (1 - yy / h)], axis=2).astype(np.float32)
    ref[50:120, 55:95] = [0.48, 0.34, 0.27]        # reference face
    for cy, cx in [(30, 20), (40, 130), (25, 90), (60, 145)]:
        ref[cy - 6:cy + 6, cx - 10:cx + 10] = [0.95, 0.90, 0.75]
    ref = np.clip(ref, 0, 1)

    est = estimate_params(analyze(ref), analyze(clip))
    assert 0.0 <= est.exposure_stops <= 1.0


def test_recovers_contrast():
    est = recover(Params(contrast_slope=1.35, contrast_pivot=0.45))
    assert est.contrast_slope == pytest.approx(1.35, abs=0.2)


def test_recovers_warm_white_balance():
    # Warm = red gain up, blue gain down. Engine should ask for warmth:
    # positive b* delta and red gain > blue gain.
    est = recover(Params(wb_gains=[1.25, 1.0, 0.8]))
    assert est.wb_delta_ab[1] > 2.0
    assert est.wb_gains[0] > 1.0 > est.wb_gains[2]


def test_recovers_cool_white_balance():
    est = recover(Params(wb_gains=[0.8, 1.0, 1.25]))
    assert est.wb_delta_ab[1] < -2.0
    assert est.wb_gains[0] < 1.0 < est.wb_gains[2]


def test_recovers_saturation():
    est = recover(Params(saturation_factor=1.45))
    assert est.saturation_factor == pytest.approx(1.45, abs=0.25)


def test_recovers_desaturation():
    est = recover(Params(saturation_factor=0.6))
    assert est.saturation_factor == pytest.approx(0.6, abs=0.2)


def test_neutral_params_change_nothing():
    img = synthetic_image()
    out = apply_params(img, Params(), include_finishing=False)
    assert np.allclose(out, img, atol=1e-5)


def test_strength_scaling_interpolates_to_neutral():
    p = Params(exposure_stops=2.0, saturation_factor=2.0)
    half = scale_params(p, global_strength=0.5)
    assert half.exposure_stops == pytest.approx(1.0)
    assert half.saturation_factor == pytest.approx(1.5)
    off = scale_params(p, enabled={"exposure": False})
    assert off.exposure_stops == 0.0
    assert off.saturation_factor == pytest.approx(2.0)


def test_matched_preview_gets_closer_to_reference():
    clip = synthetic_image(seed=11)
    truth = Params(exposure_stops=0.8, contrast_slope=1.25,
                   saturation_factor=1.3, wb_gains=[1.15, 1.0, 0.9])
    ref = apply_params(clip, truth, include_finishing=False)
    est = estimate_params_sequential(ref, clip)
    predicted = apply_params(clip, est, include_finishing=False)
    before = np.abs(ref - clip).mean()
    after = np.abs(ref - predicted).mean()
    assert after < before * 0.75
