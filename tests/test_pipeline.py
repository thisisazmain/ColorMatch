"""Synthetic-image tests: apply a known change, check the engine recovers it."""

import numpy as np
import pytest

from colormatch.analysis import analyze
from colormatch.color import rec709_to_working, working_to_rec709
from colormatch.pipeline import (Params, apply_params, apply_params_working,
                                 estimate_params,
                                 estimate_params_sequential, scale_params)


def sequential(ref_display, clip_display):
    """Sequential estimation now takes the clip in DWG/DI working
    space; synthetic clips are display images, so convert first."""
    return estimate_params_sequential(ref_display,
                                      rec709_to_working(clip_display),
                                      tone_mapping_out="None")


def predicted_display(clip_display, params):
    return working_to_rec709(apply_params_working(
        rec709_to_working(clip_display), params,
        tone_mapping_out="None"), "None")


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


def warm_reference_and_neutral_clip():
    """Warm triptych-like reference vs dark, mostly-neutral clip."""
    h = w = 160
    ref = np.tile(np.array([0.02, 0.02, 0.02], dtype=np.float32), (h, w, 1))
    gradient = np.linspace(0.0, 1.0, 70, dtype=np.float32)[:, None, None]
    ref[:70, :] = (np.array([0.30, 0.20, 0.12], dtype=np.float32)
                   + gradient * np.array([0.18, 0.12, 0.06],
                                         dtype=np.float32))  # warm clock
    ref[70:115, :] = [0.30, 0.21, 0.14]    # warm skin/eyes band
    ref[115:, :] = [0.42, 0.27, 0.15]      # warm tabletop
    ref[20:45, 20:60] = [0.08, 0.06, 0.04]
    ref[120:135, :] = [0.58, 0.40, 0.20]   # warm highlight strip

    # Mostly slightly-cool neutral background, like the real clip.
    clip = np.tile(np.array([0.075, 0.085, 0.095], dtype=np.float32),
                   (h, w, 1))
    clip[40:115, 90:145] = [0.36, 0.24, 0.17]   # face
    clip[115:160, 75:155] = [0.04, 0.045, 0.055]  # dark clothing
    clip[128:142, 95:140] = [0.42, 0.32, 0.10]  # yellow collar
    return ref, clip


def test_warm_reference_vs_neutral_clip_saturation_is_safe():
    """Regression: warm triptych reference (clock/eyes/tabletop, ~72%
    skin-like warm pixels) vs a dark LOG portrait that is mostly neutral
    background. Mean-chroma ratio was >3, saturation hit the old 2.2 cap,
    white balance saw almost no warmth (non-skin midtones were neutral),
    and the preview posterized into orange/white patches on skin — even
    though the clip's skin was already as chromatic as the reference's.
    Saturation must stay gentle and warmth must come from white balance.
    """
    ref, clip = warm_reference_and_neutral_clip()
    est = sequential(ref, clip)
    # >1.35 here would again be composition-chasing: the clip's skin and
    # colorful pixels are already near reference chroma.
    assert est.saturation_factor <= 1.35
    # Warmth is recognized as white balance, not left to saturation.
    assert est.wb_delta_ab[1] > 2.0
    assert est.wb_gains[0] > 1.0 > est.wb_gains[2]


def test_skin_protection_reduces_saturation_on_skin():
    # Skin-colored gradient plus a saturated non-skin patch.
    img = np.zeros((40, 80, 3), dtype=np.float32)
    gradient = np.linspace(0.25, 0.55, 80, dtype=np.float32)
    img[..., 0] = gradient[None, :]
    img[..., 1] = gradient[None, :] * 0.68
    img[..., 2] = gradient[None, :] * 0.48
    img[:15, :20] = [0.75, 0.35, 0.05]  # saturated orange, gamut edge

    params = Params(saturation_factor=1.6)
    protected = apply_params(img, params, skin_protection=True,
                             include_finishing=False)
    unprotected = apply_params(img, params, skin_protection=False,
                               include_finishing=False)

    def skin_chroma(image):
        from colormatch.color import rec709_gamma_to_lab
        lab = rec709_gamma_to_lab(np.clip(image, 0, 1))
        return float(np.median(np.hypot(lab[20:, :, 1], lab[20:, :, 2])))

    assert skin_chroma(protected) < skin_chroma(unprotected) * 0.85
    # Gamut-safe: saturation alone must not slam channels into clipping.
    assert protected.max() <= 1.0
    assert np.mean(np.any(protected >= 0.999, axis=2)) < 0.01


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
    est = sequential(ref, clip)
    predicted = predicted_display(clip, est)
    before = np.abs(ref - clip).mean()
    after = np.abs(ref - predicted).mean()
    assert after < before * 0.75


def test_white_gain_is_tonal_not_global():
    """Regression: white_gain used to multiply the whole image, so
    matching a lower reference white point dragged midtones/subject
    down and undid contrast. Gain must taper by tonal zone."""
    img = np.zeros((10, 30, 3), dtype=np.float32)
    img[:, :10] = 0.12   # midtone / subject
    img[:, 10:20] = 0.45  # highlight
    img[:, 20:] = 0.02   # shadow
    out = apply_params(img, Params(white_gain=0.8), include_finishing=False)
    # Midtone barely moves (old global model gave 0.096).
    assert out[0, 0, 0] > 0.11
    # Highlight moves most of the way toward 0.45 * 0.8 = 0.36.
    assert out[0, 15, 0] < 0.40
    assert out[0, 25, 0] == pytest.approx(0.02, abs=0.005)


def test_highlight_split_tone_engages_on_dark_image():
    """Regression: highlight split-tone weight was zero below luma 0.5,
    so on a dark night portrait (p99 ~0.38) warm highlight tinting did
    literally nothing and the reference mood could not be matched."""
    img = np.tile(np.array([0.25, 0.22, 0.20], dtype=np.float32), (20, 20, 1))
    params = Params(split_highlight_tint=[0.06, -0.04, -0.02])
    out = apply_params(img, params, include_finishing=False)
    assert out[0, 0, 0] > img[0, 0, 0] + 0.01   # red/warm added
    assert out[0, 0, 1] < img[0, 0, 1] - 0.005  # green pulled down
    # Pure black stays black: shadow tint tapers out at the black point.
    black = np.zeros((5, 5, 3), dtype=np.float32)
    out_black = apply_params(
        black, Params(split_shadow_tint=[0.05, -0.03, -0.03]),
        include_finishing=False)
    assert np.allclose(out_black, 0.0, atol=1e-6)


def test_sequential_refinement_closes_warmth_gap_safely():
    """User feedback: the safe grade stopped visibly short of the warm
    reference. The residual refinement pass must move the predicted
    result measurably closer (warmer global/highlight cast, richer
    mean chroma) while saturation stays in the safe bound and no
    highlights clip."""
    ref, clip = warm_reference_and_neutral_clip()
    est = sequential(ref, clip)
    predicted = predicted_display(clip, est)
    ref_a, clip_a, pred_a = analyze(ref), analyze(clip), analyze(predicted)

    def cast_gap(a):
        return float(np.hypot(ref_a.global_cast_lab_ab[0] - a.global_cast_lab_ab[0],
                              ref_a.global_cast_lab_ab[1] - a.global_cast_lab_ab[1]))

    assert cast_gap(pred_a) < cast_gap(clip_a) * 0.8
    assert pred_a.mean_chroma > clip_a.mean_chroma * 1.3
    assert est.saturation_factor <= 1.35
    assert pred_a.clipped_fraction < 0.001


def test_sequential_identity_is_neutral():
    """Refinement must not invent a grade when clip already matches."""
    img = synthetic_image(seed=7)
    est = sequential(img, img)
    assert est.exposure_stops == pytest.approx(0.0, abs=0.05)
    assert est.saturation_factor == pytest.approx(1.0, abs=0.05)
    assert est.wb_gains == pytest.approx([1.0, 1.0, 1.0], abs=0.03)
    predicted = predicted_display(img, est)
    assert np.abs(predicted - img).mean() < 0.01
