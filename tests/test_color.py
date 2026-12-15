"""Profile conversion tests against Sony's published values."""

import numpy as np
import pytest

from colormatch.color import (
    PROFILES,
    gamut_conversion_matrix,
    profile_to_rec709,
    rec709_to_profile,
    slog2_decode,
    slog2_encode,
    slog3_decode,
    slog3_encode,
)


def test_slog3_middle_gray_matches_sony_table():
    # Sony: 18% gray -> 10-bit code 420; 90% white -> code 598.
    assert slog3_encode(np.array([0.18]))[0] == pytest.approx(420 / 1023, abs=1e-4)
    assert slog3_encode(np.array([0.90]))[0] == pytest.approx(598 / 1023, abs=2e-3)


def test_slog2_middle_gray_matches_sony_table():
    # Sony: S-Log2 18% gray -> 10-bit code 347.
    assert slog2_encode(np.array([0.18]))[0] == pytest.approx(347 / 1023, abs=2e-3)


@pytest.mark.parametrize("encode,decode", [(slog3_encode, slog3_decode),
                                           (slog2_encode, slog2_decode)])
def test_log_round_trip(encode, decode):
    x = np.array([0.0, 0.005, 0.01125, 0.05, 0.18, 0.5, 0.9, 2.0, 5.0])
    back = decode(encode(x))
    assert np.allclose(back, x, rtol=1e-3, atol=1e-4)


def test_gamut_matrix_preserves_gray():
    # D65 white/gray must stay neutral through any gamut conversion.
    for gamut in ("Sony S-Gamut", "Sony S-Gamut3", "Sony S-Gamut3.Cine"):
        m = gamut_conversion_matrix(gamut, "Rec.709")
        gray = m @ np.array([0.18, 0.18, 0.18])
        assert np.allclose(gray, [0.18, 0.18, 0.18], atol=1e-6)


def test_profile_round_trip_gray_and_color():
    img = np.zeros((4, 4, 3), dtype=np.float32)
    img[:] = [0.45, 0.45, 0.45]  # neutral gray in Rec.709 gamma space
    img[0, 0] = [0.7, 0.3, 0.2]
    for key in ("sony_slog3_cine", "sony_slog3", "sony_slog2"):
        profile = PROFILES[key]
        log_img = rec709_to_profile(img, profile)
        assert log_img.max() <= 1.0 and log_img.min() >= 0.0
        back = profile_to_rec709(log_img, profile, 'None', 'None')
        # Gray must come back neutral and close to the original.
        assert np.allclose(back[2, 2], [0.45, 0.45, 0.45], atol=0.02)
        assert np.allclose(back[0, 0], [0.7, 0.3, 0.2], atol=0.05)


def test_slog3_frame_looks_flat_before_conversion_and_normal_after():
    rng = np.random.default_rng(7)
    scene = rng.uniform(0.05, 0.85, (64, 64, 3)).astype(np.float32)
    profile = PROFILES["sony_slog3_cine"]
    log_img = rec709_to_profile(scene, profile)
    converted = profile_to_rec709(log_img, profile, 'None', 'None')
    # LOG signal is compressed into a narrow band; converted is not.
    assert log_img.std() < converted.std()
    assert np.abs(converted.mean() - scene.mean()) < 0.08


def test_rec709_profile_is_near_identity():
    # CST In+Out for an already-Rec.709 profile must be (near-)identity:
    # only the CST Out highlight shoulder may bend near-white values.
    img = np.random.default_rng(1).uniform(0, 0.9, (8, 8, 3)).astype(np.float32)
    out = profile_to_rec709(img, PROFILES["already_rec709"], 'None', 'None')
    assert np.allclose(out, img, atol=0.01)
