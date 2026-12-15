"""DaVinci tone-mapping model tests (calibrated 2026-12-15 against the
user's Resolve CST-only export: DaVinci on both CST In and CST Out)."""

import numpy as np
import pytest

from colormatch.color import (PROFILES, davinci_tone_map_linear,
                              profile_to_rec709, profile_to_working,
                              rec709_to_profile, working_to_rec709)


def test_davinci_tone_map_lifts_black_and_is_monotonic():
    grays = np.linspace(-0.02, 2.0, 50, dtype=np.float32)
    img = np.stack([grays] * 3, axis=-1)[None, :, :]
    out = davinci_tone_map_linear(img)[0, :, 0]
    # Black does not stay black: the lifted/faded toe is the signature
    # of DaVinci tone mapping in the Resolve CST-only export.
    black = davinci_tone_map_linear(np.zeros((1, 1, 3)))[0, 0, 0]
    assert black > 0.005
    assert np.all(np.diff(out) > 0)  # strictly monotonic
    # Highlights compress: doubling linear light adds far less than 2x.
    hi = davinci_tone_map_linear(np.array([[[1.0, 1.0, 1.0],
                                           [2.0, 2.0, 2.0]]]))[0, :, 0]
    assert hi[1] < hi[0] * 1.3


def test_davinci_tone_map_desaturates():
    img = np.array([[[0.30, 0.10, 0.02]]], dtype=np.float32)
    out = davinci_tone_map_linear(img)[0, 0]
    chroma_in = img.max() - img.min()
    # Relative chroma (vs mean) shrinks.
    assert (out.max() - out.min()) / out.mean() < chroma_in / img.mean()


def test_none_is_pure_conversion_davinci_lifts_base():
    profile = PROFILES["sony_slog3_cine"]
    scene = np.full((16, 16, 3), 0.10, dtype=np.float32)  # dark gray
    log_img = rec709_to_profile(scene, profile)
    base_none = profile_to_rec709(log_img, profile, "None", "None")
    base_davinci = profile_to_rec709(log_img, profile,
                                     "DaVinci", "DaVinci")
    # Pure conversion round-trips the dark gray; DaVinci/DaVinci lifts
    # it (faded blacks), matching the user's Resolve CST-only export
    # where near-black S-Log rendered around 0.10-0.13 display.
    assert np.allclose(base_none, scene, atol=0.02)
    assert base_davinci.mean() > base_none.mean() + 0.03
    # Black S-Log signal under DaVinci/DaVinci lands lifted, not 0.
    black_log = np.full((4, 4, 3), 95.0 / 1023.0, dtype=np.float32)
    lifted = profile_to_rec709(black_log, profile, "DaVinci", "DaVinci")
    assert 0.05 < lifted.mean() < 0.25
    crushed = profile_to_rec709(black_log, profile, "None", "None")
    assert crushed.mean() < 0.02


def test_tone_mapping_setting_validated():
    profile = PROFILES["sony_slog3_cine"]
    img = np.full((4, 4, 3), 0.3, dtype=np.float32)
    with pytest.raises(ValueError):
        profile_to_working(img, profile, "Filmic")
    with pytest.raises(ValueError):
        working_to_rec709(img, "Filmic")
