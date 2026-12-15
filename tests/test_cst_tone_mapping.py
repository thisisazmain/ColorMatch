"""DaVinci tone-mapping model tests (recalibrated 2026-12-15, correct
direction: faded S-Log3 original -> contrasted converted Rec.709
target, DaVinci on both CST In and CST Out)."""

import numpy as np
import pytest

from colormatch.color import (PROFILES, davinci_tone_map_linear,
                              profile_to_rec709, profile_to_working,
                              rec709_to_profile, working_to_rec709)


def test_davinci_tone_map_keeps_black_and_is_monotonic():
    grays = np.linspace(-0.02, 2.0, 50, dtype=np.float32)
    img = np.stack([grays] * 3, axis=-1)[None, :, :]
    out = davinci_tone_map_linear(img)[0, :, 0]
    # Black stays black: contrasted output, deep blacks, no lift.
    black = davinci_tone_map_linear(np.zeros((1, 1, 3)))[0, 0, 0]
    assert black == pytest.approx(0.0, abs=1e-9)
    assert np.all(np.diff(out) > 0)  # strictly monotonic
    # Highlights compress: doubling linear light adds far less than 2x.
    hi = davinci_tone_map_linear(np.array([[[1.0, 1.0, 1.0],
                                           [2.0, 2.0, 2.0]]]))[0, :, 0]
    assert hi[1] < hi[0] * 1.7


def test_davinci_tone_map_contrast_toe():
    # Dark linear values are pushed down harder than midtones
    # (contrast toe, deep blacks), not lifted.
    img = np.array([[[0.01, 0.01, 0.01], [0.10, 0.10, 0.10]]],
                   dtype=np.float32)
    out = davinci_tone_map_linear(img)[0, :, 0]
    assert out[0] / 0.01 < out[1] / 0.10


def test_none_is_pure_conversion_davinci_contrasts_base():
    profile = PROFILES["sony_slog3_cine"]
    scene = np.full((16, 16, 3), 0.10, dtype=np.float32)  # dark gray
    log_img = rec709_to_profile(scene, profile)
    base_none = profile_to_rec709(log_img, profile, "None", "None")
    base_davinci = profile_to_rec709(log_img, profile,
                                     "DaVinci", "DaVinci")
    # Pure conversion round-trips; DaVinci/DaVinci darkens/contrasts
    # it toward the user's converted file (deep blacks).
    assert np.allclose(base_none, scene, atol=0.02)
    assert base_davinci.mean() < base_none.mean() - 0.02
    black_log = np.full((4, 4, 3), 95.0 / 1023.0, dtype=np.float32)
    converted = profile_to_rec709(black_log, profile,
                                   "DaVinci", "DaVinci")
    assert converted.mean() < 0.02


def test_tone_mapping_setting_validated():
    profile = PROFILES["sony_slog3_cine"]
    img = np.full((4, 4, 3), 0.3, dtype=np.float32)
    with pytest.raises(ValueError):
        profile_to_working(img, profile, "Filmic")
    with pytest.raises(ValueError):
        working_to_rec709(img, "Filmic")


def test_default_chain_is_davinci_both():
    # Step 1 (2026-12-15): default matches the user's Resolve nodes,
    # DaVinci on both CSTs, faded S-Log -> contrasted Rec.709.
    import inspect

    from colormatch.lut import generate_cube_lut
    from colormatch.nodes import base_rec709
    from colormatch.recipe import build_recipe
    for fn in (profile_to_rec709, base_rec709, build_recipe,
               generate_cube_lut):
        sig = inspect.signature(fn)
        assert sig.parameters["tone_mapping_in"].default == "DaVinci"
        assert sig.parameters["tone_mapping_out"].default == "DaVinci"
