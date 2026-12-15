"""v1.4 tests: DWG/DI working space, CST stages, grade health."""

import numpy as np
import pytest

from colormatch.analysis import analyze
from colormatch.color import (
    PROFILES,
    davinci_intermediate_decode,
    davinci_intermediate_encode,
    gamut_conversion_matrix,
    profile_to_rec709,
    profile_to_working,
    rec709_to_profile,
    rec709_to_working,
    working_to_rec709,
)
from colormatch.diagnostics import grade_health
from colormatch.pipeline import Params, apply_params_working


def test_davinci_intermediate_anchors_and_round_trip():
    # Blackmagic DWG/Intermediate spec anchors.
    assert davinci_intermediate_encode(np.array([0.18]))[0] == \
        pytest.approx(0.336043, abs=1e-4)
    assert davinci_intermediate_encode(np.array([1.0]))[0] == \
        pytest.approx(0.513837, abs=1e-4)
    assert davinci_intermediate_encode(np.array([100.0]))[0] == \
        pytest.approx(1.0, abs=1e-3)
    x = np.array([-0.05, -0.01, 0.0, 0.002, 0.18, 1.0, 10.0, 100.0])
    back = davinci_intermediate_decode(davinci_intermediate_encode(x))
    assert np.allclose(back, x, rtol=1e-3, atol=1e-5)
    # Negatives survive (linear toe), they do not clip to black.
    assert davinci_intermediate_encode(np.array([-0.01]))[0] < 0


def test_dwg_matrix_preserves_gray():
    m = gamut_conversion_matrix("Sony S-Gamut3.Cine", "DaVinci Wide Gamut")
    gray = m @ np.array([0.18, 0.18, 0.18])
    assert np.allclose(gray, [0.18, 0.18, 0.18], atol=1e-6)


def test_cst_stages_differ_and_base_is_sane():
    # A mid-gray S-Log3.Cine frame: CST In (working) is flat log-like,
    # CST In+Out base conversion lands back near the original gray.
    scene = np.full((16, 16, 3), 0.45, dtype=np.float32)
    profile = PROFILES["sony_slog3_cine"]
    log_img = rec709_to_profile(scene, profile)
    working = profile_to_working(log_img, profile, 'None')
    base = profile_to_rec709(log_img, profile, 'None', 'None')
    assert np.allclose(base, scene, atol=0.03)
    # Working values are DI-encoded: 18%-ish gray sits near 0.34, and
    # the stage image must not equal the display base conversion.
    assert not np.allclose(np.clip(working, 0, 1), base, atol=0.02)


def test_working_grade_preserves_superwhite_and_negatives():
    img = np.zeros((4, 4, 3), dtype=np.float32)
    img[:] = [0.62, 0.55, 0.50]  # bright DI values
    out = apply_params_working(img, Params(exposure_stops=1.0))
    # +1 stop in working space must not hard-clip at 1.0.
    assert out.max() > 0.62
    display = working_to_rec709(out)
    assert display.max() <= 1.0
    # Neutral working params are identity in working space.
    assert np.allclose(apply_params_working(img, Params()), img, atol=1e-5)


def test_diagnostics_flag_overexposure_and_clipping():
    ref = np.full((64, 64, 3), 0.35, dtype=np.float32)
    ref[10:40, 10:40] = [0.45, 0.33, 0.25]  # skin-ish patch
    blown = np.clip(ref * 2.6, 0, 1)        # overexposed, clipping
    diags = grade_health(analyze(ref), analyze(ref), analyze(blown))
    titles = {d.title: d.level for d in diags}
    assert titles.get("Highlights clipping") in ("warn", "bad")
    assert any(d.level in ("warn", "bad") for d in diags)
    # A healthy match produces mostly ok verdicts.
    healthy = grade_health(analyze(ref), analyze(ref), analyze(ref))
    assert all(d.level == "ok" for d in healthy)


def test_separate_skin_tint_only_moves_skin():
    img = np.tile(np.array([0.10, 0.11, 0.12], dtype=np.float32), (40, 80, 1))
    img[:, 40:] = [0.42, 0.30, 0.21]  # skin-colored half (display)
    working = rec709_to_working(img)
    params = Params(skin_tint=[0.03, 0.0, -0.03])
    on = working_to_rec709(apply_params_working(working, params, True))
    off = working_to_rec709(apply_params_working(working, params, False))
    # Skin half warms; neutral half is (nearly) untouched either way.
    assert on[20, 60, 0] > off[20, 60, 0] + 0.005
    assert np.allclose(on[20, 10], off[20, 10], atol=0.01)
