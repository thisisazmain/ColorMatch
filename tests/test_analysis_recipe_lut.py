"""Analysis, recipe, LUT, re-check and IO tests."""

import numpy as np
import pytest

from colormatch.analysis import analyze
from colormatch.color import PROFILES, rec709_to_profile
from colormatch.io import downscale, load_image_bytes
from colormatch.lut import generate_cube_lut
from colormatch.pipeline import Params, estimate_params
from colormatch.recheck import recheck_advice
from colormatch.recipe import build_recipe
from tests.test_pipeline import synthetic_image


def test_analysis_percentiles_and_flags():
    img = synthetic_image()
    a = analyze(img)
    assert a.percentiles_gamma["p1"] <= a.median_luma_gamma
    assert a.median_luma_gamma <= a.percentiles_gamma["p99"]
    assert len(a.hue_bins) == 12
    assert 0.0 <= a.mean_saturation <= 1.0
    # Faded blacks: lift everything.
    faded = analyze(np.clip(img * 0.7 + 0.18, 0, 1))
    assert faded.faded_blacks


def test_log_image_detected():
    # A saturated, contrasty scene (the flat synthetic image legitimately
    # looks LOG-like, which is the heuristic working as intended).
    rng = np.random.default_rng(5)
    contrasty = np.clip(rng.uniform(0.0, 1.0, (128, 128, 3)), 0, 1).astype("float32")
    log_img = rec709_to_profile(synthetic_image(), PROFILES["sony_slog3_cine"])
    assert analyze(log_img).looks_like_log
    assert not analyze(contrasty).looks_like_log
    # The contrasty image is exactly what the "already Rec.709" warning
    # is for; the LOG image must not trigger it.
    assert analyze(contrasty).strong_rec709_evidence
    assert not analyze(log_img).strong_rec709_evidence


def _dark_slog_portrait():
    """Very dark scene encoded as S-Log3/S-Gamut3.Cine: mostly black
    background, one dim face, compressed highlights, low saturation."""
    h = w = 160
    scene = np.tile(np.array([0.01, 0.012, 0.015], dtype=np.float32),
                    (h, w, 1))
    scene[45:115, 95:140] = [0.30, 0.20, 0.15]
    scene[115:160, 80:155] = [0.03, 0.03, 0.035]
    return rec709_to_profile(scene, PROFILES["sony_slog3_cine"])


def test_dark_slog_frame_does_not_trigger_rec709_warning():
    """Regression: a genuine dark S-Log frame repeatedly warned "does
    not look like LOG" because its blacks were not lifted. The warning
    now requires strong positive Rec.709 evidence, which a dark,
    flat, desaturated frame does not provide."""
    log_img = _dark_slog_portrait()
    a = analyze(log_img)
    assert not a.strong_rec709_evidence
    # Even with blacks crushed (screenshot / limited-range expansion),
    # it stays ambiguous rather than "already converted".
    crushed = analyze(log_img * 0.55)
    assert not crushed.strong_rec709_evidence


def test_screenshot_black_border_is_excluded_from_analysis():
    """A frame grabbed as a screenshot carries a pure-black surround;
    it must not drag p5/median down or break LOG detection."""
    log_img = _dark_slog_portrait()
    canvas = np.zeros((200, 200, 3), dtype=np.float32)
    canvas[25:185, 20:180] = log_img
    bordered = analyze(canvas)
    plain = analyze(log_img)
    assert bordered.percentiles_gamma["p5"] == pytest.approx(
        plain.percentiles_gamma["p5"], abs=0.01)
    assert bordered.median_luma_gamma == pytest.approx(
        plain.median_luma_gamma, abs=0.01)
    assert bordered.looks_like_log
    assert not bordered.strong_rec709_evidence


def test_recipe_cards_include_cst_in_and_out():
    clip = synthetic_image()
    ref = synthetic_image(seed=9)
    params = estimate_params(analyze(ref), analyze(clip))
    recipe = build_recipe(
        analyze(ref), analyze(clip), params,
        PROFILES["sony_slog3_cine"], "Sony", "ZV-E10",
        mask_advice=["example advice"],
    )
    labels = [c.node_label for c in recipe.cards]
    assert labels[0] == "01 CST In"
    assert labels[-1] == "10 CST Out"
    assert "Sony S-Gamut3.Cine" in recipe.cards[0].instruction
    assert "DaVinci Wide Gamut" in recipe.cards[0].instruction
    assert "Rec.709" in recipe.cards[-1].instruction
    assert "Gamma 2.4" in recipe.cards[-1].instruction
    md = recipe.to_markdown()
    assert "CST In" in md and "CST Out" in md
    assert "example advice" in md
    assert recipe.to_json()


def test_recipe_slog2_uses_s_gamut():
    clip = synthetic_image()
    params = estimate_params(analyze(clip), analyze(clip))
    recipe = build_recipe(
        analyze(clip), analyze(clip), params,
        PROFILES["sony_slog2"], "Sony", "ZV-E10")
    assert "Sony S-Gamut" in recipe.cards[0].instruction
    assert "Sony S-Log2" in recipe.cards[0].instruction


def test_lut_format_and_identity():
    text = generate_cube_lut(Params(), size=33)
    lines = [ln for ln in text.splitlines() if ln and not ln.startswith(
        ("TITLE", "LUT_3D_SIZE", "DOMAIN", "#"))]
    assert "LUT_3D_SIZE 33" in text
    assert len(lines) == 33 ** 3
    first = [float(v) for v in lines[0].split()]
    last = [float(v) for v in lines[-1].split()]
    assert first == pytest.approx([0, 0, 0], abs=1e-5)
    assert last == pytest.approx([1, 1, 1], abs=1e-5)
    # Intensity 0 = identity even with strong params.
    text0 = generate_cube_lut(Params(exposure_stops=2.0), size=5, intensity=0.0)
    data = [ln for ln in text0.splitlines()
            if ln and ln[0].isdigit()]
    assert len(data) == 125
    assert [float(v) for v in data[-1].split()] == pytest.approx([1, 1, 1])


def test_recheck_advice_direction():
    ref = synthetic_image()
    darker = np.clip(ref * 0.6, 0, 1)
    advice = "\n".join(recheck_advice(analyze(ref), analyze(darker)))
    assert "too dark" in advice


def test_io_load_and_downscale_and_errors():
    from colormatch.io import image_to_png_bytes

    img = synthetic_image(size=64)
    loaded = load_image_bytes(image_to_png_bytes(img), "test.png")
    assert loaded.shape == img.shape
    small = downscale(np.zeros((100, 200, 3), dtype=np.float32), 50)
    assert max(small.shape[:2]) == 50
    with pytest.raises(ValueError):
        load_image_bytes(b"not an image", "bad.jpg")
