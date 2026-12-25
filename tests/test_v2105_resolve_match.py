"""v2.10.5: PowerGrade Resolve-match calibration.

User v2.10.4 Resolve screenshot: full 10 nodes, purple gone,
warm brown/muted, teal/green palette missing vs the ColorMatch
still. Audit findings:
- WB Gain wheel calibrated at DI 0.45, but this dark scene's
  channels sit at DI ~0.15-0.32, so the wheel delivered ~1.16x
  blue instead of the preview's 1.41x linear gain.
- Node 07 hue curves are empty in the template (no proven
  control IDs) and skin tint/protection are qualifier effects:
  both were simply dropped from the PowerGrade.
Fix: calibrate the wheel at the scene's DI level (pivot x 0.85)
and fold hue-shift/skin direction (capped) into proven controls.
"""
import numpy as np

from colormatch.analysis import rgb_to_hsv
from colormatch.color import rec709_to_working, working_to_rec709
from colormatch.drx import build_powergrade, parse_drx_summary, resolve_values
from colormatch.color import PROFILES
from colormatch.pipeline import (Params, _curve_offset_map,
                                 _display_luma_from_working, _tone_weights,
                                 apply_params_working)
from colormatch.color import (davinci_intermediate_decode,
                              davinci_intermediate_encode)

IMG = np.tile(np.linspace(0, 1, 320, dtype=np.float32),
              (180, 1))[:, :, None].repeat(3, axis=2)

# User's exact grade values + representative teal hue shifts /
# skin tint (the parts v2.10.4 dropped entirely).
USER = Params(
    exposure_stops=-0.29,
    wb_gains=[0.59, 1.11, 1.41],
    wb_delta_ab=[-7.59, -28.28],
    contrast_slope=1.49, contrast_pivot=0.35,
    shadow_offset=0.063, highlight_offset=0.003,
    saturation_factor=0.92,
    curve_offsets=[0.02, 0.01, 0.0, -0.01, -0.02],
    split_shadow_tint=[-0.04, 0.02, 0.03],
    split_highlight_tint=[-0.03, 0.01, 0.025],
    hue_shifts=[0, -8, -5, 5, 10, 8, 5, 0, 0, 0, 0, 0],
    hue_sat_factors=[1, 0.9, 0.95, 1.05, 1.2, 1.25, 1.2, 1.1,
                     1, 1, 1, 1],
    skin_tint=[-0.02, 0.01, 0.015],
    finishing={"noise_reduction": 35, "sharpen": 25},
)

PIXELS = {
    "skin": [0.45, 0.32, 0.22],
    "skin_dark": [0.30, 0.20, 0.14],
    "teal_bg": [0.10, 0.25, 0.25],
    "dark_bg": [0.08, 0.12, 0.13],
    "neutral": [0.35, 0.35, 0.35],
    "green": [0.15, 0.35, 0.20],
}


def _drx_sim(work, values):
    """Approximate Resolve node chain from resolve_values()."""
    out = davinci_intermediate_encode(
        davinci_intermediate_decode(work.astype(np.float64))
        * 2 ** USER.exposure_stops)
    out = out * np.array(values["wb_gain_wheel"])
    out = (out - values["pivot"]) * values["contrast"] + values["pivot"]
    lum = _display_luma_from_working(out)[..., None]
    out = out + _curve_offset_map(lum, values["curve_offsets"])
    lum = _display_luma_from_working(out)[..., None]
    shadow_w, highlight_w = _tone_weights(lum)
    out = (out + USER.shadow_offset * 0.35 * shadow_w
           + USER.highlight_offset * 0.35 * highlight_w)
    lum2 = out @ np.array([0.2126, 0.7152, 0.0722])
    out = lum2[..., None] + (out - lum2[..., None]) * values["saturation"]
    lift = np.array(values["split_shadow_tint"])
    gain = 1.0 + np.array(values["split_highlight_tint"])
    out = (out + lift * (1.0 - out)) * gain
    return working_to_rec709(out.astype(np.float32))


def _v2104_values():
    v = dict(resolve_values(USER))
    v["wb_gain_wheel"] = [0.878, 1.024, 1.080]  # DI-0.45 calibration
    v["saturation"] = 0.96
    v["split_shadow_tint"] = [x * 0.25 for x in USER.split_shadow_tint]
    v["split_highlight_tint"] = [x * 0.25
                                 for x in USER.split_highlight_tint]
    return v


def test_wb_wheel_calibrated_at_scene_level_stronger_teal():
    v = resolve_values(USER)
    assert v["wb_di_ref"] == 0.35 * 0.85
    r, g, b = v["wb_gain_wheel"]
    # Stronger than v2.10.4 wheel in the teal direction.
    assert r < 0.878 and g > 1.0 and b > 1.080
    assert r < 1.0 < g < b


def test_hue_and_skin_fold_capped():
    v = resolve_values(USER)
    assert 0.03 < v["hue_fold_blue"] <= 0.05
    # Teal hue saturation lifts global saturation above 0.96 but
    # stays near neutral (no neon overshoot).
    assert 0.96 < v["saturation"] < 1.05
    # Skin tint folded into split values (more teal than split alone).
    assert v["split_highlight_tint"][2] > 0.025 * 0.25
    assert v["split_highlight_tint"][0] < -0.03 * 0.25
    # No hue/skin input -> no fold (neutral grades unchanged).
    plain = resolve_values(Params(wb_gains=[0.59, 1.11, 1.41],
                                  contrast_pivot=0.35,
                                  saturation_factor=0.92))
    assert plain["hue_fold_blue"] == 0.0
    assert plain["saturation"] == 0.96


def test_simulated_resolve_closer_to_preview_than_v2104():
    img = np.array([[PIXELS[k] for k in PIXELS]], dtype=np.float32)
    work = rec709_to_working(img)
    preview = working_to_rec709(apply_params_working(work, USER))
    new = _drx_sim(work, resolve_values(USER))
    old = _drx_sim(work, _v2104_values())
    err_new = np.abs(new - preview).mean()
    err_old = np.abs(old - preview).mean()
    assert err_new < err_old * 0.6
    # Teal/green stronger than v2.10.4: blue up on teal/green/skin.
    for i, name in enumerate(PIXELS):
        if name in ("teal_bg", "green", "skin", "neutral"):
            assert new[0, i, 2] > old[0, i, 2]
    # Skin not purple: red pulled below green, hue in teal-green
    # half, not magenta/purple (hue ~280-330).
    skin = new[0, 0]
    hue = rgb_to_hsv(skin.reshape(1, 1, 3).astype(np.float32))[0, 0, 0]
    assert skin[0] < skin[1]
    assert 90 < hue < 210


def test_drx_carries_folded_values():
    drx, _ = build_powergrade(USER, PROFILES["sony_slog3_cine"], IMG)
    nodes = parse_drx_summary(drx)["nodes"]
    wb = [n for n in nodes if "White Balance" in n["label"]][0]
    v = resolve_values(USER)
    assert wb["controls"][100663325] == np.float32(v["wb_gain_wheel"][0])
    assert wb["controls"][100663327] > 1.10  # blue wheel, was 1.080
    sat = [n for n in nodes if "Saturation" in n["label"]][0]
    assert sat["controls"][100663301] > 0.96


def test_version_2105():
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    assert 'APP_VERSION = "2.10.5"' in (root / "desktop_server.py").read_text()
    assert "## 2.10.5" in (root / "CHANGELOG.md").read_text()
