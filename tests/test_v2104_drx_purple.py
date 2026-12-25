"""v2.10.4: PowerGrade purple-skin fix (user Resolve screenshots).

User grade: Exposure -0.29, WB gains 0.59/1.11/1.41, Contrast
slope 1.49, Highlights/Shadows +0.063/+0.003, Saturation x0.92.
Preview teal; Resolve applied purple. Root cause: Temp/Tint from
the old Lab-delta scale (Temp -509, Tint -46) under-cooled the
grade -- red skin survived and added blue made it purple.
"""
import math

import numpy as np
import pytest

from colormatch.color import (PROFILES, davinci_intermediate_decode,
                              davinci_intermediate_encode)
from colormatch.drx import build_powergrade, parse_drx_summary, resolve_values
from colormatch.pipeline import Params

IMG = np.tile(np.linspace(0, 1, 320, dtype=np.float32),
              (180, 1))[:, :, None].repeat(3, axis=2)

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
)


def test_temp_tint_derived_from_gain_ratios():
    v = resolve_values(USER)
    # Strong cooling, not the old -509: ln(0.59/1.41)*2900 ~ -2527.
    assert v["temperature"] == pytest.approx(
        math.log(0.59 / 1.41) * 2900, abs=1)
    assert v["temperature"] < -2000
    # Tint green but not the old extreme -46.
    assert -35 < v["tint"] < -15


def test_wb_gain_wheel_direction_and_magnitude():
    v = resolve_values(USER)
    r, g, b = v["wb_gain_wheel"]
    # Teal direction: red down, green/blue up, blue most.
    assert r < 1.0 < g < b
    # v2.10.5: calibrated at scene DI level (pivot 0.35 x 0.85),
    # stronger than the v2.10.4 DI-0.45 wheel (0.878/1.024/1.080)
    # which under-delivered teal on this dark grade.
    assert r == pytest.approx(0.826, abs=0.01)
    assert g == pytest.approx(1.035, abs=0.01)
    assert b == pytest.approx(1.116, abs=0.01)


def test_drx_wb_node_gain_rgb_temp_tint_zero():
    drx, _ = build_powergrade(USER, PROFILES["sony_slog3_cine"], IMG)
    nodes = parse_drx_summary(drx)["nodes"]
    wb = [n for n in nodes if "White Balance" in n["label"]][0]
    assert wb["controls"][2248147221] == pytest.approx(0)  # Temp
    assert wb["controls"][2248147222] == pytest.approx(0)  # Tint
    assert wb["controls"][100663325] < 1.0   # Gain R down
    assert wb["controls"][100663326] > 1.0   # Gain G up
    assert wb["controls"][100663327] > wb["controls"][100663326]


def test_split_and_curve_scaled_to_preview_strength():
    v = resolve_values(USER)
    assert v["split_shadow_tint"] == pytest.approx(
        [-0.01, 0.005, 0.0075])
    assert v["split_highlight_tint"] == pytest.approx(
        [-0.0075, 0.0025, 0.00625])
    assert v["curve_offsets"] == pytest.approx(
        [0.007, 0.0035, 0.0, -0.0035, -0.007])


def test_simulated_skin_hue_teal_not_purple():
    """Skin pixel through preview WB vs DRX gain wheel (DI midtone).

    Purple = red stays highest while blue rises. Teal preview has
    red pulled down toward green/blue.
    """
    skin = np.array([0.45, 0.32, 0.22])  # converted warm skin
    preview = (skin ** 2.4 * np.array(USER.wb_gains)) ** (1 / 2.4)
    wheel = np.array(resolve_values(USER)["wb_gain_wheel"])
    # Gain wheel multiplies DI-encoded values: encode, multiply,
    # decode back to display gamma.
    di = davinci_intermediate_encode(skin ** 2.4)
    resolve = np.maximum(
        davinci_intermediate_decode(di * wheel), 0) ** (1 / 2.4)
    for out in (preview, resolve):
        assert out[0] < skin[0]              # red pulled down
        assert out[2] / out[0] > skin[2] / skin[0]  # cooler balance
    # Red/green gap closes like the preview (purple keeps it wide).
    assert resolve[0] - resolve[1] < (skin[0] - skin[1]) * 0.75


def test_other_node_values_unchanged():
    v = resolve_values(USER)
    assert v["exposure_stops"] == pytest.approx(-0.29)
    assert v["contrast"] == pytest.approx(1.49 ** 0.42)
    assert v["saturation"] == pytest.approx(0.96)
    assert v["shadows"] == pytest.approx(6.3)
    assert v["highlights"] == pytest.approx(0.3)
