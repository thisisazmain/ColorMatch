"""v2.7 PowerGrade (.drx/.dpx) generation tests."""
import io
import re
import struct
import zipfile

import numpy as np
import pytest

from colormatch.color import PROFILES
from colormatch.drx import (POWERGRADE_README, build_powergrade,
                            build_powergrade_zip, parse_drx_summary,
                            resolve_values)
from colormatch.pipeline import Params

IMG = np.tile(np.linspace(0, 1, 320, dtype=np.float32),
              (180, 1))[:, :, None].repeat(3, axis=2)


def warm_params():
    # The proven colormatch-test2 values.
    return Params(
        exposure_stops=0.85, wb_delta_ab=[67 / 6, 133 / 18],
        wb_gains=[1.10, 0.87, 0.91],
        contrast_slope=1.19 ** (1 / 0.42), contrast_pivot=0.35,
        shadow_offset=0.18, highlight_offset=-0.12,
        saturation_factor=1.52,
        split_shadow_tint=[0.012, -0.004, -0.008],
        split_highlight_tint=[0.03, -0.01, -0.03])


def test_structure_matches_proven_envelope():
    drx, dpx = build_powergrade(warm_params(),
                                PROFILES["sony_slog3_cine"], IMG)
    s = parse_drx_summary(drx)
    assert s["version"] == "21.2.1.0007"
    assert (s["width"], s["height"], s["bit_depth"],
            s["descriptor"], s["endianship"]) == (1920, 1080, 10, 50, 1)
    for tag in ("FieldsBlob", "GalleryPath", "Vsr", "BtThumnail",
                "ClipThumbnails", "pClipFullVer", "pTrackVer"):
        assert tag in s["tags"]
    # Adaptive (v2.8): empty Color Shifts + Finishing omitted.
    assert [n["label"] for n in s["nodes"]] == [
        "01 CST In", "02 Exposure", "03 White Balance", "04 Contrast",
        "05 Highlights Shadows", "06 Saturation",
        "07 Split Toning", "08 CST Out"]
    assert s["connections"] == 7
    assert all(n["enabled"] for n in s["nodes"])
    assert len(dpx) == 8302592
    assert dpx[:4] == b"SDPX"
    assert struct.unpack_from(">I", dpx, 4)[0] == 8192  # data offset
    assert f"{s['still_uuid']}.dpx".encode() in dpx[:136]


def test_param_mapping_matches_proven_values():
    drx, _ = build_powergrade(warm_params(),
                              PROFILES["sony_slog3_cine"], IMG)
    nodes = parse_drx_summary(drx)["nodes"]
    assert nodes[1]["controls"]["exposure_stops"] == pytest.approx(0.85)
    # v2.10.4: WB via Gain-wheel RGB, Temp/Tint zero (no stacking).
    assert nodes[2]["controls"][2248147221] == pytest.approx(0)
    assert nodes[2]["controls"][2248147222] == pytest.approx(0)
    assert nodes[2]["controls"][100663325] > 1.0  # Gain R up (warm)
    assert nodes[2]["controls"][100663326] < 1.0  # Gain G down
    assert nodes[2]["controls"][100663327] < 1.0  # Gain B down
    assert nodes[3]["controls"][2248147137] == pytest.approx(1.19)
    assert nodes[3]["controls"][2248147136] == pytest.approx(0.35)
    assert nodes[4]["controls"][2248147216] == pytest.approx(-12)
    assert nodes[4]["controls"][2248147217] == pytest.approx(18)
    assert nodes[5]["controls"][100663301] == pytest.approx(1.26)
    assert nodes[6]["controls"][100663320] == pytest.approx(0.003)
    assert nodes[6]["controls"][100663325] == pytest.approx(1.0075)
    assert nodes[0]["cst"]["inputColorSpace"] == "SGAMUT3CINE_COLORSPACE"
    assert nodes[0]["cst"]["inputGamma"] == "SONY_SLOG3_GAMMA"
    assert nodes[-1]["cst"]["outputColorSpace"] == "REC709_COLORSPACE"
    assert nodes[-1]["cst"]["outputGamma"] == "TWOPOINTFOUR_GAMMA"


def test_node_toggles_and_black_white_points():
    p = warm_params()
    p.black_offset, p.white_gain = 0.05, 1.1
    drx, _ = build_powergrade(p, PROFILES["sony_slog3_cine"], IMG,
                              node_enabled={"saturation": False,
                                            "cst_in": False})
    nodes = parse_drx_summary(drx)["nodes"]
    # CST always on in export; toggled-off Saturation omitted.
    assert nodes[0]["enabled"] is True
    assert not any("Saturation" in n["label"] for n in nodes)
    assert nodes[4]["controls"][100663320] == pytest.approx(0.0175)
    assert nodes[4]["controls"][100663325] == pytest.approx(1.05)


@pytest.mark.parametrize("key,space,gamma", [
    ("sony_slog3_cine", "SGAMUT3CINE_COLORSPACE", "SONY_SLOG3_GAMMA"),
    ("sony_slog3", "SGAMUT3_COLORSPACE", "SONY_SLOG3_GAMMA"),
    ("sony_slog2", "SGAMUT_COLORSPACE", "SONY_SLOG2_GAMMA"),
    ("iphone_normal", "REC709_COLORSPACE", "TWOPOINTFOUR_GAMMA"),
    ("android_rec709", "REC709_COLORSPACE", "TWOPOINTFOUR_GAMMA"),
    ("already_rec709", "REC709_COLORSPACE", "TWOPOINTFOUR_GAMMA"),
])
def test_profile_variants(key, space, gamma):
    drx, _ = build_powergrade(Params(), PROFILES[key], IMG)
    cst = parse_drx_summary(drx)["nodes"][0]["cst"]
    assert cst["inputColorSpace"] == space
    assert cst["inputGamma"] == gamma
    assert cst["outputColorSpace"] == "DWG_COLORSPACE"


def test_zip_folder_pair_and_readme():
    data = build_powergrade_zip(warm_params(),
                                PROFILES["sony_slog3_cine"], IMG)
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        assert z.namelist() == [
            "colormatch-grade/colormatch-grade.drx",
            "colormatch-grade/colormatch-grade.dpx",
            "colormatch-grade/README.txt"]
        readme = z.read("colormatch-grade/README.txt").decode()
        assert readme.startswith(POWERGRADE_README)
        for phrase in ("keep them together", "PowerGrade album",
                       "Options", "DPX", "Apply Grade"):
            assert phrase in readme
        summary = parse_drx_summary(
            z.read("colormatch-grade/colormatch-grade.drx"))
        assert len(summary["nodes"]) == 8  # adaptive subset


def test_resolve_values_clamped():
    p = Params(exposure_stops=99, saturation_factor=99,
                wb_delta_ab=[999, 999])
    v = resolve_values(p)
    assert v["exposure_stops"] == 4.0
    assert v["saturation"] == 2.0
    assert abs(v["temperature"]) <= 3500


def test_app_wires_powergrade_and_version():
    app = open("app.py", encoding="utf-8").read()
    assert 'APP_VERSION = "2.10.5"' in app
    assert "Download PowerGrade ZIP" in app
    assert "build_powergrade_zip" in app
    assert "PowerGrade + LUT" in app


def test_low_key_exposure_cap_and_bright_unaffected():
    from colormatch.analysis import Analysis
    from colormatch.pipeline import estimate_exposure_stops, low_key_score

    def analysis(median, p95, skin=0.14):
        a = Analysis(median_luma_gamma=median, black_point=0.0,
                     skin_fraction=0.2, skin_median_luma_gamma=skin,
                     skin_median_luma_linear=skin ** 2.4)
        a.percentiles_gamma = {"p5": 0.0, "p95": p95}
        a.percentiles_linear = {
            f"p{p}": (median * f) ** 2.4
            for p, f in ((25, 0.6), (50, 1.0), (75, 1.6),
                         (90, 2.2), (95, 2.6))}
        return a

    ref, clip = analysis(0.11, 0.31), analysis(0.05, 0.20)
    assert low_key_score(ref, clip) > 0.25
    # Skin already placed: global lift stays gentle despite dark median.
    assert estimate_exposure_stops(ref, clip) <= 0.45
    bright_ref, bright_clip = analysis(0.55, 0.9, 0.6), analysis(0.3, 0.7, 0.35)
    assert low_key_score(bright_ref, bright_clip) == 0.0
    assert estimate_exposure_stops(bright_ref, bright_clip) > 0.45


def test_declutter_advanced_collapsed():
    app = open("app.py", encoding="utf-8").read()
    assert 'st.expander("Grade tools")' in app
    assert 'st.expander("Scopes")' in app
    assert 'st.expander("Match confidence")' in app
    assert '_label("Scopes — final")' not in app
