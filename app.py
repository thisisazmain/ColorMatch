"""ColorMatch v2.7 — single-page color workspace.

Left: viewer (final Rec.709 large, reference/converted strip, scopes).
Right: grade controls and the serial node list 01-10; each node row
carries its own on/off toggle, hover shows its value/explanation, and
clicking a node shows its Resolve settings directly under the list.
No tabs. The expensive grading estimation runs once per
reference/clip/settings and is cached — toggles only re-render.
Everything local; never controls Resolve.
"""

from __future__ import annotations

import copy
import html
import hashlib
import json
import time
import urllib.request
import zipfile
import io as _io_module
from pathlib import Path

import streamlit as st

from colormatch import config
from colormatch.analysis import analyze
from colormatch.color import (DEFAULT_PROFILE_KEY, PROFILES,
                              profile_to_working, working_to_rec709)
from colormatch.diagnostics import grade_health, match_confidence
from colormatch.drx import POWERGRADE_README, build_powergrade_zip
from colormatch.io import (analysis_image, downscale, downscale_float,
                           extract_video_frame, image_to_jpeg_bytes,
                           load_image_bytes, preview_image,
                           probe_video_duration)
from colormatch.lut import generate_cube_lut
from colormatch.masks import residual_grid_advice
from colormatch.nodes import NODE_DEFS, render_with_nodes
from colormatch.pipeline import (STEP_LABELS, STEP_ORDER,
                                 estimate_params_sequential, scale_params)
from colormatch.recheck import recheck_advice
from colormatch.recipe import build_recipe
from colormatch.scopes import (histogram_figure, vectorscope_figure,
                               waveform_figure)
from colormatch.viewer import FALSE_COLOR_LEGEND, VIEWER_MODES, viewer_image

STATE_DIR = Path.home() / ".colormatch"
LAST_SELECTION_FILE = STATE_DIR / "last_selection.json"
PRESETS_FILE = STATE_DIR / "presets.json"
CALIBRATION_FILE = STATE_DIR / "calibration.json"
APP_VERSION = "2.7"
CHANGELOG = [
    ("2.7", "Automatic node tree (PowerGrade ZIP), cleaner "
            "main screen, low-light-aware exposure. Download PowerGrade ZIP in "
            "Send to DaVinci, import in Gallery PowerGrade album, "
            "Apply Grade — Node 01-10 created for you."),
    ("2.6", "Faster estimation/preview, undo/redo, guided start, "
            "match-confidence warning, plain error messages."),
    ("2.5", "Editable node sliders, Versions A/B/C, skin qualifier, "
            "false color, curves, film finishing."),
    ("2.3", "Simple copy-one-by-one node instructions."),
    ("2.2", "Clean single-page UI: left viewer, right nodes."),
    ("2.0", "DaVinci-style UI, fast node toggles, Node 01-10."),
    ("1.8", "Correct S-Log to Rec.709 converter."),
]

# Muted neutral grays, thin borders, one accent. No decoration.
CSS = """
<style>
.stApp {background:#191b1e; color:#cfd3d9; font-size:14px;}
section[data-testid="stSidebar"] {display:none;}
.block-container {padding:0.6rem 1.4rem 2rem; max-width:1500px;}
h1,h2,h3,h4 {color:#e8eaed !important; font-weight:600;}
.cm-topbar {display:flex;justify-content:space-between;align-items:baseline;
 border-bottom:1px solid #33363c;padding:2px 0 8px;margin-bottom:10px;}
.cm-logo {font-size:17px;font-weight:650;color:#e8eaed;letter-spacing:.04em;}
.cm-ver {color:#8b9099;font-size:12px;letter-spacing:.06em;}
.cm-label {color:#8b9099;font-size:11px;font-weight:650;letter-spacing:.14em;
 text-transform:uppercase;margin:18px 0 8px;}
.cm-label:first-child {margin-top:0;}
.cm-viewer {border:1px solid #3a3e45;background:#101214;padding:4px;}
.cm-detail {border:1px solid #3a3e45;border-left:2px solid #c98a2d;
 background:#1e2024;padding:10px 12px;margin-top:8px;}
.cm-detail h4 {margin:0 0 4px;font-size:14px;}
.cm-muted {color:#8b9099;font-size:12px;}
.stButton>button,.stDownloadButton>button {background:#23262b;color:#cfd3d9;
 border:1px solid #3a3e45;border-radius:3px;font-size:13px;}
.stButton>button:hover,.stDownloadButton>button:hover {
 border-color:#565c66;color:#fff;}
/* Node rows: left-aligned, compact, selected = accent edge only. */
.st-key-cm_nodes .stButton>button {justify-content:flex-start;
 text-align:left;min-height:34px;padding:4px 10px;white-space:pre;
 font-variant-numeric:tabular-nums;}
.st-key-cm_nodes .stButton>button[kind="primary"] {background:#2b2620;
 border:1px solid #c98a2d;color:#f0e6d6;}
div[data-testid="stToggle"] {padding-top:6px;}
label[data-testid="stWidgetLabel"] p {font-size:12px;color:#9ba1ab;}
.cm-steps {width:100%;border-collapse:collapse;margin:6px 0 8px;}
.cm-steps td {padding:7px 10px;border-bottom:1px solid #33363c;
 font-size:16px;color:#e8eaed;font-variant-numeric:tabular-nums;}
.cm-steps td.n {color:#8b9099;width:28px;font-size:13px;}
.cm-steps td.v {text-align:right;font-weight:650;white-space:nowrap;}
.cm-loc {color:#9ba1ab;font-size:13px;margin:2px 0 4px;}
.cm-done {color:#cfd3d9;font-size:14px;margin:4px 0 2px;}
div[data-testid="stExpander"] {border:1px solid #33363c;border-radius:3px;
 background:#1c1e22;}
</style>
"""


def _read_json(path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def _write_json(path, data):
    try:
        STATE_DIR.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    except Exception:
        pass


def _hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:16]


@st.cache_data(show_spinner=False)
def cached_load_image(data: bytes, name: str):
    return load_image_bytes(data, name)


@st.cache_data(show_spinner=False)
def cached_video_duration(data: bytes, suffix: str) -> float:
    return probe_video_duration(data, suffix)


@st.cache_data(show_spinner=False)
def cached_video_frame(data: bytes, when: float, suffix: str):
    return extract_video_frame(data, when, suffix)


def _node_values(p, profile) -> dict:
    return {
        "cst_in": f"{profile.gamma} to DWG",
        "exposure": f"{p.exposure_stops:+.2f} stops",
        "white_balance": " / ".join(f"{g:.2f}" for g in p.wb_gains),
        "contrast": f"slope {p.contrast_slope:.2f}",
        "highlights_shadows": f"sh {p.shadow_offset:+.3f}  hi {p.highlight_offset:+.3f}",
        "saturation": f"x{p.saturation_factor:.2f}",
        "color_shifts": "hue curves",
        "split_toning": "shadow/highlight tint",
        "finishing": f"NR {p.finishing.get('noise_reduction', 35)}  Sharp {p.finishing.get('sharpen', 25)}",
        "cst_out": "to Rec.709 G2.4",
    }


def _select_node(key: str) -> None:
    st.session_state["cm_selected_node"] = key


def _label(text: str) -> None:
    st.markdown(f'<div class="cm-label">{text}</div>',
                unsafe_allow_html=True)


def _render_card_simple(card, heading: bool = True) -> None:
    """Simple copy-one-by-one node instructions (v2.3)."""
    if heading:
        st.markdown(f"#### {card.heading}")
    if card.skip:
        st.markdown('<div class="cm-done">Leave at default — '
                    'skip this node.</div>', unsafe_allow_html=True)
    else:
        st.markdown(
            f'<div class="cm-loc">In Resolve: '
            f'{html.escape(card.resolve_location)}</div>',
            unsafe_allow_html=True)
        rows = "".join(
            f'<tr><td class="n">{i}</td>'
            f'<td>{html.escape(label.strip())}</td>'
            f'<td class="v">{html.escape(value)}</td></tr>'
            for i, (label, value) in enumerate(card.steps, 1))
        st.markdown(f'<table class="cm-steps">{rows}</table>',
                    unsafe_allow_html=True)
    if card.plain_line:
        st.markdown(f'<div class="cm-done">Done. '
                    f'{html.escape(card.plain_line)}</div>',
                    unsafe_allow_html=True)


def _why_html(card) -> str:
    return (
        f'<div class="cm-muted">Reference: '
        f'{html.escape(card.reference_value)}'
        f'<br>Your clip: {html.escape(card.clip_value)}'
        f'<br>Difference: {html.escape(card.delta)}'
        f'<br>Detail: {html.escape(card.instruction)}'
        f'<br>Why: {html.escape(card.why)}</div>')



# ---- Phase 1 control: editable node sliders + versions A/B/C ----
# Edit values live in session state under cm_edit_* keys, initialized
# from the auto grade. Changing a slider only re-renders (cached
# estimation untouched) and the recipe is rebuilt from edited params,
# so the numbers to type in Resolve always match the preview.
NODE_EDIT_KEYS = {
    "exposure": ["cm_edit_exposure"],
    "white_balance": ["cm_edit_temperature", "cm_edit_tint"],
    "contrast": ["cm_edit_contrast", "cm_edit_pivot",
                 "cm_edit_curve_0", "cm_edit_curve_1", "cm_edit_curve_2",
                 "cm_edit_curve_3", "cm_edit_curve_4"],
    "highlights_shadows": ["cm_edit_shadows", "cm_edit_highlights"],
    "saturation": ["cm_edit_saturation"],
    "split_toning": ["cm_edit_split_intensity"],
    "finishing": ["cm_edit_nr", "cm_edit_sharpen", "cm_edit_grain",
                  "cm_edit_glow", "cm_edit_halation", "cm_edit_vignette"],
}
ALL_EDIT_KEYS = [k for keys in NODE_EDIT_KEYS.values() for k in keys]


def _edit_defaults(auto) -> dict:
    """Slider starting values = the auto grade, in Resolve units."""
    da, db = auto.wb_delta_ab
    fin = auto.finishing
    return {
        "cm_edit_exposure": round(float(auto.exposure_stops), 2),
        "cm_edit_temperature": round(float(np_clip(
            db * config.TEMP_UNITS_PER_LAB_UNIT,
            -config.MAX_TEMP_DELTA, config.MAX_TEMP_DELTA))),
        "cm_edit_tint": round(float(np_clip(
            da * config.TINT_UNITS_PER_LAB_UNIT,
            -config.MAX_TINT_DELTA, config.MAX_TINT_DELTA))),
        "cm_edit_contrast": round(float(
            auto.contrast_slope ** config.CONTRAST_EXPONENT), 3),
        "cm_edit_pivot": round(float(auto.contrast_pivot), 3),
        **{f"cm_edit_curve_{i}": round(float(v) * 100, 1)
           for i, v in enumerate(auto.curve_offsets)},
        "cm_edit_shadows": round(float(auto.shadow_offset) * 100, 1),
        "cm_edit_highlights": round(float(auto.highlight_offset) * 100, 1),
        "cm_edit_saturation": round(float(
            config.RESOLVE_SATURATION_DEFAULT
            * (1.0 + (auto.saturation_factor - 1.0)
               * config.SATURATION_EXPONENT))),
        "cm_edit_split_intensity": 100,
        "cm_edit_nr": int(fin.get("noise_reduction", 35)),
        "cm_edit_sharpen": int(fin.get("sharpen", 25)),
        "cm_edit_grain": int(fin.get("grain_amount", 25 if fin.get("grain") else 0)),
        "cm_edit_glow": int(fin.get("glow_amount", 20 if fin.get("glow") else 0)),
        "cm_edit_halation": int(fin.get("halation_amount", 0)),
        "cm_edit_vignette": int(fin.get(
            "vignette_amount", 35 if fin.get("vignette") else 0)),
    }


def np_clip(value, lo, hi):
    return max(lo, min(hi, value))


def _params_from_edits(auto):
    """Auto params with the user's node-slider edits applied."""
    p = copy.deepcopy(auto)
    e = st.session_state
    p.exposure_stops = float(e["cm_edit_exposure"])
    db = float(e["cm_edit_temperature"]) / config.TEMP_UNITS_PER_LAB_UNIT
    da = float(e["cm_edit_tint"]) / config.TINT_UNITS_PER_LAB_UNIT
    p.wb_delta_ab = [da, db]
    k = config.WB_GAIN_PER_LAB_UNIT
    p.wb_gains = [float(np_clip(1.0 + db * k, 0.55, 1.8)),
                  float(np_clip(1.0 - da * k, 0.55, 1.8)),
                  float(np_clip(1.0 - db * k, 0.55, 1.8))]
    p.contrast_slope = float(e["cm_edit_contrast"]) ** (
        1.0 / config.CONTRAST_EXPONENT)
    p.contrast_pivot = float(e["cm_edit_pivot"])
    p.curve_offsets = [float(e[f"cm_edit_curve_{i}"]) / 100.0
                       for i in range(5)]
    p.shadow_offset = float(e["cm_edit_shadows"]) / 100.0
    p.highlight_offset = float(e["cm_edit_highlights"]) / 100.0
    p.saturation_factor = 1.0 + (
        float(e["cm_edit_saturation"])
        / config.RESOLVE_SATURATION_DEFAULT - 1.0) / config.SATURATION_EXPONENT
    split = float(e["cm_edit_split_intensity"]) / 100.0
    p.split_shadow_tint = [v * split for v in auto.split_shadow_tint]
    p.split_highlight_tint = [v * split for v in auto.split_highlight_tint]
    p.skin_tint = [v * split for v in auto.skin_tint]
    p.skin_protection = float(
        st.session_state.get("cm_skin_protection", 65)) / 100.0
    p.finishing["noise_reduction"] = int(e["cm_edit_nr"])
    p.finishing["sharpen"] = int(e["cm_edit_sharpen"])
    for name in ("grain", "glow", "halation", "vignette"):
        amount = int(e[f"cm_edit_{name}"])
        p.finishing[f"{name}_amount"] = amount
        p.finishing[name] = amount > 0
    return p


def _reset_node_edits(node_key: str) -> None:
    defaults = st.session_state.get("cm_edit_defaults", {})
    for key in NODE_EDIT_KEYS.get(node_key, []):
        if key in defaults:
            st.session_state[key] = defaults[key]


def _reset_all_edits() -> None:
    defaults = st.session_state.get("cm_edit_defaults", {})
    for key, value in defaults.items():
        st.session_state[key] = value
    st.session_state["cm_global_strength"] = 100
    st.session_state["cm_skin_protection"] = 65
    st.session_state["cm_separate_skin"] = True
    for step in STEP_ORDER:
        st.session_state[f"st_{step}"] = 100
    for key, _, _ in NODE_DEFS:
        st.session_state[f"node_{key}"] = True


def _save_version(letter: str) -> None:
    snapshot = st.session_state.get("cm_current_snapshot")
    if snapshot:
        st.session_state.setdefault("cm_versions", {})[letter] = \
            copy.deepcopy(snapshot)


def _apply_snapshot(snapshot) -> None:
    if not snapshot:
        return
    for key, value in snapshot["edits"].items():
        st.session_state[key] = value
    st.session_state["cm_global_strength"] = snapshot["global_strength"]
    st.session_state["cm_skin_protection"] = snapshot["skin_protection"]
    st.session_state["cm_separate_skin"] = snapshot["separate_skin"]
    for step, value in snapshot["step_strength"].items():
        st.session_state[f"st_{step}"] = value
    for key, value in snapshot["node_enabled"].items():
        st.session_state[f"node_{key}"] = value


def _load_version(letter: str) -> None:
    _apply_snapshot(st.session_state.get("cm_versions", {}).get(letter))


def _undo() -> None:
    stack = st.session_state.get("cm_undo", [])
    current = st.session_state.get("cm_current_snapshot")
    if not stack or not current:
        return
    st.session_state.setdefault("cm_redo", []).append(
        copy.deepcopy(current))
    target = stack.pop()
    st.session_state["cm_last_snapshot"] = copy.deepcopy(target)
    _apply_snapshot(target)


def _redo() -> None:
    stack = st.session_state.get("cm_redo", [])
    current = st.session_state.get("cm_current_snapshot")
    if not stack or not current:
        return
    st.session_state.setdefault("cm_undo", []).append(
        copy.deepcopy(current))
    target = stack.pop()
    st.session_state["cm_last_snapshot"] = copy.deepcopy(target)
    _apply_snapshot(target)


def _reset_session() -> None:
    """Crash-safety reset: clear grade state, keep uploads/camera."""
    for key in list(st.session_state.keys()):
        if key.startswith(("cm_", "node_", "st_")):
            st.session_state.pop(key, None)


def _node_sliders(selected: str) -> None:
    """Editable sliders inside the selected node detail (Phase 1)."""
    if selected not in NODE_EDIT_KEYS:
        return
    _label("Adjust — preview and recipe update live")
    if selected == "exposure":
        st.slider("Exposure (stops)", -3.0, 3.0, step=0.01,
                  key="cm_edit_exposure",
                  help="Overall brightness. +1 stop = twice as bright.")
    elif selected == "white_balance":
        c1, c2 = st.columns(2)
        c1.slider("Temperature", -1200, 1200, step=5,
                  key="cm_edit_temperature")
        c2.slider("Tint", -150, 150, step=1, key="cm_edit_tint")
    elif selected == "contrast":
        c1, c2 = st.columns(2)
        c1.slider("Contrast", 0.70, 1.30, step=0.005,
                  key="cm_edit_contrast")
        c2.slider("Pivot", 0.05, 0.90, step=0.005, key="cm_edit_pivot")
        _label("Custom curve")
        cols = st.columns(5)
        for i, name in enumerate(
                ("Blacks", "Shadows", "Mids", "Highlights", "Whites")):
            cols[i].slider(name, -10.0, 10.0, step=0.5,
                           key=f"cm_edit_curve_{i}")
    elif selected == "highlights_shadows":
        c1, c2 = st.columns(2)
        c1.slider("Shadows", -15.0, 15.0, step=0.5, key="cm_edit_shadows")
        c2.slider("Highlights", -15.0, 15.0, step=0.5,
                  key="cm_edit_highlights")
    elif selected == "saturation":
        st.slider("Saturation (Resolve, default 50)", 20, 90, step=1,
                  key="cm_edit_saturation",
                  help="50 is neutral in Resolve Primaries.")
    elif selected == "split_toning":
        st.slider("Split toning intensity %", 0, 200, step=5,
                  key="cm_edit_split_intensity")
    elif selected == "finishing":
        c1, c2 = st.columns(2)
        c1.slider("Noise reduction", 0, 100, key="cm_edit_nr")
        c2.slider("Sharpen", 0, 100, key="cm_edit_sharpen")
        c1.slider("Film grain", 0, 100, key="cm_edit_grain")
        c2.slider("Glow", 0, 100, key="cm_edit_glow")
        c1.slider("Halation", 0, 100, key="cm_edit_halation")
        c2.slider("Vignette", 0, 100, key="cm_edit_vignette")
    st.button("Reset this node", key=f"reset_node_{selected}",
              on_click=_reset_node_edits, args=(selected,))


def main() -> None:
    st.set_page_config(page_title="ColorMatch", layout="wide",
                       initial_sidebar_state="collapsed")
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown(
        '<div class="cm-topbar"><div class="cm-logo">ColorMatch</div>'
        f'<div class="cm-ver">VERSION {APP_VERSION}</div></div>',
        unsafe_allow_html=True)

    last = _read_json(LAST_SELECTION_FILE, {})
    calibration = _read_json(CALIBRATION_FILE, {})

    # ---- source strip: uploads + camera, compact, one row ----
    src_ref, src_clip, src_cam = st.columns([1.1, 1.3, 1.0])
    with src_ref:
        _label("1 · Reference image")
        ref_file = st.file_uploader(
            "Reference image", type=["jpg", "jpeg", "png", "tif", "tiff",
                                     "webp"], key="ref",
            label_visibility="collapsed",
            help="Film still / screenshot whose look you want.")
    clip_img_raw, clip_id = None, ""
    with src_clip:
        _label("2 · Your clip — unedited")
        clip_kind = st.radio("Clip type", ["Still frame", "Video MP4/MOV"],
                             horizontal=True, label_visibility="collapsed")
        if clip_kind == "Still frame":
            clip_file = st.file_uploader(
                "Unedited frame", type=["jpg", "jpeg", "png", "tif",
                                        "tiff", "webp"], key="clip_still",
                label_visibility="collapsed")
            if clip_file is not None:
                clip_id = _hash(clip_file.getvalue())
                try:
                    clip_img_raw = cached_load_image(
                        clip_file.getvalue(), clip_file.name)
                except ValueError as exc:
                    st.error("That file could not be used. " + str(exc))
        else:
            video_file = st.file_uploader(
                "Unedited video", type=["mp4", "mov", "m4v"],
                key="clip_video", label_visibility="collapsed")
            if video_file is not None:
                data = video_file.getvalue()
                suffix = Path(video_file.name).suffix.lower() or ".mp4"
                try:
                    duration = cached_video_duration(data, suffix)
                    when = st.slider("Frame (seconds)", 0.0,
                                     max(duration - 0.05, 0.05),
                                     min(1.0, max(duration - 0.05, 0.05)),
                                     step=0.1)
                    clip_id = _hash(data) + f"@{round(float(when), 1)}"
                    clip_img_raw = cached_video_frame(
                        data, round(float(when), 1), suffix)
                except ValueError as exc:
                    st.error("That file could not be used. " + str(exc))
    with src_cam:
        _label("3 · Camera")
        makes = ["Sony", "Apple", "Android", "Other"]
        make = st.selectbox(
            "Make", makes,
            index=makes.index(last.get("make", "Sony"))
            if last.get("make", "Sony") in makes else 0,
            label_visibility="collapsed")
        model = st.text_input("Model", value=last.get("model", "ZV-E10"),
                              label_visibility="collapsed")
        profile_keys = list(PROFILES.keys())
        default_key = last.get("profile", DEFAULT_PROFILE_KEY)
        if default_key not in profile_keys:
            default_key = DEFAULT_PROFILE_KEY
        profile_key = st.selectbox(
            "Footage profile", profile_keys,
            index=profile_keys.index(default_key),
            format_func=lambda k: PROFILES[k].label,
            label_visibility="collapsed",
            help="Profile the clip was shot in. S-Log3 on the ZV-E10 "
                 "is S-Gamut3.Cine.")
        profile = PROFILES[profile_key]
        tm1, tm2 = st.columns(2)
        tone_mapping_in = tm1.selectbox("CST In tone mapping",
                                        ["DaVinci", "None"], index=0)
        tone_mapping_out = tm2.selectbox("CST Out tone mapping",
                                         ["DaVinci", "None"], index=0)
        _write_json(LAST_SELECTION_FILE,
                    {"make": make, "model": model, "profile": profile_key})
        with st.expander("Exclude an area (optional)"):
            use_exclude = st.toggle("Exclude a rectangle", False)
            exclude_rect = None
            if use_exclude:
                ex0 = st.slider("Left %", 0, 95, 0) / 100.0
                ex1 = st.slider("Right %", 5, 100, 100) / 100.0
                ey0 = st.slider("Top %", 0, 95, 0) / 100.0
                ey1 = st.slider("Bottom %", 5, 100, 100) / 100.0
                exclude_rect = (ex0, ey0, ex1, ey1)

    if ref_file is None or clip_img_raw is None:
        missing = []
        if ref_file is None:
            missing.append("1 · Reference image")
        if clip_img_raw is None:
            missing.append("2 · Your unedited clip")
        st.markdown(
            '<div class="cm-detail"><h4>Start here</h4>'
            '<div class="cm-done">Still needed: '
            + " and ".join(missing) + '.</div>'
            '<div class="cm-muted">Then check 3 · Camera matches how '
            'the clip was shot. What happens: your faded S-Log clip '
            'is converted to Rec.709, graded toward the reference, '
            'and you get the final image plus simple node values to '
            'copy into DaVinci Resolve. Everything stays on this '
            'Mac.</div></div>',
            unsafe_allow_html=True)
        _changelog()
        _how_to_apply()
        return
    try:
        ref_img = cached_load_image(ref_file.getvalue(), ref_file.name)
    except ValueError as exc:
        st.error("That file could not be used. " + str(exc))
        return

    # Grade controls that affect estimation live in the right panel;
    # separate_skin is read from session state so estimation can run
    # before the panel is drawn (widget below keeps the same key).
    separate_skin = st.session_state.get("cm_separate_skin", True)

    # ---- cached heavy work: estimation/analysis/conversion ----
    # Key excludes toggles/strength/NR: those only re-render.
    cache_key = (_hash(ref_file.getvalue()), clip_id, profile_key,
                 tone_mapping_in, tone_mapping_out, str(exclude_rect),
                 separate_skin)
    cache = st.session_state.setdefault("cm_cache", {})
    if cache.get("key") != cache_key:
        t0 = time.perf_counter()
        try:
            with st.spinner("Converting and measuring grade "
                            "(first time only)"):
                ref_prev = preview_image(ref_img)
                clip_raw_prev = preview_image(clip_img_raw)
                clip_working = profile_to_working(
                    clip_raw_prev, profile, tone_mapping_in)
                clip_base = working_to_rec709(clip_working,
                                              tone_mapping_out)
                ref_analysis = analyze(analysis_image(ref_prev),
                                       exclude_rect)
                clip_analysis = analyze(analysis_image(clip_base),
                                        exclude_rect)
                raw_analysis = analyze(analysis_image(clip_raw_prev),
                                       exclude_rect)
                params = estimate_params_sequential(
                    analysis_image(ref_prev), clip_working,
                    exclude_rect, separate_skin, tone_mapping_out)
        except Exception:
            st.error("Something went wrong measuring this grade. "
                     "Check the reference/clip files and camera "
                     "profile, then try again. Your uploads are "
                     "not changed.")
            st.button("Reset grade state", key="reset_after_error",
                      on_click=_reset_session)
            return
        cache.clear()
        cache.update(key=cache_key, ref_prev=ref_prev,
                     clip_raw_prev=clip_raw_prev,
                     clip_working=clip_working, clip_base=clip_base,
                     ref_analysis=ref_analysis,
                     clip_analysis=clip_analysis,
                     raw_analysis=raw_analysis, params=params,
                     estimate_seconds=time.perf_counter() - t0,
                     renders={}, scope_png={}, health={})
        st.session_state["cm_reset_edits"] = True
    ref_prev = cache["ref_prev"]
    clip_raw_prev = cache["clip_raw_prev"]
    clip_base = cache["clip_base"]
    ref_analysis, clip_analysis = cache["ref_analysis"], cache["clip_analysis"]
    raw_analysis = cache["raw_analysis"]
    edit_defaults = _edit_defaults(cache["params"])
    st.session_state["cm_edit_defaults"] = edit_defaults
    if st.session_state.pop("cm_reset_edits", False):
        for key in ALL_EDIT_KEYS:
            st.session_state.pop(key, None)
        st.session_state.pop("cm_versions", None)
        st.session_state.pop("cm_current_snapshot", None)
        st.session_state.pop("cm_undo", None)
        st.session_state.pop("cm_redo", None)
        st.session_state.pop("cm_last_snapshot", None)
    for key, value in edit_defaults.items():
        st.session_state.setdefault(key, value)
    st.session_state.setdefault("cm_global_strength", 100)
    st.session_state.setdefault("cm_skin_protection", 65)

    if raw_analysis.looks_like_log and not profile.is_log:
        st.warning("Clip looks like LOG but a non-LOG profile is selected.")
    if profile.is_log and raw_analysis.strong_rec709_evidence:
        st.warning("Clip looks already converted to Rec.709 but a LOG "
                   "profile is selected — upload the faded S-Log "
                   "original, not a converted export.")

    confidence = match_confidence(ref_analysis, clip_analysis)
    if confidence.level == "low":
        st.warning(f"{confidence.title}. {confidence.suggestion}")
    with st.expander("Match confidence"):
        st.markdown(f"**{confidence.title}.** {confidence.detail} "
                    f"{confidence.suggestion}")

    node_keys = [k for k, _, _ in NODE_DEFS]
    node_labels = {k: label for k, label, _ in NODE_DEFS}
    node_plain = {k: plain for k, _, plain in NODE_DEFS}
    selected = st.session_state.get("cm_selected_node", "exposure")
    if selected not in node_keys:
        selected = "exposure"
        st.session_state["cm_selected_node"] = selected

    viewer_col, panel_col = st.columns([1.65, 1.0], gap="large")

    # ---- right panel first (code order): controls determine render ----
    with panel_col:
        _label("Grade")
        g1, g2 = st.columns(2)
        global_strength = g1.slider(
            "Strength", 0, 100, key="cm_global_strength") / 100.0
        separate_skin = g2.toggle(
            "Separate skin", True, key="cm_separate_skin",
            help="Protect skin; match skin separately from surroundings.")
        with st.expander("Advanced / Tools"):
            st.slider("Skin protection %", 0, 95,
                      key="cm_skin_protection",
                      help="How much saturation/color shifts are held back "
                           "on skin. Check coverage with the Skin "
                           "qualifier viewer mode.")
            _label("Versions — save a look, flip to compare")
            versions = st.session_state.get("cm_versions", {})
            vcols = st.columns(3)
            for col, letter in zip(vcols, "ABC"):
                col.markdown(
                    f'<div class="cm-muted">Version {letter}'
                    f'{" · saved" if letter in versions else ""}</div>',
                    unsafe_allow_html=True)
                b1, b2 = col.columns(2)
                b1.button("Save", key=f"save_version_{letter}",
                          on_click=_save_version, args=(letter,),
                          use_container_width=True)
                b2.button("Load", key=f"load_version_{letter}",
                          on_click=_load_version, args=(letter,),
                          disabled=letter not in versions,
                          use_container_width=True)
            u1, u2, u3 = st.columns(3)
            u1.button("Undo", key="cm_undo_btn", on_click=_undo,
                      use_container_width=True,
                      help="Undo the last slider/toggle change.")
            u2.button("Redo", key="cm_redo_btn", on_click=_redo,
                      use_container_width=True)
            u3.button("Reset all", key="reset_all",
                      on_click=_reset_all_edits, use_container_width=True,
                      help="Back to the auto grade.")
            st.radio("Preview quality", ["Balanced", "Fast"],
                     horizontal=True, key="cm_preview_quality",
                     help="Fast renders a smaller preview while you "
                          "adjust. Recipe and LUT values do not change.")
            step_strength = {}
            _label("Node strength")
            if True:  # node strength, inside Advanced / Tools
                for step in STEP_ORDER:
                    step_strength[step] = st.slider(
                        STEP_LABELS[step], 0, 100, 100,
                        key=f"st_{step}") / 100.0

        params = _params_from_edits(cache["params"])
        scaled = scale_params(params, global_strength, step_strength,
                              {s: True for s in STEP_ORDER})
        values = _node_values(scaled, profile)

        fast = st.session_state.get("cm_preview_quality") == "Fast"
        if fast:
            render_raw = downscale(clip_raw_prev,
                                   config.PREVIEW_FAST_MAX_DIM)
            render_working = downscale_float(
                cache["clip_working"], config.PREVIEW_FAST_MAX_DIM)
        else:
            render_raw = clip_raw_prev
            render_working = cache["clip_working"]

        def render_cached(enabled):
            rkey = (tuple(enabled[k] for k in node_keys),
                    json.dumps(scaled.to_dict(), sort_keys=True,
                               default=str),
                    separate_skin, fast)
            renders = cache.setdefault("renders", {})
            if rkey not in renders:
                if len(renders) > 24:
                    renders.clear()
                renders[rkey] = render_with_nodes(
                    render_raw, profile, scaled, enabled, separate_skin,
                    tone_mapping_in, tone_mapping_out,
                    clip_working=render_working)
            return renders[rkey]

        _label("Nodes — click for settings, switch to bypass")
        node_enabled = {}
        with st.container(key="cm_nodes"):
            for key in node_keys:
                label = node_labels[key]
                num = label.split("—")[0].strip().replace("Node ", "")
                name = label.split("—", 1)[1].strip()
                row_btn, row_sw = st.columns([5, 1])
                row_btn.button(
                    f"{num}  {name:<22} {values[key]}",
                    key=f"pill_{key}",
                    type="primary" if key == selected else "secondary",
                    use_container_width=True,
                    help=(f"{label}. {node_plain[key]} "
                          f"Value: {values[key]}. "
                          "Click for the exact settings to type in "
                          "Resolve."),
                    on_click=_select_node, args=(key,))
                node_enabled[key] = row_sw.toggle(
                    f"{label} on/off", True, key=f"node_{key}",
                    label_visibility="collapsed",
                    help=f"{label} on/off (bypass)")

        st.session_state["cm_current_snapshot"] = {
            "edits": {k: st.session_state[k] for k in ALL_EDIT_KEYS},
            "global_strength": int(global_strength * 100),
            "skin_protection": int(
                st.session_state.get("cm_skin_protection", 65)),
            "separate_skin": bool(separate_skin),
            "step_strength": {
                step: int(step_strength[step] * 100)
                for step in STEP_ORDER},
            "node_enabled": dict(node_enabled),
        }
        snapshot_now = st.session_state["cm_current_snapshot"]
        last_snapshot = st.session_state.get("cm_last_snapshot")
        if last_snapshot is not None and snapshot_now != last_snapshot:
            undo_stack = st.session_state.setdefault("cm_undo", [])
            undo_stack.append(copy.deepcopy(last_snapshot))
            del undo_stack[:-30]
            st.session_state["cm_redo"] = []
        st.session_state["cm_last_snapshot"] = copy.deepcopy(snapshot_now)
        try:
            final_img, is_final = render_cached(node_enabled)
            predicted, _ = render_cached({k: True for k in node_keys})
        except Exception:
            st.error("The preview could not be rendered with these "
                     "settings. Undo or reset adjustments to continue.")
            st.button("Reset adjustments", key="reset_render_error",
                      on_click=_reset_all_edits)
            return
        off_labels = [node_labels[k] for k in node_keys
                      if not node_enabled[k]]

        nav1, nav2 = st.columns(2)
        sel_idx = node_keys.index(selected)
        nav1.button("← Previous node", key="prev_node",
                    disabled=sel_idx == 0, use_container_width=True,
                    on_click=_select_node,
                    args=(node_keys[max(0, sel_idx - 1)],))
        nav2.button("Next node →", key="next_node",
                    disabled=sel_idx == len(node_keys) - 1,
                    use_container_width=True, on_click=_select_node,
                    args=(node_keys[min(len(node_keys) - 1,
                                         sel_idx + 1)],))
        # Selected node detail, directly under the node list.
        mask_advice = residual_grid_advice(analysis_image(ref_prev),
                                           analysis_image(predicted))
        recipe = build_recipe(ref_analysis, clip_analysis, scaled, profile,
                              make, model, mask_advice=mask_advice,
                              calibration=calibration,
                              tone_mapping_in=tone_mapping_in,
                              tone_mapping_out=tone_mapping_out)
        st.session_state["cm_recipe"] = recipe
        card = recipe.cards[node_keys.index(selected)]
        st.markdown(
            f'<div class="cm-detail"><h4>{card.heading}</h4></div>',
            unsafe_allow_html=True)
        _node_sliders(selected)
        _render_card_simple(card, heading=False)
        with st.expander("Why these numbers?"):
            st.markdown(_why_html(card), unsafe_allow_html=True)
        idx = node_keys.index(selected)

        def upto(i, force_out):
            # Before/after are small thumbnails: render at 480px so
            # slider changes do not pay two extra full renders.
            subset = {k: (j <= i) for j, k in enumerate(node_keys)}
            if force_out:
                subset["cst_out"] = True
            rkey = ("small", tuple(subset[k] for k in node_keys),
                    json.dumps(scaled.to_dict(), sort_keys=True,
                               default=str), separate_skin)
            renders = cache.setdefault("renders", {})
            if rkey not in renders:
                renders[rkey] = render_with_nodes(
                    downscale(render_raw, 480), profile, scaled, subset,
                    separate_skin, tone_mapping_in, tone_mapping_out,
                    clip_working=downscale_float(render_working, 480))
            return renders[rkey][0]

        if selected == "cst_in":
            before, after = downscale(render_raw, 480), upto(idx, False)
        elif selected == "cst_out":
            before, after = upto(idx - 1, False), upto(idx, True)
        else:
            before, after = upto(idx - 1, True), upto(idx, True)
        bcol, acol = st.columns(2)
        bcol.image(image_to_jpeg_bytes(before), caption="Before",
                   use_container_width=True)
        acol.image(image_to_jpeg_bytes(after), caption="After",
                   use_container_width=True)

    # ---- left: viewer ----
    with viewer_col:
        if not is_final:
            final_caption = "Not final — Node 10 CST Out is off"
        elif off_labels:
            final_caption = "Checking with " + ", ".join(off_labels) + " off"
        else:
            final_caption = "Final Rec.709"
        _label(final_caption)
        viewer_mode = st.radio(
            "Viewer mode", VIEWER_MODES, horizontal=True,
            key="cm_viewer_mode", label_visibility="collapsed")
        st.markdown('<div class="cm-viewer">', unsafe_allow_html=True)
        st.image(image_to_jpeg_bytes(viewer_image(final_img, viewer_mode)),
                 use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
        if viewer_mode == "False color":
            st.markdown(f'<div class="cm-muted">{FALSE_COLOR_LEGEND}</div>',
                        unsafe_allow_html=True)
        elif viewer_mode == "Clipping":
            st.markdown(
                '<div class="cm-muted">Red = clipped highlights '
                '(detail lost) · Blue = crushed blacks.</div>',
                unsafe_allow_html=True)
        elif viewer_mode == "Skin qualifier":
            st.markdown(
                '<div class="cm-muted">Green/color area = what skin '
                'protection treats as skin. Faces should be covered; '
                'background should stay gray.</div>',
                unsafe_allow_html=True)
        s1, s2 = st.columns(2)
        s1.image(image_to_jpeg_bytes(ref_prev), caption="Reference",
                 use_container_width=True)
        s2.image(image_to_jpeg_bytes(clip_base),
                 caption="Converted Rec.709, no grade",
                 use_container_width=True)
        with st.expander("Wipe — converted / final"):
            wipe = st.slider("Wipe position", 0, 100, 50) / 100.0
            h = min(clip_base.shape[0], final_img.shape[0])
            w = min(clip_base.shape[1], final_img.shape[1])
            split = int(w * wipe)
            wipe_img = final_img[:h, :w].copy()
            wipe_img[:, :split] = clip_base[:h, :split]
            st.image(image_to_jpeg_bytes(wipe_img),
                     use_container_width=True)
        with st.expander("Scopes"):
            scope_key = json.dumps(scaled.to_dict(), sort_keys=True,
                                   default=str)
            scope_png = cache.setdefault("scope_png", {})
            s_final = downscale(predicted, 480)
            if scope_key not in scope_png:
                import io as _io
                pngs = []
                for fig in (vectorscope_figure(s_final, "Vectorscope"),
                            waveform_figure(s_final, "Waveform")):
                    buf = _io.BytesIO()
                    fig.savefig(buf, format="png", dpi=110)
                    pngs.append(buf.getvalue())
                scope_png.clear()
                scope_png[scope_key] = pngs
            sc1, sc2 = st.columns(2)
            sc1.image(scope_png[scope_key][0], use_container_width=True)
            sc2.image(scope_png[scope_key][1], use_container_width=True)
            if True:  # reference comparison, inside Scopes
                s_ref = downscale(ref_prev, 480)
                s_base = downscale(clip_base, 480)
                st.pyplot(histogram_figure({"Reference": s_ref,
                                            "Converted": s_base,
                                            "Final": s_final}))
                r1, r2 = st.columns(2)
                r1.pyplot(vectorscope_figure(s_ref, "Reference vectorscope"))
                r2.pyplot(waveform_figure(s_ref, "Reference waveform"))
                st.markdown(
                    '<div class="cm-muted">Vectorscope: rings are saturation, '
                    'R/Y/G/C/B/M boxes are color targets, dashed line is skin '
                    'tones.</div>', unsafe_allow_html=True)

    # ---- Send to DaVinci: PowerGrade first, then manual paths ----
    _label("Send to DaVinci")
    st.markdown("#### Automatic node tree — PowerGrade (recommended)")
    st.markdown(
        '<div class="cm-muted">Download the ZIP, unzip it, and keep '
        'the .drx + .dpx pair inside its folder. In Resolve: Color '
        'page &gt; Gallery &gt; PowerGrade album &gt; right-click '
        '&gt; Import &gt; select the .dpx (Options &gt; DPX if '
        'grayed out) &gt; right-click the still &gt; Apply Grade. '
        'Node 01–10 are created on your clip. Node 07 is empty and '
        'Node 09 is bypassed for manual finishing.</div>',
        unsafe_allow_html=True)
    drx_key = json.dumps(
        {"params": scaled.to_dict(), "enabled": node_enabled,
         "profile": profile_key, "calibration": calibration},
        sort_keys=True, default=str)
    if st.button("Prepare PowerGrade ZIP", key="prepare_powergrade",
                 help="Builds the .drx + .dpx pair for the current "
                      "grade, node toggles and camera profile."):
        try:
            st.session_state["cm_powergrade"] = (
                drx_key,
                build_powergrade_zip(scaled, profile, predicted,
                                     node_enabled, calibration))
        except Exception:
            st.error("PowerGrade could not be built. The LUT and "
                     "editable node paths below still work.")
    powergrade = st.session_state.get("cm_powergrade")
    if powergrade and powergrade[0] == drx_key:
        st.download_button(
            "Download PowerGrade ZIP (automatic Node 01–10)",
            powergrade[1], file_name="colormatch-grade.zip",
            mime="application/zip", key="dl_powergrade",
            type="primary")
    elif powergrade:
        st.markdown('<div class="cm-muted">Grade changed — prepare '
                    'the PowerGrade again.</div>',
                    unsafe_allow_html=True)
    send_a, send_b = st.columns(2, gap="large")
    with send_a:
        st.markdown("#### A · Fast LUT path (3 nodes)")
        lut_steps = [
            "Node 01 — Color Space Transform: " + "; ".join(
                f"{k} {v}" for k, v in recipe.cards[0].steps),
            "Node 02 — apply the downloaded .cube LUT "
            "(Color page > LUTs, or drag onto the node).",
            "Node 03 — Color Space Transform: " + "; ".join(
                f"{k} {v}" for k, v in recipe.cards[-1].steps),
            "Compare with the final still in the package; trim "
            "Exposure/Temperature on a node before the LUT if needed.",
        ]
        for i, step in enumerate(lut_steps):
            st.checkbox(f"{i + 1}. {step}", key=f"lut_step_{i}")
        if st.button("Prepare LUT + package", key="prepare_package",
                     help="Builds the .cube LUT and ZIP once for the "
                          "current grade."):
            try:
                lut_text = generate_cube_lut(
                    scaled, intensity=1.0, separate_skin=separate_skin,
                    tone_mapping_in=tone_mapping_in,
                    tone_mapping_out=tone_mapping_out)
                powergrade_zip = build_powergrade_zip(
                    scaled, profile, predicted, node_enabled,
                    calibration)
                buf = _io_module.BytesIO()
                with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
                    with zipfile.ZipFile(
                            _io_module.BytesIO(powergrade_zip)) as pz:
                        for name in pz.namelist():
                            z.writestr(name, pz.read(name))
                    z.writestr("colormatch.cube", lut_text)
                    z.writestr("recipe.md", recipe.to_markdown())
                    z.writestr("recipe.txt", recipe.to_markdown())
                    z.writestr("final_rec709.jpg",
                               image_to_jpeg_bytes(predicted, 92))
                    z.writestr("reference.jpg",
                               image_to_jpeg_bytes(ref_prev, 92))
                    z.writestr("README.txt",
                               "Automatic: colormatch-grade/ "
                               "PowerGrade — see its README.txt.\n"
                               "A Fast LUT: CST In node, LUT node, "
                               "CST Out node.\nB Editable: build "
                               "Node 01-10 from recipe.md.\n")
                st.session_state["cm_package"] = (
                    json.dumps(scaled.to_dict(), sort_keys=True,
                               default=str), lut_text, buf.getvalue())
            except Exception:
                st.error("Package could not be built. The recipe "
                         "values still work in Resolve.")
        package = st.session_state.get("cm_package")
        current_key = json.dumps(scaled.to_dict(), sort_keys=True,
                                 default=str)
        if package and package[0] == current_key:
            st.download_button("Download .cube LUT", package[1],
                               file_name="colormatch.cube",
                               mime="text/plain", key="dl_lut_fast")
            st.download_button(
                "Download package ZIP (PowerGrade + LUT + recipe + stills)",
                package[2], file_name="colormatch_package.zip",
                mime="application/zip", key="dl_package")
        elif package:
            st.markdown('<div class="cm-muted">Grade changed — '
                        'prepare the package again.</div>',
                        unsafe_allow_html=True)
    with send_b:
        st.markdown("#### B · Editable nodes path (Node 01–10)")
        done = [bool(st.session_state.get(f"done_{k}", False))
                for k in node_keys]
        st.progress(sum(done) / len(done),
                    text=f"{sum(done)} of {len(done)} nodes done")
        st.markdown(f"**Now: {card.heading}**")
        _render_card_simple(card, heading=False)
        copy_text = "\n".join(
            [card.heading, f"In Resolve: {card.resolve_location}"]
            + [f"{k}: {v}" for k, v in card.steps])
        st.code(copy_text, language=None)
        st.checkbox(f"Done — {card.heading} copied in Resolve",
                    key=f"done_{selected}")
        nb1, nb2 = st.columns(2)
        nb1.button("← Previous", key="send_prev_node",
                   disabled=sel_idx == 0, use_container_width=True,
                   on_click=_select_node,
                   args=(node_keys[max(0, sel_idx - 1)],))
        nb2.button("Next node →", key="send_next_node",
                   disabled=sel_idx == len(node_keys) - 1,
                   use_container_width=True, on_click=_select_node,
                   args=(node_keys[min(len(node_keys) - 1,
                                        sel_idx + 1)],))

    # ---- bottom: secondary, collapsed ----
    _label("Advanced / Tools")
    with st.expander("Grade health"):
        health_key = json.dumps(scaled.to_dict(), sort_keys=True,
                                default=str)
        health_cache = cache.setdefault("health", {})
        if health_key not in health_cache:
            health_cache.clear()
            health_cache[health_key] = analyze(
                analysis_image(predicted), exclude_rect)
        predicted_analysis = health_cache[health_key]
        for diag in grade_health(ref_analysis, clip_analysis,
                                 predicted_analysis):
            st.markdown(f"**{diag.level.upper()} — {diag.title}.** "
                        f"{diag.detail}")
            if diag.level != "ok":
                st.markdown(f'<div class="cm-muted">Do this: '
                            f'{diag.action}</div>',
                            unsafe_allow_html=True)
    with st.expander("Full recipe — all 10 nodes"):
        for c in recipe.cards:
            _render_card_simple(c)
            st.markdown(
                "<details><summary>Why these numbers?</summary>"
                + _why_html(c) + "</details>",
                unsafe_allow_html=True)
        _label("Node tree plan")
        for item in recipe.node_tree_plan:
            st.markdown(f"- {item}")
        if mask_advice:
            _label("Mask advice (draw by hand)")
            for item in mask_advice:
                st.markdown(f"- {item}")
    with st.expander("Export"):
        e1, e2, e3 = st.columns(3)
        e1.download_button("Recipe (Markdown)", recipe.to_markdown(),
                           file_name="colormatch_recipe.md",
                           mime="text/markdown")
        e2.download_button("Recipe (JSON)", recipe.to_json(),
                           file_name="colormatch_recipe.json",
                           mime="application/json")
        lut_intensity = e3.slider("LUT intensity", 0, 100, 100) / 100.0
        if e3.checkbox("Generate LUT (.cube, color only, "
                       "between Node 01 and 10)"):
            try:
                lut_text = generate_cube_lut(
                    scaled, intensity=lut_intensity,
                    separate_skin=separate_skin,
                    tone_mapping_in=tone_mapping_in,
                    tone_mapping_out=tone_mapping_out)
                e3.download_button("Download LUT", lut_text,
                                   file_name="colormatch.cube",
                                   mime="text/plain")
            except Exception:
                e3.error("LUT could not be generated. The recipe "
                         "values above still work in Resolve.")
        _label("Presets")
        preset_data = {"make": make, "model": model, "profile": profile_key,
                       "global_strength": global_strength,
                       "step_strength": step_strength,
                       "separate_skin": separate_skin}
        p1, p2 = st.columns(2)
        preset_name = p1.text_input("Preset name", value=f"{make} {model}")
        if p1.button("Save preset on this Mac"):
            presets = _read_json(PRESETS_FILE, {})
            presets[preset_name] = preset_data
            _write_json(PRESETS_FILE, presets)
            st.success(f"Saved preset '{preset_name}'.")
        p2.download_button("Download preset (JSON)",
                           json.dumps(preset_data, indent=2),
                           file_name="colormatch_preset.json",
                           mime="application/json")
        _label("Calibration")
        new_calibration = dict(calibration)
        for key in config.CALIBRATION_KEYS:
            new_calibration[key] = st.slider(
                f"{key} multiplier", 0.3, 2.0,
                float(calibration.get(key, 1.0)), step=0.05,
                key=f"cal_{key}")
        if st.button("Save calibration"):
            _write_json(CALIBRATION_FILE, new_calibration)
            st.success("Calibration saved.")
    with st.expander("Re-check — graded still from Resolve"):
        graded_file = st.file_uploader(
            "Graded still exported from Resolve",
            type=["jpg", "jpeg", "png", "tif", "tiff", "webp"],
            key="graded")
        if graded_file is not None:
            try:
                graded_img = cached_load_image(graded_file.getvalue(),
                                               graded_file.name)
                graded_prev = preview_image(graded_img)
                graded_analysis = analyze(analysis_image(graded_prev),
                                          exclude_rect)
                g1, g2 = st.columns(2)
                g1.image(image_to_jpeg_bytes(ref_prev), caption="Reference",
                         use_container_width=True)
                g2.image(image_to_jpeg_bytes(graded_prev),
                         caption="Your graded still",
                         use_container_width=True)
                for line in recheck_advice(ref_analysis, graded_analysis):
                    st.markdown(f"- {line}")
            except ValueError as exc:
                st.error("That file could not be used. " + str(exc))
    _changelog()
    _how_to_apply()


def _changelog() -> None:
    with st.expander(f"What's new — Version {APP_VERSION}"):
        for version, text in CHANGELOG:
            st.markdown(f"**{version}** — {text}")
        st.markdown(
            '<div class="cm-muted">Update on your Mac: stop the app '
            '(Ctrl+C in the terminal), run git pull, then ./run.sh. '
            'Nothing is checked online unless you press the button '
            'below.</div>', unsafe_allow_html=True)
        if st.button("Check for update (online, optional)",
                     key="check_update"):
            try:
                req = urllib.request.Request(
                    "https://api.github.com/repos/thisisazmain/"
                    "ColorMatch/commits/main",
                    headers={"Accept": "application/vnd.github+json"})
                with urllib.request.urlopen(req, timeout=5) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                msg = data.get("commit", {}).get("message", "")
                st.success(f"Latest on GitHub: {msg.splitlines()[0]}. "
                           "If that is newer than this version, "
                           "git pull and restart.")
            except Exception:
                st.error("Could not check online (no connection or "
                         "GitHub unavailable). The app still works "
                         "fully offline.")


def _how_to_apply() -> None:
    with st.expander("How to apply in DaVinci Resolve (free version)"):
        st.markdown("""
**Automatic (recommended):** Send to DaVinci > Prepare PowerGrade
ZIP > Download. Unzip, keep the .drx + .dpx pair inside its folder.
Resolve Color page > Gallery > PowerGrade album > right-click >
Import > select the .dpx (Options > DPX if grayed out) >
right-click the still > Apply Grade. Node 01-10 appear on your clip.

**Manual alternative:**
1. Color page. Create serial nodes in order, label them:
   `01 CST In` → `02 Exposure` → `03 White Balance` → `04 Contrast` →
   `05 Highlights / Shadows` → `06 Saturation` → `07 Color Shifts` →
   `08 Split Toning` → `09 Finishing` → `10 CST Out`.
2. Nodes 01 and 10: **Color Space Transform** effect, values from the
   node detail panel.
3. Grading nodes: type the values shown for each node.
4. Masks/power windows by hand where advised; finish skin by eye.
5. Export a graded still and use Re-check at the bottom of this page.

The PowerGrade is a strong starting point; Node 07 hue shifts and
Node 09 finishing are manual, and the final 10–15% is yours.
""")


if __name__ == "__main__":
    main()
