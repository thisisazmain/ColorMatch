"""ColorMatch v2.2 — single-page color workspace.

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
import hashlib
import json
import time
from pathlib import Path

import streamlit as st

from colormatch import config
from colormatch.analysis import analyze
from colormatch.color import (DEFAULT_PROFILE_KEY, PROFILES,
                              profile_to_working, working_to_rec709)
from colormatch.diagnostics import grade_health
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

STATE_DIR = Path.home() / ".colormatch"
LAST_SELECTION_FILE = STATE_DIR / "last_selection.json"
PRESETS_FILE = STATE_DIR / "presets.json"
CALIBRATION_FILE = STATE_DIR / "calibration.json"

# Muted neutral grays, thin borders, one accent. No decoration.
CSS = """
<style>
.stApp {background:#191b1e; color:#cfd3d9; font-size:14px;}
section[data-testid="stSidebar"] {display:none;}
.block-container {padding:0.8rem 1.2rem 2rem; max-width:1600px;}
h1,h2,h3,h4 {color:#e8eaed !important; font-weight:600;}
.cm-topbar {display:flex;justify-content:space-between;align-items:baseline;
 border-bottom:1px solid #33363c;padding:2px 0 8px;margin-bottom:10px;}
.cm-logo {font-size:17px;font-weight:650;color:#e8eaed;letter-spacing:.04em;}
.cm-ver {color:#8b9099;font-size:12px;letter-spacing:.06em;}
.cm-label {color:#8b9099;font-size:11px;font-weight:650;letter-spacing:.14em;
 text-transform:uppercase;margin:14px 0 6px;}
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


def main() -> None:
    st.set_page_config(page_title="ColorMatch", layout="wide",
                       initial_sidebar_state="collapsed")
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown(
        '<div class="cm-topbar"><div class="cm-logo">ColorMatch</div>'
        '<div class="cm-ver">VERSION 2.2</div></div>',
        unsafe_allow_html=True)

    last = _read_json(LAST_SELECTION_FILE, {})
    calibration = _read_json(CALIBRATION_FILE, {})

    # ---- source strip: uploads + camera, compact, one row ----
    src_ref, src_clip, src_cam = st.columns([1.1, 1.3, 1.0])
    with src_ref:
        _label("Reference")
        ref_file = st.file_uploader(
            "Reference image", type=["jpg", "jpeg", "png", "tif", "tiff",
                                     "webp"], key="ref",
            label_visibility="collapsed")
    clip_img_raw, clip_id = None, ""
    with src_clip:
        _label("Your clip — unedited")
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
                    st.error(str(exc))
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
                    st.error(str(exc))
    with src_cam:
        _label("Camera")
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
            label_visibility="collapsed")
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
        st.markdown(
            '<div class="cm-muted">Upload a reference image and your '
            'unedited clip. The clip is converted S-Log to Rec.709, '
            'then graded toward the reference; the final Rec.709 image '
            'and the node recipe appear here.</div>',
            unsafe_allow_html=True)
        _how_to_apply()
        return
    try:
        ref_img = cached_load_image(ref_file.getvalue(), ref_file.name)
    except ValueError as exc:
        st.error(str(exc))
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
        with st.spinner("Converting and measuring grade (first time only)"):
            ref_prev = preview_image(ref_img)
            clip_raw_prev = preview_image(clip_img_raw)
            clip_working = profile_to_working(clip_raw_prev, profile,
                                              tone_mapping_in)
            clip_base = working_to_rec709(clip_working, tone_mapping_out)
            ref_analysis = analyze(analysis_image(ref_prev), exclude_rect)
            clip_analysis = analyze(analysis_image(clip_base), exclude_rect)
            raw_analysis = analyze(analysis_image(clip_raw_prev),
                                   exclude_rect)
            params = estimate_params_sequential(
                analysis_image(ref_prev),
                downscale_float(clip_working, config.ANALYSIS_MAX_DIM),
                exclude_rect, separate_skin, tone_mapping_out)
        cache.clear()
        cache.update(key=cache_key, ref_prev=ref_prev,
                     clip_raw_prev=clip_raw_prev, clip_working=clip_working,
                     clip_base=clip_base, ref_analysis=ref_analysis,
                     clip_analysis=clip_analysis, raw_analysis=raw_analysis,
                     params=params, estimate_seconds=time.perf_counter() - t0,
                     renders={})
    ref_prev = cache["ref_prev"]
    clip_raw_prev = cache["clip_raw_prev"]
    clip_base = cache["clip_base"]
    ref_analysis, clip_analysis = cache["ref_analysis"], cache["clip_analysis"]
    raw_analysis = cache["raw_analysis"]

    if raw_analysis.looks_like_log and not profile.is_log:
        st.warning("Clip looks like LOG but a non-LOG profile is selected.")
    if profile.is_log and raw_analysis.strong_rec709_evidence:
        st.warning("Clip looks already converted to Rec.709 but a LOG "
                   "profile is selected — upload the faded S-Log "
                   "original, not a converted export.")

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
        global_strength = g1.slider("Strength", 0, 100, 100) / 100.0
        separate_skin = g2.toggle(
            "Separate skin", True, key="cm_separate_skin",
            help="Protect skin; match skin separately from surroundings.")
        n1, n2 = st.columns(2)
        noise_reduction = n1.slider("Noise reduction (Node 09)", 0, 100, 35)
        sharpen = n2.slider("Sharpen (Node 09)", 0, 100, 25)
        step_strength = {}
        with st.expander("Node strength"):
            for step in STEP_ORDER:
                step_strength[step] = st.slider(
                    STEP_LABELS[step], 0, 100, 100,
                    key=f"st_{step}") / 100.0

        params = copy.deepcopy(cache["params"])
        params.finishing["noise_reduction"] = noise_reduction
        params.finishing["sharpen"] = sharpen
        scaled = scale_params(params, global_strength, step_strength,
                              {s: True for s in STEP_ORDER})
        values = _node_values(scaled, profile)

        def render_cached(enabled):
            rkey = (tuple(enabled[k] for k in node_keys),
                    json.dumps(scaled.to_dict(), sort_keys=True,
                               default=str),
                    separate_skin)
            renders = cache.setdefault("renders", {})
            if rkey not in renders:
                if len(renders) > 24:
                    renders.clear()
                renders[rkey] = render_with_nodes(
                    clip_raw_prev, profile, scaled, enabled, separate_skin,
                    tone_mapping_in, tone_mapping_out)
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
                    "On", True, key=f"node_{key}",
                    label_visibility="collapsed",
                    help=f"{label} on/off (bypass)")

        final_img, is_final = render_cached(node_enabled)
        predicted, _ = render_cached({k: True for k in node_keys})
        off_labels = [node_labels[k] for k in node_keys
                      if not node_enabled[k]]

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
            f'<div class="cm-detail"><h4>{node_labels[selected]}</h4>'
            f'<div class="cm-muted">{node_plain[selected]}</div></div>',
            unsafe_allow_html=True)
        st.markdown(f"**Type this in Resolve:** {card.instruction}")
        st.markdown(
            f'<div class="cm-muted">Reference: {card.reference_value}'
            f'<br>Your clip: {card.clip_value}'
            f'<br>Difference: {card.delta}'
            f'<br>Why: {card.why}</div>', unsafe_allow_html=True)
        idx = node_keys.index(selected)

        def upto(i, force_out):
            subset = {k: (j <= i) for j, k in enumerate(node_keys)}
            if force_out:
                subset["cst_out"] = True
            return render_cached(subset)[0]

        if selected == "cst_in":
            before, after = clip_raw_prev, upto(idx, False)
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
        st.markdown('<div class="cm-viewer">', unsafe_allow_html=True)
        st.image(image_to_jpeg_bytes(final_img), use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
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
        _label("Scopes — final")
        s_final = downscale(predicted, 480)
        sc1, sc2 = st.columns(2)
        sc1.pyplot(vectorscope_figure(s_final, "Vectorscope"))
        sc2.pyplot(waveform_figure(s_final, "Waveform"))
        with st.expander("Scopes — reference comparison"):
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

    # ---- bottom: secondary, collapsed ----
    with st.expander("Grade health"):
        predicted_analysis = analyze(analysis_image(predicted), exclude_rect)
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
            st.markdown(f"#### {c.node_label} — {c.title}")
            st.markdown(f"**Do this:** {c.instruction}")
            st.markdown(
                f'<div class="cm-muted">Reference: {c.reference_value} · '
                f'Your clip: {c.clip_value} · Difference: {c.delta}'
                f'<br>Why: {c.why}</div>', unsafe_allow_html=True)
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
            e3.download_button(
                "Download LUT",
                generate_cube_lut(scaled, intensity=lut_intensity,
                                  separate_skin=separate_skin,
                                  tone_mapping_in=tone_mapping_in,
                                  tone_mapping_out=tone_mapping_out),
                file_name="colormatch.cube", mime="text/plain")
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
                st.error(str(exc))
    _how_to_apply()


def _how_to_apply() -> None:
    with st.expander("How to apply in DaVinci Resolve (free version)"):
        st.markdown("""
1. Color page. Create serial nodes in order, label them:
   `01 CST In` → `02 Exposure` → `03 White Balance` → `04 Contrast` →
   `05 Highlights / Shadows` → `06 Saturation` → `07 Color Shifts` →
   `08 Split Toning` → `09 Finishing` → `10 CST Out`.
2. Nodes 01 and 10: **Color Space Transform** effect, values from the
   node detail panel.
3. Grading nodes: type the values shown for each node.
4. Masks/power windows by hand where advised; finish skin by eye.
5. Export a graded still and use Re-check at the bottom of this page.

Free Resolve cannot be controlled by an outside app; the recipe is a
strong starting point, final 10–15% is yours.
""")


if __name__ == "__main__":
    main()
