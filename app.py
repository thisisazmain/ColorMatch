"""ColorMatch v2 — professional DaVinci-style Streamlit UI.

Prototype v1.8 stays untouched in ../app. v2 adds: dark color-page
layout (viewer center, node graph, scopes), tabs, node numbering
01-10, and performance caching — the expensive grading estimation
(~14s) runs once per reference/clip/settings, never on node toggles.
Everything local; never controls Resolve.
"""

from __future__ import annotations

import copy
import hashlib
import json
import time
from pathlib import Path

import numpy as np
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
from colormatch.nodegraph import node_graph_png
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

CSS = """
<style>
.stApp {background:#14161a; color:#dfe3ea;}
section[data-testid="stSidebar"] {background:#1b1e24; border-right:1px solid #333845;}
h1,h2,h3 {color:#f2f4f8 !important; letter-spacing:.02em;}
.cm-topbar {display:flex;justify-content:space-between;align-items:center;
 background:linear-gradient(180deg,#262b36,#1b1e24);border:1px solid #333845;
 border-radius:10px;padding:10px 16px;margin-bottom:12px;}
.cm-logo {font-size:24px;font-weight:800;color:#fff;}
.cm-logo span {color:#40aaff;}
.cm-ver {color:#9aa3b2;font-size:13px;}
.cm-panel {background:#1b1e24;border:1px solid #333845;border-radius:10px;
 padding:10px 14px;margin:8px 0;}
.cm-final {border:2px solid #40aaff;border-radius:10px;padding:6px;background:#101318;}
div[data-testid="stTabs"] button {font-size:16px;font-weight:600;}
.stButton>button,.stDownloadButton>button {background:#2a3040;color:#fff;
 border:1px solid #465064;border-radius:8px;}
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
        "cst_in": f"{profile.gamma} → DWG",
        "exposure": f"{p.exposure_stops:+.2f} stops",
        "white_balance": " / ".join(f"{g:.2f}" for g in p.wb_gains),
        "contrast": f"slope {p.contrast_slope:.2f}",
        "highlights_shadows": f"sh {p.shadow_offset:+.3f} hi {p.highlight_offset:+.3f}",
        "saturation": f"×{p.saturation_factor:.2f}",
        "color_shifts": "hue curves",
        "split_toning": "shadow/highlight tint",
        "finishing": f"NR {p.finishing.get('noise_reduction', 35)} · Sharp {p.finishing.get('sharpen', 25)}",
        "cst_out": "→ Rec.709 Γ2.4",
    }


def main() -> None:
    st.set_page_config(page_title="ColorMatch v2", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown(
        '<div class="cm-topbar"><div class="cm-logo">Color<span>Match</span></div>'
        '<div class="cm-ver">Version 2.0 — color page UI · converter + '
        'grading · local only</div></div>', unsafe_allow_html=True)

    last = _read_json(LAST_SELECTION_FILE, {})
    calibration = _read_json(CALIBRATION_FILE, {})

    with st.sidebar:
        st.header("Camera")
        makes = ["Sony", "Apple", "Android", "Other"]
        make = st.selectbox("Camera make", makes,
                            index=makes.index(last.get("make", "Sony"))
                            if last.get("make", "Sony") in makes else 0)
        model = st.text_input("Camera model",
                              value=last.get("model", "ZV-E10"))
        profile_keys = list(PROFILES.keys())
        default_key = last.get("profile", DEFAULT_PROFILE_KEY)
        if default_key not in profile_keys:
            default_key = DEFAULT_PROFILE_KEY
        profile_key = st.selectbox(
            "Footage profile (how you shot this clip)", profile_keys,
            index=profile_keys.index(default_key),
            format_func=lambda k: PROFILES[k].label)
        profile = PROFILES[profile_key]
        tone_mapping_in = st.selectbox(
            "Node 01 CST In tone mapping (match Resolve)",
            ["DaVinci", "None"], index=0)
        tone_mapping_out = st.selectbox(
            "Node 10 CST Out tone mapping (match Resolve)",
            ["DaVinci", "None"], index=0)
        st.caption(f"Node 01: {profile.resolve_input_color_space} / "
                   f"{profile.resolve_input_gamma} → DaVinci Wide Gamut / "
                   "DaVinci Intermediate.")
        _write_json(LAST_SELECTION_FILE,
                    {"make": make, "model": model, "profile": profile_key})

        st.header("Grade")
        global_strength = st.slider("Overall strength", 0, 100, 100) / 100.0
        separate_skin = st.toggle(
            "Separate skin from surroundings", True,
            help="Protect skin; match skin separately from surroundings.")
        st.subheader("Node 09 — Finishing")
        noise_reduction = st.slider("Noise reduction", 0, 100, 35)
        sharpen = st.slider("Sharpen", 0, 100, 25)
        step_strength = {}
        with st.expander("Node strength (optional)"):
            for step in STEP_ORDER:
                step_strength[step] = st.slider(
                    f"{STEP_LABELS[step]} strength", 0, 100, 100,
                    key=f"st_{step}") / 100.0
        st.header("Exclude an area (optional)")
        use_exclude = st.toggle("Exclude a rectangle from analysis", False)
        exclude_rect = None
        if use_exclude:
            ex0 = st.slider("Exclude left %", 0, 95, 0) / 100.0
            ex1 = st.slider("Exclude right %", 5, 100, 100) / 100.0
            ey0 = st.slider("Exclude top %", 0, 95, 0) / 100.0
            ey1 = st.slider("Exclude bottom %", 5, 100, 100) / 100.0
            exclude_rect = (ex0, ey0, ex1, ey1)

    # ---- uploads (left/center top) ----
    col_ref, col_clip = st.columns(2)
    with col_ref:
        ref_file = st.file_uploader(
            "Reference image (look you want)",
            type=["jpg", "jpeg", "png", "tif", "tiff", "webp"], key="ref")
    clip_img_raw, clip_id = None, ""
    with col_clip:
        clip_kind = st.radio("Your clip is a…",
                             ["Still frame image", "Video file (MP4/MOV)"],
                             horizontal=True)
        if clip_kind == "Still frame image":
            clip_file = st.file_uploader(
                "Unedited S-Log frame from your clip",
                type=["jpg", "jpeg", "png", "tif", "tiff", "webp"],
                key="clip_still")
            if clip_file is not None:
                clip_id = _hash(clip_file.getvalue())
                try:
                    clip_img_raw = cached_load_image(
                        clip_file.getvalue(), clip_file.name)
                except ValueError as exc:
                    st.error(str(exc))
        else:
            video_file = st.file_uploader(
                "Unedited video clip", type=["mp4", "mov", "m4v"],
                key="clip_video")
            if video_file is not None:
                data = video_file.getvalue()
                suffix = Path(video_file.name).suffix.lower() or ".mp4"
                try:
                    duration = cached_video_duration(data, suffix)
                    when = st.slider("Pick a frame (seconds)", 0.0,
                                     max(duration - 0.05, 0.05),
                                     min(1.0, max(duration - 0.05, 0.05)),
                                     step=0.1)
                    clip_id = _hash(data) + f"@{round(float(when), 1)}"
                    clip_img_raw = cached_video_frame(
                        data, round(float(when), 1), suffix)
                except ValueError as exc:
                    st.error(str(exc))

    if ref_file is None or clip_img_raw is None:
        st.info("Upload a reference image and your unedited clip. "
                "Step 1 converts S-Log → Rec.709, Step 2 grades toward "
                "the reference. Final Rec.709 preview + node recipe.")
        _how_to_apply()
        return
    try:
        ref_img = cached_load_image(ref_file.getvalue(), ref_file.name)
    except ValueError as exc:
        st.error(str(exc))
        return

    # ---- cached heavy work: estimation/analysis/conversion ----
    # Key excludes toggles/strength/NR: those only re-render.
    cache_key = (_hash(ref_file.getvalue()), clip_id, profile_key,
                 tone_mapping_in, tone_mapping_out, str(exclude_rect),
                 separate_skin)
    cache = st.session_state.setdefault("cm_cache", {})
    if cache.get("key") != cache_key:
        t0 = time.perf_counter()
        with st.spinner("Converting + measuring grade (first time only)…"):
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
    params = copy.deepcopy(cache["params"])
    params.finishing["noise_reduction"] = noise_reduction
    params.finishing["sharpen"] = sharpen
    scaled = scale_params(params, global_strength, step_strength,
                          {s: True for s in STEP_ORDER})

    if raw_analysis.looks_like_log and not profile.is_log:
        st.warning("Clip looks like LOG but a non-LOG profile is selected.")
    if profile.is_log and raw_analysis.strong_rec709_evidence:
        st.warning("Clip looks already converted to Rec.709 but a LOG "
                   "profile is selected — check you uploaded the faded "
                   "S-Log original, not a converted export.")

    tab_preview, tab_nodes, tab_scopes, tab_export, tab_recheck = st.tabs(
        ["Preview", "Nodes & Recipe", "Scopes", "Export", "Re-check"])

    # Node toggles (state shared across tabs via session keys)
    node_enabled = {key: st.session_state.get(f"node_{key}", True)
                    for key, _, _ in NODE_DEFS}

    def render_cached(enabled):
        rkey = (tuple(enabled[k] for k, _, _ in NODE_DEFS),
                json.dumps(scaled.to_dict(), sort_keys=True, default=str),
                separate_skin)
        renders = cache.setdefault("renders", {})
        if rkey not in renders:
            if len(renders) > 24:
                renders.clear()
            renders[rkey] = render_with_nodes(
                clip_raw_prev, profile, scaled, enabled, separate_skin,
                tone_mapping_in, tone_mapping_out)
        return renders[rkey]

    final_img, is_final = render_cached(node_enabled)
    predicted, _ = render_cached({k: True for k, _, _ in NODE_DEFS})
    off_labels = [label for key, label, _ in NODE_DEFS
                  if not node_enabled[key]]

    with tab_preview:
        st.caption(f"Grade measured in {cache.get('estimate_seconds', 0):.1f}s "
                   "(cached — node toggles now re-render only).")
        c1, c2, c3 = st.columns(3)
        c1.image(image_to_jpeg_bytes(ref_prev),
                 caption="Reference (look you want)",
                 use_container_width=True)
        c2.image(image_to_jpeg_bytes(clip_base),
                 caption="Converted Rec.709 — no grade (Node 01 + 10)",
                 use_container_width=True)
        with c3:
            st.markdown('<div class="cm-final">', unsafe_allow_html=True)
            st.image(image_to_jpeg_bytes(final_img),
                     caption=("FINAL Rec.709 — judge this" if is_final
                              and not off_labels else
                              "Checking: " + ", ".join(off_labels) + " OFF"
                              if is_final else
                              "Not final — Node 10 CST Out OFF"),
                     use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)
        wipe = st.slider("Wipe: converted <-> final", 0, 100, 50) / 100.0
        h = min(clip_base.shape[0], final_img.shape[0])
        w = min(clip_base.shape[1], final_img.shape[1])
        split = int(w * wipe)
        wipe_img = final_img[:h, :w].copy()
        wipe_img[:, :split] = clip_base[:h, :split]
        st.image(image_to_jpeg_bytes(wipe_img),
                 caption="Wipe (left converted, right final)",
                 use_container_width=True)
        st.subheader("Grade health check")
        predicted_analysis = analyze(analysis_image(predicted), exclude_rect)
        icons = {"ok": "✅", "warn": "⚠️", "bad": "🛑"}
        for diag in grade_health(ref_analysis, clip_analysis,
                                 predicted_analysis):
            st.write(f"{icons[diag.level]} **{diag.title}** — {diag.detail}")
            if diag.level != "ok":
                st.caption(f"Do this: {diag.action}")

    with tab_nodes:
        selected = st.selectbox(
            "Selected node", [k for k, _, _ in NODE_DEFS],
            format_func=lambda k: dict((a, b) for a, b, _ in NODE_DEFS)[k])
        st.image(node_graph_png(node_enabled, selected,
                                _node_values(scaled, profile)),
                 use_container_width=True)
        st.caption("Serial node tree, same order as Resolve. Toggle = "
                   "bypass. Final image updates in Preview tab.")
        cols = st.columns(5)
        for i, (key, label, plain) in enumerate(NODE_DEFS):
            with cols[i % 5]:
                st.toggle(label, True, key=f"node_{key}")
                st.caption(plain)
        with st.expander("Check each node (before / after)"):
            node_keys = [k for k, _, _ in NODE_DEFS]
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
            bcol.image(image_to_jpeg_bytes(before), caption="Before node",
                       use_container_width=True)
            acol.image(image_to_jpeg_bytes(after), caption="After node",
                       use_container_width=True)
        mask_advice = residual_grid_advice(analysis_image(ref_prev),
                                           analysis_image(predicted))
        recipe = build_recipe(ref_analysis, clip_analysis, scaled, profile,
                              make, model, mask_advice=mask_advice,
                              calibration=calibration,
                              tone_mapping_in=tone_mapping_in,
                              tone_mapping_out=tone_mapping_out)
        st.subheader("Recipe — create these nodes in Resolve, in order")
        for card in recipe.cards:
            with st.expander(f"**{card.node_label}** — {card.title}",
                             expanded=card.node_label.startswith(("01", "02"))):
                st.write(f"**Reference:** {card.reference_value}")
                st.write(f"**Your clip:** {card.clip_value}")
                st.write(f"**Difference:** {card.delta}")
                st.write(f"**Do this:** {card.instruction}")
                st.caption(f"Why: {card.why}")
        st.subheader("Node tree plan")
        for item in recipe.node_tree_plan:
            st.write(f"- {item}")
        if mask_advice:
            st.subheader("Mask advice (draw by hand)")
            for item in mask_advice:
                st.write(f"- {item}")
        _how_to_apply()
        st.session_state["cm_recipe"] = recipe

    with tab_scopes:
        s_ref = downscale(ref_prev, 480)
        s_base = downscale(clip_base, 480)
        s_final = downscale(predicted, 480)
        st.pyplot(histogram_figure({"Reference": s_ref,
                                    "Converted": s_base,
                                    "Final": s_final}))
        w1, w2 = st.columns(2)
        w1.pyplot(waveform_figure(s_ref, "Reference waveform"))
        w2.pyplot(waveform_figure(s_final, "Final waveform"))
        v1, v2 = st.columns(2)
        v1.pyplot(vectorscope_figure(s_ref, "Reference vectorscope"))
        v2.pyplot(vectorscope_figure(s_final, "Final vectorscope"))
        st.caption("Vectorscope: rings = saturation, R/Y/G/C/B/M boxes = "
                   "color targets, dashed line = skin tones. Skin should "
                   "sit near the dashed line.")

    with tab_export:
        recipe = st.session_state.get("cm_recipe")
        if recipe is None:
            mask_advice = residual_grid_advice(analysis_image(ref_prev),
                                               analysis_image(predicted))
            recipe = build_recipe(ref_analysis, clip_analysis, scaled,
                                  profile, make, model,
                                  mask_advice=mask_advice,
                                  calibration=calibration,
                                  tone_mapping_in=tone_mapping_in,
                                  tone_mapping_out=tone_mapping_out)
        e1, e2, e3 = st.columns(3)
        e1.download_button("Recipe (Markdown)", recipe.to_markdown(),
                           file_name="colormatch_recipe.md",
                           mime="text/markdown")
        e2.download_button("Recipe (JSON)", recipe.to_json(),
                           file_name="colormatch_recipe.json",
                           mime="application/json")
        lut_intensity = e3.slider("LUT intensity", 0, 100, 100) / 100.0
        if e3.checkbox("Generate LUT (.cube, color only, between Node 01 and 10)"):
            e3.download_button(
                "Download LUT",
                generate_cube_lut(scaled, intensity=lut_intensity,
                                  separate_skin=separate_skin,
                                  tone_mapping_in=tone_mapping_in,
                                  tone_mapping_out=tone_mapping_out),
                file_name="colormatch.cube", mime="text/plain")
        st.subheader("Presets")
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
        st.subheader("Calibration (optional)")
        new_calibration = dict(calibration)
        for key in config.CALIBRATION_KEYS:
            new_calibration[key] = st.slider(
                f"{key} multiplier", 0.3, 2.0,
                float(calibration.get(key, 1.0)), step=0.05,
                key=f"cal_{key}")
        if st.button("Save calibration"):
            _write_json(CALIBRATION_FILE, new_calibration)
            st.success("Calibration saved.")

    with tab_recheck:
        st.write("Export a graded still from Resolve and upload it. "
                 "ColorMatch compares it with the reference.")
        graded_file = st.file_uploader(
            "My graded still exported from Resolve",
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
                    st.write(f"- {line}")
            except ValueError as exc:
                st.error(str(exc))


def _how_to_apply() -> None:
    with st.expander("How to apply in DaVinci Resolve (free version)"):
        st.markdown("""
1. Color page. Create serial nodes in order, label them:
   `01 CST In` → `02 Exposure` → `03 White Balance` → `04 Contrast` →
   `05 Highlights / Shadows` → `06 Saturation` → `07 Color Shifts` →
   `08 Split Toning` → `09 Finishing` → `10 CST Out`.
2. Nodes 01 and 10: **Color Space Transform** effect, values from cards.
3. Grading nodes: type the card values (Primaries, Curves).
4. Masks/power windows by hand where advised; finish skin by eye.
5. Export a graded still → Re-check tab.

Free Resolve cannot be controlled by an outside app; the recipe is a
strong starting point, final 10–15% is yours.
""")


if __name__ == "__main__":
    main()
