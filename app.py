"""ColorMatch — Streamlit UI (v1).

Run with ./run.sh (recommended) or: streamlit run app.py
Everything runs locally on your Mac. No network calls, no accounts,
no telemetry. ColorMatch never controls DaVinci Resolve: it measures,
previews, and gives you a node-by-node recipe to apply by hand.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import streamlit as st

from colormatch import config
from colormatch.analysis import analyze
from colormatch.color import (DEFAULT_PROFILE_KEY, PROFILES,
                              profile_to_working, working_to_rec709)
from colormatch.diagnostics import grade_health
from colormatch.io import (
    analysis_image,
    downscale_float,
    extract_video_frame,
    image_to_png_bytes,
    load_image_bytes,
    preview_image,
    probe_video_duration,
)
from colormatch.lut import generate_cube_lut
from colormatch.masks import residual_grid_advice
from colormatch.nodes import NODE_DEFS, render_with_nodes
from colormatch.pipeline import (STEP_LABELS, STEP_ORDER, apply_params,
                                 apply_params_working,
                                 estimate_params_sequential, scale_params)
from colormatch.recheck import recheck_advice
from colormatch.recipe import build_recipe
from colormatch.scopes import histogram_figure, vectorscope_figure, waveform_figure

STATE_DIR = Path.home() / ".colormatch"
LAST_SELECTION_FILE = STATE_DIR / "last_selection.json"
PRESETS_FILE = STATE_DIR / "presets.json"
CALIBRATION_FILE = STATE_DIR / "calibration.json"


def _read_json(path: Path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def _write_json(path: Path, data) -> None:
    try:
        STATE_DIR.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    except Exception:
        pass  # remembering preferences must never break the app


def _hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:16]


@st.cache_data(show_spinner=False)
def cached_load_image(data: bytes, name: str) -> np.ndarray:
    return load_image_bytes(data, name)


@st.cache_data(show_spinner=False)
def cached_video_duration(data: bytes, suffix: str) -> float:
    return probe_video_duration(data, suffix)


@st.cache_data(show_spinner=False)
def cached_video_frame(data: bytes, when: float, suffix: str) -> np.ndarray:
    return extract_video_frame(data, when, suffix)


def main() -> None:
    st.set_page_config(page_title="ColorMatch", layout="wide")
    st.title("🎨 ColorMatch")
    st.caption("Version 1.8 — S-Log to Rec.709 converter + node toggles + NR")
    st.caption(
        "Match a reference look to your clip, one DaVinci Resolve node at a "
        "time. This is a fast, explainable starting point — not an exact "
        "match. You create the nodes in Resolve by hand; ColorMatch does "
        "the measuring and tells you what to type. Everything stays on "
        "your Mac."
    )

    last = _read_json(LAST_SELECTION_FILE, {})
    calibration = _read_json(CALIBRATION_FILE, {})

    # ------------------------------------------------------------------
    # Sidebar: camera / profile selection (never fixed — asked every time,
    # with your last choice remembered as the starting point).
    # ------------------------------------------------------------------
    with st.sidebar:
        st.header("1. Your camera")
        make = st.selectbox(
            "Camera make",
            ["Sony", "Apple", "Android", "Other"],
            index=["Sony", "Apple", "Android", "Other"].index(
                last.get("make", "Sony")) if last.get("make", "Sony") in
            ["Sony", "Apple", "Android", "Other"] else 0,
        )
        model = st.text_input(
            "Camera model", value=last.get("model", "ZV-E10"),
            help="Type your exact model, e.g. ZV-E10, iPhone 15, Pixel 8.",
        )
        profile_keys = list(PROFILES.keys())
        default_key = last.get("profile", DEFAULT_PROFILE_KEY)
        if default_key not in profile_keys:
            default_key = DEFAULT_PROFILE_KEY
        profile_key = st.selectbox(
            "Footage profile (how you shot this clip)",
            profile_keys,
            index=profile_keys.index(default_key),
            format_func=lambda k: PROFILES[k].label,
            help="S-Log2 and S-Log3 are different curves — pick the one "
                 "this clip was actually shot in.",
        )
        profile = PROFILES[profile_key]
        tone_mapping_in = st.selectbox(
            "Node 00 CST In tone mapping (match Resolve)",
            ["DaVinci", "None"], index=0,
            help="Tone Mapping Method on your 00 CST In node in Resolve. "
                 "DaVinci here + DaVinci on CST Out (recommended, "
                 "matches your Resolve nodes) = contrasted converted "
                 "base with deep blacks. None = pure conversion, "
                 "brighter and flatter. Keep app and Resolve the same.")
        tone_mapping_out = st.selectbox(
            "Node 99 CST Out tone mapping (match Resolve)",
            ["DaVinci", "None"], index=0,
            help="Tone Mapping Method on your 99 CST Out node in Resolve.")
        st.caption(
            f"Node 00 in Resolve will be: {profile.resolve_input_color_space} / "
            f"{profile.resolve_input_gamma} → DaVinci Wide Gamut / "
            "DaVinci Intermediate."
        )
        _write_json(LAST_SELECTION_FILE,
                    {"make": make, "model": model, "profile": profile_key})

        st.header("Strength")
        global_strength = st.slider("Overall strength", 0, 100, 100) / 100.0
        separate_skin = st.toggle(
            "Separate skin from surroundings (protect + match skin "
            "separately)", True,
            help="Skin is protected from global saturation/hue shifts "
                 "and nudged toward the reference's skin cast, while "
                 "the surroundings follow the global grade.")
        # Node on/off toggles live next to the preview (main area),
        # like bypassing nodes in Resolve. Here: strength only.
        step_enabled = {step: True for step in STEP_ORDER}
        step_strength = {}
        st.subheader("Node 08 — Finishing")
        noise_reduction = st.slider(
            "Noise reduction", 0, 100, 35,
            help="Cleans grain/color speckle, strongest on color noise. "
                 "Dark LOG footage needs some; too much makes skin waxy.")
        sharpen = st.slider(
            "Sharpen", 0, 100, 25,
            help="Edge detail after noise reduction. Too much makes "
                 "halos and brings grain back.")
        st.caption("Preview finishing only — the recipe card tells you "
                   "the Resolve settings; the LUT does not contain "
                   "noise reduction or sharpening.")
        with st.expander("Node strength (optional)"):
            for step in STEP_ORDER:
                step_strength[step] = st.slider(
                    f"{STEP_LABELS[step]} strength", 0, 100, 100,
                    key=f"st_{step}") / 100.0

        st.header("Exclude an area (optional)")
        use_exclude = st.toggle(
            "Exclude a rectangle from analysis", False,
            help="Useful when a huge sky or wall would skew the measurements.")
        exclude_rect = None
        if use_exclude:
            ex0 = st.slider("Exclude left %", 0, 95, 0) / 100.0
            ex1 = st.slider("Exclude right %", 5, 100, 100) / 100.0
            ey0 = st.slider("Exclude top %", 0, 95, 0) / 100.0
            ey1 = st.slider("Exclude bottom %", 5, 100, 100) / 100.0
            exclude_rect = (ex0, ey0, ex1, ey1)

    # ------------------------------------------------------------------
    # Uploads
    # ------------------------------------------------------------------
    st.header("2. Reference image and your clip")
    col_ref, col_clip = st.columns(2)
    with col_ref:
        ref_file = st.file_uploader(
            "Reference image (film still, screenshot, Pinterest photo…)",
            type=["jpg", "jpeg", "png", "tif", "tiff", "webp"],
            key="ref",
        )
    with col_clip:
        clip_kind = st.radio(
            "Your clip is a…",
            ["Still frame image", "Video file (MP4/MOV)"],
            horizontal=True,
        )
        clip_img_raw = None
        if clip_kind == "Still frame image":
            clip_file = st.file_uploader(
                "Unedited frame from your clip",
                type=["jpg", "jpeg", "png", "tif", "tiff", "webp"],
                key="clip_still",
            )
            if clip_file is not None:
                try:
                    clip_img_raw = cached_load_image(
                        clip_file.getvalue(), clip_file.name)
                except ValueError as exc:
                    st.error(str(exc))
        else:
            video_file = st.file_uploader(
                "Unedited video clip", type=["mp4", "mov", "m4v"],
                key="clip_video",
            )
            if video_file is not None:
                data = video_file.getvalue()
                suffix = Path(video_file.name).suffix.lower() or ".mp4"
                try:
                    duration = cached_video_duration(data, suffix)
                    when = st.slider(
                        "Pick a frame (seconds)", 0.0,
                        max(duration - 0.05, 0.05),
                        min(1.0, max(duration - 0.05, 0.05)), step=0.1,
                    )
                    clip_img_raw = cached_video_frame(
                        data, round(float(when), 1), suffix)
                except ValueError as exc:
                    st.error(str(exc))

    if ref_file is None or clip_img_raw is None:
        st.info(
            "Upload a reference image and your unedited clip frame/video. "
            "ColorMatch will measure both, show the final Rec.709 preview, and "
            "give you a node-by-node recipe for DaVinci Resolve."
        )
        _how_to_apply()
        return

    try:
        ref_img = cached_load_image(ref_file.getvalue(), ref_file.name)
    except ValueError as exc:
        st.error(str(exc))
        return

    # Convert clip to Rec.709-like space; reference is assumed display-ready.
    # Two-stage CST model: clip -> DWG/DI working space (CST In),
    # grade there, render through CST Out model for display/analysis.
    # Reference is assumed display-ready Rec.709.
    clip_raw_prev = preview_image(clip_img_raw)
    clip_working = profile_to_working(clip_raw_prev, profile, tone_mapping_in)
    clip_base = working_to_rec709(clip_working, tone_mapping_out)  # CST In+Out
    ref_prev = preview_image(ref_img)
    clip_analysis = analyze(analysis_image(clip_base), exclude_rect)
    ref_analysis = analyze(analysis_image(ref_prev), exclude_rect)

    # Profile mismatch warnings (advice only, never silent changes).
    raw_analysis = analyze(analysis_image(clip_raw_prev), exclude_rect)
    if raw_analysis.looks_like_log and not profile.is_log:
        st.warning(
            "Your clip frame looks like LOG (flat, lifted blacks, washed "
            f"out) but you selected '{profile.label}'. If you shot S-Log2 "
            "or S-Log3, select that profile on the left — otherwise the "
            "match will be wrong."
        )
    # Only warn on strong evidence the frame is already Rec.709. A dark,
    # flat S-Log frame does not look like textbook LOG (blacks are not
    # lifted, highlights are compressed), and warning on that alone
    # false-alarmed on genuine dark LOG footage.
    if profile.is_log and raw_analysis.strong_rec709_evidence:
        st.warning(
            f"You selected a LOG profile ({profile.label}) but this frame "
            "looks already converted to Rec.709 (wide contrast, strong "
            "color, near-white highlights). If this still was already "
            "converted (e.g. exported after a CST in Resolve), select "
            "'Already converted to Rec.709' so it is not converted twice."
        )

    params = estimate_params_sequential(
        analysis_image(ref_prev),
        downscale_float(clip_working, config.ANALYSIS_MAX_DIM),
        exclude_rect, separate_skin, tone_mapping_out)
    params.finishing["noise_reduction"] = noise_reduction
    params.finishing["sharpen"] = sharpen
    scaled = scale_params(params, global_strength, step_strength, step_enabled)
    graded_working = apply_params_working(clip_working, scaled, separate_skin,
                                         tone_mapping_out=tone_mapping_out)
    predicted = working_to_rec709(graded_working, tone_mapping_out)
    # Finishing is spatial/display-side: applied after CST Out.
    if step_enabled.get("finishing", True):
        predicted = apply_params(
            predicted,
            scale_params(scaled, 1.0, {}, {"exposure": False,
                         "white_balance": False, "contrast": False,
                         "highlights_shadows": False, "saturation": False,
                         "color_shifts": False, "split_toning": False}),
            separate_skin, upto_step="finishing")
    predicted_analysis = analyze(analysis_image(predicted), exclude_rect)
    mask_advice = residual_grid_advice(
        analysis_image(ref_prev), analysis_image(predicted))

    # ------------------------------------------------------------------
    # Preview: reference | your clip in Rec.709 (no grade) | FINAL
    # Rec.709 result. Node toggles bypass nodes like in Resolve.
    # ------------------------------------------------------------------
    st.header("3. Preview — final result in Rec.709")
    st.caption(
        "The image on the right is the FINAL result in Rec.709 — "
        "that is the one you judge. The middle image is also Rec.709: "
        "your clip converted with Node 00 + Node 99 only, no grade yet "
        "(proper converted base: deep blacks, natural color — "
        "the grade nodes then add the reference look).")

    st.subheader("Nodes — turn any node off to check without it")
    st.caption(
        "Same nodes, same order as the recipe below and as you build "
        "in Resolve. Turning a node off here is like bypassing it in "
        "Resolve: the final image updates so you can see what that "
        "node was doing.")
    node_enabled = {}
    node_cols = st.columns(2)
    for i, (key, label, plain) in enumerate(NODE_DEFS):
        with node_cols[i % 2]:
            node_enabled[key] = st.toggle(label, True, key=f"node_{key}")
            st.caption(plain)
    off_labels = [label for key, label, _ in NODE_DEFS
                  if not node_enabled[key]]
    final_img, is_final = render_with_nodes(
        clip_raw_prev, profile, scaled, node_enabled, separate_skin,
        tone_mapping_in, tone_mapping_out)
    if not is_final:
        final_caption = ("Not final — Node 99 (CST Out) is OFF. This is "
                         "the flat working image, not Rec.709. Turn "
                         "Node 99 on to judge the final result.")
    elif off_labels:
        final_caption = ("Final result in Rec.709 — checking with "
                         + ", ".join(off_labels) + " OFF")
    else:
        final_caption = ("Final result in Rec.709 — this is what "
                         "you judge")
    if off_labels:
        st.info("Checking mode: " + ", ".join(off_labels)
                + " off. Turn every node back on for the full grade "
                  "the recipe describes.")

    c1, c2, c3 = st.columns(3)
    c1.image(image_to_png_bytes(ref_prev),
             caption="Reference (look you want)",
             use_container_width=True)
    c2.image(image_to_png_bytes(clip_base),
             caption="Your clip in Rec.709 — no grade yet "
                     "(Node 00 + Node 99 only)",
             use_container_width=True)
    c3.image(image_to_png_bytes(final_img), caption=final_caption,
             use_container_width=True)

    wipe = st.slider("Wipe: no grade <-> final result", 0, 100, 50) / 100.0
    h = min(clip_base.shape[0], final_img.shape[0])
    w = min(clip_base.shape[1], final_img.shape[1])
    split = int(w * wipe)
    wipe_img = final_img[:h, :w].copy()
    wipe_img[:, :split] = clip_base[:h, :split]
    st.image(image_to_png_bytes(wipe_img),
             caption="Wipe view (left = your clip in Rec.709, no grade; "
                     "right = final result)",
             use_container_width=True)

    with st.expander("Check each node (before / after one node)"):
        st.caption(
            "Pick a node to see the image just before it and just "
            "after it. If a node already looks different in Resolve, "
            "the problem is in that node's settings, not later nodes.")
        node_keys = [key for key, _, _ in NODE_DEFS]
        check_key = st.selectbox(
            "Node", node_keys,
            format_func=lambda k: dict(
                (key, label) for key, label, _ in NODE_DEFS)[k])
        idx = node_keys.index(check_key)

        def _render_upto(upto_idx, force_out):
            subset = {key: (i <= upto_idx) for i, key in
                      enumerate(node_keys)}
            if force_out:
                subset["cst_out"] = True
            img, _ = render_with_nodes(
                clip_raw_prev, profile, scaled, subset, separate_skin,
                tone_mapping_in, tone_mapping_out)
            return img

        if check_key == "cst_in":
            before_img = clip_raw_prev
            after_img = _render_upto(idx, force_out=False)
            before_cap = "Before Node 00 — your raw camera signal"
            after_cap = ("After Node 00 — grading space (flat/gray is "
                         "correct; not the final look)")
        elif check_key == "cst_out":
            before_img = _render_upto(idx - 1, force_out=False)
            after_img = _render_upto(idx, force_out=True)
            before_cap = ("Before Node 99 — flat working image "
                          "(not final)")
            after_cap = "After Node 99 — final result in Rec.709"
        else:
            before_img = _render_upto(idx - 1, force_out=True)
            after_img = _render_upto(idx, force_out=True)
            label = dict((key, lab) for key, lab, _ in NODE_DEFS)[check_key]
            before_cap = f"Before {label} (shown in Rec.709)"
            after_cap = f"After {label} (shown in Rec.709)"
        bcol, acol = st.columns(2)
        bcol.image(image_to_png_bytes(before_img), caption=before_cap,
                   use_container_width=True)
        acol.image(image_to_png_bytes(after_img), caption=after_cap,
                   use_container_width=True)

    # ------------------------------------------------------------------
    # Grade health check
    # ------------------------------------------------------------------
    st.header("Grade health check")
    st.caption(
        "Exposure / contrast / color judgment for the final grade "
        "(all nodes on), measured against the reference and your "
        "ungraded Rec.709 clip — so you can see what the grade needs, "
        "whether it looks nice.")
    icons = {"ok": "✅", "warn": "⚠️", "bad": "🛑"}
    for diag in grade_health(ref_analysis, clip_analysis,
                             predicted_analysis):
        st.write(f"{icons[diag.level]} **{diag.title}** — {diag.detail}")
        if diag.level != "ok":
            st.caption(f"Do this: {diag.action}")


    # ------------------------------------------------------------------
    # Scopes
    # ------------------------------------------------------------------
    st.header("4. Scopes")
    tab_hist, tab_wave, tab_vec = st.tabs(
        ["RGB histogram", "Waveform", "Vectorscope"])
    with tab_hist:
        st.pyplot(histogram_figure({
            "Reference": ref_prev, "No grade (Rec.709)": clip_base,
            "Final result": predicted}))
    with tab_wave:
        wcol1, wcol2 = st.columns(2)
        wcol1.pyplot(waveform_figure(ref_prev, "Reference waveform"))
        wcol2.pyplot(waveform_figure(predicted, "Final result waveform"))
    with tab_vec:
        vcol1, vcol2 = st.columns(2)
        vcol1.pyplot(vectorscope_figure(ref_prev, "Reference"))
        vcol2.pyplot(vectorscope_figure(predicted, "Final result"))

    # ------------------------------------------------------------------
    # Recipe
    # ------------------------------------------------------------------
    st.header("5. Recipe — create these nodes in Resolve, in this order")
    recipe = build_recipe(
        ref_analysis, clip_analysis, scaled, profile, make, model,
        mask_advice=mask_advice, calibration=calibration,
        tone_mapping_in=tone_mapping_in, tone_mapping_out=tone_mapping_out,
    )
    for card in recipe.cards:
        with st.expander(f"**{card.node_label}** — {card.title}",
                         expanded=card.node_label.startswith(("00", "01"))):
            st.write(f"**Reference:** {card.reference_value}")
            st.write(f"**Your clip:** {card.clip_value}")
            st.write(f"**Difference:** {card.delta}")
            st.write(f"**Do this:** {card.instruction}")
            st.caption(f"Why: {card.why}")
    st.subheader("Node tree plan")
    for item in recipe.node_tree_plan:
        st.write(f"- {item}")
    if mask_advice:
        st.subheader("Mask advice (you draw these by hand)")
        for item in mask_advice:
            st.write(f"- {item}")

    _how_to_apply()

    # ------------------------------------------------------------------
    # Exports & presets
    # ------------------------------------------------------------------
    st.header("6. Export")
    ecol1, ecol2, ecol3 = st.columns(3)
    ecol1.download_button(
        "Recipe (Markdown notes)", recipe.to_markdown(),
        file_name="colormatch_recipe.md", mime="text/markdown")
    ecol2.download_button(
        "Recipe (JSON)", recipe.to_json(),
        file_name="colormatch_recipe.json", mime="application/json")
    lut_intensity = ecol3.slider("LUT intensity", 0, 100, 100) / 100.0
    ecol3.download_button(
        "LUT (.cube, color only — no NR/sharpen; apply BETWEEN CST In and CST Out)",
        generate_cube_lut(scaled, intensity=lut_intensity,
                          separate_skin=separate_skin,
                          tone_mapping_in=tone_mapping_in,
                          tone_mapping_out=tone_mapping_out),
        file_name="colormatch.cube", mime="text/plain")

    st.subheader("Presets")
    preset_data = {
        "make": make, "model": model, "profile": profile_key,
        "global_strength": global_strength,
        "step_enabled": {k: node_enabled.get(k, True) for k in STEP_ORDER}, "step_strength": step_strength,
        "separate_skin": separate_skin,
    }
    pcol1, pcol2 = st.columns(2)
    preset_name = pcol1.text_input("Preset name", value=f"{make} {model}")
    if pcol1.button("Save preset on this Mac"):
        presets = _read_json(PRESETS_FILE, {})
        presets[preset_name] = preset_data
        _write_json(PRESETS_FILE, presets)
        st.success(f"Saved preset '{preset_name}'.")
    pcol2.download_button(
        "Download preset (JSON)", json.dumps(preset_data, indent=2),
        file_name="colormatch_preset.json", mime="application/json")
    presets = _read_json(PRESETS_FILE, {})
    if presets:
        st.caption("Saved presets on this Mac: " + ", ".join(presets.keys())
                   + ". (Loading a preset restores camera/profile/strength "
                     "choices; re-select them on the left to apply.)")

    # ------------------------------------------------------------------
    # Re-check loop
    # ------------------------------------------------------------------
    st.header("7. Re-check your grade")
    st.write(
        "After applying the recipe in Resolve, export one still of your "
        "graded clip (Gallery → right-click still → Export, or "
        "File → Export → Current Frame as Still) and upload it here. "
        "ColorMatch compares it with the reference and tells you what is "
        "still different."
    )
    graded_file = st.file_uploader(
        "My graded still exported from Resolve",
        type=["jpg", "jpeg", "png", "tif", "tiff", "webp"], key="graded")
    if graded_file is not None:
        try:
            graded_img = cached_load_image(
                graded_file.getvalue(), graded_file.name)
            graded_analysis = analyze(
                analysis_image(preview_image(graded_img)), exclude_rect)
            gcol1, gcol2 = st.columns(2)
            gcol1.image(image_to_png_bytes(ref_prev), caption="Reference",
                        use_container_width=True)
            gcol2.image(image_to_png_bytes(preview_image(graded_img)),
                        caption="Your graded still", use_container_width=True)
            for line in recheck_advice(ref_analysis, graded_analysis):
                st.write(f"- {line}")
        except ValueError as exc:
            st.error(str(exc))

    # ------------------------------------------------------------------
    # Calibration
    # ------------------------------------------------------------------
    st.header("8. Calibration (optional, makes future recipes better)")
    st.write(
        "Resolve's controls don't map 1:1 to physical units, so ColorMatch "
        "uses calibration constants (see `colormatch/config.py`). If a step "
        "consistently over- or under-shoots in Resolve compared with the "
        "preview, adjust its multiplier here. 1.0 = default. Changes are "
        "saved on this Mac only."
    )
    new_calibration = dict(calibration)
    for key in config.CALIBRATION_KEYS:
        new_calibration[key] = st.slider(
            f"{key} multiplier", 0.3, 2.0,
            float(calibration.get(key, 1.0)), step=0.05, key=f"cal_{key}")
    if st.button("Save calibration"):
        _write_json(CALIBRATION_FILE, new_calibration)
        st.success("Calibration saved. It applies to recipe numbers from "
                   "now on; re-run the match to see updated values.")


def _how_to_apply() -> None:
    with st.expander("How to apply this in DaVinci Resolve (free version)"):
        st.markdown(
            """
1. Open your clip on the **Color** page.
2. Create serial nodes in the recipe order and label each one
   (right-click node → Node Label): `00 CST In`, `01 Exposure`,
   `02 White Balance`, `03 Contrast`, `04 Highlights / Shadows`,
   `05 Saturation`, `06 Color Shifts`, `07 Split Toning`, `99 CST Out`.
3. On `00 CST In` and `99 CST Out`, add the **Color Space Transform**
   effect (Effects library) and set the values from those cards.
4. On each grading node, type in the values from its card
   (Primaries wheels/sliders, Curves for color shifts).
5. Optional: add `08 Finishing` as a **parallel** node for
   grain/glow/vignette and mix it low.
6. Add your own masks/power windows where the mask advice suggests,
   then finish by eye — especially skin tones.
7. Export a graded still and use the Re-check section above.

ColorMatch cannot create nodes for you in free Resolve (external
scripting is Studio-only), and a single reference image can never give a
perfect match — different scene, usually 8-bit compressed footage. Treat
the recipe as a strong starting point, then do your final 10–15%.
            """
        )


if __name__ == "__main__":
    main()
