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
from colormatch.color import DEFAULT_PROFILE_KEY, PROFILES, profile_to_rec709
from colormatch.io import (
    analysis_image,
    extract_video_frame,
    image_to_png_bytes,
    load_image_bytes,
    preview_image,
    probe_video_duration,
)
from colormatch.lut import generate_cube_lut
from colormatch.masks import residual_grid_advice
from colormatch.pipeline import (STEP_LABELS, STEP_ORDER, apply_params,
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
    st.caption("Version 1.3 — skin-safe saturation + stronger reference match")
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
        st.caption(
            f"Resolve CST In will be: {profile.resolve_input_color_space} / "
            f"{profile.resolve_input_gamma} → DaVinci Wide Gamut / "
            "DaVinci Intermediate."
        )
        _write_json(LAST_SELECTION_FILE,
                    {"make": make, "model": model, "profile": profile_key})

        st.header("Strength")
        global_strength = st.slider("Overall strength", 0, 100, 100) / 100.0
        skin_protection = st.toggle(
            "Protect skin tones (saturation + color shifts)", True)
        step_enabled, step_strength = {}, {}
        with st.expander("Per-step controls"):
            for step in STEP_ORDER:
                step_enabled[step] = st.toggle(
                    STEP_LABELS[step], True, key=f"en_{step}")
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
            "ColorMatch will measure both, show a predicted preview, and "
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
    clip_709 = profile_to_rec709(preview_image(clip_img_raw), profile)
    ref_prev = preview_image(ref_img)
    clip_analysis = analyze(analysis_image(clip_709), exclude_rect)
    ref_analysis = analyze(analysis_image(ref_prev), exclude_rect)

    # Profile mismatch warnings (advice only, never silent changes).
    raw_analysis = analyze(analysis_image(preview_image(clip_img_raw)),
                           exclude_rect)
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
        analysis_image(ref_prev), analysis_image(clip_709), exclude_rect,
        skin_protection)
    scaled = scale_params(params, global_strength, step_strength, step_enabled)
    predicted = apply_params(clip_709, scaled, skin_protection)
    mask_advice = residual_grid_advice(
        analysis_image(ref_prev), analysis_image(predicted))

    # ------------------------------------------------------------------
    # Preview
    # ------------------------------------------------------------------
    st.header("3. Preview")
    c1, c2, c3 = st.columns(3)
    c1.image(image_to_png_bytes(ref_prev), caption="Reference",
             use_container_width=True)
    c2.image(image_to_png_bytes(clip_709),
             caption=f"Your clip ({profile.label} → Rec.709)",
             use_container_width=True)
    c3.image(image_to_png_bytes(predicted), caption="Predicted result",
             use_container_width=True)

    wipe = st.slider("Wipe: original ↔ predicted", 0, 100, 50) / 100.0
    h = min(clip_709.shape[0], predicted.shape[0])
    w = min(clip_709.shape[1], predicted.shape[1])
    split = int(w * wipe)
    wipe_img = predicted[:h, :w].copy()
    wipe_img[:, :split] = clip_709[:h, :split]
    st.image(image_to_png_bytes(wipe_img),
             caption="Wipe view (left = original, right = predicted)",
             use_container_width=True)

    with st.expander("Before / after for one step"):
        step_choice = st.selectbox(
            "Step", STEP_ORDER, format_func=lambda s: STEP_LABELS[s])
        idx = STEP_ORDER.index(step_choice)
        before = (clip_709 if idx == 0 else
                  apply_params(clip_709, scaled, skin_protection,
                               upto_step=STEP_ORDER[idx - 1]))
        after = apply_params(clip_709, scaled, skin_protection,
                             upto_step=step_choice)
        bcol, acol = st.columns(2)
        bcol.image(image_to_png_bytes(before),
                   caption=f"Before {STEP_LABELS[step_choice]}",
                   use_container_width=True)
        acol.image(image_to_png_bytes(after),
                   caption=f"After {STEP_LABELS[step_choice]}",
                   use_container_width=True)

    # ------------------------------------------------------------------
    # Scopes
    # ------------------------------------------------------------------
    st.header("4. Scopes")
    tab_hist, tab_wave, tab_vec = st.tabs(
        ["RGB histogram", "Waveform", "Vectorscope"])
    with tab_hist:
        st.pyplot(histogram_figure({
            "Reference": ref_prev, "Your clip": clip_709,
            "Predicted": predicted}))
    with tab_wave:
        wcol1, wcol2 = st.columns(2)
        wcol1.pyplot(waveform_figure(ref_prev, "Reference waveform"))
        wcol2.pyplot(waveform_figure(predicted, "Predicted waveform"))
    with tab_vec:
        vcol1, vcol2 = st.columns(2)
        vcol1.pyplot(vectorscope_figure(ref_prev, "Reference"))
        vcol2.pyplot(vectorscope_figure(predicted, "Predicted"))

    # ------------------------------------------------------------------
    # Recipe
    # ------------------------------------------------------------------
    st.header("5. Recipe — create these nodes in Resolve, in this order")
    recipe = build_recipe(
        ref_analysis, clip_analysis, scaled, profile, make, model,
        mask_advice=mask_advice, calibration=calibration,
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
        "LUT (.cube, apply after CST Out)",
        generate_cube_lut(scaled, intensity=lut_intensity),
        file_name="colormatch.cube", mime="text/plain")

    st.subheader("Presets")
    preset_data = {
        "make": make, "model": model, "profile": profile_key,
        "global_strength": global_strength,
        "step_enabled": step_enabled, "step_strength": step_strength,
        "skin_protection": skin_protection,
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
