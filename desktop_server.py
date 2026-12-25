"""ColorMatch desktop backend (v2.10.5).

Lightweight localhost-only HTTP server for the Mac app's custom
single-window frontend (desktop/index.html). It reuses the existing
colormatch engine unchanged (same grade math, nodes, recipe, LUT and
PowerGrade builders as the Streamlit app). The Streamlit app.py +
run.sh remain the emergency web fallback and are not touched here.

Session state lives in memory only (no autosave). Exports save
straight to ~/Downloads (WKWebView has no download delegate), one
click, idempotent on repeated clicks for the same grade.
"""

from __future__ import annotations

import argparse
import base64
import copy
import hashlib
import io as _io
import json
import os
import secrets
import subprocess
import sys
import threading
import time
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from colormatch import config  # noqa: E402
from colormatch.analysis import analyze  # noqa: E402
from colormatch.color import (DEFAULT_PROFILE_KEY, PROFILES,  # noqa: E402
                              profile_to_working, working_to_rec709)
from colormatch.diagnostics import grade_health, match_confidence  # noqa: E402
from colormatch.drx import build_powergrade_zip, build_selftest_zip  # noqa: E402
from colormatch.io import (analysis_image, downscale, downscale_float,  # noqa: E402
                           extract_video_frame, image_to_jpeg_bytes,
                           load_image_bytes, preview_image,
                           probe_video_duration)
from colormatch.lut import generate_cube_lut  # noqa: E402
from colormatch.masks import residual_grid_advice  # noqa: E402
from colormatch.nodes import (NODE_DEFS, display_node_keys,  # noqa: E402
                              meaningful_node_keys, node_display_name,
                              render_with_nodes)
from colormatch.pipeline import (STEP_LABELS, STEP_ORDER,  # noqa: E402
                                estimate_params_sequential, scale_params)
from colormatch.reference import apply_crop, detect_border_crop, quality_note  # noqa: E402
from colormatch.recipe import build_recipe  # noqa: E402
from colormatch.viewer import viewer_image  # noqa: E402

APP_VERSION = "2.10.5"
STATE_DIR = Path.home() / ".colormatch"
NODE_KEYS = [k for k, _, _ in NODE_DEFS]
NODE_PLAIN = {k: plain for k, _, plain in NODE_DEFS}
MAX_BODY = 300 * 1024 * 1024  # video uploads as base64 JSON


def _clip(value, lo, hi):
    return max(lo, min(hi, value))


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _data_url(jpeg: bytes) -> str:
    return "data:image/jpeg;base64," + _b64(jpeg)


def _decode(payload: dict) -> bytes:
    raw = payload.get("data_b64") or ""
    if "," in raw[:64]:  # tolerate data: URLs
        raw = raw.split(",", 1)[1]
    return base64.b64decode(raw)


def _read_json(path: Path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def download_dir() -> Path:
    override = os.environ.get("COLORMATCH_DOWNLOAD_DIR")
    return Path(override) if override else Path.home() / "Downloads"


def unique_path(directory: Path, filename: str) -> Path:
    candidate = directory / filename
    if not candidate.exists():
        return candidate
    stem, suffix = Path(filename).stem, Path(filename).suffix
    for i in range(1, 1000):
        candidate = directory / f"{stem} ({i}){suffix}"
        if not candidate.exists():
            return candidate
    return directory / f"{stem}-{int(time.time())}{suffix}"


# --- edit model: same Resolve-unit sliders as app.py -----------------------
def edit_defaults(auto) -> dict:
    da, db = auto.wb_delta_ab
    fin = auto.finishing
    return {
        "exposure": round(float(auto.exposure_stops), 2),
        "temperature": round(float(_clip(
            db * config.TEMP_UNITS_PER_LAB_UNIT,
            -config.MAX_TEMP_DELTA, config.MAX_TEMP_DELTA))),
        "tint": round(float(_clip(
            da * config.TINT_UNITS_PER_LAB_UNIT,
            -config.MAX_TINT_DELTA, config.MAX_TINT_DELTA))),
        "contrast": round(float(
            auto.contrast_slope ** config.CONTRAST_EXPONENT), 3),
        "pivot": round(float(auto.contrast_pivot), 3),
        **{f"curve_{i}": round(float(v) * 100, 1)
           for i, v in enumerate(auto.curve_offsets)},
        "shadows": round(float(auto.shadow_offset) * 100, 1),
        "highlights": round(float(auto.highlight_offset) * 100, 1),
        "saturation": round(float(
            config.RESOLVE_SATURATION_DEFAULT
            * (1.0 + (auto.saturation_factor - 1.0)
               * config.SATURATION_EXPONENT))),
        "split_intensity": 100,
        "nr": int(fin.get("noise_reduction", 35)),
        "sharpen": int(fin.get("sharpen", 25)),
        "grain": int(fin.get("grain_amount", 25 if fin.get("grain") else 0)),
        "glow": int(fin.get("glow_amount", 20 if fin.get("glow") else 0)),
        "halation": int(fin.get("halation_amount", 0)),
        "vignette": int(fin.get(
            "vignette_amount", 35 if fin.get("vignette") else 0)),
    }


def params_from_edits(auto, edits: dict, skin_protection: float = 0.65):
    p = copy.deepcopy(auto)
    e = {**edit_defaults(auto), **(edits or {})}
    p.exposure_stops = float(e["exposure"])
    db = float(e["temperature"]) / config.TEMP_UNITS_PER_LAB_UNIT
    da = float(e["tint"]) / config.TINT_UNITS_PER_LAB_UNIT
    p.wb_delta_ab = [da, db]
    k = config.WB_GAIN_PER_LAB_UNIT
    p.wb_gains = [float(_clip(1.0 + db * k, 0.55, 1.8)),
                  float(_clip(1.0 - da * k, 0.55, 1.8)),
                  float(_clip(1.0 - db * k, 0.55, 1.8))]
    p.contrast_slope = float(e["contrast"]) ** (1.0 / config.CONTRAST_EXPONENT)
    p.contrast_pivot = float(e["pivot"])
    p.curve_offsets = [float(e[f"curve_{i}"]) / 100.0 for i in range(5)]
    p.shadow_offset = float(e["shadows"]) / 100.0
    p.highlight_offset = float(e["highlights"]) / 100.0
    p.saturation_factor = 1.0 + (
        float(e["saturation"]) / config.RESOLVE_SATURATION_DEFAULT - 1.0
    ) / config.SATURATION_EXPONENT
    split = float(e["split_intensity"]) / 100.0
    p.split_shadow_tint = [v * split for v in auto.split_shadow_tint]
    p.split_highlight_tint = [v * split for v in auto.split_highlight_tint]
    p.skin_tint = [v * split for v in auto.skin_tint]
    p.skin_protection = float(skin_protection)
    p.finishing["noise_reduction"] = int(e["nr"])
    p.finishing["sharpen"] = int(e["sharpen"])
    for name in ("grain", "glow", "halation", "vignette"):
        amount = int(e[name])
        p.finishing[f"{name}_amount"] = amount
        p.finishing[name] = amount > 0
    return p


def node_values(p, profile) -> dict:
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


class Session:
    """One grade session, memory only."""

    def __init__(self):
        self.lock = threading.RLock()
        self.ready = False
        self.ref_name = self.clip_name = ""
        self.ref_bytes = self.clip_bytes = None  # for change-one-side
        self.clip_kind = "still"
        self.frame_time = 1.0
        self.settings = {}
        self.profile = PROFILES[DEFAULT_PROFILE_KEY]
        self.ref_prev = self.clip_raw_prev = None
        self.clip_working = self.clip_base = None
        self.ref_analysis = self.clip_analysis = self.raw_analysis = None
        self.auto_params = None
        self.warnings: list[str] = []
        self.confidence = None
        self.crop_note = ""
        self.exports: dict[str, dict] = {}   # signature -> saved record
        self.render_cache: dict = {}
        self.mask_cache: dict = {}
        self.video_cache: dict[str, bytes] = {}

    # -- import / estimate -------------------------------------------------
    def import_grade(self, payload: dict) -> dict:
        with self.lock:
            settings = {**self.settings, **(payload.get("settings") or {})}
            ref = payload.get("reference")
            clip = payload.get("clip")
            if ref and ref.get("data_b64"):
                self.ref_bytes = _decode(ref)
                self.ref_name = ref.get("name") or "reference"
            if clip and clip.get("data_b64"):
                self.clip_bytes = _decode(clip)
                self.clip_name = clip.get("name") or "clip"
                self.clip_kind = clip.get("kind") or "still"
            if clip and clip.get("frame_time") is not None:
                self.frame_time = float(clip["frame_time"])
            if not self.ref_bytes or not self.clip_bytes:
                raise ValueError("Add a reference image and your clip first.")
            self.settings = settings
            profile_key = settings.get("profile") or DEFAULT_PROFILE_KEY
            if profile_key not in PROFILES:
                profile_key = DEFAULT_PROFILE_KEY
            self.profile = PROFILES[profile_key]
            tm_in = settings.get("tone_mapping_in") or "DaVinci"
            tm_out = settings.get("tone_mapping_out") or "DaVinci"
            separate_skin = bool(settings.get("separate_skin", True))
            exclude = settings.get("exclude_rect")
            exclude_rect = tuple(exclude) if exclude else None

            ref_img = load_image_bytes(self.ref_bytes, self.ref_name)
            self.crop_note = ""
            if settings.get("auto_crop", True):
                crop_box = detect_border_crop(ref_img)
                if any(crop_box):
                    self.crop_note = (
                        f"Reference auto-crop removed borders "
                        f"(top {crop_box[0]}px, bottom {crop_box[1]}px, "
                        f"left {crop_box[2]}px, right {crop_box[3]}px).")
                    ref_img = apply_crop(ref_img, crop_box)
            if self.clip_kind == "video":
                suffix = Path(self.clip_name).suffix.lower() or ".mp4"
                clip_img = extract_video_frame(
                    self.clip_bytes, self.frame_time, suffix)
            else:
                clip_img = load_image_bytes(self.clip_bytes, self.clip_name)

            self.ref_prev = preview_image(ref_img)
            self.clip_raw_prev = preview_image(clip_img)
            self.clip_working = profile_to_working(
                self.clip_raw_prev, self.profile, tm_in)
            self.clip_base = working_to_rec709(self.clip_working, tm_out)
            self.ref_analysis = analyze(analysis_image(self.ref_prev),
                                         exclude_rect)
            self.clip_analysis = analyze(analysis_image(self.clip_base),
                                          exclude_rect)
            self.raw_analysis = analyze(analysis_image(self.clip_raw_prev),
                                         exclude_rect)
            self.auto_params = estimate_params_sequential(
                analysis_image(self.ref_prev), self.clip_working,
                exclude_rect, separate_skin, tm_out)
            self.confidence = match_confidence(self.ref_analysis,
                                               self.clip_analysis)
            self.warnings = []
            qnote = quality_note(ref_img, len(self.ref_bytes))
            if qnote:
                self.warnings.append("Reference quality: " + qnote + ".")
            if profile_key == "iphone_normal":
                self.warnings.append(
                    "iPhone often records HDR (HLG / Dolby Vision). This "
                    "profile assumes normal Rec.709 — HDR clips will be off.")
            if self.raw_analysis.looks_like_log and not self.profile.is_log:
                self.warnings.append(
                    "Clip looks like LOG but a non-LOG profile is selected.")
            if self.profile.is_log and self.raw_analysis.strong_rec709_evidence:
                self.warnings.append(
                    "Clip looks already converted to Rec.709 but a LOG "
                    "profile is selected — use the faded S-Log original.")
            if self.confidence.level == "low":
                self.warnings.append(
                    f"{self.confidence.title}. {self.confidence.suggestion}")
            self.render_cache.clear()
            self.mask_cache.clear()
            self.exports.clear()
            self.ready = True
            self._save_selection(settings)
            return self.state_payload(payload.get("controls") or {})

    def _save_selection(self, settings: dict) -> None:
        try:
            STATE_DIR.mkdir(parents=True, exist_ok=True)
            last = _read_json(STATE_DIR / "last_selection.json", {})
            last.update({k: settings[k] for k in
                         ("make", "model", "profile", "resolve_version")
                         if settings.get(k)})
            (STATE_DIR / "last_selection.json").write_text(
                json.dumps(last), encoding="utf-8")
        except Exception:
            pass

    # -- render / state ------------------------------------------------------
    def _scaled(self, controls: dict):
        edits = controls.get("edits") or {}
        skin = float(controls.get("skin_protection", 65)) / 100.0
        params = params_from_edits(self.auto_params, edits, skin)
        strength = float(controls.get("strength", 100)) / 100.0
        step_strength = {s: float((controls.get("step_strength") or {})
                                  .get(s, 100)) / 100.0
                         for s in STEP_ORDER}
        return scale_params(params, strength, step_strength,
                            {s: True for s in STEP_ORDER})

    def _render(self, scaled, enabled: dict, controls: dict):
        separate = bool(self.settings.get("separate_skin", True))
        fast = controls.get("preview_quality", "Fast") != "Balanced"
        tm_in = self.settings.get("tone_mapping_in") or "DaVinci"
        tm_out = self.settings.get("tone_mapping_out") or "DaVinci"
        key = (tuple(enabled[k] for k in NODE_KEYS),
               json.dumps(scaled.to_dict(), sort_keys=True, default=str),
               separate, fast)
        if key not in self.render_cache:
            if len(self.render_cache) > 24:
                self.render_cache.clear()
            if fast:
                raw = downscale(self.clip_raw_prev,
                                config.PREVIEW_FAST_MAX_DIM)
                working = downscale_float(self.clip_working,
                                          config.PREVIEW_FAST_MAX_DIM)
            else:
                raw, working = self.clip_raw_prev, self.clip_working
            self.render_cache[key] = render_with_nodes(
                raw, self.profile, scaled, enabled, separate,
                tm_in, tm_out, clip_working=working)
        return self.render_cache[key]

    def state_payload(self, controls: dict) -> dict:
        with self.lock:
            if not self.ready:
                raise ValueError("Import a reference and clip first.")
            t0 = time.perf_counter()
            scaled = self._scaled(controls)
            enabled = {k: bool((controls.get("node_enabled") or {})
                               .get(k, True)) for k in NODE_KEYS}
            show_all = bool(controls.get("show_all_nodes", False))
            already = bool(self.settings.get("already_managed", False))
            displayed = display_node_keys(scaled, include_all=show_all,
                                          include_cst=not already)
            if not displayed:
                displayed = ["exposure"]
            export_keys = meaningful_node_keys(
                scaled, enabled, include_all=show_all,
                include_cst=not already)
            final_img, is_final = self._render(scaled, enabled, controls)
            predicted, _ = self._render(
                scaled, {k: True for k in NODE_KEYS}, controls)
            mode = controls.get("viewer_mode") or "Final"
            preview = viewer_image(final_img, mode)
            values = node_values(scaled, self.profile)
            recipe = self._recipe(scaled, enabled, export_keys)
            cards = {}
            for key in NODE_KEYS:
                card = recipe.cards[NODE_KEYS.index(key)]
                if key in export_keys:
                    heading = card.heading_for(export_keys.index(key) + 1)
                elif key in displayed:
                    heading = (card.heading_for(displayed.index(key) + 1)
                               + " — off, not exported")
                else:
                    heading = card.heading + " — neutral, omitted"
                cards[key] = {
                    "heading": heading,
                    "resolve_location": card.resolve_location,
                    "steps": [[str(a), str(b)] for a, b in card.steps],
                    "plain_line": card.plain_line,
                    "skip": bool(card.skip),
                    "why": (f"Reference: {card.reference_value}\n"
                            f"Your clip: {card.clip_value}\n"
                            f"Difference: {card.delta}\n{card.why}"),
                    "partly_manual": key in ("color_shifts", "finishing"),
                }
            nodes = [{
                "key": key,
                "number": f"{i + 1:02d}",
                "name": node_display_name(key),
                "value": values[key],
                "plain": NODE_PLAIN[key],
                "enabled": enabled[key],
                "exported": key in export_keys,
            } for i, key in enumerate(displayed)]
            return {
                "version": APP_VERSION,
                "preview": _data_url(image_to_jpeg_bytes(preview, 88)),
                "is_final": bool(is_final),
                "off_nodes": [node_display_name(k) for k in NODE_KEYS
                              if not enabled[k]],
                "reference": _data_url(image_to_jpeg_bytes(
                    downscale(self.ref_prev, 480), 85)),
                "converted": _data_url(image_to_jpeg_bytes(
                    downscale(self.clip_base, 480), 85)),
                "nodes": nodes,
                "cards": cards,
                "export_count": len(export_keys),
                "export_keys": export_keys,
                "edit_defaults": edit_defaults(self.auto_params),
                "warnings": self.warnings,
                "crop_note": self.crop_note,
                "confidence": {
                    "level": self.confidence.level,
                    "title": self.confidence.title,
                    "detail": self.confidence.detail,
                    "suggestion": self.confidence.suggestion,
                },
                "ref_name": self.ref_name,
                "clip_name": self.clip_name,
                "render_ms": round((time.perf_counter() - t0) * 1000),
                "_scaled": scaled, "_enabled": enabled,
                "_export_keys": export_keys, "_predicted": predicted,
                "_recipe": recipe,
            }

    def public_state(self, controls: dict) -> dict:
        state = self.state_payload(controls)
        return {k: v for k, v in state.items() if not k.startswith("_")}

    def _recipe(self, scaled, enabled, export_keys):
        mask_key = json.dumps(scaled.to_dict(), sort_keys=True, default=str)
        if mask_key not in self.mask_cache:
            self.mask_cache.clear()
            predicted, _ = self._render(
                scaled, {k: True for k in NODE_KEYS}, {})
            self.mask_cache[mask_key] = residual_grid_advice(
                analysis_image(self.ref_prev), analysis_image(predicted))
        calibration = _read_json(STATE_DIR / "calibration.json", {})
        recipe = build_recipe(
            self.ref_analysis, self.clip_analysis, scaled, self.profile,
            self.settings.get("make") or "", self.settings.get("model") or "",
            mask_advice=self.mask_cache[mask_key],
            calibration=calibration,
            tone_mapping_in=self.settings.get("tone_mapping_in") or "DaVinci",
            tone_mapping_out=self.settings.get("tone_mapping_out") or "DaVinci",
            node_enabled=enabled)
        recipe.active_keys = list(export_keys)
        return recipe

    # -- extras ---------------------------------------------------------------
    def before_after(self, controls: dict, selected: str) -> dict:
        with self.lock:
            scaled = self._scaled(controls)
            idx = NODE_KEYS.index(selected)

            def upto(i, force_out):
                subset = {k: (j <= i) for j, k in enumerate(NODE_KEYS)}
                if force_out:
                    subset["cst_out"] = True
                img, _ = render_with_nodes(
                    downscale(self.clip_raw_prev, 480), self.profile, scaled,
                    subset, bool(self.settings.get("separate_skin", True)),
                    self.settings.get("tone_mapping_in") or "DaVinci",
                    self.settings.get("tone_mapping_out") or "DaVinci",
                    clip_working=downscale_float(self.clip_working, 480))
                return _data_url(image_to_jpeg_bytes(img, 85))

            if selected == "cst_in":
                before = _data_url(image_to_jpeg_bytes(
                    downscale(self.clip_raw_prev, 480), 85))
                after = upto(idx, False)
            elif selected == "cst_out":
                before, after = upto(idx - 1, False), upto(idx, True)
            else:
                before, after = upto(idx - 1, True), upto(idx, True)
            return {"before": before, "after": after}

    def scopes(self, controls: dict) -> dict:
        with self.lock:
            from colormatch.scopes import (histogram_figure,
                                           vectorscope_figure,
                                           waveform_figure)
            state = self.state_payload(controls)
            final = downscale(state["_predicted"], 480)
            out = {}
            for name, fig in (
                    ("vectorscope", vectorscope_figure(final, "Vectorscope")),
                    ("waveform", waveform_figure(final, "Waveform")),
                    ("histogram", histogram_figure({
                        "Reference": downscale(self.ref_prev, 480),
                        "Converted": downscale(self.clip_base, 480),
                        "Final": final}))):
                buf = _io.BytesIO()
                fig.savefig(buf, format="png", dpi=100,
                            facecolor="#171a1f")
                out[name] = ("data:image/png;base64," + _b64(buf.getvalue()))
                import matplotlib.pyplot as plt
                plt.close(fig)
            return out

    def health(self, controls: dict) -> dict:
        with self.lock:
            state = self.state_payload(controls)
            predicted_analysis = analyze(
                analysis_image(state["_predicted"]),
                tuple(self.settings["exclude_rect"])
                if self.settings.get("exclude_rect") else None)
            return {"items": [{
                "level": d.level, "title": d.title,
                "detail": d.detail, "action": d.action,
            } for d in grade_health(self.ref_analysis, self.clip_analysis,
                                    predicted_analysis)]}

    # -- export -----------------------------------------------------------------
    def export(self, kind: str, controls: dict) -> dict:
        with self.lock:
            if kind == "selftest":
                data, filename = build_selftest_zip(), "colormatch-selftest.zip"
                signature = "selftest"
            else:
                state = self.state_payload(controls)
                scaled, enabled = state["_scaled"], state["_enabled"]
                export_keys, predicted = state["_export_keys"], state["_predicted"]
                recipe = state["_recipe"]
                signature = hashlib.sha256(json.dumps({
                    "kind": kind, "params": scaled.to_dict(),
                    "enabled": enabled, "keys": export_keys,
                    "profile": self.profile.key,
                    "settings": self.settings,
                }, sort_keys=True, default=str).encode()).hexdigest()
                if signature in self.exports:
                    record = self.exports[signature]
                    if Path(record["path"]).exists():
                        return {**record, "already_saved": True}
                calibration = _read_json(STATE_DIR / "calibration.json", {})
                separate = bool(self.settings.get("separate_skin", True))
                tm_in = self.settings.get("tone_mapping_in") or "DaVinci"
                tm_out = self.settings.get("tone_mapping_out") or "DaVinci"
                if kind == "powergrade":
                    data = build_powergrade_zip(
                        scaled, self.profile, predicted, enabled,
                        calibration, include_keys=export_keys)
                    filename = "colormatch-grade.zip"
                elif kind == "lut":
                    data = generate_cube_lut(
                        scaled, intensity=1.0, separate_skin=separate,
                        tone_mapping_in=tm_in,
                        tone_mapping_out=tm_out).encode()
                    filename = "colormatch.cube"
                elif kind == "package":
                    lut_text = generate_cube_lut(
                        scaled, intensity=1.0, separate_skin=separate,
                        tone_mapping_in=tm_in, tone_mapping_out=tm_out)
                    pg = build_powergrade_zip(
                        scaled, self.profile, predicted, enabled,
                        calibration, include_keys=export_keys)
                    buf = _io.BytesIO()
                    with zipfile.ZipFile(buf, "w",
                                         zipfile.ZIP_DEFLATED) as z:
                        with zipfile.ZipFile(_io.BytesIO(pg)) as pz:
                            for name in pz.namelist():
                                z.writestr(name, pz.read(name))
                        z.writestr("colormatch.cube", lut_text)
                        z.writestr("recipe.md", recipe.to_markdown())
                        z.writestr("final_rec709.jpg",
                                   image_to_jpeg_bytes(predicted, 92))
                        z.writestr("reference.jpg",
                                   image_to_jpeg_bytes(self.ref_prev, 92))
                        z.writestr("README.txt",
                                   "Automatic: colormatch-grade/ "
                                   "PowerGrade — see its README.txt.\n"
                                   "Fast LUT: CST In, LUT, CST Out.\n"
                                   "Editable: build the nodes from "
                                   "recipe.md.\n")
                    data, filename = buf.getvalue(), "colormatch_package.zip"
                elif kind == "recipe_md":
                    data, filename = recipe.to_markdown().encode(), \
                        "colormatch_recipe.md"
                elif kind == "recipe_json":
                    data, filename = recipe.to_json().encode(), \
                        "colormatch_recipe.json"
                elif kind == "diagnostics":
                    diag = {
                        "version": APP_VERSION, "profile": self.profile.key,
                        "calibration_status":
                            config.PROFILE_CALIBRATION_STATUS.get(
                                self.profile.key, "Estimated"),
                        "tested_resolve": list(config.RESOLVE_TESTED_VERSIONS),
                        "nodes_exported": export_keys,
                        "already_managed": bool(
                            self.settings.get("already_managed", False)),
                        "confidence": self.confidence.level,
                    }
                    data = json.dumps(diag, indent=2).encode()
                    filename = "colormatch-diagnostics.txt"
                else:
                    raise ValueError(f"Unknown export: {kind}")
            if signature in self.exports and \
                    Path(self.exports[signature]["path"]).exists():
                return {**self.exports[signature], "already_saved": True}
            directory = download_dir()
            directory.mkdir(parents=True, exist_ok=True)
            path = unique_path(directory, filename)
            tmp = path.with_suffix(path.suffix + ".tmp")
            tmp.write_bytes(data)
            os.replace(tmp, path)
            record = {"path": str(path), "filename": path.name,
                      "already_saved": False}
            self.exports[signature] = record
            return record


SESSION = Session()


def profiles_payload() -> list:
    return [{
        "key": p.key, "label": p.label, "make": p.make,
        "calibration": config.PROFILE_CALIBRATION_STATUS.get(
            p.key, "Estimated"),
    } for p in PROFILES.values()]


def make_handler(token: str):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):  # quiet; launcher log stays clean
            pass

        def _send(self, code, body: bytes, content_type: str):
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code, payload):
            self._send(code, json.dumps(payload).encode(),
                       "application/json")

        def _authorized(self) -> bool:
            return (self.headers.get("X-ColorMatch-Token") == token
                    or not token)

        def do_GET(self):
            path = urlparse(self.path).path
            if path == "/api/health":
                return self._json(200, {"ok": True,
                                        "version": APP_VERSION})
            if path in ("/", "/index.html"):
                page = ROOT / "desktop" / "index.html"
                if page.is_file():
                    return self._send(200, page.read_bytes(),
                                      "text/html; charset=utf-8")
                return self._json(404, {"error": "Frontend missing."})
            if path == "/api/bootstrap":
                if not self._authorized():
                    return self._json(401, {"error": "Unauthorized."})
                last = _read_json(STATE_DIR / "last_selection.json", {})
                return self._json(200, {
                    "version": APP_VERSION,
                    "profiles": profiles_payload(),
                    "default_profile": DEFAULT_PROFILE_KEY,
                    "last": last,
                    "tested_resolve": list(config.RESOLVE_TESTED_VERSIONS),
                    "step_labels": STEP_LABELS,
                })
            return self._json(404, {"error": "Not found."})

        def do_POST(self):
            path = urlparse(self.path).path
            if not self._authorized():
                return self._json(401, {"error": "Unauthorized."})
            try:
                length = int(self.headers.get("Content-Length") or 0)
                if length > MAX_BODY:
                    return self._json(413, {"error": "File too large."})
                payload = json.loads(self.rfile.read(length) or b"{}")
                controls = payload.get("controls") or {}
                if path == "/api/video-info":
                    data = _decode(payload)
                    suffix = Path(payload.get("name") or "clip.mp4") \
                        .suffix.lower() or ".mp4"
                    duration = probe_video_duration(data, suffix)
                    return self._json(200, {"duration": duration})
                if path == "/api/import":
                    state = SESSION.import_grade(payload)
                    return self._json(200, {k: v for k, v in state.items()
                                            if not k.startswith("_")})
                if path == "/api/update":
                    return self._json(200, SESSION.public_state(controls))
                if path == "/api/before-after":
                    return self._json(200, SESSION.before_after(
                        controls, payload.get("selected") or "exposure"))
                if path == "/api/scopes":
                    return self._json(200, SESSION.scopes(controls))
                if path == "/api/health-check":
                    return self._json(200, SESSION.health(controls))
                if path == "/api/export":
                    return self._json(200, SESSION.export(
                        payload.get("kind") or "powergrade", controls))
                if path == "/api/reveal":
                    target = Path(payload.get("path") or "")
                    if download_dir() not in target.parents \
                            or not target.exists():
                        return self._json(400, {
                            "error": "That file is not in Downloads."})
                    if sys.platform == "darwin":
                        subprocess.Popen(["open", "-R", str(target)])
                    return self._json(200, {"ok": True})
                return self._json(404, {"error": "Not found."})
            except (ValueError, KeyError, json.JSONDecodeError) as exc:
                return self._json(400, {"error": str(exc)})
            except Exception as exc:  # plain message, grade unchanged
                return self._json(500, {
                    "error": f"Something went wrong: {exc}. "
                             "Your grade is unchanged."})

    return Handler


def serve(port: int, token: str = "") -> int:
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(token))
    print(f"[colormatch] desktop backend {APP_VERSION} on "
          f"127.0.0.1:{port}", file=sys.stderr, flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--token", default=os.environ.get(
        "COLORMATCH_TOKEN", ""))
    args = parser.parse_args(argv)
    return serve(args.port, args.token)


if __name__ == "__main__":
    raise SystemExit(main())
