"""ColorMatch v2.10.5 — single-page color workspace.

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
import os
import subprocess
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
from colormatch.drx import (POWERGRADE_README, build_powergrade_zip,
                           build_selftest_zip)
from colormatch.io import (analysis_image, downscale, downscale_float,
                           extract_video_frame, image_to_jpeg_bytes,
                           load_image_bytes, preview_image,
                           probe_video_duration)
from colormatch.lut import generate_cube_lut
from colormatch.masks import residual_grid_advice
from colormatch.nodes import (NODE_DEFS, display_node_keys,
                             meaningful_node_keys,
                             node_display_name, render_with_nodes)
from colormatch.pipeline import (STEP_LABELS, STEP_ORDER,
                                 estimate_params_sequential, scale_params)
from colormatch.recheck import recheck_advice
from colormatch.reference import apply_crop, detect_border_crop, quality_note
from colormatch.recipe import build_recipe
from colormatch.scopes import (histogram_figure, vectorscope_figure,
                               waveform_figure)
from colormatch.viewer import FALSE_COLOR_LEGEND, VIEWER_MODES, viewer_image

STATE_DIR = Path.home() / ".colormatch"
LAST_SELECTION_FILE = STATE_DIR / "last_selection.json"
PRESETS_FILE = STATE_DIR / "presets.json"
CALIBRATION_FILE = STATE_DIR / "calibration.json"
APP_VERSION = "2.10.5"
CHANGELOG = [
    ("2.10.5", "PowerGrade matches the preview teal much closer: "
            "white balance calibrated at your scene's brightness, "
            "hue-shift and skin direction folded into the node "
            "values Resolve can carry."),
    ("2.10.4", "PowerGrade white balance fixed: Gain-wheel RGB "
            "matching the preview (strong teal grades no longer "
            "turn purple in Resolve); split toning and curve "
            "amounts scaled to preview strength."),
    ("2.10.3", "Mac app layout: import, sources, camera settings "
            "and Grade my clip live in the left sidebar; the right "
            "panel is adjustments only; reference/converted "
            "thumbnails show the full image, uncropped."),
    ("2.10.2", "Mac app typography rebuilt on a strict SF Pro "
            "token system (Apple HIG sizes, weights, line heights)."),
    ("2.10.1", "Mac app redesigned as a single-window desktop app: "
            "sidebar steps 1 Import / 2 Grade / 3 Export, no long "
            "scroll, preview fixed in place, clean node rows, "
            "Save PowerGrade ZIP always in the bottom bar. Same "
            "grading engine; this web version stays as fallback."),
    ("2.9.1", "Downloads save reliably in the Mac app (one click, "
            "to Downloads, with Reveal in Finder); disabled nodes "
            "stay visible and can be re-enabled; node toggles "
            "update only the preview in place, no page reload; "
            "cleaner 1 Import / 2 Grade / 3 Send layout."),
    ("2.9", "Safety fixes, same design: already-color-managed "
            "toggle (no double CST), reference black-bar auto-crop, "
            "Calibrated/Estimated profile badges, iPhone HDR warning, "
            "PowerGrade Self-test + tested-Resolve warning, fully "
            "offline (no web font)."),
    ("2.8", "Modern professional redesign + adaptive node count: "
            "only the nodes your clip needs (not always 10) in the "
            "list, recipe and PowerGrade, renumbered in order. "
            "Send to DaVinci is three clear option cards — "
            "PowerGrade (automatic), Fast LUT, Editable Nodes. "
            "Advanced > Show all nodes brings back the full tree."),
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

# Modern dark professional design system (v2.8): one amber accent,
# refined type/spacing, rounded cards, polished controls, no chrome.
CSS = """
<style>
:root{--cm-bg:#0e1013;--cm-panel:#16191e;--cm-panel2:#1b1f26;--cm-line:#262c36;
--cm-line2:#333b48;--cm-text:#eef1f6;--cm-body:#c3cad6;--cm-muted:#8b95a7;
--cm-accent:#e8a33d;--cm-accent2:#f4bc63;--cm-accent-ink:#241806;
--cm-radius:14px;--cm-shadow:0 10px 30px rgba(0,0,0,.35);}
html,body,.stApp{font-family:-apple-system,'Inter','Segoe UI',sans-serif !important;}
.stApp{background:radial-gradient(1100px 520px at 18% -8%,#1d2129 0%,var(--cm-bg) 55%) fixed,var(--cm-bg);
 color:var(--cm-body);font-size:14px;-webkit-font-smoothing:antialiased;}
/* Hide Streamlit chrome: Deploy button, menu, footer, decoration. */
header[data-testid="stHeader"],[data-testid="stToolbar"],
[data-testid="stDecoration"],[data-testid="stStatusWidget"],
#MainMenu,footer,section[data-testid="stSidebar"]{display:none !important;}
.block-container{padding:1.1rem 1.6rem 2.6rem;max-width:1520px;}
h1,h2,h3,h4{color:var(--cm-text) !important;font-weight:700;letter-spacing:-.01em;}
p,li{line-height:1.55;}
::selection{background:rgba(232,163,61,.35);}
/* ---- app bar ---- */
.cm-topbar{display:flex;justify-content:space-between;align-items:center;gap:16px;
 background:linear-gradient(180deg,rgba(255,255,255,.035),rgba(255,255,255,0)),var(--cm-panel);
 border:1px solid var(--cm-line);border-radius:16px;padding:14px 18px;
 margin-bottom:16px;box-shadow:var(--cm-shadow);}
.cm-brand{display:flex;align-items:center;gap:13px;min-width:0;}
.cm-mark{width:40px;height:40px;border-radius:11px;flex:0 0 auto;display:flex;
 align-items:center;justify-content:center;font-weight:800;font-size:15px;
 letter-spacing:.02em;color:var(--cm-accent-ink);
 background:linear-gradient(135deg,var(--cm-accent2),var(--cm-accent) 55%,#c97e1e);
 box-shadow:0 6px 18px rgba(232,163,61,.28);}
.cm-logo{font-size:19px;font-weight:800;color:var(--cm-text);letter-spacing:-.02em;line-height:1.1;}
.cm-tagline{font-size:12px;color:var(--cm-muted);margin-top:2px;white-space:nowrap;
 overflow:hidden;text-overflow:ellipsis;}
.cm-topmeta{display:flex;align-items:center;gap:8px;flex:0 0 auto;}
.cm-ver{color:var(--cm-body);font-size:11px;font-weight:700;letter-spacing:.12em;
 border:1px solid var(--cm-line2);border-radius:999px;padding:6px 11px;background:#101318;}
.cm-pill{display:inline-flex;align-items:center;gap:7px;color:#a9d8b4;font-size:11px;
 font-weight:650;letter-spacing:.04em;border:1px solid rgba(105,190,130,.35);
 background:rgba(105,190,130,.08);border-radius:999px;padding:6px 11px;}
.cm-pill i{width:7px;height:7px;border-radius:50%;background:#69be82;
 box-shadow:0 0 0 3px rgba(105,190,130,.18);}
/* ---- labels & cards ---- */
.cm-label{color:var(--cm-muted);font-size:11px;font-weight:700;letter-spacing:.16em;
 text-transform:uppercase;margin:20px 0 10px;}
.cm-label:first-child{margin-top:0;}
div[data-testid="stVerticalBlockBorderWrapper"]{background:linear-gradient(180deg,rgba(255,255,255,.025),rgba(255,255,255,0)),var(--cm-panel);
 border:1px solid var(--cm-line) !important;border-radius:var(--cm-radius) !important;
 padding:6px 8px;box-shadow:0 4px 18px rgba(0,0,0,.22);}
.cm-viewer{border:1px solid var(--cm-line2);background:#08090b;padding:6px;
 border-radius:var(--cm-radius);box-shadow:var(--cm-shadow);}
.cm-detail{border:1px solid var(--cm-line);border-left:3px solid var(--cm-accent);
 background:var(--cm-panel2);padding:13px 15px;margin-top:10px;border-radius:12px;}
.cm-detail h4{margin:0;font-size:15px;}
.cm-muted{color:var(--cm-muted);font-size:12.5px;line-height:1.55;}
.cm-empty{border:1px dashed var(--cm-line2);background:var(--cm-panel);
 border-radius:var(--cm-radius);padding:22px 24px;margin-top:16px;}
.cm-empty h4{margin:0 0 6px;font-size:16px;}
/* images */
[data-testid="stImage"] img{border-radius:10px;border:1px solid var(--cm-line);}
[data-testid="stImageCaption"]{color:var(--cm-muted);font-size:12px;font-weight:550;}
/* ---- buttons: primary / secondary / download ---- */
.stButton>button,.stDownloadButton>button{font-family:inherit;font-weight:650;
 font-size:13.5px;border-radius:10px;padding:.55rem 1.05rem;min-height:42px;
 transition:all .16s ease;border:1px solid var(--cm-line2);
 background:linear-gradient(180deg,#242a34,#1c212a);color:var(--cm-text);
 box-shadow:0 2px 8px rgba(0,0,0,.25);}
.stButton>button:hover,.stDownloadButton>button:hover{border-color:#4a5468;
 color:#fff;transform:translateY(-1px);box-shadow:0 6px 16px rgba(0,0,0,.35);}
.stButton>button:active,.stDownloadButton>button:active{transform:translateY(0);}
.stButton>button:focus-visible,.stDownloadButton>button:focus-visible{
 outline:2px solid var(--cm-accent);outline-offset:2px;box-shadow:none;}
.stButton>button[kind="primary"],.stDownloadButton>button[kind="primary"]{
 background:linear-gradient(180deg,var(--cm-accent2),var(--cm-accent));
 border-color:#b97c22;color:var(--cm-accent-ink);
 box-shadow:0 6px 20px rgba(232,163,61,.30);}
.stButton>button[kind="primary"]:hover,.stDownloadButton>button[kind="primary"]:hover{
 background:linear-gradient(180deg,#ffc978,#f0ab45);border-color:#d18f2a;color:#1c1204;}
.stButton>button:disabled,.stDownloadButton>button:disabled{opacity:.42;transform:none;}
/* ---- inputs / selects / uploader ---- */
[data-testid="stTextInput"] input,[data-testid="stNumberInput"] input,
[data-baseweb="select"]>div{background:#101318 !important;color:var(--cm-text) !important;
 border:1px solid var(--cm-line2) !important;border-radius:10px !important;}
[data-testid="stTextInput"] input:focus{border-color:var(--cm-accent) !important;
 box-shadow:0 0 0 3px rgba(232,163,61,.18) !important;}
[data-testid="stFileUploaderDropzone"]{background:#101318 !important;
 border:1.5px dashed #39424f !important;border-radius:12px !important;
 padding:14px !important;transition:border-color .16s ease,background .16s ease;}
[data-testid="stFileUploaderDropzone"]:hover{border-color:var(--cm-accent) !important;
 background:#131720 !important;}
[data-testid="stFileUploaderDropzone"] button{border-radius:9px !important;
 font-weight:650 !important;}
[data-testid="stFileUploaderFile"]{background:var(--cm-panel2);border-radius:10px;}
label[data-testid="stWidgetLabel"] p{font-size:12px;color:var(--cm-muted);font-weight:600;}
/* radio / checkbox / toggle / slider */
[data-testid="stRadio"] label,[data-testid="stCheckbox"] label{color:var(--cm-body);font-size:13px;}
[data-baseweb="radio"] div:first-child,[data-baseweb="checkbox"] div:first-child{
 border-color:#4a5468 !important;}
[data-testid="stSlider"] [data-baseweb="slider"] div[role="slider"]{
 background:var(--cm-accent) !important;border:2px solid #ffe1ae !important;
 box-shadow:0 2px 8px rgba(232,163,61,.45);}
[data-testid="stSlider"] [data-testid="stTickBar"]{color:var(--cm-muted);}
div[data-testid="stToggle"]{padding-top:5px;}
div[data-testid="stToggle"] label span[data-baseweb="toggle"] div{
 background:#39424f !important;}
div[data-testid="stToggle"] input:checked+div{background:var(--cm-accent) !important;}
/* expanders / alerts / progress / code */
div[data-testid="stExpander"]{border:1px solid var(--cm-line);border-radius:12px;
 background:var(--cm-panel);overflow:hidden;}
div[data-testid="stExpander"] summary{font-weight:650;color:var(--cm-text);
 padding:11px 14px;}
div[data-testid="stExpander"] summary:hover{color:var(--cm-accent2);}
[data-testid="stAlert"]{border-radius:12px;border:1px solid var(--cm-line2);}
[data-testid="stProgress"] div[role="progressbar"]>div{background:var(--cm-accent) !important;}
[data-testid="stCode"]{border-radius:10px;border:1px solid var(--cm-line);}
/* ---- node rows ---- */
.st-key-cm_nodes .stButton>button{justify-content:flex-start;text-align:left;
 min-height:40px;padding:7px 13px;white-space:pre;border-radius:10px;
 font-variant-numeric:tabular-nums;background:#14181f;
 box-shadow:none;font-size:13px;}
.st-key-cm_nodes .stButton>button:hover{background:#1a1f28;transform:none;}
.st-key-cm_nodes .stButton>button[kind="primary"]{
 background:linear-gradient(90deg,rgba(232,163,61,.20),rgba(232,163,61,.07));
 border:1px solid var(--cm-accent);color:#ffe9c4;box-shadow:none;}
/* node detail steps table */
.cm-steps{width:100%;border-collapse:separate;border-spacing:0;margin:8px 0 10px;
 border:1px solid var(--cm-line);border-radius:10px;overflow:hidden;}
.cm-steps td{padding:9px 12px;border-bottom:1px solid var(--cm-line);
 background:#14181f;font-size:15px;color:var(--cm-text);
 font-variant-numeric:tabular-nums;}
.cm-steps tr:last-child td{border-bottom:none;}
.cm-steps td.n{color:var(--cm-accent2);width:30px;font-size:12.5px;font-weight:700;}
.cm-steps td.v{text-align:right;font-weight:700;white-space:nowrap;}
.cm-loc{color:var(--cm-muted);font-size:12.5px;margin:2px 0 4px;}
.cm-done{color:var(--cm-body);font-size:13.5px;margin:5px 0 2px;}
/* ---- Send to DaVinci option cards ---- */
.cm-send-head{display:flex;align-items:baseline;justify-content:space-between;
 gap:14px;margin:26px 0 4px;}
.cm-send-head h3{margin:0;font-size:19px;}
.cm-send-sub{color:var(--cm-muted);font-size:13px;margin:0 0 14px;}
.cm-card-badge{display:inline-block;font-size:10.5px;font-weight:800;
 letter-spacing:.13em;text-transform:uppercase;color:var(--cm-accent-ink);
 background:linear-gradient(180deg,var(--cm-accent2),var(--cm-accent));
 border-radius:999px;padding:4px 10px;margin-bottom:10px;}
.cm-card-badge.ghost{color:var(--cm-muted);background:transparent;
 border:1px solid var(--cm-line2);}
.cm-card-title{font-size:16.5px;font-weight:750;color:var(--cm-text);
 letter-spacing:-.01em;margin:0 0 5px;}
.cm-card-desc{color:var(--cm-muted);font-size:13px;line-height:1.55;margin:0 0 12px;
 min-height:40px;}
.cm-mini-steps{margin:0 0 14px;padding:0;list-style:none;counter-reset:cmstep;}
.cm-mini-steps li{counter-increment:cmstep;position:relative;color:var(--cm-body);
 font-size:13px;line-height:1.5;padding:5px 0 5px 30px;}
.cm-mini-steps li::before{content:counter(cmstep);position:absolute;left:0;top:5px;
 width:19px;height:19px;border-radius:50%;background:#232a35;color:var(--cm-accent2);
 border:1px solid var(--cm-line2);font-size:11px;font-weight:750;
 display:flex;align-items:center;justify-content:center;}
.st-key-cm_send_power div[data-testid="stVerticalBlockBorderWrapper"]{
 border-color:rgba(232,163,61,.55) !important;
 background:linear-gradient(180deg,rgba(232,163,61,.07),rgba(232,163,61,0) 55%),var(--cm-panel);
 box-shadow:0 12px 34px rgba(0,0,0,.38);}
.cm-chain{display:flex;flex-wrap:wrap;gap:6px;align-items:center;font-size:11.5px;color:var(--cm-muted);margin:10px 0 2px;}
.cm-chain b{color:var(--cm-text);background:#232a35;border:1px solid var(--cm-line);border-radius:6px;padding:3px 8px;font-weight:650;}
.cm-badge{display:inline-block;font-size:10.5px;font-weight:750;letter-spacing:.08em;text-transform:uppercase;border-radius:999px;padding:3px 9px;margin:6px 0 2px;border:1px solid var(--cm-line2);color:var(--cm-muted);}
.cm-badge.ok{color:#3DBE8B;border-color:rgba(61,190,139,.5);}
.cm-badge.warn{color:var(--cm-accent2);border-color:rgba(232,163,61,.55);}
/* ---- v2.9.1 clean Mac design system: one type scale, centered
   controls, equal heights/padding/radii everywhere ---- */
.stButton>button,.stDownloadButton>button{display:flex;align-items:center;
 justify-content:center;text-align:center;gap:8px;line-height:1.25;}
.stButton>button p,.stDownloadButton>button p{margin:0;text-align:center;
 font-size:13.5px;font-weight:650;}
div[data-testid="stToggle"]{display:flex;align-items:center;min-height:40px;
 padding:0;justify-content:center;}
div[data-testid="stToggle"] label{display:flex;align-items:center;gap:8px;
 margin:0;min-height:40px;}
[data-baseweb="select"]>div{min-height:42px;display:flex;align-items:center;}
[data-testid="stTextInput"] input{min-height:42px;}
[data-testid="stRadio"]>div{display:flex;align-items:center;gap:18px;
 min-height:42px;}
[data-testid="stRadio"] label{display:flex;align-items:center;gap:7px;margin:0;}
[data-testid="stCheckbox"] label{display:flex;align-items:center;gap:8px;
 min-height:36px;margin:0;}
div[data-testid="stExpander"] summary{display:flex;align-items:center;
 min-height:46px;}
.st-key-cm_nodes .stButton>button{justify-content:flex-start;}
/* disabled node row: stays visible, greyed, same position */
[class*="st-key-cm_node_"][class*="_off"] .stButton>button{
 opacity:.42;filter:grayscale(.6);}
[class*="st-key-cm_node_"][class*="_off"] .stButton>button:hover{opacity:.65;}
/* step bar: 1 Import -> 2 Grade -> 3 Send to DaVinci */
.cm-steps-bar{display:flex;align-items:center;gap:10px;margin:0 0 14px;
 background:var(--cm-panel);border:1px solid var(--cm-line);
 border-radius:12px;padding:9px 14px;}
.cm-step{display:flex;align-items:center;gap:8px;color:var(--cm-muted);
 font-size:13px;font-weight:650;white-space:nowrap;}
.cm-step i{width:22px;height:22px;border-radius:50%;font-style:normal;
 display:flex;align-items:center;justify-content:center;font-size:11.5px;
 font-weight:800;background:#232a35;color:var(--cm-muted);
 border:1px solid var(--cm-line2);flex:0 0 auto;}
.cm-step.active{color:var(--cm-text);}
.cm-step.active i{background:linear-gradient(180deg,var(--cm-accent2),
 var(--cm-accent));color:var(--cm-accent-ink);border-color:#b97c22;}
.cm-step.done{color:var(--cm-body);}
.cm-step.done i{background:rgba(105,190,130,.16);color:#a9d8b4;
 border-color:rgba(105,190,130,.45);}
.cm-step-arrow{color:#4a5468;font-size:13px;}
.cm-source-strip{color:var(--cm-body);font-size:13px;}
/* viewer keeps its box while the preview swaps in place */
.cm-viewer{min-height:320px;display:flex;align-items:center;
 justify-content:center;}
.cm-viewer [data-testid="stImage"]{width:100%;}
@media (max-width:900px){.cm-tagline{display:none;}
 .block-container{padding:0.8rem 0.9rem 2rem;}
 .cm-step span{display:none;}}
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


# ---- downloads (v2.9.1) ----
# Root cause of "Download button does nothing / app crashes": the
# Mac app is a WKWebView with no download delegate, so Streamlit's
# download_button (a blob navigation) goes nowhere and can wedge
# the view on repeated clicks. The Streamlit server runs on the
# user's own Mac, so in Mac-app mode (launcher sets
# COLORMATCH_MAC_APP=1) a click writes the file straight to
# ~/Downloads and shows the saved path + Reveal in Finder.
# Web/emergency mode keeps the normal browser download_button.
IS_MAC_APP = os.environ.get("COLORMATCH_MAC_APP") == "1"


def download_dir() -> Path:
    override = os.environ.get("COLORMATCH_DOWNLOAD_DIR")
    return Path(override) if override else Path.home() / "Downloads"


def unique_download_path(directory: Path, filename: str) -> Path:
    """First free path: name.ext, name (1).ext, name (2).ext ..."""
    directory.mkdir(parents=True, exist_ok=True)
    candidate = directory / filename
    if not candidate.exists():
        return candidate
    stem, suffix = Path(filename).stem, Path(filename).suffix
    for i in range(1, 1000):
        candidate = directory / f"{stem} ({i}){suffix}"
        if not candidate.exists():
            return candidate
    return directory / f"{stem} ({_hash(filename.encode())}){suffix}"


def save_download_bytes(data, filename: str,
                        directory: Path | None = None) -> Path:
    """Atomically write download bytes; returns the saved path."""
    if isinstance(data, str):
        data = data.encode("utf-8")
    path = unique_download_path(directory or download_dir(), filename)
    tmp = path.with_name(path.name + ".part")
    tmp.write_bytes(data)
    tmp.replace(path)
    return path


def _reveal_in_finder(path: str) -> None:
    try:
        subprocess.Popen(["open", "-R", path])
    except Exception:
        pass


def download_control(label: str, data, filename: str, mime: str,
                     key: str, type: str = "secondary",
                     help: str | None = None,
                     cache_token: str | None = None) -> None:
    """One download control that works in Mac app AND web.

    ``data`` may be bytes/str or a zero-arg callable returning
    them (built only on click in Mac mode). Repeated clicks are
    idempotent for the same cache_token/content: the already
    saved file is reported instead of rebuilding/re-saving.
    """
    if not IS_MAC_APP:
        payload = data() if callable(data) else data
        st.download_button(label, payload, file_name=filename,
                           mime=mime, key=key, type=type,
                           use_container_width=True, help=help)
        return
    saved = st.session_state.setdefault("cm_saved_downloads", {})
    token = cache_token or key
    if st.button(label, key=key, type=type,
                 use_container_width=True, help=help):
        existing = saved.get(token)
        if existing and Path(existing).exists():
            st.session_state[f"{key}_msg"] = (
                f"Already saved: {existing}")
        else:
            try:
                with st.spinner("Preparing download…"):
                    payload = data() if callable(data) else data
                    path = save_download_bytes(payload, filename)
                saved[token] = str(path)
                st.session_state[f"{key}_msg"] = f"Saved to {path}"
            except Exception:
                st.session_state[f"{key}_msg"] = (
                    "That download could not be saved. Check the "
                    "Downloads folder and try again — your grade "
                    "is unchanged.")
    msg = st.session_state.get(f"{key}_msg")
    if msg:
        st.markdown(f'<div class="cm-muted">{html.escape(msg)}</div>',
                    unsafe_allow_html=True)
        saved_path = saved.get(token)
        if saved_path and Path(saved_path).exists():
            st.button("Reveal in Finder", key=f"{key}_reveal",
                      use_container_width=True,
                      on_click=_reveal_in_finder, args=(saved_path,))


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


def _render_card_simple(card, heading: bool = True,
                        heading_text: str | None = None) -> None:
    """Simple copy-one-by-one node instructions (v2.3)."""
    if heading:
        st.markdown(f"#### {heading_text or card.heading}")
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
        '<div class="cm-topbar"><div class="cm-brand">'
        '<div class="cm-mark">CM</div><div>'
        '<div class="cm-logo">ColorMatch</div>'
        '<div class="cm-tagline">Match a reference look to your clip '
        '— a strong starting grade for DaVinci Resolve</div></div></div>'
        '<div class="cm-topmeta">'
        '<span class="cm-pill"><i></i>Local · Private</span>'
        f'<span class="cm-ver">VERSION {APP_VERSION}</span>'
        '</div></div>',
        unsafe_allow_html=True)

    last = _read_json(LAST_SELECTION_FILE, {})
    calibration = _read_json(CALIBRATION_FILE, {})

    # ---- step bar + import (stays visible, collapses after grade) ----
    _has_grade = bool(st.session_state.get("cm_cache", {}).get("key"))
    _step = 2 if _has_grade else 1
    def _step_html(n, label):
        cls = "active" if n == _step else ("done" if n < _step else "")
        mark = "✓" if n < _step else str(n)
        return (f'<div class="cm-step {cls}"><i>{mark}</i>'                f"<span>{label}</span></div>")
    st.markdown(
        '<div class="cm-steps-bar">'
        + _step_html(1, "Import")
        + '<div class="cm-step-arrow">→</div>'
        + _step_html(2, "Grade")
        + '<div class="cm-step-arrow">→</div>'
        + _step_html(3, "Send to DaVinci") + "</div>",
        unsafe_allow_html=True)
    with st.expander(
            "1 · Import — reference, clip and camera"            + ("  ·  change anytime" if _has_grade else ""),
            expanded=not _has_grade):
        # ---- source strip: uploads + camera, compact, one row ----
        src_ref, src_clip, src_cam = st.columns([1.1, 1.3, 1.0], gap="medium")
        with src_ref, st.container(border=True, key="cm_src_ref"):
            _label("1 · Reference image")
            ref_file = st.file_uploader(
                "Reference image", type=["jpg", "jpeg", "png", "tif", "tiff",
                                         "webp"], key="ref",
                label_visibility="collapsed",
                help="Film still / screenshot whose look you want.")
            auto_crop = st.toggle(
                "Auto-crop black bars / borders", True, key="cm_auto_crop",
                help="Letterbox bars and screenshot borders skew the "
                     "measurements; detected borders are cropped out.")
        clip_img_raw, clip_id = None, ""
        with src_clip, st.container(border=True, key="cm_src_clip"):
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
        with src_cam, st.container(border=True, key="cm_src_cam"):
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
            calib_status = config.PROFILE_CALIBRATION_STATUS.get(
                profile_key, "Estimated")
            st.markdown(
                f'<span class="cm-badge '
                f'{"ok" if calib_status == "Calibrated" else "warn"}">'
                f'{calib_status}</span>', unsafe_allow_html=True)
            if profile_key == "iphone_normal":
                st.warning(
                    "iPhone often records HDR (HLG / Dolby Vision) by "
                    "default. This profile assumes normal Rec.709 — if "
                    "your clip is HDR, results will be off; turn HDR "
                    "off in iPhone camera settings or convert first.")
            already_managed = st.toggle(
                "Project already color managed / clip already has CST",
                False, key="cm_already_managed",
                help="Skips the CST In/Out nodes so the grade does not "
                     "convert twice. Grade nodes only.")
            chain = ("<b>Your CST</b> → <b>Grade nodes</b> → "
                     "<b>Your output</b>" if already_managed else
                     f"<b>{profile.resolve_input_gamma}</b> → "
                     "<b>CST In</b> → <b>DaVinci Wide Gamut / "
                     "Intermediate</b> → <b>Grade nodes</b> → "
                     "<b>CST Out</b> → <b>Rec.709 Gamma 2.4</b>")
            st.markdown(f'<div class="cm-chain">{chain}</div>',
                        unsafe_allow_html=True)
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
            '<div class="cm-empty"><h4>Start here</h4>'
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
    crop_box = detect_border_crop(ref_img) if auto_crop else (0, 0, 0, 0)
    if any(crop_box):
        st.markdown(
            f'<div class="cm-muted">Reference auto-crop: removed '
            f'borders top {crop_box[0]}px, bottom {crop_box[1]}px, '
            f'left {crop_box[2]}px, right {crop_box[3]}px. '
            'Turn Auto-crop off to use the full frame.</div>',
            unsafe_allow_html=True)
        ref_img = apply_crop(ref_img, crop_box)
    qnote = quality_note(ref_img, len(ref_file.getvalue()))
    if qnote:
        st.warning("Reference quality: " + qnote + ".")

    # Grade controls that affect estimation live in the right panel;
    # separate_skin is read from session state so estimation can run
    # before the panel is drawn (widget below keeps the same key).
    separate_skin = st.session_state.get("cm_separate_skin", True)

    # ---- cached heavy work: estimation/analysis/conversion ----
    # Key excludes toggles/strength/NR: those only re-render.
    cache_key = (_hash(ref_file.getvalue()), clip_id, profile_key,
                 tone_mapping_in, tone_mapping_out, str(exclude_rect),
                 str(crop_box), already_managed, separate_skin)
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

    # ---- grade workspace as a fragment (v2.9.1): toggling a
    # node or moving a slider reruns ONLY this fragment — the
    # preview updates in place like Resolve, import/step bar do
    # not reload, scroll position is preserved. ----
    @st.fragment
    def _grade_workspace():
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
            with st.expander("Grade tools"):
                st.toggle(
                    "Show all nodes", False, key="cm_show_all_nodes",
                    help="Adaptive node count is on by default: only "
                         "nodes this clip needs are listed/exported. "
                         "Turn this on to see all 10 and force-enable "
                         "a neutral node by hand.")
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
                         index=1, horizontal=True,
                         key="cm_preview_quality",
                         help="Fast renders a smaller preview while you "
                              "adjust. Recipe and LUT values do not change.")
                step_strength = {}
                _label("Node strength")
                if True:  # node strength, inside Grade tools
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

            # Adaptive node count (v2.8): CST In/Out always; grade
            # nodes only if meaningful + toggle on. Omitted nodes live
            # in Advanced > Show all nodes.
            show_all_nodes = bool(
                st.session_state.get("cm_show_all_nodes", False))
            pre_enabled = {k: bool(st.session_state.get(f"node_{k}", True))
                           for k in node_keys}
            # v2.9.1: disabled nodes stay visible (greyed, same
            # position) like a bypassed Resolve node; only the
            # export omits them.
            displayed_keys = display_node_keys(
                scaled, include_all=show_all_nodes,
                include_cst=not already_managed)
            if not displayed_keys:
                displayed_keys = ["exposure"]
            if selected not in displayed_keys:
                selected = (displayed_keys[1] if len(displayed_keys) > 2
                            else displayed_keys[0])
                st.session_state["cm_selected_node"] = selected
            _active_pre = meaningful_node_keys(
                scaled, pre_enabled, include_all=show_all_nodes,
                include_cst=not already_managed)
            _label(f"2 · Grade — {len(displayed_keys)} nodes · "
                   f"{len(_active_pre)} active for export"
                   + ("" if show_all_nodes else
                      " · neutral steps omitted"))
            node_enabled = dict(pre_enabled)
            with st.container(key="cm_nodes"):
                for pos, key in enumerate(displayed_keys):
                    label = node_labels[key]
                    num = f"{pos + 1:02d}"
                    name = node_display_name(key)
                    is_on = pre_enabled.get(key, True)
                    with st.container(
                            key=f"cm_node_{key}_{'on' if is_on else 'off'}"):
                        row_btn, row_sw = st.columns([5, 1])
                        row_btn.button(
                            f"{num}  {name:<22} {values[key]}"
                            + ("" if is_on else "  · off"),
                            key=f"pill_{key}",
                            type="primary" if key == selected
                            else "secondary",
                            use_container_width=True,
                            help=(f"Node {num} — {name}. "
                                  f"{node_plain[key]} "
                                  f"Value: {values[key]}. "
                                  "Click for the exact settings to "
                                  "type in Resolve."),
                            on_click=_select_node, args=(key,))
                        node_enabled[key] = row_sw.toggle(
                            f"Node {num} {name} on/off", True,
                            key=f"node_{key}",
                            label_visibility="collapsed",
                            help=f"Node {num} — {name} on/off "
                                 "(bypass, stays in the list)")

            export_keys = meaningful_node_keys(
                scaled, node_enabled, include_all=show_all_nodes,
                include_cst=not already_managed)
            # Preview still renders the full chain so FINAL stays
            # judgeable; only the export omits CST/disabled nodes.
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
            sel_idx = displayed_keys.index(selected)
            nav1.button("← Previous node", key="prev_node",
                        disabled=sel_idx == 0, use_container_width=True,
                        on_click=_select_node,
                        args=(displayed_keys[max(0, sel_idx - 1)],))
            nav2.button("Next node →", key="next_node",
                        disabled=sel_idx == len(displayed_keys) - 1,
                        use_container_width=True, on_click=_select_node,
                        args=(displayed_keys[min(len(displayed_keys) - 1,
                                                  sel_idx + 1)],))
            # Selected node detail, directly under the node list.
            _mask_cache = cache.setdefault("mask_advice", {})
            _mask_key = json.dumps(scaled.to_dict(), sort_keys=True,
                                   default=str)
            if _mask_key not in _mask_cache:
                _mask_cache.clear()
                _mask_cache[_mask_key] = residual_grid_advice(
                    analysis_image(ref_prev),
                    analysis_image(predicted))
            mask_advice = _mask_cache[_mask_key]
            recipe = build_recipe(ref_analysis, clip_analysis, scaled, profile,
                                  make, model, mask_advice=mask_advice,
                                  calibration=calibration,
                                  tone_mapping_in=tone_mapping_in,
                                  tone_mapping_out=tone_mapping_out,
                                  node_enabled=node_enabled)
            recipe.active_keys = list(export_keys)
            st.session_state["cm_recipe"] = recipe
            card = recipe.cards[node_keys.index(selected)]
            if selected in export_keys:
                card_heading = card.heading_for(
                    export_keys.index(selected) + 1)
            else:
                card_heading = (card.heading_for(sel_idx + 1)
                                + " — off, not exported")
            manual_tag = (' <span class="cm-badge warn">Partly manual'
                          '</span>' if selected in ("color_shifts",
                                                   "finishing") else "")
            st.markdown(
                f'<div class="cm-detail"><h4>{card_heading}{manual_tag}'
                '</h4></div>', unsafe_allow_html=True)
            if selected == "color_shifts":
                st.markdown('<div class="cm-muted">Checklist: apply the '
                            'hue shifts by hand in Resolve '
                            '(Hue vs Hue / Hue vs Sat curves); the '
                            'PowerGrade leaves this node empty.</div>',
                            unsafe_allow_html=True)
            if selected == "finishing":
                st.markdown('<div class="cm-muted">Checklist: NR / '
                            'sharpen / grain / glow / halation are '
                            'manual in free Resolve; this node is '
                            'bypassed in the PowerGrade.</div>',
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

            if st.toggle("Before / after this node", False,
                         key="cm_show_before_after"):
                if selected == "cst_in":
                    before = downscale(render_raw, 480)
                    after = upto(idx, False)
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
                final_caption = "Not final — CST Out is off"
            elif off_labels:
                final_caption = "Checking with " + ", ".join(off_labels) + " off"
            else:
                final_caption = "Final Rec.709"
            st.markdown('<div id="cm-grade-anchor"></div>',
                        unsafe_allow_html=True)
            if st.session_state.get("cm_scrolled_for") != cache_key:
                st.session_state["cm_scrolled_for"] = cache_key
                st.components.v1.html(
                    "<script>window.parent.document"
                    ".getElementById('cm-grade-anchor')"
                    "?.scrollIntoView({behavior:'smooth',"
                    "block:'start'});</script>", height=0)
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
            _jpeg = cache.setdefault("static_jpeg", {})
            if "ref" not in _jpeg:
                _jpeg["ref"] = image_to_jpeg_bytes(ref_prev)
                _jpeg["base"] = image_to_jpeg_bytes(clip_base)
            s1, s2 = st.columns(2)
            s1.image(_jpeg["ref"], caption="Reference",
                     use_container_width=True)
            s2.image(_jpeg["base"],
                     caption="Converted Rec.709, no grade",
                     use_container_width=True)
            with st.expander("Wipe — converted / final"):
                if st.toggle("Show wipe", False, key="cm_show_wipe"):
                    wipe = st.slider("Wipe position", 0, 100, 50) / 100.0
                    h = min(clip_base.shape[0], final_img.shape[0])
                    w = min(clip_base.shape[1], final_img.shape[1])
                    split = int(w * wipe)
                    wipe_img = final_img[:h, :w].copy()
                    wipe_img[:, :split] = clip_base[:h, :split]
                    st.image(image_to_jpeg_bytes(wipe_img),
                             use_container_width=True)
            with st.expander("Scopes"):
                if st.toggle("Show scopes", False, key="cm_show_scopes"):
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

            # ---- Send to DaVinci: three clean option cards (v2.8) ----
        n_nodes = len(export_keys)
        st.markdown(
            '<div class="cm-send-head"><h3>3 · Send to DaVinci</h3></div>'
            f'<p class="cm-send-sub">{n_nodes} nodes for this clip — '
            'neutral steps are left out. Pick one way in:</p>',
            unsafe_allow_html=True)
        resolve_version = st.text_input(
            "Your DaVinci Resolve version",
            value=last.get("resolve_version", "21.2.1"),
            key="cm_resolve_version",
            help="PowerGrade .drx was tested in free Resolve "
                 + ", ".join(config.RESOLVE_TESTED_VERSIONS) + ".")
        _write_json(LAST_SELECTION_FILE,
                    {"make": make, "model": model, "profile": profile_key,
                     "resolve_version": resolve_version})
        if resolve_version.strip() not in config.RESOLVE_TESTED_VERSIONS:
            st.warning(
                f"PowerGrade .drx is untested in Resolve "
                f"{resolve_version} (tested: "
                f"{', '.join(config.RESOLVE_TESTED_VERSIONS)}). Run the "
                "Self-test below first; LUT and checklist always work.")
        st.markdown(
            '<div class="cm-muted">Apply Grade replaces the clip\'s '
            'existing nodes — append instead if your Resolve offers it. '
            'CST nodes are '
            + ("<b>skipped</b> (already color managed)."
               if already_managed else "<b>included</b>.")
            + ' Finishing, if present, is bypassed/manual in free '
            'Resolve (no Studio effects are generated). To reuse on '
            'other clips: select them, apply the same still, then '
            'touch up exposure per shot.</div>', unsafe_allow_html=True)
        drx_key = json.dumps(
            {"params": scaled.to_dict(), "enabled": node_enabled,
             "export_keys": export_keys,
             "profile": profile_key, "calibration": calibration},
            sort_keys=True, default=str)
        with st.container(border=True, key="cm_send_power"):
            st.markdown(
                '<span class="cm-card-badge">Recommended · Automatic</span>'
                '<p class="cm-card-title">PowerGrade node tree</p>'
                f'<p class="cm-card-desc">Resolve builds the '
                f'{n_nodes}-node tree for you. Nothing to type.</p>'
                '<ol class="cm-mini-steps">'
                '<li>Download the ZIP and unzip it — keep the '
                '.drx + .dpx pair inside its folder.</li>'
                '<li>Resolve: Color page &gt; Gallery &gt; PowerGrade '
                'album &gt; right-click &gt; Import &gt; select the '
                '.dpx (Options &gt; DPX if grayed out).</li>'
                '<li>Right-click the still &gt; Apply Grade.</li></ol>',
                unsafe_allow_html=True)
            def _build_powergrade():
                cached = st.session_state.get("cm_powergrade")
                if cached and cached[0] == drx_key:
                    return cached[1]
                data = build_powergrade_zip(
                    scaled, profile, predicted, node_enabled,
                    calibration, include_keys=export_keys)
                st.session_state["cm_powergrade"] = (drx_key, data)
                return data

            if IS_MAC_APP:
                download_control(
                    f"Save PowerGrade ZIP ({n_nodes} nodes) "
                    "to Downloads",
                    _build_powergrade, "colormatch-grade.zip",
                    "application/zip", key="dl_powergrade",
                    type="primary",
                    cache_token=f"powergrade:{drx_key}",
                    help="One click: builds the .drx + .dpx pair "
                         "and saves the ZIP to your Downloads "
                         "folder.")
            else:
                if st.button("Prepare PowerGrade ZIP",
                             key="prepare_powergrade", type="primary",
                             use_container_width=True):
                    try:
                        _build_powergrade()
                    except Exception:
                        st.error("PowerGrade could not be built. "
                                 "The LUT and editable node paths "
                                 "still work.")
                powergrade = st.session_state.get("cm_powergrade")
                if powergrade and powergrade[0] == drx_key:
                    download_control(
                        f"Download PowerGrade ZIP ({n_nodes} nodes)",
                        powergrade[1], "colormatch-grade.zip",
                        "application/zip", key="dl_powergrade",
                        type="primary",
                        cache_token=f"powergrade:{drx_key}")
                elif powergrade:
                    st.markdown('<div class="cm-muted">Grade '
                                'changed — prepare the PowerGrade '
                                'again.</div>', unsafe_allow_html=True)

        with st.expander("Other ways — Fast LUT / Editable nodes"):
            card_lut, card_nodes = st.columns(2, gap="medium")
            with card_lut, st.container(border=True, key="cm_send_lut"):
                st.markdown(
                    '<span class="cm-card-badge ghost">Fast · 3 nodes</span>'
                    '<p class="cm-card-title">Fast LUT path (3 nodes)</p>'
                    '<p class="cm-card-desc">One LUT node between CST In '
                    'and CST Out. Quick, less editable.</p>'
                    '<ol class="cm-mini-steps">'
                    '<li>CST In node (camera profile &gt; DWG).</li>'
                    '<li>LUT node — apply the .cube file.</li>'
                    '<li>CST Out node (DWG &gt; Rec.709).</li></ol>',
                    unsafe_allow_html=True)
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
                with st.expander("LUT checklist"):
                    for i, step in enumerate(lut_steps):
                        st.checkbox(f"{i + 1}. {step}", key=f"lut_step_{i}")
                def _build_package():
                    cached = st.session_state.get("cm_package")
                    if cached and cached[0] == drx_key:
                        return cached
                    lut_text = generate_cube_lut(
                        scaled, intensity=1.0,
                        separate_skin=separate_skin,
                        tone_mapping_in=tone_mapping_in,
                        tone_mapping_out=tone_mapping_out)
                    powergrade_zip = build_powergrade_zip(
                        scaled, profile, predicted, node_enabled,
                        calibration, include_keys=export_keys)
                    buf = _io_module.BytesIO()
                    with zipfile.ZipFile(buf, "w",
                                         zipfile.ZIP_DEFLATED) as z:
                        with zipfile.ZipFile(_io_module.BytesIO(
                                powergrade_zip)) as pz:
                            for name in pz.namelist():
                                z.writestr(name, pz.read(name))
                        z.writestr("colormatch.cube", lut_text)
                        z.writestr("recipe.md", recipe.to_markdown())
                        z.writestr("recipe.txt", recipe.to_markdown())
                        z.writestr("final_rec709.jpg",
                                   image_to_jpeg_bytes(predicted, 92))
                        z.writestr("reference.jpg",
                                   image_to_jpeg_bytes(ref_prev, 92))
                        z.writestr(
                            "README.txt",
                            "Automatic: colormatch-grade/ PowerGrade "
                            "— see its README.txt.\nFast LUT: CST In "
                            "node, LUT node, CST Out node.\nEditable: "
                            f"build the {n_nodes} nodes from "
                            "recipe.md.\n")
                    result = (drx_key, lut_text, buf.getvalue())
                    st.session_state["cm_package"] = result
                    return result

                if IS_MAC_APP:
                    download_control(
                        "Save .cube LUT to Downloads",
                        lambda: _build_package()[1],
                        "colormatch.cube", "text/plain",
                        key="dl_lut_fast",
                        cache_token=f"lut:{drx_key}")
                    download_control(
                        "Save package ZIP to Downloads",
                        lambda: _build_package()[2],
                        "colormatch_package.zip", "application/zip",
                        key="dl_package",
                        cache_token=f"package:{drx_key}",
                        help="PowerGrade + LUT + recipe + stills.")
                else:
                    if st.button("Prepare LUT + package",
                                 key="prepare_package",
                                 use_container_width=True):
                        try:
                            _build_package()
                        except Exception:
                            st.error("Package could not be built. "
                                     "The recipe values still work "
                                     "in Resolve.")
                    package = st.session_state.get("cm_package")
                    if package and package[0] == drx_key:
                        download_control(
                            "Download .cube LUT", package[1],
                            "colormatch.cube", "text/plain",
                            key="dl_lut_fast",
                            cache_token=f"lut:{drx_key}")
                        download_control(
                            "Download package ZIP", package[2],
                            "colormatch_package.zip",
                            "application/zip", key="dl_package",
                            cache_token=f"package:{drx_key}")
                    elif package:
                        st.markdown('<div class="cm-muted">Grade '
                                    'changed — prepare the package '
                                    'again.</div>',
                                    unsafe_allow_html=True)

            with card_nodes, st.container(border=True, key="cm_send_nodes"):
                st.markdown(
                    '<span class="cm-card-badge ghost">Manual · Editable</span>'
                    '<p class="cm-card-title">Editable nodes path</p>'
                    f'<p class="cm-card-desc">Build the {n_nodes} nodes '
                    'yourself, one at a time. Full control.</p>',
                    unsafe_allow_html=True)
                done = [bool(st.session_state.get(f"done_{k}", False))
                        for k in export_keys]
                st.progress(sum(done) / len(done),
                            text=f"{sum(done)} of {len(done)} nodes done")
                st.markdown(f"**Now: {card_heading}**"
                            + ("" if selected in export_keys else
                               " — turn it on to export it"))
                with st.expander("Node checklist — values to copy",
                                 expanded=True):
                    _render_card_simple(card, heading=False)
                    copy_text = "\n".join(
                        [card_heading, f"In Resolve: {card.resolve_location}"]
                        + [f"{k}: {v}" for k, v in card.steps])
                    st.code(copy_text, language=None)
                    st.checkbox(f"Done — {card_heading} copied in Resolve",
                                key=f"done_{selected}")
                    nb1, nb2 = st.columns(2)
                    nb1.button("← Previous", key="send_prev_node",
                               disabled=sel_idx == 0, use_container_width=True,
                               on_click=_select_node,
                               args=(displayed_keys[max(0, sel_idx - 1)],))
                    nb2.button("Next node →", key="send_next_node",
                               disabled=sel_idx == len(displayed_keys) - 1,
                               use_container_width=True, on_click=_select_node,
                               args=(displayed_keys[min(
                                   len(displayed_keys) - 1, sel_idx + 1)],))

        # ---- bottom: secondary, collapsed ----
        _label("More tools")
        with st.expander("Grade health"):
            if st.toggle("Show grade health", False, key="cm_show_health"):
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
        with st.expander(f"Full recipe — {n_nodes} nodes for this clip"):
            if st.toggle("Show full recipe", False, key="cm_show_recipe"):
                for number, c in enumerate(recipe.active_cards, 1):
                    _render_card_simple(c, heading_text=c.heading_for(number))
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
            with e1:
                download_control("Recipe (Markdown)",
                                 recipe.to_markdown(),
                                 "colormatch_recipe.md",
                                 "text/markdown", key="dl_recipe_md",
                                 cache_token="recipe_md:"
                                 + _hash(recipe.to_markdown().encode()))
            with e2:
                download_control("Recipe (JSON)", recipe.to_json(),
                                 "colormatch_recipe.json",
                                 "application/json", key="dl_recipe_json",
                                 cache_token="recipe_json:"
                                 + _hash(recipe.to_json().encode()))
            lut_intensity = e3.slider("LUT intensity", 0, 100, 100) / 100.0
            if e3.checkbox("Generate LUT (.cube, color only, "
                           "between Node 01 and 10)"):
                try:
                    lut_text = generate_cube_lut(
                        scaled, intensity=lut_intensity,
                        separate_skin=separate_skin,
                        tone_mapping_in=tone_mapping_in,
                        tone_mapping_out=tone_mapping_out)
                    with e3:
                        download_control("Download LUT", lut_text,
                                         "colormatch.cube",
                                         "text/plain", key="dl_lut_export",
                                         cache_token="lut_export:"
                                         + _hash(lut_text.encode()))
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
            with p2:
                download_control("Download preset (JSON)",
                                 json.dumps(preset_data, indent=2),
                                 "colormatch_preset.json",
                                 "application/json", key="dl_preset",
                                 cache_token="preset:" + _hash(
                                     json.dumps(preset_data).encode()))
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
        with st.expander("PowerGrade Self-test + diagnostics"):
            _label("Self-test (run after a Resolve update)")
            st.markdown(
                '<div class="cm-muted">1) Download the self-test ZIP. '
                '2) Unzip, keep the pair in its folder. 3) Resolve: '
                'Gallery &gt; PowerGrade album &gt; Import the .dpx '
                '&gt; Apply Grade. Three nodes should appear. If it '
                'fails, use the LUT or checklist instead.</div>',
                unsafe_allow_html=True)
            def _build_selftest():
                if not st.session_state.get("cm_selftest"):
                    st.session_state["cm_selftest"] = \
                        build_selftest_zip()
                return st.session_state["cm_selftest"]

            if IS_MAC_APP:
                download_control(
                    "Save Self-test ZIP to Downloads", _build_selftest,
                    "colormatch-selftest.zip", "application/zip",
                    key="dl_selftest", cache_token="selftest")
            else:
                if st.button("Prepare Self-test ZIP",
                             key="prepare_selftest"):
                    _build_selftest()
                if st.session_state.get("cm_selftest"):
                    download_control(
                        "Download Self-test ZIP",
                        st.session_state["cm_selftest"],
                        "colormatch-selftest.zip", "application/zip",
                        key="dl_selftest", cache_token="selftest")
            selftest_result = st.radio(
                "Self-test result in your Resolve",
                ["Not run", "Pass", "Fail"], horizontal=True,
                key="cm_selftest_result")
            if selftest_result != "Not run":
                _write_json(STATE_DIR / "selftest.json",
                            {"resolve_version": resolve_version,
                             "result": selftest_result})
                st.markdown(
                    f'<div class="cm-muted">Recorded: {selftest_result} '
                    f'on Resolve {resolve_version}.</div>',
                    unsafe_allow_html=True)
            _label("Diagnostics (no images)")
            diagnostics = {
                "version": APP_VERSION, "profile": profile_key,
                "calibration_status": calib_status,
                "resolve_version": resolve_version,
                "tested_resolve": list(config.RESOLVE_TESTED_VERSIONS),
                "nodes_exported": export_keys,
                "already_managed": already_managed,
                "confidence": confidence.level,
            }
            st.code(json.dumps(diagnostics, indent=2), language="json")
            download_control(
                "Download diagnostics (.txt)",
                json.dumps(diagnostics, indent=2),
                "colormatch-diagnostics.txt", "text/plain",
                key="dl_diagnostics",
                cache_token="diagnostics:" + _hash(
                    json.dumps(diagnostics, sort_keys=True).encode()))
        _changelog()
        _how_to_apply()


    _grade_workspace()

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
**PowerGrade (recommended):** Send to DaVinci > Prepare PowerGrade
ZIP > Download. Unzip, keep the .drx + .dpx pair inside its folder.
Resolve Color page > Gallery > PowerGrade album > right-click >
Import > select the .dpx (Options > DPX if grayed out) >
right-click the still > Apply Grade. Only the nodes your clip
needs appear — not always 10 — numbered in order, CST In first
and CST Out last.

**Manual alternative:**
1. Color page. Create serial nodes in the order shown in the node
   list (adaptive: neutral steps are omitted; Advanced > Show all
   nodes brings back the full 10 if you want them).
2. First and last nodes: **Color Space Transform** effect, values
   from the node detail panel.
3. Grading nodes between them: type the values shown for each node.
4. Masks/power windows by hand where advised; finish skin by eye.
5. Export a graded still and use Re-check at the bottom of this page.

The PowerGrade is a strong starting point; hue shifts and
finishing are manual if present. This is a strong starting point; masks and final finishing are yours.
""")


if __name__ == "__main__":
    main()
