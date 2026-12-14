# ColorMatch — Finalized v1 Specification (M0 complete)

Status: M0 answers received 2026-12-14. Ready to build on user's go-ahead.
Repo: `thisisazmain/ColorMatch` (private)
Source brief: `ColorMatch_Brief.md` (uploaded 2026-12-14)

## What it is

A local macOS tool that helps match the look of a reference image to the
user's own video clip, step by step, one DaVinci Resolve node at a time.
It analyzes a reference image and a frame from the user's clip, then
produces a recipe: one card per Resolve node with exact values and a "why",
a predicted preview, scopes, a node-tree plan, mask advice, and a re-check
loop (export a graded still from Resolve; the tool reports what is still
different). Exports: recipe JSON + Markdown, 33-point `.cube` LUT, presets.

Expectation set by the user: the app should do as much as it reasonably
can; the user will handle the last ~10–15% themselves (masks, finishing,
final judgment). It is a fast starting point, not a guaranteed exact match.

## User and setup (confirmed)

- Camera: Sony ZV-E10. Sometimes S-Log2, sometimes S-Log3.
  Personally uses S-Gamut3.Cine with S-Log3.
- Also shoots iPhone and normal Rec.709 Android sometimes.
- Mac: MacBook Pro with M1 (macOS version not yet stated; not blocking —
  `run.sh` must check and print exact fix commands if anything is missing).
- DaVinci Resolve: free version, version 21 (exact minor not stated).
- Output: Rec.709, Gamma 2.4. Already uses CST nodes.
- Clips: usually MP4, sometimes MOV, usually 8-bit.
- References: film stills, movie/social-media screenshots, Pinterest-like
  photos; typically include people/skin.
- Not a programmer; can run Terminal commands if told exactly what to type.
- Will provide a real sample set (reference + clip frame) later for testing.
- Workflow preference: build the complete v1 prototype, then the user tests
  it and reports problems. Do NOT stop after each milestone for testing.
  (Milestone commits still happen internally; push the finished v1.)

## Camera / profile selection (hard requirement, overrides the brief)

- Never hard-code a camera or profile. The app asks the user for:
  camera make, camera model, and profile, per clip/session.
- v1 supported inputs:
  - Sony: S-Log2 (S-Gamut), S-Log3 (S-Gamut3.Cine default for this user,
    S-Gamut3 also selectable)
  - iPhone: normal (Rec.709-like) — model entered by user
  - Android / other: normal Rec.709 — make/model entered by user
- Design the selector so more brands/profiles can be added later without
  rewriting the engine.
- Remember the last selection as a preset/default.

## Color workflow decision (user said: go with the best)

Manual CST node chain in DaVinci YRGB (matches how the user already works):

1. `00 CST In` — Input: selected camera gamut/gamma
   (e.g. Sony S-Gamut3.Cine / Sony S-Log3; S-Log2 uses S-Gamut).
   Output: DaVinci Wide Gamut / DaVinci Intermediate.
   For iPhone/Android Rec.709 input, CST In converts Rec.709/Gamma 2.4
   (or the selected normal profile) into DaVinci Wide Gamut / Intermediate
   so all grading nodes behave the same way.
2. Grading nodes (recipe steps) sit between CST In and CST Out, working in
   DaVinci Wide Gamut / DaVinci Intermediate.
3. `99 CST Out` — Input: DaVinci Wide Gamut / DaVinci Intermediate.
   Output: Rec.709 / Gamma 2.4.

ColorMatch itself converts the selected input profile to a Rec.709-like
space for analysis and preview, so the reference and clip are compared
fairly, and the recipe cards include the exact CST In / CST Out settings
above. If the user instead supplies an already-converted still, they select
"already Rec.709" so nothing is converted twice. Warn if the image looks
like LOG but a non-LOG profile is selected (and vice versa).

## Online vs offline decision

- Core v1 runs fully locally: free, private, no account, no uploads.
  The core color measurements are math on pixels; being online would not
  make them more accurate.
- Architecture must not block optional online features later (for example
  smarter semantic masks or look description), but any future online feature
  must be opt-in, clearly labeled, and never upload footage without
  explicit consent. No paid API dependency in v1.

## Inputs (decided: both)

- Reference image: drag-and-drop (JPG/PNG/screenshot).
- Clip side: either a still frame image, OR a video file (MP4/MOV) with a
  frame-picker slider (ffmpeg extraction). Both paths supported in v1.
- Optional exclude-rectangle; automatic skin-tone mask excluded from white
  balance and hue statistics; skin protection in color shifts.
- Re-check: upload graded still exported from Resolve.

## Analysis and pipeline (from brief, confirmed)

Measurements: luma percentiles p1–p99 in linear light; median/mean RGB in
shadows/midtones/highlights; Lab a*/b* cast; contrast spread/slope;
saturation and per-hue chroma/hue shift (12 bins); split tone; black/white
points with faded-black/clipped-highlight flags; grain/glow/vignette
heuristics for optional finishing suggestions.

Pipeline order, each step toggleable with 0–100% strength plus global
strength; same functions drive preview and recipe numbers:
Exposure (±3 stops cap) → White balance → Contrast →
Highlights/shadows/black/white → Saturation → Per-hue color shifts →
Split toning → Finishing suggestions (grain/glow/vignette, parallel nodes).

Recipe cards: node label, reference value, clip value, delta, instruction
in Resolve terms (plus Offset/Gain RGB direction where useful), one-line
"why". Node-tree plan includes serial order, parallel finishing nodes, and
mask advice from a coarse residual grid. Masks are advice only.

Priority (decided for efficiency): recipe cards + preview first, scopes and
re-check second, LUT/exports included in v1 but secondary.

## Tech and quality (from brief, confirmed)

- Python 3.12, `.venv`, Streamlit UI, numpy, opencv-python, scikit-image,
  Pillow, matplotlib, ffmpeg, pytest. `./run.sh` one-command launch;
  checks prerequisites and prints exact install commands if missing.
- Analysis engine in pure functions, no UI code.
- All Resolve conversion constants in heavily commented `config.py`.
- Unit tests with synthetic images (known exposure/contrast/temperature
  changes must be recovered within tolerance).
- Friendly errors; downscale large images for analysis.
- Free Resolve constraint: never depend on controlling Resolve, scripting,
  creating nodes, or drawing masks.
- Phase 2 `.drx`: do not build a writer. Inspector only if a real sample
  exists; out of scope for v1.

## Build plan (complete v1, then user tests)

1. Scaffold: structure, `run.sh`, requirements, README, brief + spec in repo.
2. IO: image loading, video frame extraction, profile conversion
   (Sony S-Log2/S-Gamut, S-Log3/S-Gamut3.Cine, S-Log3/S-Gamut3,
   Rec.709 normal) to Rec.709-like analysis space.
3. Analysis engine + synthetic tests.
4. Pipeline forward model + preview + tests.
5. Recipe cards, CST In/Out cards, node-tree plan, mask/finishing advice.
6. Streamlit UI: selectors (make/model/profile/gamut), uploads, frame
   picker, sliders/toggles, side-by-side + wipe, scopes, recipe cards,
   "How to apply in Resolve" section.
7. Re-check loop + calibration notes/constants.
8. Exports: JSON, Markdown, `.cube` LUT, presets.
9. Final test pass, README with exact run/test instructions, commit + push
   to `thisisazmain/ColorMatch`, hand over for user testing.

## Still unknown (not blocking v1)

- Exact macOS version; exact Resolve 21 minor version.
- iPhone model / whether Apple Log is ever used; Android model(s).
- Real sample set for calibration (user will provide later).
