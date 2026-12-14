# ColorMatch: Project Brief for Claude Code

Read this whole file before doing anything. It is the full specification for the tool I want built. Work in milestones, run tests after each one, and make a git commit after each milestone. Before writing any code, show me a short plan and ask me about anything in the "MY DETAILS" section that is still blank.

---

## 0. MY DETAILS (fill in, or ask me if blank)

- Camera / phone I shoot on: `TO FILL`
- Footage type: `TO FILL` (LOG / flat, or normal color such as Rec.709 / iPhone standard)
- Mac model and macOS version: `TO FILL`
- DaVinci Resolve version: `TO FILL` (Help > About). It is the FREE version.
- Kind of reference images I usually use: `TO FILL` (film stills, ads, social media screenshots, etc.)
- Comfort level: I can run commands in Terminal if you tell me exactly what to type. I am not a programmer.

---

## 1. What I want

A local macOS tool that helps me match the look of a reference image to my own video clip, **step by step, one DaVinci Resolve node at a time** (exposure first, then white balance, then contrast, and so on). I know it will not be 100% accurate. I want it to be a fast, reliable starting point so I grade more efficiently.

The tool analyzes a reference image and a still frame from my clip, then produces a **recipe**: one card per Resolve node, telling me exactly what to set and why. It also shows a predicted preview, scopes, and a **re-check loop** where I export a graded still from Resolve and the tool tells me what is still different from the reference.

### Hard constraints (learned from research, do not ignore)

- I use **free** DaVinci Resolve. External scripting is Studio-only. Reports say free Resolve 21.1 even removed Python scripting from the Workspace > Scripts menu. **The tool must not depend on controlling Resolve in any way.**
- Even where scripting works, the Resolve API cannot create nodes or draw masks. So node creation and masks are done by me by hand. The tool only tells me what to do.
- A single reference image cannot give an exact match (different content, usually compressed 8-bit). The tool measures the look and pushes toward it. Say so in the README and the UI.
- Must run fully offline. No network calls, no accounts, no cloud services.
- Resolve's own controls (Temperature, Tint, Contrast, etc.) do not map 1:1 to physical units. All conversion constants must live in `config.py`, clearly commented, so they can be calibrated by testing against real Resolve results.

---

## 2. Tech stack

- Python 3.12, virtual environment in `.venv`
- Streamlit for the UI (v1)
- numpy, opencv-python, scikit-image, Pillow, matplotlib
- ffmpeg (installed with Homebrew) to extract frames from video files
- pytest for tests
- `run.sh`: creates the venv if missing, installs `requirements.txt`, launches the app. Must work with one command: `./run.sh`
- `README.md`: setup, usage, limitations, and how to calibrate

Keep the analysis engine in **pure functions with no UI code**, so a native Mac UI can replace Streamlit later.

### Suggested structure

```
ColorMatch/
  run.sh
  requirements.txt
  README.md
  ColorMatch_Brief.md        (this file)
  colormatch/
    config.py                (all calibration constants)
    io.py                    (load images, extract video frames, color handling)
    analysis.py              (measurements)
    pipeline.py              (adjustment steps = forward model)
    recipe.py                (numbers -> Resolve-style instructions + node plan)
    masks.py                 (mask suggestions, skin mask, region exclusion)
    scopes.py                (histogram, waveform, vectorscope)
    lut.py                   (.cube export)
    recheck.py               (compare graded still vs reference)
  app.py                     (Streamlit UI)
  tests/
  samples/                   (my reference, clip frame, later test.drx)
  drx/
    inspect_drx.py           (phase 2, see section 8)
```

---

## 3. Analysis engine (per image)

Support an optional rectangle to exclude regions (for example a big sky), and an automatic **skin-tone mask** (YCbCr range) that is excluded from white balance and hue statistics.

Measure:

- Luma percentiles: p1, p5, p25, p50, p75, p95, p99 (computed in linear light after sRGB / Rec.709 decoding).
- Median and mean RGB in shadows, midtones and highlights.
- Color cast: mean Lab a* (green-magenta) and b* (blue-yellow) in midtones.
- Contrast: spread between percentiles, and the slope of the tone curve around the median.
- Saturation: mean chroma overall, and mean chroma plus mean hue shift per hue range (12 bins).
- Split tone: mean a*, b* in the darkest 20% vs the brightest 20% of pixels.
- Black point and white point (p1 and p99). Flag faded blacks and clipped highlights.
- Heuristic detection of finishing looks: grain (high-frequency noise level), glow/bloom (highlight bleed), vignette (edge vs center brightness). These feed optional parallel-node suggestions only.

**LOG warning:** if the clip frame looks like LOG (very low contrast, lifted blacks, washed out), warn me and tell me to analyze a still taken **after** my Resolve color space transform (so the tool compares Rec.709-like images).

---

## 4. Pipeline (fixed order, forward model)

Each step is toggleable and has a 0-100% strength slider, plus a global strength slider. **The same functions produce both the preview image and the recipe numbers**, so the recipe always matches what the preview shows.

1. **Exposure**: gain in stops from the median luma ratio (reference vs clip). Cap at +/-3 stops.
2. **White balance**: temperature and tint, from the midtone a*/b* difference, excluding skin.
3. **Contrast**: adjust slope around a pivot so the percentile spread matches.
4. **Highlights and shadows / black and white points**: black point, white point, lift, highlight roll-off.
5. **Saturation**: global saturation match.
6. **Color shifts**: hue and saturation changes per hue range (for example greens toward teal, skin warmer), with skin protection toggle.
7. **Split toning**: shadow tint and highlight tint.
8. **Finishing** (suggestions only): grain, glow, vignette as optional parallel nodes.

---

## 5. Recipe cards (one per step)

Each card must show:

- Step number and **suggested node label** (for example `01 Exposure`, `02 White Balance`)
- Reference value, my clip value, and the delta
- The instruction in Resolve terms: stops of exposure, Temp/Tint amount and direction, Contrast and Pivot, Lift/Gamma/Gain direction, Saturation %, Hue vs Hue / Hue vs Sat adjustments
- Also give the equivalent as Offset/Gain RGB direction where useful (Temp/Tint units are approximate)
- A one-sentence "why" note

Also output a **node tree plan**:

- Serial nodes in order (the steps above)
- Which effects belong in a **parallel node** (grain, glow, vignette) and how to mix them
- **Where a mask is likely needed.** Compare a coarse 4x4 grid of luminance/color residuals after matching and give advice such as "gradient from the top, the sky is darker in the reference". Masks are advice only, the tool cannot create them.

---

## 6. UI (Streamlit)

- Drag-and-drop for the reference image and the clip frame (or a video file: pick a frame with a slider)
- Overall strength slider, per-step toggles and sliders
- Region box selection to exclude areas from analysis
- Side-by-side: reference / original clip / predicted result, with a wipe slider
- RGB histogram, waveform and vectorscope for reference, original and predicted result
- Recipe cards below, each with a before/after toggle for that step
- A short plain-language "How to apply this in Resolve" section: create labeled nodes in this order, then set the values

### Re-check loop

A second upload box for **"my graded still exported from Resolve"**. Compare it to the reference using the same measurements and output the remaining differences as next adjustments (for example "0.3 stops too dark", "slightly too warm", "highlights clipped"). Include an optional "calibration" mode: I tell the tool what I typed into a Resolve control and it adjusts the constants in `config.py` accordingly.

---

## 7. Exports

- Recipe as JSON and as Markdown (readable notes, one section per node)
- 33-point `.cube` LUT of the full pipeline, with an intensity option (works in free Resolve as a quick starting point)
- Save and load presets

---

## 8. Phase 2: DRX grade files (DO NOT build yet)

Resolve stores grades in `.drx` files (exported from the Gallery together with a `.dpx` thumbnail; both files are needed to import). If I can generate a `.drx` file, I could import it into the Gallery and apply it to a clip, which would create all the labeled nodes for me.

Do not guess the format. For now only create `drx/inspect_drx.py`, which parses a sample file at `samples/test.drx` and prints its structure (node names, values, anything readable). Only after I confirm a real sample exists should you propose a writer. Unknowns to test: whether a generated file imports into free Resolve, whether node names and values are preserved, and whether curves, per-color adjustments and masks can be included.

---

## 9. Quality requirements

- Unit tests with **synthetic images**: apply a known exposure, contrast and temperature change to an image and check the engine recovers it within tolerance.
- Clear, friendly error messages (missing ffmpeg, unreadable file, tiny image).
- Handle large images efficiently (downscale for analysis, keep full resolution for LUT-free previews only if fast).
- No network calls. No telemetry.
- Comment `config.py` heavily so I can tune constants.
- After each milestone, tell me **exactly** how to run and test it and what to look for.

---

## 10. Milestones

- **M0**: Plan and questions. Confirm my details from section 0.
- **M1**: Project scaffold, `run.sh`, `io.py` (load images, extract video frames with ffmpeg), first tests.
- **M2**: Analysis engine plus tests.
- **M3**: Pipeline steps (forward model) plus tests, with a simple preview.
- **M4**: Recipe cards and node tree plan, including mask suggestions and finishing detection.
- **M5**: Streamlit UI plus scopes.
- **M6**: Re-check loop and calibration mode.
- **M7**: Exports (JSON, Markdown, .cube LUT, presets).
- **M8**: `drx/inspect_drx.py` (only if `samples/test.drx` exists), then a proposal for phase 2.

Commit after each milestone with a clear message. Stop after each milestone and wait for me to test before starting the next.

---

## 11. Background (for context, no action needed)

- Resolve's Gallery "Still" holds a clip's node structure. Exporting gives a `.drx` (grade) and a `.dpx` (thumbnail). Import with right-click in the Gallery, then apply to a clip by middle-click or right-click > Apply Grade.
- A commercial plugin, Pocket Grade with CopyCat, does a similar job inside Resolve Studio. It builds nodes from its own ten prepared looks (my inference from its documentation), so it is not an exact measured match. I do not want to buy it, and ColorMatch should not copy it. The goal here is a measured, step-by-step, explainable match with every value visible.
