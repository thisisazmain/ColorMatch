# ColorMatch

A application to match the reference color from just an image.

ColorMatch is a local Mac tool that helps you match the look of a reference
image (film still, movie/social-media screenshot, Pinterest photo) to your
own video clip, **step by step, one DaVinci Resolve node at a time**. It
measures both images and gives you a recipe: one card per node with exact
values and a one-line "why", a predicted preview, scopes, and a re-check
loop for after you grade.

It works with the **free** version of DaVinci Resolve. Since v2.7 it can
also generate a **PowerGrade** (.drx + .dpx pair): import it in the
Gallery PowerGrade album, Apply Grade, and the node tree is created on
your clip automatically — no typing values one by one. Since v2.8 the
node count is **adaptive**: only the nodes your clip actually needs
(CST In/Out always, plus grade steps with a meaningful effect) appear
in the app, the recipe and the PowerGrade, renumbered in order — a
simple clip might need 4 nodes, a complex one 9. Neutral steps are
left out; **Advanced / Tools > Show all nodes** brings back the full
10 if you want to force-enable one by hand. The manual
recipe and LUT paths are still there if you prefer them. Think of it as a fast,
explainable starting point that does most of the match, leaving you the
masks and final finishing to you by eye. Node 09 finishing includes Noise reduction (default 35) and Sharpen (default 25) sliders for dark LOG grain; they are preview-only spatial ops, excluded from the color-only LUT, with Resolve equivalents in the Node 09 recipe card.

Everything runs on your Mac. No accounts, no uploads, no telemetry,
no web fonts — fully offline.

**v2.9 safety fixes** (same design): "Project already color managed"
toggle skips CST In/Out so a managed project is never converted
twice, with a color-chain diagram; reference black bars/borders are
auto-cropped (toggleable) with an exclude-rectangle option; profiles
show **Calibrated** (Sony S-Log3/S-Gamut3.Cine only) or **Estimated**
badges, with an iPhone HDR/HLG warning; PowerGrade .drx is tested in
free Resolve **21.2.1** — after a Resolve update run the in-app
**Self-test** (Send to DaVinci > PowerGrade Self-test + diagnostics)
and fall back to the LUT/checklist if import fails. No autosave.

---

## Quick start (M1 MacBook Pro)

### 1. Get the code

In VS Code: **Source Control → Clone Repository**, paste
`https://github.com/thisisazmain/ColorMatch`, and open the cloned folder.
(Or on GitHub, use **Code → Download ZIP**, unzip it, and open that folder.)

### 2. Install the two prerequisites (one time)

Open **Terminal** (press `Cmd+Space`, type `Terminal`, press Enter) and type
these commands one at a time:

```bash
brew install python@3.12
brew install ffmpeg
```

If Terminal says `brew: command not found`, install Homebrew first from
https://brew.sh (copy the one command on that page into Terminal), then run
the two commands above.

### 3. Run ColorMatch

In Terminal, go into the ColorMatch folder and start it. If you cloned it
into your home folder, that is:

```bash
cd ~/ColorMatch
./run.sh
```

(If the folder is somewhere else, type `cd `, then drag the ColorMatch
folder into the Terminal window, press Enter, then type `./run.sh`.)

The first run creates a `.venv` folder and installs Python packages — this
takes a few minutes and needs internet **this one time**. After that,
ColorMatch runs fully offline. Your browser should open automatically; if
it does not, open http://localhost:8501 in your browser.

To stop ColorMatch, press `Ctrl+C` in the Terminal window. To start it again
later, just run `./run.sh` again.

### 4. Run the tests (optional, to check everything works)

```bash
cd ~/ColorMatch
.venv/bin/python -m pytest -q
```

You should see all tests pass. If anything fails, copy the error text and
send it back with a note about what you clicked.

---

## Mac app (ColorMatch.app — no Terminal, no browser)

You can build ColorMatch as a real Mac app you open from Applications
or the Dock. It is the **same v2.9** inside, in its own native window.
The web version is **not** removed or changed: `./run.sh` + browser
stays exactly as before, as an emergency fallback.
Building happens on your Mac, one command; it is free (personal build,
no Apple Developer account).

### 1. Update and build (one time, a few minutes)

In Terminal, inside the ColorMatch folder:

```bash
git pull
bash macos/build_mac_app.sh
```

Every build starts clean (old `dist`, `build`, `.venv-build` are
deleted) and installs the pinned package set in
`macos/requirements-macos.txt`, generates the icon, and produces
`dist/ColorMatch.app` and `dist/ColorMatch.dmg`. Before making the
DMG it runs the built app's own import check (`--bundle-check`:
unittest, pyparsing, matplotlib, NumPy, OpenCV, Streamlit, every
ColorMatch module, font-cache seed) and stops with an error if
anything is missing — look for `Bundle check OK: imports`. It
prints the next steps when it finishes. (Prerequisites are the same as above:
`brew install python@3.12` and, for video frame picking,
`brew install ffmpeg`.)

### 2. Install

1. Open `dist/ColorMatch.dmg`.
2. Drag **ColorMatch** onto the **Applications** folder in that window.
3. Open **Applications**, **right-click ColorMatch → Open**, then click
   **Open** again. This is one time only: macOS asks because this
   personal build is not notarized by Apple (that needs the paid
   $99/year developer program — not needed for your own Mac).
   If macOS still blocks it: Apple menu → **System Settings →
   Privacy & Security** → scroll down → **Open Anyway**.
4. After that, double-click works normally. Drag ColorMatch to your
   Dock if you like. Check the top of the window says **VERSION 2.9**.

### 3. Using / updating the app

- On launch a ColorMatch splash screen appears immediately while the
  engine starts behind it (a few seconds), then the workspace opens
  in the same window. The build bundles a pre-generated matplotlib
  font cache (generated on your Mac during the build), so launches
  do not rescan system fonts. If an older build left a bad cache
  behind, delete `~/Library/Caches/ColorMatch/matplotlib` once and
  relaunch — the app reseeds it automatically.
- Quit with the red window button or `Cmd+Q`; the engine stops with it.
- Your settings/presets/calibration stay in `~/.colormatch`, shared
  with the `./run.sh` version. Nothing is written inside the .app.
- To update after a new version: `git pull`, then
  `bash macos/build_mac_app.sh` again, and drag the new app over the old one
  in Applications (choose Replace).
- If the app window shows a "could not start" message, it names a log
  file in `~/Library/Logs/ColorMatch/` — send that file back with a
  screenshot.

---

## How to use it

1. **Tell it your camera** (left sidebar): make, model, and the profile
   this clip was shot in — Sony S-Log2 / S-Gamut, Sony S-Log3 /
   S-Gamut3.Cine, Sony S-Log3 / S-Gamut3, iPhone normal, Android/other
   Rec.709, or "already converted to Rec.709" if your still was exported
   after a CST in Resolve. Nothing is fixed; your last choice is remembered.
2. **Upload the reference image** and your **unedited** clip — either a
   still frame, or the MP4/MOV file and pick a frame with the slider.
3. **Check the preview.** The right image is the **final result in
   Rec.709** — the one you judge. The middle image is your clip in
   Rec.709 with no grade yet (Node 01 + Node 10 only). Use the **node
   toggles** above the preview to turn any node off and see the final
   image without it, like bypassing a node in Resolve. Adjust overall
   strength if the result looks too strong or too weak.
   Click any node (01-10) to see its exact Resolve values and adjust
   it with sliders (exposure, temperature/tint, contrast + custom
   curve, shadows/highlights, saturation, split intensity, and Node 09
   NR/sharpen/grain/glow/halation/vignette) — preview and recipe
   update live. Save looks as Versions A/B/C and flip between them;
   reset one node or all adjustments. Viewer modes above the final
   image check exposure (False color), crushed/clipped detail
   (Clipping), and skin-protection coverage (Skin qualifier, with a
   Skin protection % slider in the Grade panel).
4. **Send to DaVinci** (three option cards under the viewer; the
   heading shows how many nodes this clip needs):
   **PowerGrade node tree (recommended)**: Prepare
   PowerGrade ZIP, download, unzip, and keep the .drx + .dpx pair
   inside its `colormatch-grade` folder (importing loose files can
   fail). In Resolve: Color page > Gallery > PowerGrade album >
   right-click > Import > select the `.dpx` (Options > DPX if grayed
   out) > right-click the still > Apply Grade. Only the needed
   nodes appear on your clip, renumbered, with the current grade,
   node toggles and camera profile. Color Shifts (if present) is
   empty and Finishing (if present) is bypassed for manual work.
   Also **Fast LUT path (3 nodes)** — CST In node, LUT node, CST Out
   node, with a checklist and one-click package ZIP (PowerGrade +
   LUT + recipe + stills); or **Editable nodes path** — the same
   adaptive nodes one at a time with simple values, copy block,
   done checkbox and progress. Undo/Redo are
   in the Grade panel; a match-confidence note warns when the
   reference and clip are very different scenes. There is no
   autosave — Versions A/B/C and exports are how you keep a look.
5. **Apply the recipe in Resolve.** Create serial nodes in the order
   shown in the app for this clip (adaptive — e.g. `01 CST In` →
   `02 Exposure` → `03 Saturation` → `04 CST Out`); label each node
   as shown. The full possible tree is CST In, Exposure, White
   Balance, Contrast, Highlights/Shadows, Saturation, Color Shifts,
   Split Toning, Finishing, CST Out.
   - `CST In` (first node): Color Space Transform, Input = your camera gamut/gamma
     (the card shows the exact values), Output = DaVinci Wide Gamut /
     DaVinci Intermediate, Tone Mapping Method = DaVinci (the app
     default, calibrated to match this Resolve chain; keep the
     app's "CST In tone mapping" selector matched).
   - Grading nodes: type in the values from each card.
   - `CST Out` (last node): Color Space Transform, Input = DaVinci Wide Gamut /
     DaVinci Intermediate, Output = Rec.709 / Gamma 2.4, Tone Mapping
     Method = DaVinci (app default; keep the app's "CST Out tone
     mapping" selector matched to whatever you set here).
   - Optional `Finishing` (grain/glow/vignette) as a **parallel** node.
   - Add your own masks/power windows where the mask advice suggests.
5. **Re-check.** Export one graded still from Resolve, upload it in the
   Re-check section, and follow the remaining-difference advice.
6. **Export** the recipe as Markdown/JSON notes, or a `.cube` LUT for a
   quick one-node version of the look (see below). Save presets for your
   usual camera/profile combinations.

### Using the LUT instead of the recipe

The exported `.cube` LUT works in the DaVinci Wide Gamut / Intermediate
working space, so in Resolve apply it in a node **between** CST In
and CST Out (keep the two CST nodes). To make
Resolve see the LUT file: in Resolve, open **Settings (gear icon) → Color
Management → Open LUT Folder** (or right-click the LUTs panel → Open File
Location), copy `colormatch.cube` into that folder, then right-click the
LUTs panel and choose **Refresh**. The LUT then appears in the LUTs list;
drag it onto a node between CST In and CST Out. The recipe is still recommended for
real work because each step stays editable; the LUT is a fast shortcut.

---

## Honest limitations

- **PowerGrade limits.** The generated PowerGrade carries only the
  adaptive nodes for the clip (CST In/Out plus meaningful grade
  steps), with exposure, temperature/tint, contrast/pivot/curve,
  shadows/highlights, black/white lift/gain, saturation and split
  toning. Per-hue shifts are left empty (malformed hue curves can
  crash Resolve), Finishing NR/grain/glow/halation/vignette is
  bypassed for manual work, and skin-protection/separate-skin tint
  are not separate qualifier nodes. CST Tone Mapping is left at
  Resolve's default (DaVinci); set it manually if you use None.
  S-Gamut3.Cine was verified in free Resolve 21.2.1; check the CST In
  node after import for other profiles. Masks are still yours.
- **It is not an exact match.** A single reference image of a different
  scene, usually compressed 8-bit, cannot determine a perfect grade. It
  measures the look (brightness, contrast, cast, saturation, per-hue color,
  split tone) and pushes your clip toward it.
- **Resolve control values are approximate.** Temperature, Tint, Contrast
  and friends do not map 1:1 to physical units. All conversion constants
  live in `colormatch/config.py` (heavily commented) and can be calibrated
  — see below.
- **8-bit S-Log footage** (like the ZV-E10) bands and gets noisy when
  pushed hard. If a recipe suggests extreme moves, lower the strength.
- iPhone/Android "normal" footage is treated as Rec.709-like. HDR phone
  footage (HLG/Dolby Vision) is not specially handled in v1.
- Input stills/frames are treated as full-range signals, which matches
  ffmpeg frame extraction and stills exported from Resolve.

## Calibration (making the numbers match your Resolve)

If a step consistently over- or under-shoots in Resolve compared with the
preview, open the **Calibration** section at the bottom of the app and move
that step's multiplier (1.0 = default; lower = gentler suggestions). Saved
values live in `~/.colormatch/calibration.json` on your Mac. To change the
defaults in code, edit `colormatch/config.py` — every constant is commented
with which direction to move it.

## Troubleshooting

- **`./run.sh: Permission denied`** — type `chmod +x run.sh` once, then
  `./run.sh` again.
- **"Python 3.10 or newer was not found"** — run `brew install python@3.12`,
  then `./run.sh` again.
- **Video upload says ffmpeg was not found** — run `brew install ffmpeg`,
  restart ColorMatch. Still images work without ffmpeg.
- **Browser did not open** — open http://localhost:8501 manually. If that
  page is blank, check the Terminal window for errors and send them back.
- **The preview looks wrong / double-converted** — check the profile
  selector. A raw S-Log frame needs its S-Log profile selected; a still
  exported after CST in Resolve needs "Already converted to Rec.709".
  ColorMatch warns when the frame and the selected profile disagree.
- **Port already in use** — another copy of ColorMatch is still running.
  Press `Ctrl+C` in its Terminal window, or just use the already-open tab.

## Project structure

```
ColorMatch/
  run.sh                  one-command launcher
  requirements.txt
  README.md               this file
  ColorMatch_Brief.md     original brief
  SPEC.md                 finalized v1 specification
  app.py                  Streamlit UI (only file with UI code)
  colormatch/
    config.py             calibration constants (commented)
    color.py              S-Log2/S-Log3/Rec.709 profile conversion
    io.py                 image loading, ffmpeg frame extraction
    analysis.py           look measurements
    pipeline.py           adjustment estimation + preview forward model
    recipe.py             Resolve node recipe cards
    masks.py              skin mask, exclude rectangle, mask advice
    scopes.py             histogram / waveform / vectorscope
    lut.py                .cube LUT export
    recheck.py            graded-still comparison advice
  tests/                  synthetic-image and conversion tests
  samples/                your test files (git-ignored)
  drx/inspect_drx.py      phase 2 helper (inspect only, no writer)
```

The engine (`colormatch/`) is pure functions with no UI code, so a native
Mac UI could replace Streamlit later. Phase 2 (`.drx` grade files that
could create labeled nodes automatically) is intentionally not built yet:
it needs a real sample file and testing against free Resolve first.
