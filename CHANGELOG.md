# Changelog

## 2.10.5

- PowerGrade Resolve-match calibration: WB Gain wheel now
  calibrated at the scene's own DI level (contrast pivot x 0.85)
  instead of DI 0.45, which under-delivered blue/green on dark
  scenes (teal missing, warm brown in Resolve vs teal preview).
- Node 07 hue shifts and skin tint have no writable controls in
  the PowerGrade format, so their net teal direction is folded
  (capped) into the Gain wheel, Saturation, and Split Toning.
  Recipe numbers now come from the same resolve_values() as the
  .drx, so manual and PowerGrade values always agree.

## 2.10.4

- PowerGrade purple-skin fix: white balance now writes Gain-wheel
  RGB converted from the preview linear gains (Temp/Tint stay 0),
  instead of Temp/Tint from the old Lab-delta scale that
  under-cooled strong teal grades (R0.59/G1.11/B1.41 became
  Temp -509/Tint -46; red skin survived + blue = purple).
  Manual recipe Temp/Tint now derive from gain ratios.
- Top title/version bar removed; layout fills the window,
  version in Settings/menu only.
- Split-toning Lift/Gain and custom-curve amounts scaled to the
  preview working-space strength (were 4x / ~3x too strong).

## 2.10.3

- UI structure: left sidebar owns Import/Sources (reference + clip
  drop/change, camera make/model/profile, auto-crop, already color
  managed, advanced import) with a prominent sticky "Grade my clip"
  button. Right panel is adjustments only (strength, separate skin,
  nodes, selected-node sliders/tools); Export step shows export
  options/checklist only, no duplicate import controls.
- Reference/converted thumbnails (and source/before-after images)
  show the full image with correct aspect (contain), no cover-crop
  cutting faces.

## 2.10.2

- macOS typography rebuilt on a strict SF Pro token system
  (Apple HIG sizes/weights/line heights, tracking 0, tabular
  numerals, consistent 28/32px controls). No stray font sizes,
  weights, or uppercase tracked labels.

## 2.10.1

- PowerGrade fix: curve point fields corrected to the proven Resolve
  template (Apply Grade could fall back to a single default node);
  envelope/DPX metadata restored to match Resolve exports; import
  instructions clarified (grayed files normal, Options > DPX, folder
  import, double-click is only compare wipe).
- UI polish: version in titlebar, cleaner sidebar, preview fills
  stage without black bands, symmetrical buttons.

## 2.10.0

- Mac app completely redesigned as a single-window desktop app
  (custom frontend + local backend, same grading engine): sidebar
  steps 1 Import / 2 Grade / 3 Export, no long scroll, import once
  then Change from the sidebar, final preview fixed in place at the
  correct aspect (no black blank area), clean single-border node
  rows with aligned toggles, and Save PowerGrade ZIP always visible
  in the bottom bar.
- Toggling a node updates only the preview image, like bypassing a
  node in Resolve; disabled nodes stay visible and greyed.
- The Streamlit web version (`./run.sh`) is unchanged in behaviour
  and remains the emergency fallback.

## 2.9.1

- Mac app downloads work: one click saves the PowerGrade ZIP (and
  LUT/package/recipe/preset/self-test/diagnostics) straight to
  Downloads, shows the saved path, and offers Reveal in Finder.
  Repeated clicks are safe and do not crash or duplicate.
- Disabled nodes stay visible in the list (greyed, same position)
  and can be turned back on, like bypassing a node in Resolve.
  Export still omits disabled/neutral nodes and renumbers there.
- Node toggles update only the preview in place — no whole-page
  reload, flash, or scroll jump.
- Cleaner Mac-style layout: 1 Import → 2 Grade → 3 Send to
  DaVinci, import collapses after grading but stays changeable,
  one primary PowerGrade download, consistent centered controls.

## 2.9.0

- Safety fixes: already-color-managed toggle (no double CST), reference
  black-bar auto-crop, Calibrated/Estimated profile badges, iPhone
  HDR/HLG warning, PowerGrade Self-test.
- macOS app: native window, instant splash, fast startup, DMG build.
- Fully offline — no web fonts.

## 2.8.0

- Modern professional UI.
- Adaptive node count: only the nodes a clip needs.
- Send to DaVinci: PowerGrade, Fast LUT, or editable nodes.

## 2.7.0

- PowerGrade (.drx + .dpx) export: automatic node tree in free Resolve.
- Low-light-aware exposure that preserves mood and deep blacks.

## 2.6.0

- Faster analysis, undo/redo, guided start, match-confidence note.
- Send to DaVinci checklists and package ZIP.

## 2.5.0

- Editable sliders, Versions A/B/C, skin protection, false color,
  clipping and skin-qualifier views, curves, film finishing.

## 2.2.0

- Clean single-page UI: viewer left, nodes right, simple instructions.

## 2.0.0

- Cached estimation and rendering; node toggles in about a second.
- Scopes: vectorscope, waveform, histogram.

## 1.8.0

- Converter calibrated to DaVinci CST (S-Log to Rec.709), node
  toggles, noise reduction and sharpen.
