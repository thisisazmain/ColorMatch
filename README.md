# ColorMatch — Match a Clip to a Reference Image in DaVinci Resolve

I shoot on a Sony ZV-E10, and I always have a reference image in mind — a film still, a screenshot, some look I want. Getting my clip close to that look in DaVinci Resolve used to take a lot of guessing. So I made ColorMatch. Give it your reference and a still from your clip, and it builds the grade for you — node by node, ready to use in Resolve.

It's free and runs fully on your Mac (Apple Silicon). No account, no upload, no telemetry. Your footage never leaves your computer.

<p align="center"><img src="docs/screenshots/colormatch.png" alt="ColorMatch matching a clip to a reference image in DaVinci Resolve — final Rec.709 preview and grade nodes" width="900"></p>

## Download

**[Download ColorMatch for Mac (DMG)](https://github.com/thisisazmain/ColorMatch/releases/latest)**

1. Open the DMG and drag **ColorMatch** to **Applications**.
2. Right-click ColorMatch → **Open** → **Open** (one time only).
   The app is not Apple-notarized yet, so macOS asks first.
   If blocked: **System Settings → Privacy & Security → Open Anyway**.
3. Open ColorMatch from Applications or the Dock.

Like a normal Mac app, with a full menu bar — **ColorMatch, File,
Edit, View, Window, Help**. **ColorMatch → Settings…** (⌘,) shows the
engine status and lets you restart it, open logs/cache, check for
updates, or quit completely. **⌘Q**, the red close button, and
Settings → **Quit ColorMatch Completely** all stop the engine and
exit fully (the Dock dot disappears). File → New Session (⌘N) starts
fresh; View has Reload (⌘R) and zoom.

## Use it — 3 steps

The Mac app is one window, no long scroll: your sources and **Grade my clip**
are on the left, the preview stays in the center, and adjustments/nodes are
on the right. Toggle a node and only the preview changes, like Resolve.
**Save PowerGrade ZIP** is always in the bottom bar.

1. **Add a reference image** — a film still, screenshot, or photo with the look you want.
2. **Add your clip** — an unedited still frame, or an MP4/MOV and pick a frame. Choose your camera profile.
3. **Send to DaVinci** — download the PowerGrade, import it in Resolve
   (Color page → Gallery → PowerGrade → Import → select the `.dpx`),
   then right-click the still → **Apply Grade**. Your nodes appear automatically.

Prefer manual control? ColorMatch also gives editable node values and a
`.cube` LUT. Only the nodes your clip needs are created — sometimes 4, sometimes 9.

## Supported footage

- Sony S-Log2 / S-Gamut
- Sony S-Log3 / S-Gamut3.Cine (calibrated)
- Sony S-Log3 / S-Gamut3
- iPhone normal and Android / other Rec.709 (estimated)
- Already converted to Rec.709, or already color-managed projects

Works with the **free** version of DaVinci Resolve. PowerGrade import is
tested in Resolve 21.2.1; after a Resolve update, run the in-app Self-test.

## Requirements

- Mac with Apple Silicon (M1 or newer), macOS 12 or newer
- DaVinci Resolve (free version is fine)
- `ffmpeg` only for picking frames from video files: `brew install ffmpeg`
  (still images work without it)

## Privacy

Everything runs on your Mac. Your images and clips are never uploaded.
No accounts, no telemetry, no web fonts. See [PRIVACY.md](PRIVACY.md).

## Honest limits

- It is a strong starting grade, not an exact match. Different scenes
  cannot match perfectly — you do the final touch, masks, and finishing.
- Only Sony S-Log3 / S-Gamut3.Cine is calibrated. Other profiles are
  labeled **Estimated** in the app. iPhone HDR/HLG footage is not
  specially handled.
- Color Shifts are left empty and Finishing (grain, glow, vignette) is
  bypassed for manual work in Resolve.

## Build from source / web fallback

```bash
git clone https://github.com/thisisazmain/ColorMatch.git
cd ColorMatch
./run.sh                 # web version in your browser (emergency fallback)
bash macos/build_mac_app.sh   # build dist/ColorMatch.app + .dmg yourself
```

First web run needs Python 3.12 and internet once to install packages
(`brew install python@3.12 ffmpeg`). After that it runs offline.

Tests: `.venv/bin/python -m pytest -q`

## FAQ

**Is ColorMatch free? Does it work with free DaVinci Resolve?**
Yes. ColorMatch is free, and the PowerGrade/node recipe works in the free version of DaVinci Resolve.

**Does my footage get uploaded anywhere?**
No. ColorMatch runs locally on your Mac. Your clips and reference images stay on your computer.

**Which cameras and log profiles are supported?**
Sony S-Log3 with S-Gamut3.Cine, Sony S-Log2, and normal Rec.709 from iPhone/Android. You select your camera and profile in the app — nothing is fixed to one profile.

**Does it replace a colorist?**
No. It builds a strong starting grade that matches your reference; you do the final masks and finishing touches in Resolve.

## License

[MIT](LICENSE) — free to use, copy, and modify.

Made by [thisisazmain](https://github.com/thisisazmain).

---

ColorMatch is an independent tool. It is not affiliated with or endorsed
by Blackmagic Design, Sony, or Apple. DaVinci Resolve is a trademark of
Blackmagic Design.
