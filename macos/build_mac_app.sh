#!/usr/bin/env bash
# Build ColorMatch.app + ColorMatch.dmg on your Mac — one command:
#
#     bash macos/build_mac_app.sh
#
# What it does:
#   1. Creates .venv-build and installs ColorMatch's packages plus
#      pywebview + PyInstaller (internet needed this one time).
#   2. Generates the app icon (macos/ColorMatch.icns).
#   3. Builds dist/ColorMatch.app (Apple Silicon, macOS 12+).
#   4. Ad-hoc code-signs it (free, personal use — no Apple Developer
#      account, no $99 notarization).
#   5. Creates dist/ColorMatch.dmg with an Applications shortcut.
#
# The app itself runs fully offline and writes nothing inside the .app.
set -euo pipefail
cd "$(dirname "$0")/.."  # repo root (this script lives in macos/)

if [ "$(uname -s)" != "Darwin" ]; then
  echo "This build must run on your Mac (it creates a macOS .app)."
  exit 1
fi
if [ "$(uname -m)" != "arm64" ]; then
  echo "Note: this Mac is not Apple Silicon (arm64); the app is built"
  echo "for the architecture of the Python below."
fi

# --- Find Python 3.12 (3.10+ accepted), same search as run.sh ----------
PYTHON=""
for candidate in python3.12 /opt/homebrew/bin/python3.12 /usr/local/bin/python3.12 python3.11 python3.10 python3; do
  if command -v "$candidate" >/dev/null 2>&1; then
    if "$candidate" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)'; then
      PYTHON="$candidate"
      break
    fi
  fi
done
if [ -z "$PYTHON" ]; then
  echo "Python 3.10 or newer was not found."
  echo "Open Terminal and type:"
  echo "    brew install python@3.12"
  echo "Then run:  bash macos/build_mac_app.sh"
  exit 1
fi
echo "Using Python: $($PYTHON --version) ($PYTHON)"

if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "Note: ffmpeg not found. The app still builds and works with"
  echo "still images; video frame picking needs:  brew install ffmpeg"
fi

# --- Build environment ---------------------------------------------------
# ALWAYS start clean. Reusing an old .venv-build/dist/build is how the
# first Mac build shipped NumPy 2.5.5 bundled by an old PyInstaller
# ("No module named 'numpy._core._exceptions'"). Deleting them forces
# the pinned set in macos/requirements-macos.txt to be installed fresh.
echo "Cleaning old build (dist, build, .venv-build)..."
rm -rf dist build .venv-build
echo "Creating .venv-build..."
"$PYTHON" -m venv .venv-build
echo "Installing pinned packages (internet needed)..."
.venv-build/bin/python -m pip install --quiet --upgrade pip
# ONLY the pinned macOS file -- NOT ../requirements.txt, which is
# unpinned for the web version and would pull incompatible versions.
.venv-build/bin/python -m pip install --quiet \
  -r macos/requirements-macos.txt
.venv-build/bin/python - <<'PYEOF'
import numpy, numpy._core._exceptions, cv2, streamlit
print("Pinned check OK: numpy", numpy.__version__)
PYEOF

# --- Matplotlib font-cache seed -------------------------------------------
# Scanning every system font takes >5s on macOS ("Matplotlib is
# building the font cache..."). Generate that cache HERE, once, on
# this Mac, and bundle it in the .app; the launcher installs it into
# ~/Library/Caches/ColorMatch/matplotlib before the server starts
# (pruning entries whose font files are gone), so launches never scan.
echo "Generating matplotlib font cache seed (one-time font scan)..."
rm -rf macos/fontcache-seed
mkdir -p macos/fontcache-seed
MPLBACKEND=Agg MPLCONFIGDIR="$PWD/macos/fontcache-seed" \
  .venv-build/bin/python - <<'PYEOF'
import json
from pathlib import Path

import matplotlib
from matplotlib import font_manager

seed_dir = Path("macos/fontcache-seed")
version = font_manager.FontManager.__version__
fontlist = seed_dir / f"fontlist-v{version}.json"
if not fontlist.is_file():
    raise SystemExit(f"font cache seed was not created: {fontlist}")
entries = len(font_manager.fontManager.ttflist) + \
    len(font_manager.fontManager.afmlist)
meta = {
    "matplotlib_version": matplotlib.__version__,
    "fontmanager_version": version,
    "fontlist_file": fontlist.name,
    "entries": entries,
}
(seed_dir / "fontlist-seed.meta.json").write_text(
    json.dumps(meta, indent=2) + "\n", encoding="utf-8")
print(f"Font cache seed OK: {fontlist} ({entries} fonts, "
      f"matplotlib {matplotlib.__version__})")
PYEOF

# --- Icon + app bundle ---------------------------------------------------
echo "Generating icon..."
.venv-build/bin/python macos/make_icon.py

echo "Building dist/ColorMatch.app (this takes a few minutes)..."
.venv-build/bin/python -m PyInstaller \
  --noconfirm --clean --distpath dist --workpath build \
  macos/ColorMatch.spec

# Smoke check: the compiled NumPy core must be inside the bundle.
# (This is the exact piece missing in the first Mac build.)
if ! find dist/ColorMatch.app -path "*numpy/_core*" \
      \( -name "_exceptions*" -o -name "_multiarray_umath*" \) \
      | grep -q .; then
  echo "ERROR: NumPy core is missing inside ColorMatch.app."
  echo "Do not install this build. Send this message back."
  exit 1
fi
echo "Bundle check OK: NumPy core present inside the app."

# Smoke check: the desktop frontend must be inside the bundle, or the
# Mac app window has no UI to load.
if ! find dist/ColorMatch.app -path "*desktop/index.html" | grep -q .; then
  echo "ERROR: desktop frontend (desktop/index.html) is missing inside ColorMatch.app."
  echo "Do not install this build. Send this message back."
  exit 1
fi
echo "Bundle check OK: desktop frontend present inside the app."

# Smoke check: the font-cache seed must be inside the bundle, or
# every launch pays the >5s system-font scan again.
if ! find dist/ColorMatch.app -name "fontlist-v*.json" | grep -q .; then
  echo "ERROR: matplotlib font cache seed is missing inside ColorMatch.app."
  echo "Do not install this build. Send this message back."
  exit 1
fi
echo "Bundle check OK: font cache seed present inside the app."

if [ ! -d "dist/ColorMatch.app" ]; then
  echo "Build finished but dist/ColorMatch.app is missing."
  echo "Copy the error text above and send it back."
  exit 1
fi

# --- Ad-hoc signature (free; personal use) -------------------------------
echo "Ad-hoc signing..."
codesign --force --deep --sign - dist/ColorMatch.app
codesign --verify --deep --strict dist/ColorMatch.app

# Smoke check: actually RUN the built app's import check. File
# presence checks above cannot catch a missing Python module (an
# excluded "unittest" once shipped a bundle that died on launch via
# matplotlib -> pyparsing.testing -> unittest). This imports
# unittest, pyparsing.testing, matplotlib.pyplot, NumPy core, cv2,
# Streamlit and every colormatch module inside the signed .app, and
# verifies the font-cache seed; any failure stops the build here,
# before a DMG is created.
echo "Running bundle import check inside ColorMatch.app..."
if ! dist/ColorMatch.app/Contents/MacOS/ColorMatch --bundle-check; then
  echo "ERROR: ColorMatch.app failed its import check (see above)."
  echo "Do not install this build. Send this message back."
  exit 1
fi
echo "Bundle check OK: imports inside the app."

# --- DMG with Applications shortcut --------------------------------------
echo "Creating dist/ColorMatch.dmg..."
STAGING="$(mktemp -d)"
trap 'rm -rf "$STAGING"' EXIT
cp -R dist/ColorMatch.app "$STAGING/"
ln -s /Applications "$STAGING/Applications"
rm -f dist/ColorMatch.dmg
hdiutil create -volname "ColorMatch" -srcfolder "$STAGING" \
  -ov -format UDZO dist/ColorMatch.dmg >/dev/null

echo ""
echo "=============================================================="
echo "Done:  dist/ColorMatch.app   and   dist/ColorMatch.dmg"
echo ""
echo "Next steps:"
echo "  1. Open dist/ColorMatch.dmg"
echo "  2. Drag ColorMatch onto the Applications folder in that window"
echo "  3. Open Applications, RIGHT-CLICK ColorMatch, choose Open,"
echo "     then click Open again. (One time only — macOS asks because"
echo "     this personal build is not notarized by Apple. After that,"
echo "     double-click works normally, and you can drag ColorMatch"
echo "     to your Dock.)"
echo "  4. Check the top of the window says VERSION 2.10.5."
echo ""
echo "If macOS still blocks it: Apple menu > System Settings >"
echo "Privacy & Security > scroll down > Open Anyway."
echo "=============================================================="
