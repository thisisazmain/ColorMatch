#!/usr/bin/env bash
# ColorMatch launcher — one command: ./run.sh
#
# What this script does:
#   1. Checks Python and ffmpeg, and prints exact install commands if
#      something is missing. It NEVER installs system software silently.
#   2. Creates a local .venv folder (first run only) and installs the
#      Python packages from requirements.txt into it. This needs internet
#      the first time only; the app itself runs fully offline afterwards.
#   3. Starts ColorMatch and opens it in your browser.
set -e
cd "$(dirname "$0")"

# --- Find a suitable Python (3.12 preferred, 3.10+ accepted) -------------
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
  echo "Install it on a Mac by opening Terminal and typing:"
  echo "    brew install python@3.12"
  echo "If Homebrew is not installed yet, install it first from https://brew.sh"
  echo "Then run ./run.sh again."
  exit 1
fi
echo "Using Python: $($PYTHON --version) ($PYTHON)"

# --- Check ffmpeg (needed only for video frame picking) ------------------
if ! command -v ffmpeg >/dev/null 2>&1 || ! command -v ffprobe >/dev/null 2>&1; then
  echo ""
  echo "Note: ffmpeg was not found. ColorMatch will still work with still"
  echo "images, but picking a frame from a video file needs ffmpeg."
  echo "Install it by opening Terminal and typing:"
  echo "    brew install ffmpeg"
  echo ""
fi

# --- Create the virtual environment (first run only) ---------------------
NEED_INSTALL=0
if [ ! -x ".venv/bin/python" ]; then
  echo "First run: creating .venv and installing packages..."
  echo "(This can take a few minutes and needs internet this one time.)"
  "$PYTHON" -m venv .venv
  NEED_INSTALL=1
elif ! .venv/bin/python -c 'import streamlit, numpy, cv2, skimage, PIL, matplotlib' >/dev/null 2>&1; then
  # Packages are missing or broken, so (re)install them. This is the only
  # other case that needs internet; a normal launch stays fully offline.
  echo "Some ColorMatch packages are missing, installing them..."
  NEED_INSTALL=1
fi

if [ "$NEED_INSTALL" = "1" ]; then
  .venv/bin/python -m pip install --quiet --upgrade pip
  .venv/bin/python -m pip install --quiet -r requirements.txt
fi

echo ""
echo "Starting ColorMatch... your browser should open automatically."
echo "If it does not, open this address in your browser: http://localhost:8501"
echo "Press Ctrl+C in this Terminal window to stop ColorMatch."
echo ""
# gatherUsageStats=false: ColorMatch sends no telemetry, ever.
exec .venv/bin/python -m streamlit run app.py --browser.gatherUsageStats false
