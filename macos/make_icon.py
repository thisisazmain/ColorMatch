"""Generate the ColorMatch app icon: amber "CM" on a dark rounded square.

Writes macos/ColorMatch.png (1024x1024 source). On a Mac it also builds
macos/ColorMatch.icns via iconutil, which PyInstaller puts in the .app.
Run by build_mac_app.sh; safe to run by hand:

    .venv-build/bin/python macos/make_icon.py
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PNG_PATH = HERE / "ColorMatch.png"
ICNS_PATH = HERE / "ColorMatch.icns"
SIZE = 1024
BACKGROUND = (23, 23, 23, 255)      # matches the v2.9 dark UI
AMBER = (245, 166, 35, 255)         # v2.9 accent
FONT_CANDIDATES = (
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
)


def _font(size: int):
    from PIL import ImageFont

    for candidate in FONT_CANDIDATES:
        if Path(candidate).exists():
            try:
                return ImageFont.truetype(candidate, size)
            except OSError:
                continue
    return ImageFont.load_default(size=size)


def render_icon(path: Path = PNG_PATH, size: int = SIZE) -> Path:
    from PIL import Image, ImageDraw

    scale = size / SIZE
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    margin = int(64 * scale)
    draw.rounded_rectangle(
        [margin, margin, size - margin, size - margin],
        radius=int(200 * scale),
        fill=BACKGROUND,
        outline=AMBER,
        width=max(2, int(10 * scale)),
    )
    font = _font(int(430 * scale))
    draw.text((size / 2, size / 2 - int(10 * scale)), "CM",
              font=font, fill=AMBER, anchor="mm")
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, format="PNG")
    return path


def build_icns(png_path: Path = PNG_PATH, icns_path: Path = ICNS_PATH) -> Path | None:
    """Build .icns with macOS iconutil; returns None off macOS."""
    if sys.platform != "darwin" or shutil.which("iconutil") is None:
        return None
    from PIL import Image

    iconset = HERE / "ColorMatch.iconset"
    if iconset.exists():
        shutil.rmtree(iconset)
    iconset.mkdir()
    try:
        with Image.open(png_path) as img:
            for points in (16, 32, 128, 256, 512):
                img.resize((points, points), Image.LANCZOS).save(
                    iconset / f"icon_{points}x{points}.png")
                img.resize((points * 2, points * 2), Image.LANCZOS).save(
                    iconset / f"icon_{points}x{points}@2x.png")
        subprocess.run(
            ["iconutil", "-c", "icns", str(iconset), "-o", str(icns_path)],
            check=True,
        )
    finally:
        shutil.rmtree(iconset, ignore_errors=True)
    return icns_path


def main() -> int:
    png = render_icon()
    print(f"Icon source: {png}")
    icns = build_icns(png)
    if icns is not None:
        print(f"Icon bundle: {icns}")
    else:
        print("Not on macOS (or no iconutil): .icns will be built on the Mac.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
