"""Input/output: load images, extract video frames with ffmpeg.

Pure helpers, no UI code. Friendly errors: raise ValueError with a message
a non-programmer can act on.
"""

from __future__ import annotations

import io as _io
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from . import config


def load_image_bytes(data: bytes, name: str = "image") -> np.ndarray:
    """Decode image bytes (JPG/PNG/TIFF/WebP) to float RGB 0..1."""
    try:
        with Image.open(_io.BytesIO(data)) as im:
            im = im.convert("RGB")
            arr = np.asarray(im, dtype=np.float32) / 255.0
    except Exception as exc:
        raise ValueError(
            f"Could not read '{name}'. Please use a JPG, PNG, TIFF or WebP "
            f"image file. (Details: {exc})"
        ) from exc
    if arr.shape[0] < 16 or arr.shape[1] < 16:
        raise ValueError(
            f"'{name}' is too small ({arr.shape[1]}x{arr.shape[0]}). "
            "Please use an image at least 16x16 pixels; bigger is better."
        )
    return arr


def downscale(img: np.ndarray, max_dim: int) -> np.ndarray:
    """Downscale so the longest side is at most max_dim (keeps aspect)."""
    h, w = img.shape[:2]
    longest = max(h, w)
    if longest <= max_dim:
        return img
    scale = max_dim / longest
    new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
    pil = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))
    pil = pil.resize((new_w, new_h), Image.LANCZOS)
    return np.asarray(pil, dtype=np.float32) / 255.0


def downscale_float(img: np.ndarray, max_dim: int) -> np.ndarray:
    """Downscale a float image WITHOUT clipping to 0..1.

    Working-space (DWG/DI) images legitimately contain negative and
    super-white values; the PIL uint8 path in `downscale` would
    destroy them. Per-channel float resize via PIL mode "F".
    """
    h, w = img.shape[:2]
    longest = max(h, w)
    if longest <= max_dim:
        return img.astype(np.float32)
    scale = max_dim / longest
    new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
    channels = []
    for ch in range(img.shape[2]):
        pil = Image.fromarray(img[..., ch].astype(np.float32), mode="F")
        pil = pil.resize((new_w, new_h), Image.LANCZOS)
        channels.append(np.asarray(pil, dtype=np.float32))
    return np.stack(channels, axis=-1)


def analysis_image(img: np.ndarray) -> np.ndarray:
    return downscale(img, config.ANALYSIS_MAX_DIM)


def preview_image(img: np.ndarray) -> np.ndarray:
    return downscale(img, config.PREVIEW_MAX_DIM)


def image_to_png_bytes(img: np.ndarray) -> bytes:
    pil = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))
    buf = _io.BytesIO()
    pil.save(buf, format="PNG")
    return buf.getvalue()


def image_to_jpeg_bytes(img: np.ndarray, quality: int = 88) -> bytes:
    """Faster/smaller than PNG for preview display (v2 performance)."""
    pil = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))
    buf = _io.BytesIO()
    pil.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


FFMPEG_INSTALL_HINT = (
    "ffmpeg was not found. Video frame picking needs it (still images work "
    "without it). On a Mac, install it by opening Terminal and typing:\n"
    "    brew install ffmpeg\n"
    "If Homebrew is not installed yet, install it first from https://brew.sh"
)


def probe_video_duration(data: bytes, suffix: str = ".mp4") -> float:
    """Return video duration in seconds using ffprobe."""
    if not ffmpeg_available():
        raise ValueError(FFMPEG_INSTALL_HINT)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / f"clip{suffix}"
        path.write_bytes(data)
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "json", str(path)],
            capture_output=True, text=True, timeout=60,
        )
    if result.returncode != 0:
        raise ValueError(
            "Could not read that video file. Please use an MP4 or MOV clip "
            f"straight from the camera/phone. (ffprobe said: {result.stderr.strip()[:200]})"
        )
    try:
        return float(json.loads(result.stdout)["format"]["duration"])
    except Exception as exc:
        raise ValueError("Could not determine the video length.") from exc


def extract_video_frame(data: bytes, time_seconds: float,
                        suffix: str = ".mp4") -> np.ndarray:
    """Extract one frame at `time_seconds` as float RGB 0..1.

    ffmpeg expands limited-range video to a full-range PNG, which matches
    the full-range signal assumption in color.py.
    """
    if not ffmpeg_available():
        raise ValueError(FFMPEG_INSTALL_HINT)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / f"clip{suffix}"
        path.write_bytes(data)
        result = subprocess.run(
            ["ffmpeg", "-v", "error", "-ss", f"{max(time_seconds, 0.0):.3f}",
             "-i", str(path), "-frames:v", "1", "-f", "image2pipe",
             "-vcodec", "png", "-"],
            capture_output=True, timeout=120,
        )
    if result.returncode != 0 or not result.stdout:
        raise ValueError(
            "Could not extract a frame at that time. Try a different time "
            "in the clip, or export a still from Resolve and upload that."
        )
    return load_image_bytes(result.stdout, "video frame")
