"""Scopes: RGB histogram, waveform, vectorscope (matplotlib figures).

Pure functions returning matplotlib Figure objects; the UI displays them.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .analysis import luma


def histogram_figure(images: dict[str, np.ndarray]) -> plt.Figure:
    fig, axes = plt.subplots(1, len(images), figsize=(4 * len(images), 3),
                             squeeze=False)
    for ax, (name, img) in zip(axes[0], images.items()):
        for ch, color in enumerate(("red", "green", "blue")):
            hist, edges = np.histogram(
                img[..., ch].ravel(), bins=64, range=(0, 1))
            ax.plot(edges[:-1], hist, color=color, linewidth=1)
            ax.fill_between(edges[:-1], hist, color=color, alpha=0.15)
        ax.set_title(name)
        ax.set_xlim(0, 1)
        ax.set_yticks([])
    fig.tight_layout()
    return fig


def waveform_figure(img: np.ndarray, title: str = "Waveform") -> plt.Figure:
    """Luma waveform: for each column, brightness distribution."""
    lum = luma(np.clip(img, 0, 1))
    h, w = lum.shape
    # Downsample columns for speed; build a 2D histogram (x=column, y=luma).
    step = max(1, w // 480)
    cols = lum[:, ::step]
    hist = np.zeros((128, cols.shape[1]))
    bins = np.clip((cols * 127).astype(int), 0, 127)
    for x in range(cols.shape[1]):
        hist[:, x] = np.bincount(bins[:, x], minlength=128)
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.imshow(np.log1p(hist), origin="lower", aspect="auto",
              cmap="Greens", extent=[0, w, 0, 100])
    ax.set_title(title)
    ax.set_ylabel("IRE %")
    ax.set_xlabel("image column")
    fig.tight_layout()
    return fig


def vectorscope_figure(img: np.ndarray, title: str = "Vectorscope") -> plt.Figure:
    x = np.clip(img, 0, 1).reshape(-1, 3)
    if len(x) > 20000:
        x = x[:: len(x) // 20000]
    r, g, b = x[:, 0], x[:, 1], x[:, 2]
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 0.5 * r - 0.418688 * g - 0.081312 * b
    fig, ax = plt.subplots(figsize=(3.2, 3.2))
    ax.scatter(cb, cr, s=1, c=np.clip(x, 0, 1), alpha=0.35)
    circle = plt.Circle((0, 0), 0.5, fill=False, color="gray", linewidth=0.8)
    ax.add_patch(circle)
    ax.axhline(0, color="gray", linewidth=0.5)
    ax.axvline(0, color="gray", linewidth=0.5)
    # Skin-tone line (approx. 123 degrees in CbCr space).
    ang = np.deg2rad(123)
    ax.plot([0, 0.5 * np.cos(ang)], [0, 0.5 * np.sin(ang)],
            color="orange", linewidth=1, linestyle="--")
    ax.set_xlim(-0.55, 0.55)
    ax.set_ylim(-0.55, 0.55)
    ax.set_aspect("equal")
    ax.set_title(title + " (dashed = skin line)")
    fig.tight_layout()
    return fig
