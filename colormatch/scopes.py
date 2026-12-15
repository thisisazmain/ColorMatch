"""Professional scopes (v2): dark DaVinci-style histogram, waveform,
vectorscope with graticule, color targets and skin-tone line.

Pure functions returning matplotlib Figures; UI displays them.
Images are downscaled by caller for speed.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Rectangle

from .analysis import luma

BG = "#14161a"
PANEL = "#1b1e24"
GRID = "#3a3f4a"
TEXT = "#c9ced8"


def _style(fig, ax, title):
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(PANEL)
    ax.set_title(title, color=TEXT, fontsize=10, loc="left")
    ax.tick_params(colors=TEXT, labelsize=7)
    for s in ax.spines.values():
        s.set_color(GRID)


def histogram_figure(images: dict[str, np.ndarray]) -> plt.Figure:
    fig, axes = plt.subplots(1, len(images), figsize=(3.6 * len(images), 2.8),
                             squeeze=False)
    for ax, (name, img) in zip(axes[0], images.items()):
        small = img[::2, ::2]
        for ch, color in enumerate(("#ff4d4d", "#4dff6a", "#4d8dff")):
            hist, edges = np.histogram(small[..., ch].ravel(), bins=96,
                                       range=(0, 1))
            ax.plot(edges[:-1], hist, color=color, linewidth=1.1)
            ax.fill_between(edges[:-1], hist, color=color, alpha=0.22)
        for x in (0.25, 0.5, 0.75):
            ax.axvline(x, color=GRID, linewidth=0.5, linestyle="--")
        _style(fig, ax, name)
        ax.set_xlim(0, 1)
        ax.set_yticks([])
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    fig.tight_layout()
    return fig


def waveform_figure(img: np.ndarray, title: str = "Waveform") -> plt.Figure:
    lum = luma(np.clip(img, 0, 1))
    h, w = lum.shape
    step = max(1, w // 420)
    cols = lum[::2, ::step]
    hist = np.zeros((160, cols.shape[1]))
    bins = np.clip((cols * 159).astype(int), 0, 159)
    for x in range(cols.shape[1]):
        hist[:, x] = np.bincount(bins[:, x], minlength=160)
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    ax.imshow(np.log1p(hist), origin="lower", aspect="auto",
              cmap=matplotlib.colors.LinearSegmentedColormap.from_list("phosphor", ["#1b1e24", "#14532d", "#4dff6a", "#d9ffe0"]), extent=[0, w, 0, 100], vmin=0,
              vmax=np.log1p(hist.max()) if hist.max() else 1)
    for y in (0, 25, 50, 75, 100):
        ax.axhline(y, color=GRID, linewidth=0.5, linestyle="--")
    _style(fig, ax, title)
    ax.set_ylabel("IRE %", color=TEXT, fontsize=8)
    ax.set_xticks([])
    fig.tight_layout()
    return fig


# Rec.709 primary/secondary targets in Cb/Cr (BT.601 coefficients used
# for display, matching Resolve-style vectorscope layout).
_TARGETS = {
    "R": (1, 0, 0), "Y": (1, 1, 0), "G": (0, 1, 0),
    "C": (0, 1, 1), "B": (0, 0, 1), "M": (1, 0, 1),
}
_TARGET_COLORS = {"R": "#ff4d4d", "Y": "#ffe14d", "G": "#4dff6a",
                  "C": "#4de8ff", "B": "#4d8dff", "M": "#ff4de1"}


def _cbcr(rgb):
    r, g, b = rgb
    return (-0.168736 * r - 0.331264 * g + 0.5 * b,
            0.5 * r - 0.418688 * g - 0.081312 * b)


def vectorscope_figure(img: np.ndarray, title: str = "Vectorscope") -> plt.Figure:
    x = np.clip(img, 0, 1).reshape(-1, 3)
    if len(x) > 30000:
        x = x[:: len(x) // 30000]
    r, g, b = x[:, 0], x[:, 1], x[:, 2]
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 0.5 * r - 0.418688 * g - 0.081312 * b
    fig, ax = plt.subplots(figsize=(3.4, 3.4))
    # Graticule rings + cross + diagonals
    for rad in (0.125, 0.25, 0.375, 0.5):
        ax.add_patch(Circle((0, 0), rad, fill=False, color=GRID,
                            linewidth=0.7))
    for ang in range(0, 360, 30):
        a = np.deg2rad(ang)
        ax.plot([0, 0.5 * np.cos(a)], [0, 0.5 * np.sin(a)],
                color=GRID, linewidth=0.4)
    # Color targets (75% boxes like Resolve)
    for name, rgb in _TARGETS.items():
        tx, ty = _cbcr(tuple(0.75 * c for c in rgb))
        ax.add_patch(Rectangle((tx - 0.022, ty - 0.022), 0.044, 0.044,
                               fill=False, color=_TARGET_COLORS[name],
                               linewidth=1.2))
        ax.text(tx * 1.14, ty * 1.14, name, color=_TARGET_COLORS[name],
                fontsize=9, fontweight="bold", ha="center", va="center")
    # Skin-tone line (~123 deg in CbCr)
    ang = np.deg2rad(123)
    ax.plot([0, 0.5 * np.cos(ang)], [0, 0.5 * np.sin(ang)],
            color="#ffb36b", linewidth=1.2, linestyle="--")
    ax.text(0.36 * np.cos(ang), 0.36 * np.sin(ang), "skin",
            color="#ffb36b", fontsize=7, rotation=33)
    ax.scatter(cb, cr, s=1.2, c=np.clip(x * 1.6, 0, 1), alpha=0.4,
               linewidths=0)
    ax.plot(0, 0, marker="+", color=TEXT, markersize=8)
    _style(fig, ax, title)
    ax.set_xlim(-0.58, 0.58)
    ax.set_ylim(-0.58, 0.58)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    fig.tight_layout()
    return fig
