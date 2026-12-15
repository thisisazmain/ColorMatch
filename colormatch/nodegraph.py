"""DaVinci-style node graph rendering (v2): numbered node boxes
connected by lines, bypassed nodes dimmed, selected node highlighted.

Pure PIL rendering -> PNG bytes for Streamlit. Display only; the
actual bypass toggles live in the UI under the graph.
"""

from __future__ import annotations

import io as _io

from PIL import Image, ImageDraw, ImageFont

from .nodes import NODE_DEFS

BG = (20, 22, 26)
BOX = (38, 42, 52)
BOX_OFF = (26, 28, 33)
BORDER = (90, 98, 115)
SELECTED = (255, 170, 60)
TEXT = (220, 225, 235)
DIM = (130, 136, 148)
LINE = (150, 158, 175)
ACCENT = (64, 170, 255)


def _font(size):
    for path in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                 "/System/Library/Fonts/Helvetica.ttc"):
        try:
            return ImageFont.truetype(path, size)
        except Exception:
            continue
    return ImageFont.load_default()


def node_graph_png(node_enabled: dict, selected: str | None = None,
                   values: dict | None = None,
                   width: int = 1500) -> bytes:
    """Two rows of five nodes, serial chain left->right, wrap row 2."""
    values = values or {}
    cols, rows = 5, 2
    bw, bh = 262, 118
    gap_x, gap_y = 42, 56
    pad = 24
    W = pad * 2 + cols * bw + (cols - 1) * gap_x
    H = pad * 2 + rows * bh + (rows - 1) * gap_y
    scale = width / W
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    f_num, f_name, f_val = _font(30), _font(25), _font(21)
    centers = []
    for i, (key, label, _plain) in enumerate(NODE_DEFS):
        row, col = divmod(i, cols)
        x = pad + col * (bw + gap_x)
        y = pad + row * (bh + gap_y)
        centers.append((x + bw // 2, y + bh // 2, x, y))
    # connectors (serial chain, with wrap down at row end)
    for i in range(len(centers) - 1):
        cx, cy, x, y = centers[i]
        nx, ny, nx0, ny0 = centers[i + 1]
        if ny == cy:
            d.line([(x + bw, cy), (nx0, cy)], fill=LINE, width=4)
            d.polygon([(nx0, cy), (nx0 - 12, cy - 7), (nx0 - 12, cy + 7)],
                      fill=LINE)
        else:
            d.line([(cx, y + bh), (cx, ny0 - 18), (nx, ny0 - 18),
                    (nx, ny0)], fill=LINE, width=4)
            d.polygon([(nx, ny0), (nx - 7, ny0 - 12), (nx + 7, ny0 - 12)],
                      fill=LINE)
    for i, (key, label, _plain) in enumerate(NODE_DEFS):
        _cx, _cy, x, y = centers[i]
        on = node_enabled.get(key, True)
        border = SELECTED if key == selected else (ACCENT if on else BORDER)
        d.rounded_rectangle([x, y, x + bw, y + bh], radius=14,
                            fill=BOX if on else BOX_OFF,
                            outline=border, width=4 if key == selected else 3)
        num = label.split("—")[0].strip().replace("Node ", "")
        name = label.split("—", 1)[1].strip().replace("Highlights / Shadows","Hi / Shadows").replace("Split Toning + Skin","Split + Skin").replace("Finishing (optional)","Finishing")
        d.text((x + 16, y + 12), num, font=f_num,
               fill=ACCENT if on else DIM)
        d.text((x + 74, y + 16), name[:18], font=f_name,
               fill=TEXT if on else DIM)
        val = values.get(key, "")
        if val:
            d.text((x + 16, y + 62), str(val)[:26], font=f_val,
                   fill=(170, 200, 230) if on else DIM)
        status = "ON" if on else "BYPASSED"
        d.text((x + 16, y + bh - 30), status, font=f_val,
               fill=(110, 230, 140) if on else (255, 110, 110))
        # input/output ports
        d.ellipse([x - 7, y + bh // 2 - 7, x + 7, y + bh // 2 + 7],
                  fill=BG, outline=LINE, width=3)
        d.ellipse([x + bw - 7, y + bh // 2 - 7, x + bw + 7,
                   y + bh // 2 + 7], fill=BG, outline=LINE, width=3)
    if scale != 1:
        img = img.resize((width, int(H * scale)), Image.LANCZOS)
    buf = _io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()
