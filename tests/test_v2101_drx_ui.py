"""v2.10.1: PowerGrade curve fields + envelope, UI polish."""
import re, struct
import numpy as np
from colormatch import drx
from colormatch.color import PROFILES
from colormatch.pipeline import Params

def _gen():
    img = np.zeros((540, 960, 3), "float32") + 0.3
    p = Params(exposure_stops=-0.29, contrast_slope=1.49,
               saturation_factor=0.92, curve_offsets=[0.02]*5)
    return drx.build_powergrade(p, PROFILES["sony_slog3_cine"], img,
                                include_keys=drx._NODE_KEYS)

def test_curve_point_fields_match_proven_template():
    d, _ = _gen()
    body = drx._zstd_decompress_stored(
        bytes.fromhex(re.findall(r"<Body>([0-9a-f]+)</Body>",
                                 d.decode())[0])[1:])
    graph = drx._first(drx._parse(body), 1)[2]
    nodes = drx._children(graph, 7)
    curve = [e for e in drx._control_entries(nodes[3][2])
             if drx._entry_id(e) == drx._ID["curve_y"]][0]
    payload = drx._first(curve[2], 2)[2]
    points = drx._children(drx._first(payload, 8)[2], 1)
    assert len(points) == 8
    assert points[1][2] == []  # empty sentinel point preserved
    for pt in points:
        if not pt[2]: continue  # proven template: field 1=x, field 2=y
        assert [f[0] for f in pt[2]] == [1, 2]
        assert all(f[1] == 5 for f in pt[2])

def test_envelope_matches_resolve_export_shape():
    d, dp = _gen()
    t = d.decode()
    assert t.count('DbId="') == 4  # still, clip, track, thumbnail
    assert "<TrackThumbnails/>" in t and "<ReelName/>" in t
    assert ".gallery</GalleryPath>" in t
    assert "Movies/DaVinci Resolve/.gallery" in t
    s = drx.parse_drx_summary(d)
    assert len(s["nodes"]) == 10 and s["connections"] == 9
    assert s["nodes"][1]["controls"]["exposure_stops"] == \
        struct.unpack("<f", struct.pack("<f", -0.29))[0]
    assert dp[:4] == b"SDPX" and len(dp) == 8302592

def test_ui_no_titlebar_and_preview_fill():
    # v2.10.4: no top title/version bar; layout fills the window.
    # Version lives in Settings/menu only.
    html = open("desktop/index.html").read()
    assert 'id="titlebar"' not in html and 'id="version"' not in html
    assert "grid-template-rows:1fr 58px" in html
    assert "side-foot" not in html.split("</style>")[1]
    assert "object-fit:contain;display:block" in html
    assert "max-height:calc(100vh - 300px)" not in html
