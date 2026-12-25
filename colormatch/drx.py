"""Pure-Python DaVinci Resolve PowerGrade (.drx + .dpx) generation.

No Node.js and no third-party runtime dependency: the grade body is a
protobuf template whose known control fields are rewritten in place,
then wrapped in a zstd frame made of raw (stored) blocks, which any
zstd decoder accepts. The XML still envelope and the 1920x1080 10-bit
big-endian DPX descriptor match the pair proven to import into the
user's free Resolve 21.2.1 (colormatch-test2, 2026-12-16), including
the rule that the .drx/.dpx pair must sit in its own folder.

Format research was informed by the MIT-licensed
federicosada-pixel/davinci-resolve-mcp `resolve-advanced` project and
by a still exported from the user's own Resolve; the writer here is an
independent pure-Python implementation. Node 07 hue curves are left
empty (a malformed hue-axis cage can crash Resolve) and Node 09 is
bypassed for manual finishing, exactly as in the proven test file.
"""

from __future__ import annotations

import base64
import copy
import io
import math
import re
import struct
import os
import uuid
import zipfile
import zlib
from datetime import datetime

import numpy as np
from PIL import Image

from . import config
from .color import (Profile, davinci_intermediate_decode,
                    davinci_intermediate_encode)
from .nodes import meaningful_node_keys, node_display_name
from .pipeline import Params

POWERGRADE_README = """ColorMatch PowerGrade — node tree for DaVinci Resolve
Tested in free DaVinci Resolve 21.2.1. After a Resolve update, run
the ColorMatch Self-test; if import fails, use the LUT or checklist.
Apply Grade replaces the clip's existing nodes (append instead if
your Resolve offers it). To reuse on other clips: select them in
the timeline, then apply this still; shots with different exposure
may still need a touch-up.
================================================================

Files in this folder (keep them together, in this folder):
  colormatch-grade.drx   the grade (only the nodes this clip needs)
  colormatch-grade.dpx   matching still thumbnail Resolve needs

IMPORTANT: keep the pair inside this folder. Importing loose files
from Downloads/Desktop can fail with "Unable to Import Still".

Steps:
1. Unzip the download. Keep colormatch-grade.drx and
   colormatch-grade.dpx together inside the colormatch-grade folder.
2. Open DaVinci Resolve, Color page, select your clip.
3. Open the Gallery panel (top left) and show the album list.
4. Select a PowerGrade album (right-click the album list >
   Add PowerGrade Album if there is none).
5. Right-click the empty stills area > Import.
6. Go into the colormatch-grade folder and select
   colormatch-grade.dpx. The .drx/.dpx files look grayed out in
   the file window — that is normal. Click the Options button
   at the bottom of the import window and choose the DPX file
   type, then select the .dpx and click Import. (Importing the
   whole colormatch-grade folder also works in Resolve 21.)
   Do not drag loose files in — that gives "Unable to Import
   Still ... could not be accessed".
7. The ColorMatch still appears in PowerGrade. Select your clip
   first, then right-click the still > Apply Grade. Double-
   clicking the still only shows a compare wipe (raw one side,
   graded still the other) — it does not apply the grade.
8. The nodes are created on your clip — only the ones this clip
   needs (not always 10), numbered in order. Check the first node
   (CST In) shows your camera profile and the last node (CST Out)
   shows Rec.709 / Gamma 2.4, then trim by eye.

Notes:
- Neutral/empty grade nodes are left out entirely. Color Shifts
  has no writable hue-curve controls in this format, so its net
  teal direction (and the skin tint) is folded into the White
  Balance Gain wheel, Saturation, and Split Toning values --
  close to the preview, not identical. Add exact Hue vs Hue /
  Hue vs Sat curves by hand from the recipe if you want them.
  Finishing is a bypassed placeholder: NR/sharpen/grain by hand.
- Tone Mapping is left at Resolve's CST default (DaVinci).
  If you use Tone Mapping = None, set it on the CST In/Out nodes.
- Skin protection is a qualifier effect in the preview; the
  PowerGrade approximates it via the folded values above. Use a
  qualifier node by hand if skin needs holding back further.
"""

# Resolve CST OFX enum strings per app profile key. S-Gamut3.Cine was
# verified from the user's own Resolve 21.2.1 export; the others follow
# the same naming pattern and should be checked on Node 01 after import.
_PROFILE_ENUMS = {
    "sony_slog3_cine": ("SGAMUT3CINE_COLORSPACE", "SONY_SLOG3_GAMMA"),
    "sony_slog3": ("SGAMUT3_COLORSPACE", "SONY_SLOG3_GAMMA"),
    "sony_slog2": ("SGAMUT_COLORSPACE", "SONY_SLOG2_GAMMA"),
    "iphone_normal": ("REC709_COLORSPACE", "TWOPOINTFOUR_GAMMA"),
    "android_rec709": ("REC709_COLORSPACE", "TWOPOINTFOUR_GAMMA"),
    "already_rec709": ("REC709_COLORSPACE", "TWOPOINTFOUR_GAMMA"),
}

_NODE_KEYS = ["cst_in", "exposure", "white_balance", "contrast",
              "highlights_shadows", "saturation", "color_shifts",
              "split_toning", "finishing", "cst_out"]

# Primaries control IDs in the proven template.
_ID = {
    "temperature": 2248147221, "tint": 2248147222,
    "contrast": 2248147137, "pivot": 2248147136,
    "curve_y": 2248148233,
    "highlights": 2248147216, "shadows": 2248147217,
    "saturation": 100663301,
    "lift_r": 100663320, "lift_g": 100663321, "lift_b": 100663322,
    "gain_r": 100663325, "gain_g": 100663326, "gain_b": 100663327,
    "exposure_hdr": 2248147717,
}


def _unpack(text: str) -> bytes:
    return zlib.decompress(base64.b85decode(text.encode("ascii")))

_FIELDS_BLOB = _unpack(
    "c-n=JyKVw85JgWYD1d?rrJ$rpg?NaBq=Fzqg^-"
    "pgJx{U91GFrBKL=B6gpjZ`$M*Hy@fdgj@<yGA6$_@M%t+*iobjtV4$3zZ*3P|3sv~C<kK)mU6-"
    "#2%GW#b3?+OML8gzJ*&w)+ZbVBu?HG3~|O<kdMwwDRxwMRDUj6(X3jW2CDXq@w>67$15eZDM^*lf"
    "&J{nBpu?URk2rL|17Wi3xt4(=9OZ?^v;J9K5s6V$Fs4c#yAm+1z!LYejnpVc$t"
)

_THUMB_FIELDS_BLOB = _unpack(
    "c-muNU|?i`U=apShFpephCqf=hD3%OhD?SMhDx9~69Y&A08JnSAO"
)

_BODY_TEMPLATE = _unpack(
    "c-"
    "p;IO>7%Q81=6I#^WSjHgQ;t5Tm3OVN0U5oj6Wa8Ylj%qa;pkH%TRgyK&Zug}oc>b(#ZJHvLHfaVV"
    "82Z4rMG;=rM*XeA=G2?^qY#G&GX%7F_P4v{z@dP8M)){Pt`Es~3{<kfqt`QG<t_ZvUMjaJ}fC{G8"
    "_T+AAH!DP|~k>=`J1ARISYOc^4IQ9^KT!%lj0GgrD2Gw<&@;L-"
    "A3a2wDAqT0@E2+QC5P}s=)0$YCq2W>R1Hl2lH>Z?(W{P6&jgmN5$jwTX!kpYwmMThdQOYm%<dmXP"
    "t}KW-NiB<VC9jlAi#|9CekJu0emI$5O5jo{n$Jr)HLS?0w4}xgMO7+i2LgGiPYCpN2Xm6QyVon^x"
    "@Q9UV7Hj_2WE2q+(1zBWqsJ$Z-z5uf}1qBxT2G9=&z_-"
    "G`RoXI?Xm@()0WitRaebLC35TJ3X6BW@0SOnT#6=d2#2)A?PZ|3sqc+<<q)6%kk~$_|Vvij6a+hk"
    "7mQk(PSz;F%*vS2tu+rE|y9n%koS*Ies#m9!<vmSzIwT#2<i+QdM{BF?>s8DqgR15IT)jhEO}-"
    "78#n%CdM<-R5lsS#A;&CL1t(FlTx`-P-NE1o4q}~_;LQUQhS`I?tQm<-"
    "*)&6Ff%mz(X0=KQ}Cha(t=W{mL+{OMn>TwKyj4sAlnHj&x_!~s&*5w&z_~)APa5rqB0{E-"
    "Pf<39DG%uIM@zoyqIBI@M3+WHn#vCDHCfoTdX!V)l@%cwf4)v!kE!7R=qtV_|epSL6y+3SQO=);U"
    "NLLh=&dqVcBNz!CBpdwb^8{hB3XeLsy3zG4Qn+SQ!iY-EKU9UZl@LS*)m}xn_nBXwv=<n%$;}fvp"
    "vz<M#2ZgP3mCsNa9<C~kU(P@1uOPJwsc)$#Q3B!t+X_PtxbKoemmlUu*&cyl@Ie$6F@34R!MzxlT"
    "%qT_pm5%<e)#UsX=h+DtZW87`M*3IHM0#-@4-"
    "eKRrb=y~IqfY7KQz?C0r}TE?N>6%e=P6)gtmuJ5e`#)^4;?Ga%@^@kt)TS0IIEnl>^nP`c7`Rih3"
    "We{^wLlxvr`0i#)i%}=`Nau07{E$wJfUmypiq$kR#n$mcg1$;DV+JxZ92R=M5bdKLCs!U2f64xrB"
    "a1ek$;G3wf37cHg4g6mT#Aea0A7L6lx77F3i`<bpg$TrR`ciOXqrlDNETxcu^?$Pvu08BAf%-"
    "NEeoBWAvf*~bQhKc5@K>=T21v2aFbpBilY_)<fA?FW!?pc}02x>XoJv4UKv%wx-_B+6B>7&JX*zg"
    "H|c6Ct|WrdL9*K!Pq=C8s&{=YN}YW3{A<^5LgWI<I$E)U7{?y4yJFZvKx^N9~Qe&b?8$H<}LYinz"
    "xm(@XorTr2-"
    "fDjMz=2I}QHcPCvN&t|5Q6G<!>OP)wIkaNQj523j$B!q%yjLn>dU<<|;&PuQqV=HGPSYL1B>;&5}"
    "wsU}BfHB}41UoQxaFAe#G31;CJ4agZNuBWEg-"
    "nP8h)%TtmI-0rfjNtu)0E-KgN#39cs4U5rv1kG9|RDQ3I"
)

_TRACK_TEMPLATE = _unpack(
    "c-rI2=J*c;`~r+p9vlt)0y{Wl85kPu6&m<8c5s-"
    "2m=+EE4m&tJz^bZLKq3q%0F$q9s)gH&g@Z}JA&7;8S-"
    ">HJG2z$!a~BUWN+~GpW7OEfXu;?Z>ctSm!^OqX*wE0xBg7=YlrVL}^A(8zDaRw#"
)

_DPX_HEADER_TEMPLATE = _unpack(
    "c-rliZAcSw9LIn2Sqr=+#G-"
    "=ruBXW!bn1fI=DED^DV;iB$hzGfZny{C&4;Pjf+$Fdy{mi?QUoShz6q-"
    "rGAgQ<QV2!_f*4W;686Ff*6x3ow%QJ>7eV|#aQm_U?|Z-"
    "d|9=m6O=N=uKn*RrVl4;^PYb^afSgFeBrX+H7|U6M!DZA`lrp875|-"
    "gK6<Qsq(HU5#%%G<km&;hpcJ;$wpx5e+CY|1-"
    "Gn%w|leWxMQerxyH3Cbwc>Ihfp=b@#K8`1Yfvzr&ZT9fhWTPX<@vR;<<aQE-zsF}26&w>_Io3%O@"
    "*K~50)Db5NQV;EVeRp=UXCIim2`;f2n53h%M15vQ9JA-"
    "6uanNMyJdwSB_5+pv;XBN0o*5oWwyU;45}{X{OUhcX${L%kiELe=#ZUs*&RZ-"
    "d?W86XJ**$b$nwfgKp|K_6U#C|rX(FbmIN4qn3>ScD~b2P^OaKEj$}uXyeZg_HnQay}IMF9*)Y<M"
    "9c#Xn)Sv+QqR3VSRxf;ZylHS@zllf298D$YA2{ZfQAJvRRTnvz8;q)4!697o8kN@fPl%2+8TpUsc"
    "E-9lL3h)5W|`tb%{MQ?$ZbJcVA})`0vf=S%tXZWH3sb-NTNQGwh<pJ$aPD>CEe%#59SMMeRj8mTu"
    "uRITM?m71(-"
    "s%)eh>{NZ7nzYz0Af7Y3V^l8B|BPol{KEdO9v5v|9T!IDFdyoXJ%@Q{gA#PH4f%S+yn9d|I3C=R?"
    "}OUAD4s*I>2#6#Nfbww|K*hYIWC}mEx3-!KX>&rdfxQxyf|-"
    "?{o_0@TPub87nekvem)A))FHVSBh6E&Pl@=a)2Z}x58tD8bNgeI4|6B&me0$%q<lEeuBVJ^9_mKA"
    "2@3k;>n6^*YT%0P$N3d!ICDk367k+ng$4iGOl`Gb`v-"
    "1^Q^i%opiO)q45qD{Lb|r@Nl(l>YHO;o*sIi3ovnVWp9>|My_x6kq~}G$sq+|FA47eWmwyB4-"
    "Lv9*_}BUtp}Y{*HrsakDgGNhCp#a_GpL^<a5$Q3elx!7LMF7ot?w%agTY`h7z_r3!C){L3<iV2U@"
    "(~fg>Tqe&+P"
)


# ---------------------------------------------------------------------------
# Minimal protobuf tree: [field, wire_type, value]; length-delimited
# values that parse cleanly become child lists, the rest stay bytes.
# ---------------------------------------------------------------------------

def _read_varint(data: bytes, i: int) -> tuple[int, int]:
    result = shift = 0
    while True:
        byte = data[i]
        i += 1
        result |= (byte & 0x7F) << shift
        if byte < 0x80:
            return result, i
        shift += 7


def _write_varint(value: int) -> bytes:
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def _parse(data: bytes) -> list:
    fields, i = [], 0
    while i < len(data):
        key, i = _read_varint(data, i)
        field, wire = key >> 3, key & 7
        if field == 0:
            raise ValueError("field 0")
        if wire == 0:
            value, i = _read_varint(data, i)
        elif wire == 1:
            value, i = data[i:i + 8], i + 8
        elif wire == 5:
            value, i = data[i:i + 4], i + 4
        elif wire == 2:
            size, i = _read_varint(data, i)
            raw, i = data[i:i + size], i + size
            if len(raw) != size:
                raise ValueError("truncated")
            value = raw
            # Recurse only when it round-trips exactly, so JPEG/string
            # payloads are never mangled.
            try:
                child = _parse(raw)
                if _encode(child) == raw:
                    value = child
            except Exception:
                pass
        else:
            raise ValueError(f"wire {wire}")
        fields.append([field, wire, value])
    return fields


def _encode(fields: list) -> bytes:
    out = bytearray()
    for field, wire, value in fields:
        out += _write_varint((field << 3) | wire)
        if wire == 0:
            out += _write_varint(int(value))
        elif wire in (1, 5):
            out += value
        else:
            raw = _encode(value) if isinstance(value, list) else bytes(value)
            out += _write_varint(len(raw)) + raw
    return bytes(out)


def _children(fields: list, field: int) -> list:
    return [f for f in fields if f[0] == field]


def _first(fields: list, field: int):
    for f in fields:
        if f[0] == field:
            return f
    return None


def _zstd_store(data: bytes) -> bytes:
    """A valid zstd frame containing only raw (uncompressed) blocks."""
    out = bytearray(b"\x28\xb5\x2f\xfd")  # zstd magic, little-endian
    if len(data) < 256:
        out.append(0x20)  # single segment, 1-byte content size
        out.append(len(data))
    elif len(data) < 65792:
        out.append(0x60)  # single segment, 2-byte content size
        out += struct.pack("<H", len(data) - 256)
    else:
        out.append(0xE0)  # single segment, 4-byte content size
        out += struct.pack("<I", len(data))
    i = 0
    while True:
        chunk = data[i:i + 131072]
        last = 1 if i + len(chunk) >= len(data) else 0
        out += (last | (len(chunk) << 3)).to_bytes(3, "little")
        out += chunk
        i += len(chunk)
        if last:
            return bytes(out)


def _body_hex(protobuf_bytes: bytes) -> str:
    # Resolve prefixes the zstd frame with a 0x81 marker byte.
    return (b"\x81" + _zstd_store(protobuf_bytes)).hex()


# ---------------------------------------------------------------------------
# Grade mapping
# ---------------------------------------------------------------------------

def _clip(value: float, lo: float, hi: float) -> float:
    return float(max(lo, min(hi, value)))


def resolve_values(params: Params, calibration: dict | None = None) -> dict:
    """Params -> the exact Resolve panel values the recipe shows."""
    cal = calibration or {}

    def const(name):
        return getattr(config, name) * float(cal.get(name, 1.0))

    gains = [max(0.05, float(g)) for g in params.wb_gains]
    # Gain-wheel RGB that reproduces the preview's linear WB gains
    # at the scene's own DI level: the wheel multiplies DI-encoded
    # values, so the delivered linear gain depends on level.
    # Calibrating at DI 0.45 (v2.10.4) under-delivered badly on
    # dark scenes (channels at DI 0.15-0.32 got ~1.16x blue for a
    # 1.41x preview gain: teal missing, warm brown). contrast_pivot
    # is the working median luma; channels sit below luma, hence
    # the fraction. See config.DRX_WB_DI_REF_*.
    di_ref = _clip(params.contrast_pivot
                   * config.DRX_WB_DI_REF_FRACTION,
                   config.DRX_WB_DI_REF_MIN, config.DRX_WB_DI_REF_MAX)
    linear_ref = float(davinci_intermediate_decode(
        np.array([di_ref]))[0])
    wb_gain_wheel = [
        _clip(float(davinci_intermediate_encode(
            np.array([linear_ref * g]))[0]) / di_ref, 0.5, 1.6)
        for g in gains]
    # Fold Node 07 hue shifts + skin tint into proven controls.
    # The template's Color Shifts node has NO controls and no
    # proven hue-curve IDs exist to write (a malformed hue cage
    # can crash Resolve), and skin protection/tint are qualifier
    # effects. Their net teal direction is folded in here, capped:
    # green..cyan-blue bins (4-7) shifted toward teal and/or
    # saturated -> extra blue wheel, slight green pull-back, and
    # a little global saturation (below). Warm-bin desaturation
    # pulls red down a touch. Skin tint joins split Lift/Gain.
    shifts = list(params.hue_shifts) + [0.0] * 12
    hue_sats = list(params.hue_sat_factors) + [1.0] * 12
    teal_shift = sum(max(0.0, shifts[i]) for i in range(4, 8)) / 4.0
    teal_sat = sum(max(0.0, hue_sats[i] - 1.0)
                   for i in range(4, 8)) / 4.0
    hue_fold_b = _clip(teal_shift * config.DRX_HUE_FOLD_PER_DEGREE
                       + teal_sat * config.DRX_HUE_FOLD_PER_SAT,
                       0.0, config.DRX_HUE_FOLD_MAX)
    warm_desat = sum(max(0.0, 1.0 - hue_sats[i])
                     for i in range(0, 3)) / 3.0
    hue_fold_r = -_clip(warm_desat * config.DRX_HUE_FOLD_PER_SAT,
                        0.0, 0.03)
    wb_gain_wheel = [
        _clip(wb_gain_wheel[0] * (1.0 + hue_fold_r), 0.5, 1.6),
        _clip(wb_gain_wheel[1] * (1.0 - 0.5 * hue_fold_b), 0.5, 1.6),
        _clip(wb_gain_wheel[2] * (1.0 + hue_fold_b), 0.5, 1.6),
    ]
    skin_fold = [v * config.WORKING_TINT_SCALE
                 * config.DRX_SKIN_TINT_FOLD
                 for v in params.skin_tint]
    lift = params.black_offset * config.WORKING_OFFSET_SCALE
    gain_off = ((params.white_gain - 1.0)
                * config.GAIN_PER_WHITE_POINT_UNIT)
    return {
        "exposure_stops": _clip(params.exposure_stops, -4.0, 4.0),
        "wb_gains": gains,
        "wb_gain_wheel": wb_gain_wheel,
        "temperature": _clip(
            math.log(gains[0] / gains[2])
            * config.TEMP_UNITS_PER_LOG_RATIO,
            -config.MAX_RESOLVE_TEMP, config.MAX_RESOLVE_TEMP),
        "tint": _clip(
            -math.log(gains[1] / math.sqrt(gains[0] * gains[2]))
            * config.TINT_UNITS_PER_LOG_RATIO,
            -config.MAX_RESOLVE_TINT, config.MAX_RESOLVE_TINT),
        "contrast": _clip(params.contrast_slope
                          ** const("CONTRAST_EXPONENT"), 0.5, 1.6),
        "pivot": _clip(params.contrast_pivot, 0.05, 0.9),
        "curve_offsets": [v * config.WORKING_OFFSET_SCALE
                          for v in params.curve_offsets],
        "shadows": _clip(params.shadow_offset * 100.0, -100.0, 100.0),
        "highlights": _clip(params.highlight_offset * 100.0,
                            -100.0, 100.0),
        "lift": _clip(lift, -0.25, 0.25),
        "gain_offset": _clip(gain_off, -0.5, 0.5),
        # Internal saturation 1.0 = panel 50, as in the proven file
        # (panel 63 stored as 1.26). Teal hue saturation that Node
        # 07 cannot carry lifts global saturation a little (capped
        # by the fold constants; skin is protected by the stronger
        # WB red pull-down, not by a qualifier Resolve cannot get).
        "saturation": _clip(
            (1.0 + (params.saturation_factor - 1.0)
             * const("SATURATION_EXPONENT"))
            * (1.0 + teal_sat * config.DRX_HUE_SAT_TO_GLOBAL),
            0.0, 2.0),
        # Preview applies split tints scaled by WORKING_TINT_SCALE
        # in DI space; Lift/Gain must use the same scaled amounts
        # (full amounts were 4x too strong in Resolve). The skin
        # tint (qualifier-only in preview) is folded in damped:
        # half into Lift, full fold into Gain (skin sits mid/high).
        "split_shadow_tint": [
            _clip(v * config.WORKING_TINT_SCALE + 0.5 * s, -0.2, 0.2)
            for v, s in zip(params.split_shadow_tint, skin_fold)],
        "split_highlight_tint": [
            _clip(v * config.WORKING_TINT_SCALE + s, -0.5, 0.5)
            for v, s in zip(params.split_highlight_tint, skin_fold)],
        "wb_di_ref": di_ref,
        "hue_fold_blue": hue_fold_b,
    }


def _control_entries(node: list) -> list:
    """All primaries control entries of a node (mutable tree nodes)."""
    entries = []
    controls = _first(node, 9)
    if controls is None or not isinstance(controls[2], list):
        return entries
    for group in _children(controls[2], 1):
        if not isinstance(group[2], list):
            continue
        holder = _first(group[2], 6)
        if holder is None or not isinstance(holder[2], list):
            continue
        inner = _first(holder[2], 2)
        if inner is None or not isinstance(inner[2], list):
            continue
        entries.extend(_children(inner[2], 3))
    return entries


def _entry_id(entry: list):
    first = _first(entry[2], 1) if isinstance(entry[2], list) else None
    return first[2] if first else None


def _set_float_control(node: list, control_id: int, value: float) -> bool:
    for entry in _control_entries(node):
        if _entry_id(entry) == control_id:
            payload = _first(entry[2], 2)
            payload[2] = [[1, 5, struct.pack("<f", float(value))]]
            return True
    return False


def _add_float_control(node: list, template_entry: list,
                       control_id: int, value: float) -> None:
    """Clone a proven control entry into this node's first group."""
    controls = _first(node, 9)
    group = _children(controls[2], 1)[0]
    inner = _first(_first(group[2], 6)[2], 2)
    entry = copy.deepcopy(template_entry)
    _first(entry[2], 1)[2] = control_id
    _first(entry[2], 2)[2] = [[1, 5, struct.pack("<f", float(value))]]
    inner[2].append(entry)


def _curve_points(offsets: list) -> list:
    """5 app offsets (centers .05/.25/.5/.75/.95) -> Resolve Y curve.

    Points use the proven 0..1023 scale at x = 0/.25/.5/.75/1 with the
    same Gaussian offset map as the preview, plus the template's
    (-1024,-1024) anchor and duplicated end point.
    """
    centers = (0.05, 0.25, 0.50, 0.75, 0.95)
    points = [(-1024.0, -1024.0)]
    last_y = -1.0
    for x in (0.0, 0.25, 0.50, 0.75, 1.0):
        offset = sum(o * math.exp(-((x - c) ** 2) / (2 * 0.16 ** 2))
                     for c, o in zip(centers, offsets))
        y = _clip(x + offset, 0.0, 1.0)
        y = max(y, last_y)  # keep the curve monotonic
        last_y = y
        points.append((x * 1023.0, y * 1023.0))
    points.append(points[-1])
    return points


def _set_curve(node: list, offsets: list) -> None:
    for entry in _control_entries(node):
        if _entry_id(entry) != _ID["curve_y"]:
            continue
        payload = _first(entry[2], 2)[2]
        curve = _first(payload, 8)[2]
        # Template: anchor, one EMPTY point, then x=0/.25/.5/.75/1
        # plus duplicated end. Writing into the empty point shifts
        # every point and malforms the curve.
        point_fields = [f for f in _children(curve, 1) if f[2]]
        for field, (x, y) in zip(point_fields, _curve_points(offsets)):
            # Proven template point fields are 1=x, 2=y (wire 5).
            # Writing 2/3 made Resolve reject the whole grade body
            # and Apply Grade fell back to a single default node.
            field[2] = [[1, 5, struct.pack("<f", x)],
                        [2, 5, struct.pack("<f", y)]]


def _set_exposure(node: list, stops: float) -> None:
    for entry in _control_entries(node):
        if _entry_id(entry) != _ID["exposure_hdr"]:
            continue
        # Payload: field 16 { field 1 {1:"Global", 2:stops, 3:1.0} }
        zone = _first(_first(entry[2], 2)[2], 16)[2]
        inner = _first(zone, 1)[2]
        _first(inner, 2)[2] = struct.pack("<f", float(stops))


def _set_cst(node: list, clip_uuid: str, node_index: int,
             values: dict | None = None) -> None:
    """Refresh the OFX instance binding; optionally set CST enums."""
    def walk(fields):
        for f in fields:
            if f[1] == 2 and isinstance(f[2], bytes):
                text = f[2].decode("utf-8", "ignore")
                if text.startswith("OfxImageEffectContextFilter_"):
                    f[2] = (f"OfxImageEffectContextFilter_{clip_uuid}"
                            f"_{node_index}").encode()
            elif f[1] == 2 and isinstance(f[2], list):
                walk(f[2])
    walk(node)
    if not values:
        return
    # OFX params live deep in field 10; each param is {1:name, 2:{5:val}}.
    def walk_params(fields):
        name = _first(fields, 1)
        holder = _first(fields, 2)
        if (name and holder and name[1] == 2
                and isinstance(holder[2], list)):
            raw_name = (_encode(name[2]) if isinstance(name[2], list)
                        else name[2])
            key = raw_name.decode("utf-8", "ignore")
            if key in values:
                inner = _first(holder[2], 5)
                if inner is not None:
                    inner[2] = values[key].encode()
        for f in fields:
            if f[1] == 2 and isinstance(f[2], list):
                walk_params(f[2])
    walk_params(node)


def _build_body(params: Params, profile: Profile, clip_uuid: str,
                node_enabled: dict | None,
                calibration: dict | None,
                include_keys: list | None = None) -> bytes:
    tree = _parse(_BODY_TEMPLATE)
    graph = _first(tree, 1)[2]
    nodes = _children(graph, 7)
    if len(nodes) != 10:
        raise ValueError("template node count changed")
    values = resolve_values(params, calibration)
    enabled = {key: True for key in _NODE_KEYS}
    if node_enabled:
        enabled.update(node_enabled)
    for key, node in zip(_NODE_KEYS, nodes):
        on = bool(enabled.get(key, True))
        if key == "finishing":
            on = False  # manual finishing, as in the proven file
        _first(node[2], 7)[2] = 1 if on else 0

    _set_exposure(nodes[1][2], values["exposure_stops"])
    # White balance via exact Gain-wheel RGB (converted from the
    # preview linear gains). Temp/Tint stay at 0 so the two do not
    # stack; the old Temp/Tint-only mapping under-cooled strong
    # teal grades and Resolve showed purple skin.
    _set_float_control(nodes[2][2], _ID["temperature"], 0.0)
    _set_float_control(nodes[2][2], _ID["tint"], 0.0)
    split_entries = {_entry_id(e): e
                     for e in _control_entries(nodes[7][2])}
    for name, channel_value in zip(
            ("gain_r", "gain_g", "gain_b"), values["wb_gain_wheel"]):
        _add_float_control(nodes[2][2], split_entries[_ID[name]],
                           _ID[name], channel_value)
    _set_float_control(nodes[3][2], _ID["contrast"], values["contrast"])
    _set_float_control(nodes[3][2], _ID["pivot"], values["pivot"])
    _set_curve(nodes[3][2], values["curve_offsets"])
    _set_float_control(nodes[4][2], _ID["highlights"],
                       values["highlights"])
    _set_float_control(nodes[4][2], _ID["shadows"], values["shadows"])
    # Black/white points as all-channel Lift/Gain, cloned from the
    # proven split-toning entries (same control IDs, Node 05).
    for name, channel_value in (
            ("lift_r", values["lift"]), ("lift_g", values["lift"]),
            ("lift_b", values["lift"]),
            ("gain_r", 1.0 + values["gain_offset"]),
            ("gain_g", 1.0 + values["gain_offset"]),
            ("gain_b", 1.0 + values["gain_offset"])):
        _add_float_control(nodes[4][2], split_entries[_ID[name]],
                           _ID[name], channel_value)
    _set_float_control(nodes[5][2], _ID["saturation"],
                       values["saturation"])
    for name, channel_value in zip(
            ("lift_r", "lift_g", "lift_b"),
            values["split_shadow_tint"]):
        _set_float_control(nodes[7][2], _ID[name], channel_value)
    for name, channel_value in zip(
            ("gain_r", "gain_g", "gain_b"),
            values["split_highlight_tint"]):
        _set_float_control(nodes[7][2], _ID[name], 1.0 + channel_value)

    color_space, gamma = _PROFILE_ENUMS.get(
        profile.key, ("REC709_COLORSPACE", "TWOPOINTFOUR_GAMMA"))
    _set_cst(nodes[0][2], clip_uuid, 2,
             {"inputColorSpace": color_space, "inputGamma": gamma})
    _set_cst(nodes[9][2], clip_uuid, 11)

    # Adaptive node count (v2.8): keep CST In/Out always; keep a
    # grade node only if meaningful + toggle on (or explicitly
    # included via include_keys, the "show all nodes" override).
    # Removed nodes' connections are rewired serially and the rest
    # renumber sequentially with clear labels.
    if include_keys is None:
        keep = meaningful_node_keys(params, enabled)
    else:
        keep = [k for k in _NODE_KEYS if k in set(include_keys)]
        for cst in ("cst_in", "cst_out"):
            if cst not in keep:
                keep.insert(0 if cst == "cst_in" else len(keep), cst)
    keep_idx = [_NODE_KEYS.index(k) for k in keep]
    kept_nodes = []
    for pos, idx in enumerate(keep_idx):
        node = nodes[idx]
        key = _NODE_KEYS[idx]
        if key in ("cst_in", "cst_out"):
            _first(node[2], 7)[2] = 1  # CST always on in export
        short = {"highlights_shadows": "Highlights Shadows",
                 "split_toning": "Split Toning",
                 "finishing": "Finishing"}.get(
                     key, node_display_name(key))
        label = f"{pos + 1:02d} {short}"
        if key == "finishing":
            label += " manual"
        _first(node[2], 6)[2] = label.encode()
        x = _first(node[2], 4)
        if x is not None:
            x[2] = 190 + pos * 270
        kept_nodes.append(node)
    kept_ids = [_first(n[2], 1)[2] for n in kept_nodes]
    connections = [
        [8, 2, [[1, 0, kept_ids[i]], [3, 0, kept_ids[i + 1]],
                [5, 0, 64], [6, 0, 64], [7, 0, kept_ids[i + 1]]]]
        for i in range(len(kept_ids) - 1)]
    # Input/output terminal refs point at first/last kept node.
    for field_no, node_id in ((9, kept_ids[0]), (10, kept_ids[-1])):
        terminal = _first(graph, field_no)
        if terminal is not None and isinstance(terminal[2], list):
            inner = _first(terminal[2], 3)
            if inner is not None and isinstance(inner[2], list):
                ref = _first(inner[2], 4)
                if ref is not None:
                    ref[2] = node_id
    graph[:] = [f for f in graph if f[0] not in (7, 8)]
    # Re-insert nodes+connections after the header fields (1,2,3).
    insert_at = 3
    for node in kept_nodes:
        graph.insert(insert_at, node)
        insert_at += 1
    for conn in connections:
        graph.insert(insert_at, conn)
        insert_at += 1
    return _encode(tree)


# ---------------------------------------------------------------------------
# DPX still + thumbnails
# ---------------------------------------------------------------------------

def _fit_image(image: np.ndarray, width: int, height: int) -> Image.Image:
    """Center-crop to the target aspect, then resize (float 0..1 RGB)."""
    arr = np.clip(np.asarray(image, dtype=np.float64), 0.0, 1.0)
    if arr.ndim == 2:
        arr = np.repeat(arr[:, :, None], 3, axis=2)
    arr = arr[:, :, :3]
    src_h, src_w = arr.shape[:2]
    target = width / height
    if src_w / src_h > target:
        crop_w = int(src_h * target)
        x0 = (src_w - crop_w) // 2
        arr = arr[:, x0:x0 + crop_w]
    else:
        crop_h = int(src_w / target)
        y0 = (src_h - crop_h) // 2
        arr = arr[y0:y0 + crop_h]
    pil = Image.fromarray((arr * 255.0 + 0.5).astype(np.uint8), "RGB")
    return pil.resize((width, height), Image.LANCZOS)


def make_dpx(image: np.ndarray, still_uuid: str) -> bytes:
    """1920x1080, 10-bit, big-endian DPX matching the .drx descriptor."""
    pil = _fit_image(image, 1920, 1080)
    arr = np.asarray(pil).astype(np.uint32)  # 8-bit preview values
    ten = (arr << 2) | (arr >> 6)  # scale 8-bit -> 10-bit
    packed = (ten[:, :, 0] << 22) | (ten[:, :, 1] << 12) \
        | (ten[:, :, 2] << 2)
    header = bytearray(_DPX_HEADER_TEMPLATE)
    # Sanitize identity fields; keep the proven image/film/tv sections.
    def put(offset, raw):
        header[offset:offset + len(raw)] = raw
    put(36, b"\x00" * 100)
    put(36, f"{still_uuid}.dpx".encode())
    put(136, b"\x00" * 24)
    put(136, datetime.now().strftime("%Y:%m:%d:%H:%M:%S:+00").encode())
    # Keep the proven Resolve creator/metadata section untouched;
    # zeroing it made the still differ from Resolve's own export.
    struct.pack_into(">I", header, 16, 8192 + 1920 * 1080 * 4)
    return bytes(header) + packed.astype(">u4").tobytes()


def _jpeg(image: np.ndarray, width: int, height: int) -> bytes:
    buf = io.BytesIO()
    _fit_image(image, width, height).save(buf, "JPEG", quality=88)
    return buf.getvalue()


def _clip_thumbnails(image: np.ndarray) -> bytes:
    thumb = _jpeg(image, 184, 92)
    parts = []
    for kind in (2, 4):  # the two entries in the proven file
        inner = _encode([[1, 0, 184], [2, 0, 92], [3, 0, 1],
                         [4, 2, thumb]])
        parts.append([1, 2, [[1, 0, kind], [2, 2, inner]]])
    return _encode(parts)


# ---------------------------------------------------------------------------
# Envelope + public builders
# ---------------------------------------------------------------------------

def build_powergrade(params: Params, profile: Profile,
                     final_image: np.ndarray,
                     node_enabled: dict | None = None,
                     calibration: dict | None = None,
                     label: str = "ColorMatch Grade",
                     include_keys: list | None = None) -> tuple[bytes, bytes]:
    """Return (drx_bytes, dpx_bytes) for the current grade."""
    still_uuid = str(uuid.uuid4())
    clip_uuid = str(uuid.uuid4())
    track_uuid = str(uuid.uuid4())
    body = _build_body(params, profile, clip_uuid, node_enabled,
                       calibration, include_keys)
    created = datetime.now().strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3]
    thumb_uuid = str(uuid.uuid4())
    gallery_path = os.path.expanduser(
        "~/Movies/DaVinci Resolve/.gallery")
    safe_label = re.sub(r"[<>&]", "", label)[:60] or "ColorMatch Grade"
    drx = f"""<?xml version="1.0" encoding="UTF-8"?>
<!--DbAppVer="21.2.1.0007" DbPrjVer="17"-->
<Gallery::GyStill DbId="{still_uuid}">
 <FieldsBlob>{_FIELDS_BLOB.hex()}</FieldsBlob>
 <SrcHint>Timeline 1</SrcHint>
 <SrcType>1</SrcType>
 <GalleryPath>{gallery_path}</GalleryPath>
 <Label>{safe_label}</Label>
 <RecTC>01:00:16:05</RecTC>
 <SrcTC>05:07:59:08</SrcTC>
 <DpxDescriptor>50</DpxDescriptor>
 <Width>1920</Width>
 <Height>1080</Height>
 <BitDepth>10</BitDepth>
 <PAR>1</PAR>
 <Endianship>1</Endianship>
 <CreateTime>{created}</CreateTime>
 <pClipFullVer>
  <ListMgt::LmVersion DbId="{clip_uuid}">
   <FieldsBlob/>
   <Name/>
   <HasCorrection>true</HasCorrection>
   <VerType>0</VerType>
   <ImplVersion>1</ImplVersion>
   <IncludedInRecording>true</IncludedInRecording>
   <FlatPassEnabled>false</FlatPassEnabled>
   <RGBAOutputEnabled>false</RGBAOutputEnabled>
   <Body>{_body_hex(body)}</Body>
   <UseVersionClipProcParams>true</UseVersionClipProcParams>
  </ListMgt::LmVersion>
 </pClipFullVer>
 <pTrackVer>
  <ListMgt::LmVersion DbId="{track_uuid}">
   <FieldsBlob/>
   <Name/>
   <HasCorrection>false</HasCorrection>
   <VerType>1</VerType>
   <ImplVersion>1</ImplVersion>
   <IncludedInRecording>true</IncludedInRecording>
   <FlatPassEnabled>false</FlatPassEnabled>
   <RGBAOutputEnabled>false</RGBAOutputEnabled>
   <Body>{_body_hex(_TRACK_TEMPLATE)}</Body>
   <UseVersionClipProcParams>true</UseVersionClipProcParams>
  </ListMgt::LmVersion>
 </pTrackVer>
 <PrimaryCCMode>0</PrimaryCCMode>
 <Vsr>
  <BtThumnail DbId="{thumb_uuid}">
   <FieldsBlob>{_THUMB_FIELDS_BLOB.hex()}</FieldsBlob>
   <ImgWidth>576</ImgWidth>
   <ImgHeight>324</ImgHeight>
   <Buffer>{_jpeg(final_image, 576, 324).hex()}</Buffer>
  </BtThumnail>
 </Vsr>
 <ClipThumbnails>{_clip_thumbnails(final_image).hex()}</ClipThumbnails>
 <TrackThumbnails/>
 <ReelName/>
</Gallery::GyStill>
"""
    return drx.encode("utf-8"), make_dpx(final_image, still_uuid)


def build_powergrade_zip(params: Params, profile: Profile,
                         final_image: np.ndarray,
                         node_enabled: dict | None = None,
                         calibration: dict | None = None,
                         include_keys: list | None = None) -> bytes:
    """ZIP with the pair inside its own folder, plus import README."""
    drx, dpx = build_powergrade(params, profile, final_image,
                                node_enabled, calibration,
                                include_keys=include_keys)
    if not drx or not dpx:
        raise ValueError("PowerGrade pair incomplete (.drx/.dpx)")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("colormatch-grade/colormatch-grade.drx", drx)
        z.writestr("colormatch-grade/colormatch-grade.dpx", dpx)
        keys = (include_keys if include_keys is not None
                else meaningful_node_keys(params, node_enabled))
        listing = "\n".join(
            f"  {i + 1:02d} {node_display_name(k)}"
            for i, k in enumerate(keys))
        z.writestr("colormatch-grade/README.txt",
                   POWERGRADE_README
                   + f"\nThis grade has {len(keys)} nodes:\n{listing}\n")
    return buf.getvalue()


def _zstd_decompress_stored(frame: bytes) -> bytes:
    """Decode our raw-block zstd frames (for parse-back validation)."""
    if frame[:4] != b"\x28\xb5\x2f\xfd":
        raise ValueError("not a zstd frame")
    descriptor = frame[4]
    fcs_flag = descriptor >> 6
    single = (descriptor >> 5) & 1
    i = 5
    if not single:
        i += 1  # window descriptor (not produced by our writer)
    fcs_size = (1, 2, 4, 8)[fcs_flag] if (fcs_flag or single) else 0
    i += fcs_size
    out = bytearray()
    while True:
        header = int.from_bytes(frame[i:i + 3], "little")
        i += 3
        last, block_type, size = header & 1, (header >> 1) & 3, header >> 3
        if block_type != 0:
            raise ValueError("compressed block; summary needs stored")
        out += frame[i:i + size]
        i += size
        if last:
            return bytes(out)


def parse_drx_summary(drx_bytes: bytes) -> dict:
    """Structural summary of a generated .drx (used by tests)."""
    text = drx_bytes.decode("utf-8")
    summary = {
        "version": re.search(r'DbAppVer="([^"]+)"', text).group(1),
        "label": re.search(r"<Label>([^<]*)</Label>", text).group(1),
        "width": int(re.search(r"<Width>(\d+)</Width>", text).group(1)),
        "height": int(re.search(r"<Height>(\d+)</Height>", text).group(1)),
        "bit_depth": int(re.search(r"<BitDepth>(\d+)</BitDepth>",
                                   text).group(1)),
        "descriptor": int(re.search(
            r"<DpxDescriptor>(\d+)</DpxDescriptor>", text).group(1)),
        "endianship": int(re.search(
            r"<Endianship>(\d+)</Endianship>", text).group(1)),
        "still_uuid": re.search(r'GyStill DbId="([^"]+)"', text).group(1),
        "tags": sorted(set(re.findall(r"<([A-Za-z0-9_:]+)[ >]", text))),
        "nodes": [],
    }
    body_hex = re.findall(r"<Body>([0-9a-f]+)</Body>", text)[0]
    body = _zstd_decompress_stored(bytes.fromhex(body_hex)[1:])
    graph = _first(_parse(body), 1)[2]
    for node in _children(graph, 7):
        controls = {}
        for entry in _control_entries(node[2]):
            payload = _first(entry[2], 2)[2]
            if isinstance(payload, list):
                first = _first(payload, 1)
                if first and first[1] == 5:
                    controls[_entry_id(entry)] = struct.unpack(
                        "<f", first[2])[0]
        cst = {}
        def walk(fields):
            name = _first(fields, 1)
            holder = _first(fields, 2)
            if (name and holder and name[1] == 2
                    and isinstance(holder[2], list)):
                inner = _first(holder[2], 5)
                if inner is not None:
                    raw = (_encode(inner[2])
                           if isinstance(inner[2], list) else inner[2])
                    cst[(_encode(name[2]) if isinstance(name[2], list)
                         else name[2]).decode("utf-8", "ignore")] = \
                        raw.decode("utf-8", "ignore")
            for f in fields:
                if f[1] == 2 and isinstance(f[2], list):
                    walk(f[2])
        walk(node[2])
        for entry in _control_entries(node[2]):
            if _entry_id(entry) == _ID["exposure_hdr"]:
                zone = _first(_first(entry[2], 2)[2], 16)[2]
                inner = _first(zone, 1)[2]
                controls["exposure_stops"] = struct.unpack(
                    "<f", _first(inner, 2)[2])[0]
        summary["nodes"].append({
            "label": (_encode(_first(node[2], 6)[2])
                      if isinstance(_first(node[2], 6)[2], list)
                      else _first(node[2], 6)[2]).decode(),
            "enabled": bool(_first(node[2], 7)[2]),
            "controls": controls,
            "cst": cst,
        })
    summary["connections"] = len(_children(graph, 8))
    return summary


def build_selftest_zip() -> bytes:
    """Small known grade to verify .drx import after a Resolve update."""
    from .color import PROFILES
    from .pipeline import Params
    img = np.zeros((1080, 1920, 3), dtype=np.float32)
    img[:] = (0.35, 0.30, 0.25)
    img[270:810, 480:1440] = (0.65, 0.50, 0.35)
    return build_powergrade_zip(
        Params(exposure_stops=0.25), PROFILES["sony_slog3_cine"], img,
        include_keys=["cst_in", "exposure", "cst_out"])
