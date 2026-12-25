"""Recipe cards: measured numbers -> DaVinci Resolve instructions.

Pure functions, no UI code. Calibration multipliers (from the app's
Calibration section, stored in ~/.colormatch/calibration.json) scale the
constants in config.py; see config.py for what each constant means.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field

import numpy as np

from . import config
from .analysis import HUE_BIN_NAMES, Analysis
from .color import (Profile, davinci_intermediate_decode,
                    davinci_intermediate_encode)
from .nodes import NODE_KEYS, meaningful_node_keys, node_display_name
from .pipeline import Params


@dataclass
class Card:
    node_label: str
    title: str
    reference_value: str
    clip_value: str
    delta: str
    instruction: str
    why: str
    # v2.3 simple copy-one-by-one view: where in Resolve, the exact
    # rows to type (label, value), one plain line, and whether the
    # node can be skipped entirely. The measured/why detail above
    # stays available under "Why these numbers?".
    resolve_location: str = ""
    steps: list = field(default_factory=list)  # list[(label, value)]
    plain_line: str = ""
    skip: bool = False

    @property
    def heading(self) -> str:
        num, _, rest = self.node_label.partition(" ")
        return f"Node {num} — {rest}"

    def heading_for(self, number: int) -> str:
        """Sequential heading in an adaptive (subset) node tree."""
        _, _, rest = self.node_label.partition(" ")
        return f"Node {number:02d} — {rest}"

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Recipe:
    camera_make: str
    camera_model: str
    profile_label: str
    cards: list[Card] = field(default_factory=list)
    node_tree_plan: list[str] = field(default_factory=list)
    mask_advice: list[str] = field(default_factory=list)
    params: dict = field(default_factory=dict)
    # Adaptive node count (v2.8): keys actually in this grade, in
    # order. Exports/display show only these, renumbered.
    active_keys: list = field(default_factory=list)

    @property
    def active_cards(self) -> list:
        if not self.active_keys:
            return list(self.cards)
        by_key = dict(zip(NODE_KEYS, self.cards))
        return [by_key[k] for k in self.active_keys if k in by_key]

    def to_dict(self) -> dict:
        return {
            "camera_make": self.camera_make,
            "camera_model": self.camera_model,
            "profile": self.profile_label,
            "cards": [c.to_dict() for c in self.active_cards],
            "active_keys": self.active_keys,
            "node_tree_plan": self.node_tree_plan,
            "mask_advice": self.mask_advice,
            "params": self.params,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)

    def to_markdown(self) -> str:
        lines = [
            f"# ColorMatch recipe — {self.camera_make} {self.camera_model}",
            "",
            f"Input profile: **{self.profile_label}**  ",
            "Output: Rec.709 / Gamma 2.4. Create the nodes in this order "
            "in DaVinci Resolve and copy each value, one by one.",
            f"This clip needs **{len(self.active_cards)} nodes** — "
            "neutral steps are left out.",
            "",
        ]
        for number, card in enumerate(self.active_cards, 1):
            lines += [f"## {card.heading_for(number)}", ""]
            if card.skip:
                lines += ["Leave at default — skip this node.", ""]
            else:
                lines += [f"In Resolve: **{card.resolve_location}**", ""]
                for i, (label, value) in enumerate(card.steps, 1):
                    lines.append(f"{i}. **{label}:** {value}")
                lines.append("")
            if card.plain_line:
                lines += [f"Done. {card.plain_line}", ""]
            lines += [
                "<details><summary>Why these numbers?</summary>",
                "",
                f"- Reference: {card.reference_value}",
                f"- Your clip: {card.clip_value}",
                f"- Difference: {card.delta}",
                f"- Detail: {card.instruction}",
                f"- Why: {card.why}",
                "",
                "</details>",
                "",
            ]
        lines += ["## Node tree plan", ""]
        lines += [f"- {item}" for item in self.node_tree_plan]
        if self.mask_advice:
            lines += ["", "## Mask advice", ""]
            lines += [f"- {item}" for item in self.mask_advice]
        lines.append("")
        return "\n".join(lines)


def _direction(value: float, positive: str, negative: str, neutral="leave as is"):
    if value > 0.02:
        return positive
    if value < -0.02:
        return negative
    return neutral


def build_recipe(
    ref: Analysis,
    clip: Analysis,
    params: Params,
    profile: Profile,
    camera_make: str,
    camera_model: str,
    mask_advice: list[str] | None = None,
    calibration: dict[str, float] | None = None,
    tone_mapping_in: str = "DaVinci",
    tone_mapping_out: str = "DaVinci",
    node_enabled: dict | None = None,
    include_all_nodes: bool = False,
) -> Recipe:
    cal = calibration or {}

    def const(name: str) -> float:
        return getattr(config, name) * float(cal.get(name, 1.0))

    cards: list[Card] = []

    # --- 01 CST In -------------------------------------------------------
    cards.append(Card(
        node_label="01 CST In",
        title="Color Space Transform (input)",
        reference_value="—",
        clip_value=f"{profile.resolve_input_color_space} / {profile.resolve_input_gamma}",
        delta="—",
        instruction=(
            "Add a Color Space Transform effect to this node. Set Input "
            f"Color Space = {profile.resolve_input_color_space}, Input "
            f"Gamma = {profile.resolve_input_gamma}, Output Color Space = "
            "DaVinci Wide Gamut, Output Gamma = DaVinci Intermediate. "
            f"Tone Mapping Method = {tone_mapping_in}, Gamut Mapping "
            "Method = None. (Recommended chain: Tone Mapping = "
            "DaVinci on BOTH CSTs, matching your Resolve nodes — "
            "that gives the contrasted converted base with deep "
            "blacks and natural color. Keep the app selectors the "
            "same as Resolve, or the preview will not match.) "
            "Leave Apply Forward/Inverse OOTF off. Project Settings > "
            "Color Management: Color Science = DaVinci YRGB (NOT color "
            "managed) so Resolve does not add its own transforms on top "
            "of these CST nodes. Also check Clip Attributes > Data "
            "Levels: camera MP4/MOV is usually Video (limited) range — "
            "if it is set to Full, the CST result will look washed out "
            "or crushed compared with this app."
        ),
        why="This converts your camera footage into Resolve's wide working "
            "space so every grading node after it behaves consistently. "
            "ColorMatch's preview now grades in this same DWG/Intermediate "
            "space; use the app's stage check ('CST In only' / 'CST "
            "In+Out, no grade') to compare against Resolve with only "
            "these CST nodes enabled — they should look very close.",
    ))

    # --- 02 Exposure -----------------------------------------------------
    stops = params.exposure_stops
    cards.append(Card(
        node_label="02 Exposure",
        title="Exposure",
        reference_value=f"median luma {ref.median_luma_gamma:.3f}",
        clip_value=f"median luma {clip.median_luma_gamma:.3f}",
        delta=f"{stops:+.2f} stops",
        instruction=(
            f"Primaries: adjust exposure by {stops:+.2f} stops. Practical "
            f"way: set the Gain wheel multiplier to about {2 ** stops:.2f}x "
            f"(or Offset by roughly {stops * 0.1:+.3f}). "
            + _direction(stops, "Your clip needs to be brighter.",
                         "Your clip needs to be darker.",
                         "Exposure already matches; leave it.")
        ),
        why="Exposure first: matching overall brightness makes every later "
            "judgment (contrast, color) reliable. The value is estimated "
            "from several tonal anchors (percentiles and skin) and is "
            "kept conservative when the reference and clip are composed "
            "very differently, so a dark background cannot blow out the "
            "face.",
    ))

    # --- 03 White Balance ------------------------------------------------
    da, db = params.wb_delta_ab
    gains = [max(0.05, float(g)) for g in params.wb_gains]
    # Temp/Tint from the preview gain ratios (v2.10.4): the old
    # Lab-delta scale under-cooled strong teal grades (purple skin
    # in Resolve). The PowerGrade writes Gain-wheel RGB instead.
    temp = float(np.clip(
        math.log(gains[0] / gains[2])
        * config.TEMP_UNITS_PER_LOG_RATIO,
        -config.MAX_RESOLVE_TEMP, config.MAX_RESOLVE_TEMP))
    tint = float(np.clip(
        -math.log(gains[1] / math.sqrt(gains[0] * gains[2]))
        * config.TINT_UNITS_PER_LOG_RATIO,
        -config.MAX_RESOLVE_TINT, config.MAX_RESOLVE_TINT))
    # Exact PowerGrade values (v2.10.5): Gain wheel calibrated at
    # the scene's DI level, hue-shift/skin direction folded in.
    # Imported here to keep recipe numbers identical to the .drx.
    from .drx import resolve_values
    _rv = resolve_values(params, calibration)
    gain_wheel = _rv["wb_gain_wheel"]
    cards.append(Card(
        node_label="03 White Balance",
        title="White Balance",
        reference_value=f"overall cast a* {(ref.global_cast_lab_ab or ref.midtone_lab_ab)[0]:+.1f}, b* {(ref.global_cast_lab_ab or ref.midtone_lab_ab)[1]:+.1f}",
        clip_value=f"overall cast a* {(clip.global_cast_lab_ab or clip.midtone_lab_ab)[0]:+.1f}, b* {(clip.global_cast_lab_ab or clip.midtone_lab_ab)[1]:+.1f}",
        delta=f"a* {da:+.1f}, b* {db:+.1f}",
        instruction=(
            f"Primaries Gain wheel RGB: R {gain_wheel[0]:.3f}, "
            f"G {gain_wheel[1]:.3f}, B {gain_wheel[2]:.3f} "
            f"({_direction(db, 'warmer', 'cooler')}, "
            f"{_direction(da, 'more magenta', 'more green')}). "
            "This is what the PowerGrade writes. Equivalent "
            f"Temperature {temp:+.0f}, Tint {tint:+.0f} instead — "
            "do not apply both. Trust your eyes and the skin tones."
        ),
        why="White balance second. Measured on non-skin midtones when "
            "there are enough of them; when the reference's look lives in "
            "warm skin-like objects (wood, tabletops) it blends in the "
            "overall color cast instead, so warmth comes from here rather "
            "than from destructive global saturation.",
    ))

    # --- 04 Contrast -----------------------------------------------------
    slope = params.contrast_slope
    resolve_contrast = slope ** const("CONTRAST_EXPONENT")
    cards.append(Card(
        node_label="04 Contrast",
        title="Contrast",
        reference_value=f"spread (p95-p5) {ref.contrast_spread:.3f}",
        clip_value=f"spread (p95-p5) {clip.contrast_spread:.3f}",
        delta=f"slope x{slope:.2f}",
        instruction=(
            f"Primaries: Contrast = {resolve_contrast:.3f} "
            f"(default {config.RESOLVE_CONTRAST_DEFAULT:.3f}), "
            f"Pivot = {params.contrast_pivot:.3f}. "
            + _direction(slope - 1, "More contrast than your clip has now.",
                         "Less contrast — the reference is softer/flatter.",
                         "Contrast already matches.")
        ),
        why="Contrast shapes the whole tonal curve around the pivot; do it "
            "before fine highlight/shadow work.",
    ))

    # --- 05 Highlights / Shadows -----------------------------------------
    lift = params.black_offset * config.LIFT_PER_BLACK_POINT_UNIT
    gain_off = (params.white_gain - 1.0) * config.GAIN_PER_WHITE_POINT_UNIT
    notes = []
    if ref.faded_blacks:
        notes.append("Reference has faded/lifted blacks — do not crush yours to pure black.")
    if clip.clipped_highlights:
        notes.append("Your clip has clipped highlights; no grade can recover detail there, only roll them off.")
    cards.append(Card(
        node_label="05 Highlights / Shadows",
        title="Highlights, shadows, black & white points",
        reference_value=f"black {ref.black_point:.3f}, white {ref.white_point:.3f}",
        clip_value=f"black {clip.black_point:.3f}, white {clip.white_point:.3f}",
        delta=f"black {params.black_offset:+.3f}, white x{params.white_gain:.2f}",
        instruction=(
            f"Lift wheel offset about {lift:+.3f} (all channels), "
            f"Gain wheel offset about {gain_off:+.3f}, "
            f"Shadows {params.shadow_offset * 100:+.0f}, "
            f"Highlights {params.highlight_offset * 100:+.0f} "
            "(Primaries shadow/highlight sliders, approximate). "
            + " ".join(notes)
        ),
        why="Sets where black and white land, matching faded or punchy "
            "endpoints of the reference look. Lift/Gain taper by tonal "
            "zone in the preview (Gain mostly moves highlights, Lift "
            "mostly shadows), so matching a lower reference white point "
            "does not drag the subject down with it.",
    ))

    # --- 06 Saturation ----------------------------------------------------
    sat_factor = params.saturation_factor
    resolve_sat = config.RESOLVE_SATURATION_DEFAULT * _rv["saturation"]
    cards.append(Card(
        node_label="06 Saturation",
        title="Saturation",
        reference_value=f"colorful-pixel chroma {ref.colorful_mean_chroma:.1f} (whole-frame mean {ref.mean_chroma:.1f})",
        clip_value=f"colorful-pixel chroma {clip.colorful_mean_chroma:.1f} (whole-frame mean {clip.mean_chroma:.1f})",
        delta=f"x{sat_factor:.2f}",
        instruction=(
            f"Primaries: Saturation = {resolve_sat:.0f} "
            f"(default {config.RESOLVE_SATURATION_DEFAULT:.0f}). "
            + _direction(sat_factor - 1, "Reference is more colorful.",
                         "Reference is more muted/desaturated.",
                         "Saturation already matches.")
            + " The preview holds skin back from the full increase; to "
              "match it in Resolve, qualify the skin (HSL qualifier) in a "
              "parallel node and pull Saturation down there, or simply "
              "lower this global value if the face goes too orange. The "
              "exported LUT already includes the skin protection."
        ),
        why="Saturation after contrast, because contrast changes how "
            "saturated an image appears. The value is estimated from "
            "colorful-pixel and skin chroma, not the whole-frame average, "
            "and capped: chasing a colorful reference's average with "
            "global saturation posterizes 8-bit LOG skin.",
    ))

    # --- 07 Color Shifts ---------------------------------------------------
    shift_lines = []
    for i, (shift, satf) in enumerate(
            zip(params.hue_shifts, params.hue_sat_factors)):
        if abs(shift) >= 2.0 or abs(satf - 1.0) >= 0.08:
            shift_lines.append(
                f"{HUE_BIN_NAMES[i]}: Hue vs Hue {shift:+.0f} degrees, "
                f"Hue vs Sat x{satf:.2f}"
            )
    cards.append(Card(
        node_label="07 Color Shifts",
        title="Per-hue color shifts",
        reference_value="per-hue chroma/hue measured (12 ranges)",
        clip_value="per-hue chroma/hue measured (12 ranges)",
        delta=f"{len(shift_lines)} hue range(s) need a shift",
        instruction=(
            "Curves: " + ("; ".join(shift_lines) if shift_lines else
                          "no strong per-hue shifts measured; leave curves flat.")
            + " Skin was protected in the measurement; still check faces "
              "after applying, and use a qualifier/mask if skin moves."
        ),
        why="This is where looks like 'greens toward teal' or 'warm skin, "
            "cool shadows' are built.",
    ))

    # --- 08 Split Toning ---------------------------------------------------
    def tint_words(tint_rgb):
        r, g, b = tint_rgb
        parts = []
        if r > 0.01:
            parts.append("warmer/red")
        if b > 0.01:
            parts.append("cooler/blue")
        if g > 0.01:
            parts.append("greener")
        if r < -0.01 and b < -0.01:
            parts.append("more magenta")
        return ", ".join(parts) if parts else "nearly neutral"

    cards.append(Card(
        node_label="08 Split Toning",
        title="Split toning",
        reference_value=(
            f"shadow cast a* {ref.shadow_lab_ab[0]:+.1f} b* {ref.shadow_lab_ab[1]:+.1f}; "
            f"highlight cast a* {ref.highlight_lab_ab[0]:+.1f} b* {ref.highlight_lab_ab[1]:+.1f}"),
        clip_value=(
            f"shadow cast a* {clip.shadow_lab_ab[0]:+.1f} b* {clip.shadow_lab_ab[1]:+.1f}; "
            f"highlight cast a* {clip.highlight_lab_ab[0]:+.1f} b* {clip.highlight_lab_ab[1]:+.1f}"),
        delta=f"shadows {tint_words(params.split_shadow_tint)}; "
              f"highlights {tint_words(params.split_highlight_tint)}",
        instruction=(
            "Use the Lift wheel for shadow tint and the Gain wheel for "
            f"highlight tint. Shadow RGB offset about "
            f"({params.split_shadow_tint[0]:+.3f}, {params.split_shadow_tint[1]:+.3f}, "
            f"{params.split_shadow_tint[2]:+.3f}); highlight RGB offset about "
            f"({params.split_highlight_tint[0]:+.3f}, {params.split_highlight_tint[1]:+.3f}, "
            f"{params.split_highlight_tint[2]:+.3f}). Small moves; split "
            "toning is seasoning, not the meal. "
            + (
                "Skin is matched separately from the surroundings: in a "
                "parallel node, qualify the skin (HSL qualifier), and "
                f"apply a gentle skin-only tint of about RGB "
                f"({params.skin_tint[0]:+.3f}, {params.skin_tint[1]:+.3f}, "
                f"{params.skin_tint[2]:+.3f}) via the Gamma/Gain wheels, "
                "so faces move toward the reference's skin without "
                "dragging the background with them. The preview and LUT "
                "already include this skin separation."
                if any(abs(v) > 0.004 for v in params.skin_tint) else
                "Skin already sits close to the reference's skin cast, "
                "so no separate skin tint is suggested.")
        ),
        why="Separate shadow/highlight color casts are a big part of film "
            "looks (e.g. teal shadows, warm highlights). When both "
            "images' shadows are near-black they carry no measurable "
            "cast, so the shadow tint blends in the overall cast — that "
            "is what warms a neutral-gray background toward an amber "
            "reference without lifting the black point.",
    ))

    # --- 09 Finishing -------------------------------------------------------
    fin = params.finishing
    suggestions = []
    if fin.get("grain"):
        suggestions.append("add film grain (Effects > Resolve FX > Film Grain, "
                           "or a grain overlay) in a parallel node")
    if fin.get("glow"):
        suggestions.append("add a gentle glow/bloom (Effects > Resolve FX > "
                           "Glow) in a parallel node, mixed low")
    if fin.get("vignette"):
        suggestions.append("add a vignette (Color page vignette tool or a "
                           "power window) in a parallel node")
    nr = float(fin.get("noise_reduction", 35))
    sharp = float(fin.get("sharpen", 25))
    cards.append(Card(
        node_label="09 Finishing (parallel, optional)",
        title="Noise reduction + sharpen + finishing",
        reference_value=(
            f"grain {fin.get('ref_grain', 0):.3f}, glow {fin.get('ref_glow', 0):.3f}, "
            f"edge/center {fin.get('ref_vignette_ratio', 1):.2f}"),
        clip_value=(
            f"grain {fin.get('clip_grain', 0):.3f}, glow {fin.get('clip_glow', 0):.3f}, "
            f"edge/center {fin.get('clip_vignette_ratio', 1):.2f}"),
        delta=(f"noise reduction {nr:.0f}/100, sharpen {sharp:.0f}/100"
               + ("; " + "; ".join(suggestions) if suggestions else "")),
        instruction=(
            f"Noise reduction {nr:.0f}/100 and sharpen {sharp:.0f}/100 "
            "are in the app preview (Node 09) but are NOT in the LUT "
            "(a LUT is color-only). In Resolve: CST does not denoise "
            "or sharpen by itself. For NR, use the Color page Motion "
            "Effects / Noise Reduction controls if your free Resolve "
            "shows them (spatial NR is limited/Studio-gated in some "
            "versions — if it is locked, use a mild Blur in a parallel "
            "node mixed low, or denoise before grading); start around "
            f"Chroma {nr * 0.5:.0f}, Luma {nr * 0.25:.0f} and stop "
            "before skin looks waxy. Then sharpen gently: Color page "
            "Blur/Sharpen or Effects > Resolve FX > Sharpen, radius "
            f"small, amount about {sharp:.0f}/100, checking hair/"
            "glasses edges for halos. "
            + (("Also, in a parallel node: " + "; ".join(suggestions)
                + ". Use the parallel mixer's key/output gain to dial "
                  "the amount.") if suggestions else
               "No grain/glow/vignette difference was confidently "
               "detected; add those by eye only if the reference "
               "clearly has them.")
        ),
        why="Dark 8-bit LOG grain gets amplified by contrast and "
            "saturation, so the graded preview looks noisier than a "
            "CST-only export (whose H.264 compression also smooths "
            "color grain). Gentle NR before sharpening cleans color "
            "speckle while keeping real detail; finishing sits in a "
            "parallel node so it can be mixed or removed without "
            "disturbing the grade underneath.",
    ))

    # --- 10 CST Out ----------------------------------------------------------
    cards.append(Card(
        node_label="10 CST Out",
        title="Color Space Transform (output)",
        reference_value="Rec.709 / Gamma 2.4",
        clip_value="DaVinci Wide Gamut / DaVinci Intermediate (working space)",
        delta="—",
        instruction=(
            "Add a Color Space Transform effect to this last node. Set "
            "Input Color Space = DaVinci Wide Gamut, Input Gamma = "
            "DaVinci Intermediate, Output Color Space = Rec.709, Output "
            f"Gamma = Gamma 2.4. Tone Mapping Method = {tone_mapping_out}. "
            "Gamut Mapping Method = "
            "Saturation Compression if your Resolve shows it (smoothly "
            "compresses out-of-Rec.709 color instead of clipping it "
            "into flat patches); if the control is not shown, leave the "
            "default. Leave Max Input/Output Luminance at defaults and "
            "Apply Forward/Inverse OOTF off. These are the settings "
            "ColorMatch's preview model assumes — different tone/gamut "
            "mapping here is the most common reason Resolve looks "
            "different from the app preview."
        ),
        why="Converts the wide working space back to your Rec.709 Gamma 2.4 "
            "delivery space. Nothing should come after this node except "
            "delivery-safe finishing.",
    ))


    # --- v2.3 simple steps: what to tweak, how much, nothing else ------
    def _rgb(t):
        return f"R {t[0]:+.3f} · G {t[1]:+.3f} · B {t[2]:+.3f}"

    c = cards[0]
    c.resolve_location = "Effects > Color Space Transform"
    c.steps = [
        ("Input Color Space", profile.resolve_input_color_space),
        ("Input Gamma", profile.resolve_input_gamma),
        ("Output Color Space", "DaVinci Wide Gamut"),
        ("Output Gamma", "DaVinci Intermediate"),
        ("Tone Mapping Method", tone_mapping_in),
        ("Gamut Mapping Method", "None"),
        ("Apply Forward/Inverse OOTF", "Off"),
    ]
    c.plain_line = "Converts your camera footage into Resolve's working space."

    c = cards[1]
    c.resolve_location = "Color Wheels > HDR"
    c.skip = abs(stops) < 0.05
    c.steps = [("Exposure", f"{stops:+.2f} stops")]
    c.plain_line = ("Makes the image brighter." if stops > 0 else
                    "Makes the image darker.")

    c = cards[2]
    c.resolve_location = "Color Wheels > Primaries"
    c.skip = all(abs(g - 1.0) < 0.01 for g in gain_wheel)
    c.steps = [("Gain R", f"{gain_wheel[0]:.3f}"),
               ("Gain G", f"{gain_wheel[1]:.3f}"),
               ("Gain B", f"{gain_wheel[2]:.3f}")]
    warm = "warmer" if temp > 0 else "cooler"
    mag = "more magenta" if tint > 0 else "more green"
    c.plain_line = (f"Makes the image {warm}." if abs(temp) >= abs(tint)
                    else f"Makes the image {mag}.")

    c = cards[3]
    c.resolve_location = "Color Wheels > Primaries, then Curves > Custom"
    c.skip = (abs(resolve_contrast - 1.0) < 0.01
              and abs(params.contrast_pivot
                      - config.RESOLVE_PIVOT_DEFAULT) < 0.01
              and not any(abs(v) >= 0.005 for v in params.curve_offsets))
    c.steps = [("Contrast", f"{resolve_contrast:.3f}"),
               ("Pivot", f"{params.contrast_pivot:.3f}")]
    for name, offset in zip(
            ("Blacks", "Shadows", "Mids", "Highlights", "Whites"),
            params.curve_offsets):
        if abs(offset) >= 0.005:
            c.steps.append(
                (f"Curves > Custom — {name} point", f"{offset * 100:+.0f}"))
    c.plain_line = ("Adds contrast." if resolve_contrast > 1 else
                    "Softens contrast — flatter, like the reference.")

    c = cards[4]
    c.resolve_location = "Color Wheels > Primaries"
    c.steps = []
    if abs(params.shadow_offset * 100) >= 1:
        c.steps.append(("Shadows", f"{params.shadow_offset * 100:+.0f}"))
    if abs(params.highlight_offset * 100) >= 1:
        c.steps.append(("Highlights",
                        f"{params.highlight_offset * 100:+.0f}"))
    if abs(lift) >= 0.005:
        c.steps.append(("Lift wheel offset (all channels)", f"{lift:+.3f}"))
    if abs(gain_off) >= 0.005:
        c.steps.append(("Gain wheel offset (all channels)",
                        f"{gain_off:+.3f}"))
    c.skip = not c.steps
    c.plain_line = "Sets where the blacks and whites land."

    c = cards[5]
    c.resolve_location = "Color Wheels > Primaries"
    c.skip = abs(resolve_sat - config.RESOLVE_SATURATION_DEFAULT) < 1
    c.steps = [("Saturation", f"{resolve_sat:.0f}")]
    if params.skin_protection > 0.01 and resolve_sat > 50:
        c.steps.append((
            "Skin protection (parallel qualifier node, pull Saturation "
            "back on skin)", f"{params.skin_protection * 100:.0f}% hold-back"))
    c.plain_line = ("Makes colors stronger." if resolve_sat > 50 else
                    "Makes colors softer / more muted.")

    c = cards[6]
    c.resolve_location = "Curves > Hue vs Hue / Hue vs Sat"
    c.steps = []
    for i, (shift, satf) in enumerate(
            zip(params.hue_shifts, params.hue_sat_factors)):
        if abs(shift) >= 2.0:
            c.steps.append((f"{HUE_BIN_NAMES[i]} — Hue vs Hue",
                            f"{shift:+.0f}°"))
        if abs(satf - 1.0) >= 0.08:
            c.steps.append((f"{HUE_BIN_NAMES[i]} — Hue vs Sat",
                            f"×{satf:.2f}"))
    c.skip = not c.steps
    c.plain_line = "Shifts only the colors listed — nothing else moves."

    c = cards[7]
    c.resolve_location = "Color Wheels > Primaries (Lift / Gain wheels)"
    c.steps = []
    if any(abs(v) > 0.004 for v in params.split_shadow_tint):
        c.steps.append(("Lift wheel — shadow tint",
                        _rgb(_rv["split_shadow_tint"])))
    if any(abs(v) > 0.004 for v in params.split_highlight_tint):
        c.steps.append(("Gain wheel — highlight tint",
                        _rgb([1.0 + v for v in _rv["split_highlight_tint"]])))
    if any(abs(v) > 0.004 for v in params.skin_tint):
        c.steps.append(("Skin only (parallel node, HSL qualifier, "
                        "Gamma/Gain)", _rgb(params.skin_tint)))
    c.skip = not c.steps
    c.plain_line = "Tints the shadows and highlights separately."

    c = cards[8]
    c.resolve_location = "Motion Effects (NR) + Effects > Sharpen"
    c.steps = []
    if nr >= 1:
        c.steps.append(("Noise reduction", f"{nr:.0f} / 100"))
        c.steps.append(("  Chroma / Luma (starting point)",
                        f"{nr * 0.5:.0f} / {nr * 0.25:.0f}"))
    if sharp >= 1:
        c.steps.append(("Sharpen amount", f"{sharp:.0f} / 100"))
    for name, key in (("Vignette", "vignette"), ("Film grain", "grain"),
                      ("Glow", "glow"), ("Halation", "halation")):
        amount = fin.get(f"{key}_amount")
        if amount is None:
            amount = 25 if fin.get(key) else 0
        if float(amount) >= 1:
            c.steps.append(
                (f"{name} (parallel node)", f"{float(amount):.0f} / 100"))
    c.skip = not c.steps
    c.plain_line = "Cleans grain, sharpens a little, adds film finishing."

    c = cards[9]
    c.resolve_location = "Effects > Color Space Transform"
    c.steps = [
        ("Input Color Space", "DaVinci Wide Gamut"),
        ("Input Gamma", "DaVinci Intermediate"),
        ("Output Color Space", "Rec.709"),
        ("Output Gamma", "Gamma 2.4"),
        ("Tone Mapping Method", tone_mapping_out),
        ("Gamut Mapping Method",
         "Saturation Compression (if shown, else leave default)"),
        ("Max Input / Output Luminance", "Leave at default"),
        ("Apply Forward/Inverse OOTF", "Off"),
    ]
    c.plain_line = "Converts back to Rec.709 for delivery. Last node — nothing after it."

    for c in cards:
        if c.skip:
            c.plain_line = "Nothing to change here."

    active_keys = meaningful_node_keys(
        params, node_enabled, include_all=include_all_nodes)
    chain = " -> ".join(
        f"{i + 1:02d} {node_display_name(k)}"
        for i, k in enumerate(active_keys))
    node_tree = [
        f"Serial chain ({len(active_keys)} nodes for this clip): "
        f"{chain}. Neutral steps are omitted — add them back only "
        "if you want to tweak by hand.",
        "Optional shortcut: the exported .cube LUT lives in the "
        "DWG/Intermediate working space — apply it in ONE node between "
        "CST In and CST Out instead of the grade nodes (less "
        "editable, same look). Do not apply it after CST Out.",
        "Label each node exactly as the card title so future-you can "
        "read the tree. Disable nodes one at a time to check each "
        "step's effect.",
        "Masks/power windows are yours to add (ColorMatch cannot create "
        "them in free Resolve); see mask advice below.",
    ]

    return Recipe(
        camera_make=camera_make,
        camera_model=camera_model,
        profile_label=profile.label,
        cards=cards,
        node_tree_plan=node_tree,
        mask_advice=mask_advice or [],
        params=params.to_dict(),
        active_keys=active_keys,
    )
