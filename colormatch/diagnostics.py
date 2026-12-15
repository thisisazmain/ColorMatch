"""Grade health check: plain-language exposure/contrast/color verdicts.

Pure functions, no UI code. Inputs are display-referred analyses
(Rec.709 Gamma 2.4) of the reference, the clip's base conversion
(CST In+Out, no grade), and the predicted full grade.

The point is judgment, not just a pretty preview: is anything clipping
or crushing, is skin overexposed or an unnatural hue, how far are
exposure/contrast/colorfulness from the reference, and what should the
user do about it in Resolve. Each check returns a level
("ok" / "warn" / "bad"), a title, a detail with the measured numbers,
and a suggested action.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .analysis import Analysis


@dataclass
class Diagnostic:
    level: str  # "ok" | "warn" | "bad"
    title: str
    detail: str
    action: str


def _stops(ref_lin: float, clip_lin: float) -> float | None:
    if ref_lin > 1e-5 and clip_lin > 1e-5:
        return math.log2(ref_lin / clip_lin)
    return None


def _skin_hue_degrees(a: Analysis) -> float | None:
    if not a.skin_median_lab_ab:
        return None
    return math.degrees(math.atan2(a.skin_median_lab_ab[1],
                                   a.skin_median_lab_ab[0]))


def grade_health(ref: Analysis, base: Analysis,
                 predicted: Analysis) -> list[Diagnostic]:
    """Health checks for the predicted grade (base shown for context)."""
    out: list[Diagnostic] = []

    # --- Highlight clipping -------------------------------------------
    clip_pct = predicted.channel_clipped_fraction * 100.0
    ref_clip_pct = ref.channel_clipped_fraction * 100.0
    if clip_pct > max(ref_clip_pct + 1.0, 2.0):
        level = "bad" if clip_pct > 5.0 else "warn"
        out.append(Diagnostic(
            level, "Highlights clipping",
            f"{clip_pct:.1f}% of the predicted frame has a channel at "
            f"pure white (reference: {ref_clip_pct:.1f}%; your ungraded "
            f"base conversion: {base.channel_clipped_fraction * 100:.1f}%). "
            "Clipped areas lose all detail and color.",
            "Reduce Exposure a little (try -0.3 stops) or lower Gain / "
            "Highlights on the Highlights-Shadows node. If the base "
            "conversion already clips, the footage itself is overexposed "
            "there — only roll-off can soften it."))
    else:
        out.append(Diagnostic(
            "ok", "Highlights",
            f"Only {clip_pct:.1f}% of pixels clip at white "
            f"(reference {ref_clip_pct:.1f}%).",
            "No action needed."))

    # --- Crushed blacks -------------------------------------------------
    crush_pct = predicted.crushed_fraction * 100.0
    ref_crush_pct = ref.crushed_fraction * 100.0
    if crush_pct > ref_crush_pct + 8.0:
        out.append(Diagnostic(
            "warn", "Blacks crushing",
            f"{crush_pct:.0f}% of the predicted frame sits at pure black "
            f"vs {ref_crush_pct:.0f}% in the reference. Shadow detail is "
            "being thrown away.",
            "Raise Lift/Shadows slightly or reduce Contrast; check the "
            "waveform's bottom trace in Resolve."))
    elif ref.faded_blacks and not predicted.faded_blacks:
        out.append(Diagnostic(
            "warn", "Reference blacks are faded, yours are not",
            f"Reference black point is lifted ({ref.black_point:.3f}) "
            f"but the predicted grade's is {predicted.black_point:.3f}.",
            "Raise Lift a touch for that faded film look; do not crush "
            "to pure black."))
    else:
        out.append(Diagnostic(
            "ok", "Blacks",
            f"{crush_pct:.0f}% crushed black (reference "
            f"{ref_crush_pct:.0f}%), black point "
            f"{predicted.black_point:.3f} vs reference "
            f"{ref.black_point:.3f}.",
            "No action needed."))

    # --- Exposure vs reference (median + skin) --------------------------
    med_stops = _stops(ref.median_luma_linear, predicted.median_luma_linear)
    skin_stops = None
    if (ref.skin_fraction >= 0.01 and predicted.skin_fraction >= 0.01):
        skin_stops = _stops(ref.skin_median_luma_linear,
                            predicted.skin_median_luma_linear)
    if med_stops is not None:
        parts = [f"overall brightness is {med_stops:+.2f} stops from "
                 "the reference"]
        if skin_stops is not None:
            parts.append(f"skin brightness {skin_stops:+.2f} stops")
        worst = max(abs(med_stops), abs(skin_stops or 0.0))
        if worst > 0.75:
            direction = "brighter" if (skin_stops or med_stops) < 0 else "darker"
            out.append(Diagnostic(
                "warn", "Exposure still off",
                "Predicted " + "; ".join(parts) + " (negative = your "
                "result is brighter). Different scenes never match "
                "exactly, but this is a big gap.",
                f"If the face looks {direction} than you want, trim the "
                "Exposure node by about "
                f"{abs(skin_stops or med_stops) * 0.7:.1f} stops and "
                "re-check. Trust skin over the whole-frame number."))
        else:
            out.append(Diagnostic(
                "ok", "Exposure",
                "Predicted " + "; ".join(parts) + ".",
                "Close enough; fine-tune by eye."))
    # Skin absolute overexposure, regardless of reference.
    if (predicted.skin_fraction >= 0.01
            and predicted.skin_median_luma_gamma > 0.78):
        out.append(Diagnostic(
            "bad", "Skin overexposed",
            f"Median skin brightness is "
            f"{predicted.skin_median_luma_gamma:.2f} (display 0..1) — "
            "faces this bright usually lose texture and go waxy/orange.",
            "Pull Exposure or Gain down until skin sits roughly "
            "0.35–0.65, then add contrast back if it looks flat."))

    # --- Contrast vs reference ------------------------------------------
    if ref.contrast_spread > 1e-4:
        ratio = predicted.contrast_spread / ref.contrast_spread
        if ratio > 1.25:
            out.append(Diagnostic(
                "warn", "More contrast than the reference",
                f"Predicted tonal spread is {ratio:.2f}x the reference's "
                f"({predicted.contrast_spread:.3f} vs "
                f"{ref.contrast_spread:.3f}).",
                "Reduce Contrast a little or lift shadows; watch skin "
                "gradients for banding."))
        elif ratio < 0.75:
            out.append(Diagnostic(
                "warn", "Flatter than the reference",
                f"Predicted tonal spread is {ratio:.2f}x the reference's "
                f"({predicted.contrast_spread:.3f} vs "
                f"{ref.contrast_spread:.3f}).",
                "Add Contrast or pull Lift down / Gain up to stretch "
                "the endpoints toward the reference."))
        else:
            out.append(Diagnostic(
                "ok", "Contrast",
                f"Tonal spread {predicted.contrast_spread:.3f} vs "
                f"reference {ref.contrast_spread:.3f}.",
                "No action needed."))

    # --- Colorfulness vs reference ---------------------------------------
    if ref.colorful_mean_chroma > 0.5:
        ratio = predicted.colorful_mean_chroma / ref.colorful_mean_chroma
        if ratio > 1.3:
            out.append(Diagnostic(
                "warn", "More colorful than the reference",
                f"Colorful-pixel chroma is {ratio:.2f}x the reference "
                f"({predicted.colorful_mean_chroma:.1f} vs "
                f"{ref.colorful_mean_chroma:.1f}). Oversaturation is the "
                "usual cause of unnatural skin.",
                "Lower Saturation a few points; if only the face is too "
                "much, qualify skin in a parallel node and desaturate "
                "there."))
        elif ratio < 0.7:
            out.append(Diagnostic(
                "warn", "Less colorful than the reference",
                f"Colorful-pixel chroma is {ratio:.2f}x the reference "
                f"({predicted.colorful_mean_chroma:.1f} vs "
                f"{ref.colorful_mean_chroma:.1f}).",
                "Raise Saturation a little, or strengthen split toning "
                "if the missing color is mostly warmth/coolness."))
        else:
            out.append(Diagnostic(
                "ok", "Colorfulness",
                f"Colorful-pixel chroma "
                f"{predicted.colorful_mean_chroma:.1f} vs reference "
                f"{ref.colorful_mean_chroma:.1f}.",
                "No action needed."))

    # --- Skin hue naturalness ---------------------------------------------
    pred_hue = _skin_hue_degrees(predicted)
    ref_hue = _skin_hue_degrees(ref)
    # Require real skin chroma: after a warm grade the skin mask also
    # catches tinted background, whose near-zero chroma would otherwise
    # produce a meaningless hue angle and a false warning.
    if (pred_hue is not None and predicted.skin_fraction >= 0.01
            and predicted.skin_median_chroma >= 8.0):
        # Natural skin in Lab sits roughly a* 5..25, b* 8..30 (hue angle
        # ~35..65 degrees). Far outside that reads green/magenta/orange.
        if pred_hue < 25.0 or pred_hue > 75.0:
            out.append(Diagnostic(
                "warn", "Skin hue looks unnatural",
                f"Predicted skin Lab a*/b* = "
                f"{predicted.skin_median_lab_ab[0]:+.1f}/"
                f"{predicted.skin_median_lab_ab[1]:+.1f} (hue angle "
                f"{pred_hue:.0f}°; natural skin is roughly 35–65°"
                + (f", reference skin is {ref_hue:.0f}°" if ref_hue is not None else "")
                + ").",
                "Check white balance first (Tint for green/magenta, "
                "Temperature for blue/orange), then skin saturation. "
                "Use the vectorscope skin-tone line in Resolve."))
        elif ref_hue is not None and abs(pred_hue - ref_hue) > 18.0:
            out.append(Diagnostic(
                "warn", "Skin hue differs from reference skin",
                f"Predicted skin hue angle {pred_hue:.0f}° vs reference "
                f"skin {ref_hue:.0f}°.",
                "Nudge Temperature/Tint or the skin qualifier node "
                "toward the reference skin; surroundings may already "
                "match, so prefer a skin-only correction."))
        else:
            out.append(Diagnostic(
                "ok", "Skin hue",
                f"Predicted skin Lab a*/b* = "
                f"{predicted.skin_median_lab_ab[0]:+.1f}/"
                f"{predicted.skin_median_lab_ab[1]:+.1f} "
                f"(hue {pred_hue:.0f}°), inside the natural range.",
                "No action needed."))

    return out


@dataclass
class MatchConfidence:
    level: str  # "high" | "medium" | "low"
    title: str
    detail: str
    suggestion: str


def match_confidence(ref: Analysis, clip: Analysis) -> MatchConfidence:
    """How much to trust the auto match, in plain language (v2.6).

    The estimator matches statistics; when the reference and clip are
    very different scenes (brightness, contrast, skin presence,
    colorfulness), those statistics partly measure composition, not
    the look. This warns instead of silently over-matching.
    """
    reasons: list[str] = []
    score = 0
    stops = _stops(ref.median_luma_linear, clip.median_luma_linear)
    if stops is not None and abs(stops) > 1.5:
        score += 2 if abs(stops) > 2.5 else 1
        reasons.append(
            f"reference is about {abs(stops):.1f} stops "
            f"{'brighter' if stops > 0 else 'darker'} than your clip")
    if ref.contrast_spread > 0.05 and clip.contrast_spread > 0.05:
        ratio = ref.contrast_spread / clip.contrast_spread
        if ratio > 1.8 or ratio < 0.55:
            score += 1
            reasons.append("contrast range is very different")
    ref_skin = ref.skin_fraction >= 0.02
    clip_skin = clip.skin_fraction >= 0.02
    if ref_skin != clip_skin:
        score += 1
        reasons.append(
            "skin is clearly visible in the "
            + ("reference but not your clip" if ref_skin
               else "clip but not the reference"))
    if ref.colorful_mean_chroma > 3 and clip.colorful_mean_chroma > 3:
        ratio = ref.colorful_mean_chroma / clip.colorful_mean_chroma
        if ratio > 2.2 or ratio < 0.45:
            score += 1
            reasons.append("colorfulness is very different")
    if score == 0:
        return MatchConfidence(
            "high", "Match confidence: high",
            "Reference and clip are similar enough for the statistics "
            "to describe the look, not just the scene.",
            "Strength 100 is a good starting point.")
    level = "low" if score >= 3 else "medium"
    suggestion = (
        "Try Strength 60–80 and judge skin by eye; expect more "
        "manual finishing." if level == "low" else
        "Try Strength 80–100; check skin and blacks before copying "
        "every value.")
    return MatchConfidence(
        level, f"Match confidence: {level}",
        "The " + "; ".join(reasons) + ". The app still matches the "
        "look as far as it safely can, but some numbers may be "
        "chasing scene differences instead of color.",
        suggestion)
