"""Re-check loop: compare a graded still from Resolve vs the reference.

Pure functions, no UI code.
"""

from __future__ import annotations

from .analysis import Analysis
from .pipeline import estimate_exposure_stops


def recheck_advice(ref: Analysis, graded: Analysis) -> list[str]:
    """Plain-language remaining differences and next adjustments."""
    advice: list[str] = []

    if graded.median_luma_linear > 1e-6 and ref.median_luma_linear > 1e-6:
        # Same robust multi-anchor estimate as the main pipeline, so a
        # composition difference is not reported as an exposure error.
        stops = estimate_exposure_stops(ref, graded)
        if abs(stops) >= 0.08:
            direction = "brighter" if stops > 0 else "darker"
            advice.append(
                f"Exposure: still {abs(stops):.2f} stops too "
                f"{'dark' if stops > 0 else 'bright'} — make the image "
                f"{direction} by about {abs(stops):.2f} stops "
                "(01 Exposure node)."
            )
        else:
            advice.append("Exposure: median brightness matches well.")

    da = ref.midtone_lab_ab[0] - graded.midtone_lab_ab[0]
    db = ref.midtone_lab_ab[1] - graded.midtone_lab_ab[1]
    if abs(db) >= 1.0:
        advice.append(
            f"White balance: still slightly too "
            f"{'cool/blue' if db > 0 else 'warm/yellow'} — move Temperature "
            f"{'up (warmer)' if db > 0 else 'down (cooler)'} a little "
            "(02 White Balance node)."
        )
    if abs(da) >= 1.0:
        advice.append(
            f"Tint: still slightly too "
            f"{'green' if da > 0 else 'magenta'} — move Tint "
            f"{'toward magenta' if da > 0 else 'toward green'} a little."
        )
    if abs(da) < 1.0 and abs(db) < 1.0:
        advice.append("White balance: midtone cast matches well.")

    if clip_spread := graded.contrast_spread:
        ratio = ref.contrast_spread / max(clip_spread, 1e-6)
        if ratio > 1.08:
            advice.append("Contrast: still flatter than the reference — "
                          "raise Contrast a little (03 Contrast node).")
        elif ratio < 0.92:
            advice.append("Contrast: still punchier than the reference — "
                          "lower Contrast a little (03 Contrast node).")
        else:
            advice.append("Contrast: tonal spread matches well.")

    if graded.mean_chroma > 0.5:
        ratio = ref.mean_chroma / graded.mean_chroma
        if ratio > 1.1:
            advice.append("Saturation: still more muted than the reference "
                          "— raise Saturation a little (05 Saturation node).")
        elif ratio < 0.9:
            advice.append("Saturation: still more colorful than the "
                          "reference — lower Saturation a little.")
        else:
            advice.append("Saturation: overall colorfulness matches well.")

    if graded.clipped_highlights and not ref.clipped_highlights:
        advice.append(
            "Highlights are clipping in your grade but not in the "
            "reference — lower Gain/Highlights or soften the CST Out tone "
            "mapping."
        )
    if ref.faded_blacks and graded.black_point < ref.black_point - 0.03:
        advice.append(
            "The reference has faded/lifted blacks; yours are deeper — "
            "raise Lift a little (04 Highlights/Shadows node)."
        )
    if graded.looks_like_log:
        advice.append(
            "Warning: this graded still still looks like LOG (flat, lifted "
            "blacks, washed out). Check that 00 CST In and 99 CST Out are "
            "both enabled and set correctly."
        )
    return advice
