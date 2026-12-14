"""Calibration constants for ColorMatch.

IMPORTANT — READ THIS BEFORE TUNING
====================================
DaVinci Resolve's controls (Temperature, Tint, Contrast, Saturation, the
color wheels, ...) do NOT map 1:1 to physical units. There is no published
formula that says "one unit of Resolve Temperature equals X". So every
conversion between ColorMatch's measured, physical values (stops, Lab units,
ratios) and the numbers we tell you to type into Resolve lives HERE, in one
place, with a comment explaining what it does and which direction to move it.

How to calibrate (the honest way):
  1. Run ColorMatch on a reference + clip pair and apply the recipe in Resolve.
  2. Export a graded still from Resolve and upload it to the Re-check tab.
  3. If a step consistently overshoots (e.g. white balance always goes too
     warm), reduce that step's constant a little (e.g. by 10-20%).
     If it consistently undershoots, increase it.
  4. The app's Calibration section can store multipliers for these constants
     in ~/.colormatch/calibration.json without editing this file. Editing
     this file changes the defaults for everyone; the JSON file is personal.

All constants below are starting points chosen to be sane, not gospel.
"""

# ---------------------------------------------------------------------------
# Exposure
# ---------------------------------------------------------------------------
# Hard cap on suggested exposure change, in stops. Bigger corrections than
# this usually mean the reference and clip are too different to match by
# exposure alone, and pushing further destroys highlights/shadows.
MAX_EXPOSURE_STOPS = 3.0

# Exposure is estimated from several tonal anchors (luma percentiles and,
# when reliable, median skin luma), not the median alone. When the anchors
# AGREE, the clip really is brighter/darker than the reference and the full
# correction is applied. When they DISAGREE, the two scenes are composed
# differently (e.g. a bright city reference vs a mostly-black portrait), so
# the median ratio mostly measures composition, not exposure — applying it
# in full blows out faces and amplifies noise. Disagreement (the weighted
# interquartile range of the anchor estimates, in stops) beyond
# EXPOSURE_AGREEMENT_TOLERANCE therefore damps the correction:
#   damping = 1 / (1 + (disagreement - tolerance) / EXPOSURE_DAMPING_SCALE)
# Raising EXPOSURE_DAMPING_SCALE makes mismatched scenes get stronger
# exposure corrections; lowering it makes them gentler.
EXPOSURE_AGREEMENT_TOLERANCE = 0.35
EXPOSURE_DAMPING_SCALE = 0.75
# A positive correction may not push skin or the p95 highlight anchor more
# than this many stops past where the reference has them. Protects faces
# and highlights even when the overall scene looks much darker.
EXPOSURE_ANCHOR_HEADROOM_STOPS = 0.75
# Skin anchor is trusted only when both images have at least this fraction
# of skin-mask pixels.
EXPOSURE_MIN_SKIN_FRACTION = 0.01

# Resolve exposure guidance: we suggest using the Primaries "Gain" wheel /
# Offset and express the change in stops plus a gain multiplier
# (multiplier = 2 ** stops). No constant needed; stops are physical.

# ---------------------------------------------------------------------------
# White balance
# ---------------------------------------------------------------------------
# Channel gains applied in the preview per 1.0 unit of Lab a*/b* difference
# between reference and clip midtones.
#   - b* is blue(-) <-> yellow(+). To make the image warmer we raise the red
#     gain and lower the blue gain.
#   - a* is green(-) <-> magenta(+). To make the image more magenta we lower
#     the green gain.
# If the preview's white balance change looks stronger than what the same
# recipe does in Resolve, lower this. Typical sane range: 0.005 - 0.03.
WB_GAIN_PER_LAB_UNIT = 0.012

# Resolve Temperature units suggested per 1.0 unit of Lab b* difference.
# Resolve's Temperature slider is roughly in "hundreds of Kelvin"-ish units
# around a 0 default for camera raw / a neutral default in the Color page;
# in practice a value of +/-200 is a clearly visible shift. We suggest
# delta_temp = delta_b * TEMP_UNITS_PER_LAB_UNIT.
# If typing our suggested Temperature into Resolve changes the image MORE
# than the preview showed, lower this constant.
TEMP_UNITS_PER_LAB_UNIT = 18.0

# Resolve Tint units suggested per 1.0 unit of Lab a* difference.
# Positive Tint = more magenta, negative = more green.
TINT_UNITS_PER_LAB_UNIT = 6.0

# Clamp suggested Temperature/Tint so a weird reference cannot produce a
# silly instruction like "Temperature +4000".
MAX_TEMP_DELTA = 1200.0
MAX_TINT_DELTA = 150.0

# ---------------------------------------------------------------------------
# Contrast
# ---------------------------------------------------------------------------
# Resolve Contrast default is 1.000 and Pivot default is 0.435.
# We suggest Contrast = measured_slope ** CONTRAST_EXPONENT.
# The exponent < 1 softens the suggestion because Resolve's contrast works
# in its working space (DaVinci Wide Gamut / Intermediate between the CSTs),
# which reacts a bit differently from our Rec.709 preview space.
# If Resolve contrast changes look stronger than the preview, lower this.
CONTRAST_EXPONENT = 0.85
RESOLVE_CONTRAST_DEFAULT = 1.0
RESOLVE_PIVOT_DEFAULT = 0.435
# Clamp the suggested contrast slope so one odd histogram cannot suggest
# an extreme, destructive value.
MIN_CONTRAST_SLOPE = 0.55
MAX_CONTRAST_SLOPE = 1.9

# ---------------------------------------------------------------------------
# Highlights / shadows / black & white points
# ---------------------------------------------------------------------------
# Lift/Gamma/Gain wheel suggestions are expressed as small RGB offsets.
# This scales a measured black-point difference (in 0..1 gamma space) into
# a suggested Lift offset. Lift in Resolve is very sensitive; small numbers.
LIFT_PER_BLACK_POINT_UNIT = 0.6
# Scales a measured white-point ratio error into a suggested Gain offset.
GAIN_PER_WHITE_POINT_UNIT = 0.5
# Shadow/highlight wheel offsets in the preview per unit of measured
# shadow/highlight luma difference.
SHADOW_OFFSET_PER_UNIT = 0.8
HIGHLIGHT_OFFSET_PER_UNIT = 0.8

# ---------------------------------------------------------------------------
# Saturation
# ---------------------------------------------------------------------------
# Resolve Saturation default is 50. We suggest 50 * measured_chroma_ratio,
# softened by this exponent for the same working-space reason as contrast.
SATURATION_EXPONENT = 0.9
RESOLVE_SATURATION_DEFAULT = 50.0
MIN_SATURATION_FACTOR = 0.35
MAX_SATURATION_FACTOR = 2.2

# ---------------------------------------------------------------------------
# Per-hue color shifts (Hue vs Hue / Hue vs Sat curves)
# ---------------------------------------------------------------------------
# Maximum suggested hue rotation per hue range, in degrees. Bigger shifts
# than this usually look wrong and break skin tones.
MAX_HUE_SHIFT_DEGREES = 25.0
# Per-hue saturation factor clamp.
MIN_HUE_SAT_FACTOR = 0.5
MAX_HUE_SAT_FACTOR = 1.8
# A hue bin needs at least this fraction of pixels before we trust its
# measurement enough to suggest a shift.
MIN_HUE_BIN_FRACTION = 0.004

# ---------------------------------------------------------------------------
# Split toning
# ---------------------------------------------------------------------------
# RGB tint offset applied in the preview per 1.0 unit of Lab a*/b*
# difference measured in shadows / highlights.
SPLIT_TONE_PER_LAB_UNIT = 0.004
MAX_SPLIT_TONE_OFFSET = 0.08

# ---------------------------------------------------------------------------
# Finishing heuristics (grain / glow / vignette suggestions)
# ---------------------------------------------------------------------------
# Reference grain level must exceed the clip's by this factor before we
# suggest adding grain.
GRAIN_SUGGEST_RATIO = 1.6
# Edge/center brightness ratio difference that triggers a vignette suggestion.
VIGNETTE_SUGGEST_DELTA = 0.06
# Glow heuristic difference that triggers a glow suggestion.
GLOW_SUGGEST_DELTA = 0.03

# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------
# Images are downscaled so the longest side is at most this many pixels
# before analysis. Keeps the app fast on an M1 MacBook Pro; color statistics
# do not need full resolution.
ANALYSIS_MAX_DIM = 960
# Preview images are downscaled to at most this longest side.
PREVIEW_MAX_DIM = 1280
# Luma percentiles reported for every image.
PERCENTILES = (1, 5, 25, 50, 75, 90, 95, 99)

# Skin-tone detection in YCbCr (classic range, 0-255 scale). Skin pixels are
# excluded from white-balance and hue statistics so a face does not skew the
# whole-image measurements, and protected during per-hue shifts.
SKIN_CB_RANGE = (77, 127)
SKIN_CR_RANGE = (133, 173)

# LOG-look heuristic: an image "looks like LOG" when its gamma-space luma
# spread (p95-p5) is below this AND its black point (p5) is lifted above
# LOG_BLACK_LIFT AND mean saturation is low. Used only to warn about a
# likely profile mismatch; never to change data silently.
# LOG_BLACK_LIFT is deliberately modest: S-Log3 black sits near 0.093 in
# full range, but a dark/underexposed scene, limited-range expansion, or a
# screenshot's black surround can pull p5 well below that, so requiring
# strongly lifted blacks false-warns on genuine dark LOG frames.
LOG_MAX_SPREAD = 0.38
LOG_BLACK_LIFT = 0.045
LOG_MAX_SATURATION = 0.22

# The opposite warning ("you selected LOG but this looks already converted
# to Rec.709") fires ONLY on strong positive evidence of a display-ready
# image: wide tonal spread with real saturation, or near-white highlights
# over true blacks. A dark, flat, desaturated frame is ambiguous — it
# could be underexposed LOG or a dark Rec.709 shot — so it must NOT warn.
REC709_STRONG_SPREAD = 0.55
REC709_STRONG_SATURATION = 0.30
REC709_STRONG_HIGHLIGHT = 0.88
REC709_STRONG_BLACK = 0.03

# ---------------------------------------------------------------------------
# LUT export
# ---------------------------------------------------------------------------
LUT_SIZE = 33  # 33-point .cube, standard for Resolve

# Names of calibration multipliers the UI may store in
# ~/.colormatch/calibration.json. Each multiplies the constant above.
CALIBRATION_KEYS = (
    "WB_GAIN_PER_LAB_UNIT",
    "TEMP_UNITS_PER_LAB_UNIT",
    "TINT_UNITS_PER_LAB_UNIT",
    "CONTRAST_EXPONENT",
    "SATURATION_EXPONENT",
    "SPLIT_TONE_PER_LAB_UNIT",
)
