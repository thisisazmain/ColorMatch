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
# Scene-intent (low-key) exposure, v2.7: when BOTH reference and clip
# are dark with deep blacks and restrained highlights, the shot was
# made for low light. Global exposure lift then destroys the mood
# (lifted gray blacks, harsh skin) even if percentile ratios ask for
# it — composition, not exposure. Positive global lift is capped at
# LOW_KEY_MAX_EXPOSURE_STOPS for a fully low-key pair, and the excess
# is transferred to a gentle shadows/midtones lift instead. Color
# matching (WB/saturation/split tone) is NOT damped.
LOW_KEY_MEDIAN_GAMMA = 0.18   # both medians below this = dark scene
LOW_KEY_P95_GAMMA = 0.45      # both p95 below this = restrained highs
LOW_KEY_MAX_EXPOSURE_STOPS = 0.40
LOW_KEY_SKIN_HEADROOM_STOPS = 0.20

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
WB_GAIN_PER_LAB_UNIT = 0.0145  # v2: yellow (Lab b) was undershooting warm refs (pink-orange flaw)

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

# Resolve Temp/Tint derived from the preview WB gains (v2.10.4).
# The old Lab-delta scale (18 temp / 6 tint per Lab unit) badly
# under-cooled strong teal grades: gains R0.59/G1.11/B1.41 became
# Temp -509 / Tint -46, so red skin survived, blue was added, and
# Resolve showed purple where the preview was teal. Temp/Tint are
# gain-balance controls (Temp range -4000..+4000, Tint -100..+100),
# so derive them from the gain ratios the preview actually applies:
#   temp = ln(R/B) * TEMP_UNITS_PER_LOG_RATIO
#   tint = -ln(G/sqrt(R*B)) * TINT_UNITS_PER_LOG_RATIO
# The DRX itself writes exact Gain-wheel RGB (see drx.py); these
# values are the manual-recipe equivalent.
TEMP_UNITS_PER_LOG_RATIO = 2900.0
TINT_UNITS_PER_LOG_RATIO = 125.0
MAX_RESOLVE_TEMP = 3500.0
MAX_RESOLVE_TINT = 80.0

# PowerGrade WB Gain-wheel calibration level (v2.10.5). The wheel
# multiplies DI-encoded values, so the linear gain it delivers
# depends on the channel level: calibrated at DI 0.45 (v2.10.4) it
# delivered only ~1.16x blue (preview: 1.41x) on the user's dark
# teal grade, whose channels sit at DI ~0.15-0.32 -- purple gone
# but teal/green missing, warm brown instead. Calibrate at the
# scene's own level instead: contrast_pivot is the working-space
# median luma, and individual channels (blue in warm skin) sit
# below luma, hence the 0.85 factor, clamped to a sane DI range.
DRX_WB_DI_REF_FRACTION = 0.85
DRX_WB_DI_REF_MIN = 0.26
DRX_WB_DI_REF_MAX = 0.40
# Node 07 hue curves have no proven control IDs in the template
# (the node is empty; inventing hue-cage IDs risks Resolve
# rejecting/crashing on the grade), and skin tint/protection are
# qualifier effects with no node equivalent. v2.10.5 folds their
# net direction into proven controls instead: green/cyan hue
# shifts toward teal + hue saturation become a small extra blue
# Gain-wheel boost (and slight green pull-back), teal hue
# saturation lifts global Saturation a little, and the skin tint
# is added (damped) into the split-toning Lift/Gain. Capped so
# the fold can never overshoot into purple or neon.
DRX_HUE_FOLD_PER_DEGREE = 0.004
DRX_HUE_FOLD_PER_SAT = 0.10
DRX_HUE_FOLD_MAX = 0.05
DRX_HUE_SAT_TO_GLOBAL = 0.30
DRX_SKIN_TINT_FOLD = 0.6

# White balance is normally measured on non-skin midtones. But when a
# reference is dominated by warm skin-like objects (wood, clock faces,
# tabletops — the skin mask catches them) and the clip is mostly neutral
# background, the non-skin midtone sample is tiny and near-neutral, so the
# reference's warmth is missed entirely and saturation ends up doing the
# warm-look work destructively. The estimator therefore blends the
# midtone cast with a chroma-weighted global cast, trusting the midtone
# measurement only when both images have at least this fraction of
# colorful non-skin midtone pixels.
WB_CAST_RELIABILITY_FRACTION = 0.25

# ---------------------------------------------------------------------------
# Contrast
# ---------------------------------------------------------------------------
# Resolve Contrast default is 1.000 and Pivot default is 0.435.
# We suggest Contrast = measured_slope ** CONTRAST_EXPONENT.
# The exponent is small because Resolve's contrast works in DaVinci
# Intermediate log space between the CSTs, where a slope exponentiates
# linear light and reacts far more strongly than the same number in
# display gamma space. It matches the preview's working-space model
# (WORKING_CONTRAST_EXPONENT below); if Resolve contrast still looks
# stronger than the preview, lower this.
CONTRAST_EXPONENT = 0.42
RESOLVE_CONTRAST_DEFAULT = 1.0
RESOLVE_PIVOT_DEFAULT = 0.435
# Clamp the suggested contrast slope so one odd histogram cannot suggest
# an extreme, destructive value.
# Tonal curve matching (Node 04 custom curve): percentile differences
# are damped by this strength and capped, so the curve bends tonal
# shape gently instead of fighting exposure/contrast.
CURVE_MATCH_STRENGTH = 0.25
CURVE_MAX_OFFSET = 0.06
MIN_CONTRAST_SLOPE = 0.55
# 1.65, not higher: beyond this, contrast around a low pivot posterizes
# 8-bit LOG skin gradients into visible bands before saturation even runs.
MAX_CONTRAST_SLOPE = 1.65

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
# Resolve Saturation default is 50. We suggest
# 50 * (1 + (measured_factor - 1) * SATURATION_EXPONENT), softened for
# the same working-space reason as contrast (saturation in DI log
# space expands chroma more than in display gamma space). Matches the
# preview's WORKING_SATURATION_SCALE.
SATURATION_EXPONENT = 0.5
RESOLVE_SATURATION_DEFAULT = 50.0
MIN_SATURATION_FACTOR = 0.4
# Hard cap 1.6 (Resolve Saturation ~76 after the exponent). The old 2.2
# cap was reached whenever a colorful reference met a mostly-neutral
# clip, and 2.2x chroma expansion on LOG-decoded 8-bit footage produces
# posterized orange/white patches on skin. A genuinely more colorful
# same-scene reference still recovers up to this cap; beyond it, per-hue
# shifts and split toning should carry the look, not global saturation.
MAX_SATURATION_FACTOR = 1.6
# Saturation is estimated from several chroma anchors (mean, colorful-
# pixel mean/median/p75, skin median) in log space. When they disagree
# (composition difference: warm objects filling the reference vs neutral
# background filling the clip), the log correction is damped toward 0,
# like exposure. Disagreement is the weighted IQR of log ratios.
SATURATION_AGREEMENT_TOLERANCE = 0.25
SATURATION_DAMPING_SCALE = 0.5
# Lab chroma grows more slowly than the RGB saturation factor that
# produced it (a 1.45x RGB saturation raises Lab chroma only ~1.25x),
# so the log chroma ratio is scaled up by this calibration before it
# becomes a saturation factor. Without it, genuine saturation
# differences are systematically under-recovered.
SATURATION_CHROMA_CALIBRATION = 1.25
# Fraction of a saturation *increase* held back on skin-colored pixels
# in the preview (soft mask). Skin is where excess saturation looks
# worst and bands first. The recipe card explains how to reproduce this
# in Resolve with a qualifier; the LUT includes it automatically because
# the weight depends only on pixel color.
SKIN_SATURATION_PROTECTION = 0.65

# ---------------------------------------------------------------------------
# Per-hue color shifts (Hue vs Hue / Hue vs Sat curves)
# ---------------------------------------------------------------------------
# Maximum suggested hue rotation per hue range, in degrees. Bigger shifts
# than this usually look wrong and break skin tones.
MAX_HUE_SHIFT_DEGREES = 25.0
# Per-hue saturation factor clamp.
MIN_HUE_SAT_FACTOR = 0.55
MAX_HUE_SAT_FACTOR = 1.45
# A hue bin needs at least this fraction of pixels before we trust its
# measurement enough to suggest a shift.
MIN_HUE_BIN_FRACTION = 0.004
# Hue shifts/saturation are scaled by confidence = min bin fraction /
# this value (capped at 1). A hue occupying 0.4% of the frame is mostly
# noise pixels; giving it a full-strength shift speckles the shadows.
HUE_CONFIDENCE_FRACTION = 0.04

# ---------------------------------------------------------------------------
# Split toning
# ---------------------------------------------------------------------------
# RGB tint offset applied in the preview per 1.0 unit of Lab a*/b*
# difference measured in shadows / highlights.
SPLIT_TONE_PER_LAB_UNIT = 0.004
MAX_SPLIT_TONE_OFFSET = 0.055
# Shadow split tone blends the measured shadow cast with the global
# cast when the shadow casts are weaker than this chroma (near-black
# shadows carry no cast, so a warm reference over neutral-gray clip
# shadows would otherwise measure as "no shadow tint needed"). The
# global cast is scaled by this weight because it includes highlights.
SPLIT_SHADOW_CAST_RELIABILITY_CHROMA = 8.0
SPLIT_SHADOW_GLOBAL_CAST_WEIGHT = 0.7

# ---------------------------------------------------------------------------
# Residual refinement (second pass)
# ---------------------------------------------------------------------------
# One sequential pass systematically undershoots mismatched scenes: every
# estimator is damped/capped for safety, and later steps partially undo
# earlier ones, so the predicted result can sit visibly short of the
# reference mood (too muted, not warm enough) even though each step was
# "correct". The estimator therefore re-measures its own predicted result
# against the reference and composes a DAMPED residual correction into
# the same recipe values — like a colorist's second look, not a second
# node tree. Strengths are per step (1.0 = full residual); exposure is
# damped hardest because it is the destructive one, and its residual
# contribution is additionally capped. All composed totals stay inside
# the same safety caps as a first-pass estimate (split toning may reach
# RESIDUAL_MAX_SPLIT_TONE_OFFSET in total, since the preview weights it
# by tonal zone and highlights rarely see the full offset).
RESIDUAL_EXPOSURE_STRENGTH = 0.5
RESIDUAL_EXPOSURE_MAX_STOPS = 0.35
RESIDUAL_WB_STRENGTH = 0.85  # v2: stronger residual cast correction
RESIDUAL_CONTRAST_STRENGTH = 0.6
RESIDUAL_HIGHLIGHTS_SHADOWS_STRENGTH = 0.7
RESIDUAL_SATURATION_STRENGTH = 0.8
# Refinement may not push total saturation past this unless the first
# pass already justified more (a genuine same-scene difference). The
# residual measurement is made on an already-graded image whose chroma
# anchors can collapse (skin mask migrating onto tinted background),
# and compounding saturation there is exactly how posterization returns.
RESIDUAL_MAX_SATURATION_FACTOR = 1.35
RESIDUAL_HUE_STRENGTH = 0.5
RESIDUAL_SPLIT_TONE_STRENGTH = 0.8
RESIDUAL_MAX_SPLIT_TONE_OFFSET = 0.08

# ---------------------------------------------------------------------------
# Working-space (DWG/DI) application scaling
# ---------------------------------------------------------------------------
# Params are estimated in display-referred units (what the eye compares),
# but applied in DaVinci Intermediate log space, where one numeric unit
# is much stronger: a 0.1 DI offset in the shadows is ~2.6x linear
# light, and a contrast slope in log space exponentiates linear values.
# These scales map param units to working-space application so the
# preview behaves like the measurements intend — and they are also how
# recipe values are derived for Resolve's DI-timeline controls.
# Exposure/WB need no scale (linear-light gains are physical).
WORKING_CONTRAST_EXPONENT = 0.42   # DI slope = param slope ** this
WORKING_OFFSET_SCALE = 0.35        # black/shadow/highlight offsets in DI
WORKING_TINT_SCALE = 0.25          # split/skin tints in DI
WORKING_SATURATION_SCALE = 0.5     # effective factor = 1+(f-1)*this

# ---------------------------------------------------------------------------
# Separate skin vs surroundings + naturalness guardrails
# ---------------------------------------------------------------------------
# Skin-only tint: RGB offset (working-space units) per Lab a*/b* unit of
# skin-cast difference between reference skin and clip skin, damped and
# capped. Skin is matched toward reference skin through a soft mask
# while surroundings follow global WB/split toning — the "separate
# facial skin and surroundings" idea. Keep it gentle: skin hue errors
# are the fastest route to an unnatural grade.
SKIN_TINT_PER_LAB_UNIT = 0.0022
MAX_SKIN_TINT_OFFSET = 0.035
# After estimation, the predicted grade is health-checked. If the auto
# grade itself overshoots into clipping / skin overexposure / crushing
# well beyond the reference, exposure/highlights are trimmed in small
# steps (max GUARDRAIL_MAX_PASSES). This only stops destructive
# overshoot; it does not weaken a strong-but-clean match.
GUARDRAIL_MAX_PASSES = 3
GUARDRAIL_CLIP_FRACTION_LIMIT = 0.02      # >2% channel-clipped = trim
GUARDRAIL_SKIN_LUMA_LIMIT = 0.80          # median skin gamma luma cap
GUARDRAIL_EXPOSURE_TRIM_STOPS = 0.15
# Black-point guardrail (v1.7): the predicted p5 must not sit more
# than this far above the reference p5. A faded reference (its own
# p5 already lifted) legitimately allows lifted blacks, because the
# limit is relative to ref p5; a deep-black reference does not.
GUARDRAIL_BLACK_LIFT_MARGIN = 0.06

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
ANALYSIS_MAX_DIM = 640  # v2.6: stats stable, faster health/mask
# Preview images are downscaled to at most this longest side.
PREVIEW_MAX_DIM = 960  # v2: faster toggle renders
# Estimation statistics do not need 960px: the sequential estimator
# re-renders + re-analyzes ~15 times, so it runs at 480px (v2.6,
# ~4x fewer pixels, params unchanged within noise). Preview/health
# still use the larger sizes above.
ESTIMATION_MAX_DIM = 480
# Optional Fast preview render size (viewer only; recipe/LUT unaffected).
PREVIEW_FAST_MAX_DIM = 640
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
# Finishing (Node 09) spatial defaults, 0-100 slider units. Dark 8-bit
# LOG grain is amplified by contrast/saturation, so a gentle default NR
# plus mild sharpening reads closer to a Resolve export (whose H.264
# compression smooths chroma grain). Preview-only: not in the LUT.
DEFAULT_NOISE_REDUCTION = 35
DEFAULT_SHARPEN = 25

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

# ---------------------------------------------------------------------------
# v3 (Claude variant): Resolve compatibility + calibration honesty.
# The .drx format is Resolve's own, undocumented; it was proven by
# import + Apply Grade in free Resolve 21.2.1 only. After a Resolve
# update, run the in-app Self-test before trusting PowerGrade export.
RESOLVE_TESTED_VERSIONS = ("21.2.1",)
# Per-profile calibration status shown in the UI. Only Sony
# S-Log3/S-Gamut3.Cine was calibrated against the user's own Resolve
# CST export; everything else is an estimate until calibrated.
PROFILE_CALIBRATION_STATUS = {
    "sony_slog3_cine": "Calibrated",
    "sony_slog3": "Estimated",
    "sony_slog2": "Estimated",
    "iphone_normal": "Estimated",
    "android_rec709": "Estimated",
    "already_rec709": "Estimated",
}
