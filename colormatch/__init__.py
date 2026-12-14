"""ColorMatch engine package.

Pure-function modules (no UI code):
  config   - calibration constants
  color    - camera profile conversion (S-Log2/S-Log3/Rec.709)
  io       - image loading, ffmpeg frame extraction
  analysis - look measurements
  pipeline - adjustment estimation + forward model (preview)
  recipe   - Resolve node recipe cards
  masks    - skin mask, exclude rectangle, mask advice
  scopes   - histogram / waveform / vectorscope figures
  lut      - .cube LUT export
  recheck  - graded-still comparison advice
"""

__version__ = "1.0.0"
