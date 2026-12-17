# Contributing

Thanks for helping. Keep it simple:

1. Open an issue first for big changes.
2. Run the tests before a pull request:
   `.venv/bin/python -m pytest -q`
3. Keep the app local and offline. No uploads, no telemetry, no autosave.
4. Camera profiles must stay user-selectable — never hard-code one camera.
5. Do not commit sample footage, stills, `.drx`/`.dpx` files, or DMGs.

Build the Mac app with `bash macos/build_mac_app.sh`; the web fallback
is `./run.sh`.
