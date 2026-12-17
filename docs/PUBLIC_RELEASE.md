# Public release checklist (owner)

ColorMatch is ready to publish. The repo is still **private** — nothing
below happens until you do it.

## Suggested repo description (short)

> Match your clip to a reference image and create a DaVinci Resolve grade automatically. Free, local macOS app.

## Suggested topics

`davinci-resolve` `color-grading` `macos` `apple-silicon` `s-log3`
`sony` `powergrade` `lut` `video-editing` `streamlit`

## Steps, in order

1. **License: done.** MIT (`LICENSE`, © 2026 Azmain Abdur Siddiky) —
   anyone may use/copy/modify it, keeping your copyright notice.
2. **Optional cleanup before going public.** `ColorMatch_Brief.md` and
   `SPEC.md` describe your personal setup (camera, Mac, Resolve
   version). No secrets, but delete them on GitHub if you prefer a
   clean public repo. Note: deleting files does not erase git history.
3. **Make the repo public:** GitHub → repo → Settings → General →
   Danger Zone → Change visibility → Public.
4. **Set description + topics:** repo home page → gear icon next to
   "About" → paste the description and topics above.
5. **Create the release tag:** either push a tag, or on GitHub go to
   Actions → "Release macOS DMG" → Run workflow → tag `v2.9.0`.
   The workflow tests the code, builds the DMG on an Apple Silicon
   runner, and publishes it to GitHub Releases with a SHA-256 checksum.
6. **Verify the release:** open Releases → latest → download
   `ColorMatch.dmg`, install it, confirm VERSION 2.9 opens fast.
   The README download link points to `releases/latest`, so it works
   as soon as the first release exists.
7. **Share the repo link.** People find it via search/topics; the
   README is the landing page.

## Gatekeeper / notarization

The DMG is ad-hoc signed, not Apple-notarized. Public users must
right-click → Open once (the README explains this). Removing that
warning needs the Apple Developer Program ($99/year) plus signing and
notarization in the release workflow — a later upgrade, not required
to publish.
