# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec: dist/ColorMatch.app (Apple Silicon, macOS 12+).

Built by build_mac_app.sh on the user's Mac. The bundle contains the
unmodified v2.9 app.py + colormatch/ engine and Streamlit's static
assets/metadata; macos/launcher.py is the entry point and opens the
app in a native WKWebView window (no Terminal, no browser).
"""

import os

from PyInstaller.utils.hooks import (
    collect_all,
    collect_submodules,
    copy_metadata,
)

ROOT = os.path.abspath(os.path.join(SPECPATH, os.pardir))
MACOS_DIR = os.path.join(ROOT, "macos")
ICON = os.path.join(MACOS_DIR, "ColorMatch.icns")

datas = [
    # The Streamlit script and engine, read from sys._MEIPASS at runtime.
    (os.path.join(ROOT, "app.py"), "."),
    (os.path.join(ROOT, "colormatch"), "colormatch"),
]
binaries = []
hiddenimports = collect_submodules("colormatch")

# Streamlit needs its static frontend + package metadata at runtime;
# pywebview needs its Cocoa backend. collect_all grabs data, binaries
# and hidden imports for both.
# numpy/cv2/skimage/scipy ship compiled submodules PyInstaller's static
# analysis can miss (numpy._core._exceptions was missing in the first
# Mac build); collect_all forces every submodule/binary/data in.
for package in ("streamlit", "webview", "numpy", "cv2", "skimage", "scipy"):
    pkg_datas, pkg_binaries, pkg_hidden = collect_all(package)
    datas += pkg_datas
    binaries += pkg_binaries
    hiddenimports += pkg_hidden

# Packages Streamlit (and friends) look up via importlib.metadata.
for package in ("streamlit", "altair", "pydeck", "pyarrow", "pandas",
                "numpy", "Pillow", "matplotlib", "scikit-image",
                "opencv-python"):
    try:
        datas += copy_metadata(package)
    except Exception:
        pass  # optional at runtime; don't fail the whole build

hiddenimports += [
    "streamlit.web.cli",
    "webview.platforms.cocoa",
    # Explicit: the exact module missing in the first Mac build, plus
    # its compiled neighbours, so a hooks regression cannot drop them.
    "numpy._core._exceptions",
    "numpy._core._multiarray_umath",
    "numpy.core._exceptions",
]

a = Analysis(
    [os.path.join(MACOS_DIR, "launcher.py")],
    pathex=[ROOT],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["tkinter", "pytest"],
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="ColorMatch",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,  # GUI app: no Terminal window
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch="arm64",
    codesign_identity=None,  # ad-hoc signed by build_mac_app.sh
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="ColorMatch",
)

app = BUNDLE(
    coll,
    name="ColorMatch.app",
    icon=ICON if os.path.exists(ICON) else None,
    bundle_identifier="com.thisisazmain.colormatch",
    version="2.9",
    info_plist={
        "CFBundleName": "ColorMatch",
        "CFBundleDisplayName": "ColorMatch",
        "CFBundleShortVersionString": "2.9",
        "CFBundleVersion": "2.9",
        "LSMinimumSystemVersion": "12.0",
        "NSHighResolutionCapable": True,
        "LSApplicationCategoryType": "public.app-category.graphics-design",
        # The UI is served from 127.0.0.1 by the bundled Streamlit.
        "NSAppTransportSecurity": {"NSAllowsLocalNetworking": True},
        "NSHumanReadableCopyright": "ColorMatch — personal use",
    },
)
