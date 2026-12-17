"""macOS packaging: launcher logic (mocked; no GUI, no Mac needed)."""

import importlib.util
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent  # repo root
_spec = importlib.util.spec_from_file_location(
    "cm_launcher", ROOT / "macos" / "launcher.py")
launcher = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(launcher)


def test_free_port_and_urls():
    port = launcher.find_free_port()
    assert 0 < port < 65536
    assert launcher.health_url(port) == \
        f"http://127.0.0.1:{port}/_stcore/health"
    assert launcher.app_url(port) == f"http://127.0.0.1:{port}/"


class _Resp:
    status = 200

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_wait_for_health_success_after_retries():
    calls = {"n": 0}

    def opener(url, timeout=2):
        calls["n"] += 1
        if calls["n"] < 3:
            raise OSError("not up yet")
        return _Resp()

    assert launcher.wait_for_health(
        8501, timeout=10, opener=opener, sleep=lambda s: None)
    assert calls["n"] == 3


def test_wait_for_health_timeout():
    ticks = iter([0.0, 0.1, 0.2, 99.0])
    assert not launcher.wait_for_health(
        8501, timeout=1.0,
        opener=lambda url, timeout=2: (_ for _ in ()).throw(OSError()),
        sleep=lambda s: None, clock=lambda: next(ticks))


def test_server_command_frozen_reexecs_self():
    cmd = launcher.server_command(9123, frozen=True,
                                  executable="/Applications/ColorMatch.app/"
                                             "Contents/MacOS/ColorMatch")
    assert cmd[1:] == ["--streamlit-server", "9123"]


def test_server_command_dev_uses_streamlit_module(tmp_path):
    cmd = launcher.server_command(9123, root=tmp_path, frozen=False,
                                  executable="/usr/bin/python3")
    assert cmd[:3] == ["/usr/bin/python3", "-m", "streamlit"]
    assert cmd[3] == "run"
    assert cmd[4] == str(tmp_path / "app.py")
    assert "127.0.0.1" in cmd and "9123" in cmd
    assert "false" in cmd  # gatherUsageStats off


def test_server_env_adds_homebrew_ffmpeg_path(tmp_path):
    env = launcher.server_env(
        base_env={"PATH": "/usr/bin:/bin"}, home=tmp_path)
    parts = env["PATH"].split(os.pathsep)
    assert "/opt/homebrew/bin" in parts
    assert "/usr/local/bin" in parts
    assert env["STREAMLIT_BROWSER_GATHER_USAGE_STATS"] == "false"
    assert env["PYTHONDONTWRITEBYTECODE"] == "1"
    assert env["MPLCONFIGDIR"].startswith(str(tmp_path))


def test_writable_dirs_outside_bundle(tmp_path):
    dirs = launcher.ensure_writable_dirs(home=tmp_path)
    for path in dirs.values():
        assert path.is_dir()
        assert str(path).startswith(str(tmp_path))
    assert dirs["state"] == tmp_path / ".colormatch"
    assert (dirs["cache"] / "matplotlib").is_dir()


def test_resource_root_dev_points_at_repo():
    root = launcher.resource_root()
    assert (root / "app.py").exists()
    assert (root / "colormatch").is_dir()


def test_single_instance_lock(tmp_path):
    lock_path = tmp_path / "launcher.lock"
    first = launcher.SingleInstance(lock_path)
    second = launcher.SingleInstance(lock_path)
    assert first.acquire()
    assert not second.acquire()
    first.release()
    assert second.acquire()
    second.release()


def test_stop_server_terminates_group():
    import subprocess

    proc = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        start_new_session=True)
    launcher.stop_server(proc, timeout=5)
    assert proc.poll() is not None


def test_icon_renders(tmp_path):
    spec = importlib.util.spec_from_file_location(
        "cm_make_icon", ROOT / "macos" / "make_icon.py")
    make_icon = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(make_icon)
    out = make_icon.render_icon(tmp_path / "icon.png", size=256)
    from PIL import Image

    with Image.open(out) as img:
        assert img.size == (256, 256)
        assert img.mode == "RGBA"


def test_spec_and_build_script_present():
    spec_text = (ROOT / "macos" / "ColorMatch.spec").read_text()
    assert "com.thisisazmain.colormatch" in spec_text
    assert '"12.0"' in spec_text
    assert 'target_arch="arm64"' in spec_text
    build = (ROOT / "macos" / "build_mac_app.sh").read_text()
    assert "codesign --force --deep --sign -" in build
    assert "hdiutil create" in build
    assert "Applications" in build
    if sys.platform == "darwin":
        pytest.skip("packaging files only checked as text here")


def test_macos_requirements_fully_pinned_compatible():
    req = (ROOT / "macos" / "requirements-macos.txt").read_text()
    for pin in ("numpy==2.2.6", "pyinstaller==6.14.2",
                "opencv-python==4.11.0.86", "streamlit==1.46.1"):
        assert pin in req
    # Unused by the app: not installed/bundled for the Mac build.
    assert "scikit-image" not in req.split("numpy==")[-1]
    assert "\nscipy==" not in req
    # The broken combination must never come back.
    assert "numpy==2.5" not in req and "pyinstaller==6.11" not in req
    for line in req.splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            assert "==" in line, f"unpinned macOS build dep: {line}"


def test_spec_collects_compiled_packages():
    spec_text = (ROOT / "macos" / "ColorMatch.spec").read_text()
    for pkg in ('"numpy"', '"cv2"'):
        assert pkg in spec_text
    assert "collect_all" in spec_text
    # The NumPy-core regression guard must stay.
    assert "numpy._core._exceptions" in spec_text
    # Lean bundle: only provably-safe excludes, binaries stripped.
    for excluded in ('"scipy"', '"skimage"'):
        assert excluded in spec_text
    assert "strip=True" in spec_text
    assert "optimize=1" in spec_text


def test_build_script_cleans_and_uses_pinned_only():
    build = (ROOT / "macos" / "build_mac_app.sh").read_text()
    assert "rm -rf dist build .venv-build" in build
    assert "-r macos/requirements-macos.txt" in build
    assert "-r requirements.txt" not in build
    assert "--clean" in build and "--noconfirm" in build
    assert "numpy/_core" in build  # bundle smoke check


# ------------------------------------------------------- fast startup
def test_splash_html_branded_with_spinner():
    html = launcher.splash_html()
    assert "ColorMatch" in html and ">CM<" in html
    assert "spinner" in html and "@keyframes" in html
    assert 'id="cm-status"' in html
    assert "VERSION 2.9" in html
    assert "http://" not in html and "https://" not in html  # offline


def test_toolbar_hidden_and_env_tuned(tmp_path):
    args = launcher.streamlit_args(8501, tmp_path / "app.py")
    assert "--client.toolbarMode" in args
    assert args[args.index("--client.toolbarMode") + 1] == "minimal"
    env = launcher.server_env(base_env={"PATH": "/usr/bin"}, home=tmp_path)
    assert env["STREAMLIT_CLIENT_TOOLBAR_MODE"] == "minimal"
    assert env["MPLBACKEND"] == "Agg"
    assert env["OMP_NUM_THREADS"] == "4"
    assert env["STREAMLIT_BROWSER_GATHER_USAGE_STATS"] == "false"


def test_prewarm_imports_heavy_modules_and_never_raises():
    seen = []

    def importer(name):
        seen.append(name)
        if name == "cv2":
            raise ImportError("boom")  # must be swallowed

    elapsed = launcher.prewarm_imports(importer=importer)
    assert elapsed >= 0
    for name in ("numpy", "cv2", "PIL.Image", "matplotlib.pyplot",
                 "colormatch.pipeline", "colormatch.scopes"):
        assert name in seen
    assert "skimage" not in seen and "scipy" not in seen


class _FakeWindow:
    def __init__(self):
        self.loaded_url = None
        self.loaded_html = None
        self.js = []

    def load_url(self, url):
        self.loaded_url = url

    def load_html(self, html):
        self.loaded_html = html

    def evaluate_js(self, code):
        self.js.append(code)


class _FakeProc:
    def __init__(self, returncode=None):
        self._rc = returncode

    def poll(self):
        return self._rc


def _startup_task(tmp_path, window, closed, wait_result=True,
                  proc=None):
    import threading

    return launcher.StartupTask(
        window, 9123, tmp_path / "server.log", closed,
        popen=lambda *a, **k: proc or _FakeProc(),
        wait=lambda port, timeout=90.0, closed=None: wait_result)


def test_startup_navigates_splash_to_app(tmp_path):
    import threading

    window, closed = _FakeWindow(), threading.Event()
    task = _startup_task(tmp_path, window, closed)
    task.run()
    assert window.loaded_url == "http://127.0.0.1:9123/"
    assert window.loaded_html is None
    assert not task.failed
    assert any("cm-status" in code for code in window.js)


def test_startup_quit_during_load_never_navigates(tmp_path):
    import threading

    window, closed = _FakeWindow(), threading.Event()
    closed.set()  # user quit while loading
    task = _startup_task(tmp_path, window, closed, wait_result=False)
    task.run()
    assert window.loaded_url is None
    assert window.loaded_html is None  # no error shown to a dead window
    assert not task.failed


def test_startup_failure_shows_error_splash(tmp_path):
    import threading

    window, closed = _FakeWindow(), threading.Event()
    task = _startup_task(tmp_path, window, closed, wait_result=False,
                         proc=_FakeProc(returncode=1))
    task.run()
    assert task.failed
    assert window.loaded_url is None
    assert "could not start" in window.loaded_html
    assert "server.log" in window.loaded_html


def test_wait_for_health_aborts_when_closed():
    import threading

    closed = threading.Event()
    closed.set()
    assert not launcher.wait_for_health(
        8501, timeout=10, closed=closed,
        opener=lambda url, timeout=1: (_ for _ in ()).throw(OSError()),
        sleep=lambda s: None)


# ------------------------------------------------------- font cache seed
def _fontlist(entries, version=launcher.FONTLIST_VERSION):
    return {
        "__class__": "FontManager",
        "_version": version,
        "defaultFamily": {"ttf": "DejaVu Sans", "afm": "Helvetica"},
        "ttflist": entries,
        "afmlist": [],
    }


def _entry(fname, name="DejaVu Sans"):
    return {"fname": fname, "name": name, "style": "normal",
            "variant": "normal", "weight": 400, "stretch": "normal",
            "size": "scalable", "__class__": "FontEntry"}


def _fake_bundle(tmp_path, seed_entries=None):
    """Bundle root with mpl-data DejaVu + optional bundled seed."""
    root = tmp_path / "bundle"
    ttf = root / "matplotlib" / "mpl-data" / "fonts" / "ttf"
    ttf.mkdir(parents=True)
    (ttf / "DejaVuSans.ttf").write_bytes(b"font")
    if seed_entries is not None:
        import json

        seed_dir = root / "macos"
        seed_dir.mkdir()
        (seed_dir / f"fontlist-v{launcher.FONTLIST_VERSION}.json"
         ).write_text(json.dumps(_fontlist(seed_entries)))
        (seed_dir / launcher.FONT_SEED_META).write_text(json.dumps({
            "matplotlib_version": "3.10.3",
            "fontmanager_version": launcher.FONTLIST_VERSION,
            "fontlist_file":
                f"fontlist-v{launcher.FONTLIST_VERSION}.json",
            "entries": len(seed_entries)}))
    return root


def _cache_path(home):
    return (launcher.mpl_config_dir(home)
            / f"fontlist-v{launcher.FONTLIST_VERSION}.json")


def test_server_env_forces_mplconfigdir(tmp_path):
    env = launcher.server_env(
        base_env={"PATH": "/usr/bin",
                  "MPLCONFIGDIR": "/somewhere/else",
                  "XDG_CACHE_HOME": "/somewhere/else"},
        home=tmp_path)
    assert env["MPLCONFIGDIR"] == str(launcher.mpl_config_dir(tmp_path))
    assert env["XDG_CACHE_HOME"] == str(launcher.cache_dir(tmp_path))


def test_font_cache_seeded_from_bundle_pruning_missing(tmp_path):
    import json

    home = tmp_path / "home"
    root = _fake_bundle(tmp_path, seed_entries=[
        _entry("fonts/ttf/DejaVuSans.ttf"),
        _entry("/nonexistent/SystemFont.ttf", name="Ghost"),
    ])
    status = launcher.ensure_font_cache(home=home, root=root)
    assert "seeded" in status and "dropped 1/2" in status
    data = json.loads(_cache_path(home).read_text())
    assert [e["name"] for e in data["ttflist"]] == ["DejaVu Sans"]
    # Second launch: valid existing cache, no reseed/rebuild.
    status = launcher.ensure_font_cache(home=home, root=root)
    assert "valid existing" in status


def test_font_cache_repairs_missing_entries_and_stale_lock(tmp_path):
    import json

    home = tmp_path / "home"
    root = _fake_bundle(tmp_path)
    cache = _cache_path(home)
    cache.parent.mkdir(parents=True)
    cache.write_text(json.dumps(_fontlist([
        _entry("fonts/ttf/DejaVuSans.ttf"),
        _entry("/Volumes/ColorMatch/OldBundleFont.ttf", name="Ghost"),
    ])))
    lock = cache.with_name(cache.name + ".matplotlib-lock")
    lock.write_text("")
    status = launcher.ensure_font_cache(home=home, root=root)
    assert "repaired" in status and "dropped 1/2" in status
    assert "stale lock" in status and not lock.exists()
    data = json.loads(cache.read_text())
    assert [e["name"] for e in data["ttflist"]] == ["DejaVu Sans"]


def test_font_cache_corrupt_cache_replaced_by_seed(tmp_path):
    home = tmp_path / "home"
    root = _fake_bundle(
        tmp_path, seed_entries=[_entry("fonts/ttf/DejaVuSans.ttf")])
    cache = _cache_path(home)
    cache.parent.mkdir(parents=True)
    cache.write_text("{ truncated json")
    status = launcher.ensure_font_cache(home=home, root=root)
    assert "seeded" in status
    import json

    assert json.loads(cache.read_text())["_version"] == \
        launcher.FONTLIST_VERSION


def test_font_cache_no_seed_never_raises(tmp_path):
    home = tmp_path / "home"
    root = _fake_bundle(tmp_path)  # no seed bundled (dev run)
    status = launcher.ensure_font_cache(home=home, root=root)
    assert "no usable seed" in status
    assert not _cache_path(home).exists()


def test_startup_prepare_runs_before_server_and_logs(tmp_path):
    import threading

    window, closed = _FakeWindow(), threading.Event()
    order = []

    def popen(*a, **k):
        order.append("popen")
        return _FakeProc()

    task = launcher.StartupTask(
        window, 9123, tmp_path / "server.log", closed, popen=popen,
        wait=lambda port, timeout=90.0, closed=None: True,
        prepare=lambda: order.append("prepare") or
        "font cache: seeded (test)")
    task.run()
    assert order == ["prepare", "popen"]
    assert "font cache: seeded (test)" in \
        (tmp_path / "server.log").read_text()
    assert window.loaded_url == "http://127.0.0.1:9123/"


def test_build_and_spec_bundle_font_seed():
    build = (ROOT / "macos" / "build_mac_app.sh").read_text()
    assert "fontcache-seed" in build
    assert "fontlist-seed.meta.json" in build
    assert "font cache seed present" in build  # bundle smoke check
    spec_text = (ROOT / "macos" / "ColorMatch.spec").read_text()
    assert "fontcache-seed" in spec_text
    # NumPy-core regression guard stays.
    assert "numpy._core._exceptions" in spec_text


# ------------------------------------------------------- bundle check
def _seeded_root(tmp_path):
    """Bundle root with mpl-data font + valid font-cache seed."""
    root = _fake_bundle(
        tmp_path, seed_entries=[_entry("fonts/ttf/DejaVuSans.ttf")])
    return root, tmp_path / "home"


def test_spec_never_excludes_stdlib_or_runtime_deps():
    spec_text = (ROOT / "macos" / "ColorMatch.spec").read_text()
    excludes = spec_text.split("excludes=[", 1)[1].split("]", 1)[0]
    # The unittest incident: stdlib/runtime modules pinned deps
    # import on unseen paths must never be excluded again.
    for name in ("unittest", "doctest", "pydoc", "tkinter",
                 "_tkinter", "setuptools", "pip", "wheel",
                 "pkg_resources", "pytest", "IPython",
                 "streamlit.testing"):
        assert f'"{name}"' not in excludes, name
    # Only not-installed packages + explicit-runner test suites.
    for name in ("scipy", "skimage", "matplotlib.tests",
                 "numpy.tests", "PIL.tests"):
        assert f'"{name}"' in excludes, name
    # Bundle-check imports are forced in as hidden imports (the
    # launcher imports them dynamically, by name).
    hidden = spec_text.split("hiddenimports += [", 1)[1].split("]", 1)[0]
    for name in ("unittest", "pyparsing.testing",
                 "matplotlib.pyplot"):
        assert f'"{name}"' in hidden, name


def test_bundle_check_modules_cover_incident_and_engine():
    mods = launcher.BUNDLE_CHECK_MODULES
    for name in ("unittest", "pyparsing.testing",
                 "matplotlib.pyplot", "numpy._core._exceptions",
                 "cv2", "streamlit"):
        assert name in mods, name
    engine = {m for m in launcher.PREWARM_MODULES
              if m.startswith("colormatch.")}
    assert engine <= set(mods)
    assert "colormatch.scopes" in mods  # traceback entry point


def test_bundle_check_passes_with_seed_and_imports(tmp_path):
    root, home = _seeded_root(tmp_path)
    seen, lines = [], []
    rc = launcher.run_bundle_check(
        importer=seen.append, root=root, home=home,
        out=lines.append)
    assert rc == 0
    assert seen == list(launcher.BUNDLE_CHECK_MODULES)
    assert any("font cache seed present" in line for line in lines)
    assert lines[-1].startswith("Bundle check OK: imports")


def test_bundle_check_fails_on_missing_module(tmp_path):
    root, home = _seeded_root(tmp_path)
    lines = []

    def importer(name):
        if name == "unittest":
            raise ModuleNotFoundError("No module named 'unittest'")

    rc = launcher.run_bundle_check(
        importer=importer, root=root, home=home, out=lines.append)
    assert rc == 1
    assert any("FAILED: import unittest" in line for line in lines)
    assert lines[-1].startswith("Bundle check FAILED:")


def test_bundle_check_fails_without_font_seed(tmp_path):
    lines = []
    rc = launcher.run_bundle_check(
        importer=lambda name: None, root=tmp_path,
        home=tmp_path / "home", out=lines.append)
    assert rc == 1
    assert any("font cache seed" in line and "FAILED" in line
               for line in lines)


def test_main_dispatches_bundle_check(monkeypatch):
    monkeypatch.setattr(launcher, "run_bundle_check", lambda: 7)
    assert launcher.main([launcher.BUNDLE_CHECK_FLAG]) == 7


def test_build_runs_bundle_check_before_dmg():
    build = (ROOT / "macos" / "build_mac_app.sh").read_text()
    check = ("dist/ColorMatch.app/Contents/MacOS/ColorMatch "
             "--bundle-check")
    assert check in build
    assert "Bundle check OK: imports" in build
    # Signed app is checked, and the DMG is only made after it passes.
    assert build.index("codesign --verify") < build.index(check)
    assert build.index(check) < build.index("hdiutil create")
