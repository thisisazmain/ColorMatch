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
        f"http://127.0.0.1:{port}/api/health"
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
    assert cmd[1:] == ["--desktop-server", "9123", ""]


def test_server_command_dev_uses_desktop_backend(tmp_path):
    cmd = launcher.server_command(9123, root=tmp_path, frozen=False,
                                  executable="/usr/bin/python3",
                                  token="tok")
    assert cmd == ["/usr/bin/python3",
                   str(tmp_path / "desktop_server.py"),
                   "--port", "9123", "--token", "tok"]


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
    assert "VERSION 2.10.5" in html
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
    (root / "desktop").mkdir(exist_ok=True)
    (root / "desktop" / "index.html").write_text("<html></html>")
    (root / "desktop_server.py").write_text("# backend\n")
    (root / "app.py").write_text("# fallback\n")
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
    expected = list(launcher.BUNDLE_CHECK_MODULES) + (
        ["AppKit", "Foundation"] if sys.platform == "darwin" else [])
    assert seen == expected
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


# ------------------------------------------- menu / settings / quit
class _FakeLock:
    def __init__(self):
        self.released = 0

    def release(self):
        self.released += 1


class _FakeEvent:
    def __init__(self):
        self.handlers = []

    def __iadd__(self, fn):
        self.handlers.append(fn)
        return self


class _FakeAppWindow(_FakeWindow):
    def __init__(self):
        super().__init__()
        self.destroyed = 0
        self.shown_count = 0
        self.events = type("E", (), {"closed": _FakeEvent()})()

    def destroy(self):
        self.destroyed += 1

    def show(self):
        self.shown_count += 1


def _controller(tmp_path, **kw):
    dirs = launcher.ensure_writable_dirs(home=tmp_path)
    lock = _FakeLock()
    stopped = []
    controller = launcher.AppController(
        dirs, lock, stopper=lambda proc: stopped.append(proc), **kw)
    controller.window = _FakeAppWindow()
    return controller, lock, stopped


def test_menu_spec_has_settings_quit_reload_shortcuts():
    menus = {title: items for title, items in launcher.MENU_SPEC}
    app_items = {t: (a, k) for t, a, k, m in menus["ColorMatch"]}
    assert app_items["About ColorMatch"][0].startswith("native:")
    assert app_items["Settings…"] == ("open_settings", ",")
    assert app_items["Quit ColorMatch"] == ("quit", "q")
    view = {t: (a, k) for t, a, k, m in menus["View"]}
    assert view["Reload"] == ("reload", "r")
    assert view["Actual Size"] == ("zoom_reset", "0")
    assert "Zoom In" in view and "Zoom Out" in view
    help_titles = [t for t, a, k, m in menus["Help"]]
    assert "Open Logs Folder" in help_titles
    assert "GitHub Releases" in help_titles


def test_settings_html_version_status_and_quit_button():
    html = launcher.settings_html(9123, "Running")
    assert "Version 2.10.5" in html
    assert "Running" in html and "127.0.0.1:9123" in html
    for fn in ("restart_engine", "open_logs", "open_cache",
               "check_updates", "quit_app", "get_status"):
        assert fn in html
    assert "Quit ColorMatch Completely" in html
    assert "http://" not in html and "https://" not in html


def test_quit_stops_server_destroys_windows_releases_lock(
        tmp_path, monkeypatch):
    timers = []

    class _Timer:
        def __init__(self, delay, fn):
            timers.append((delay, fn))

        def start(self):
            pass

    monkeypatch.setattr(launcher.threading, "Timer", _Timer)
    controller, lock, stopped = _controller(tmp_path)
    proc = _FakeProc()
    controller.task = type("T", (), {"proc": proc, "failed": False})()
    controller.settings_window = _FakeAppWindow()
    controller._quit_sequence()
    assert stopped == [proc]
    assert lock.released == 1
    assert controller.window.destroyed == 1
    assert controller.settings_window.destroyed == 1
    assert controller.closed.is_set()
    assert timers and timers[0][0] == 3.0  # watchdog after cleanup
    # Idempotent: second cleanup/quit does not re-stop or re-release.
    controller.cleanup()
    assert stopped == [proc] and lock.released == 1


def test_main_close_button_quits_and_settings_close_does_not(tmp_path):
    controller, lock, stopped = _controller(tmp_path)
    quit_calls = []
    controller.quit = lambda: quit_calls.append(1)
    controller.on_main_closed()
    assert quit_calls == [1] and controller.closed.is_set()


def test_settings_api_bridge(tmp_path, monkeypatch):
    opened = []
    controller, lock, stopped = _controller(
        tmp_path, opener=lambda path: opened.append(str(path)))
    controller.port = 9123
    proc = _FakeProc()
    controller.task = type("T", (), {"proc": proc, "failed": False})()
    api = launcher.SettingsApi(controller)
    assert api.get_status() == {"status": "Running", "port": 9123,
                                "version": "2.10.5"}
    assert "Logs" in api.open_logs()["message"]
    assert "Cache" in api.open_cache()["message"]
    assert any(p.endswith("Logs/ColorMatch") for p in opened)
    assert any(p.endswith("Caches/ColorMatch") for p in opened)
    monkeypatch.setattr(launcher.webbrowser, "open",
                        lambda url: opened.append(url))
    api.check_updates()
    assert launcher.RELEASES_URL in opened
    quit_calls = []
    controller.quit = lambda: quit_calls.append(1)
    assert "Quitting" in api.quit_app()["message"]
    assert quit_calls == [1]


def test_open_settings_creates_then_focuses(tmp_path):
    created = []

    class _Webview:
        @staticmethod
        def create_window(title, **kw):
            created.append((title, kw))
            return _FakeAppWindow()

    controller, lock, stopped = _controller(
        tmp_path, webview_module=_Webview)
    controller.port = 9123
    controller.open_settings()
    assert created[0][0] == "ColorMatch Settings"
    assert isinstance(created[0][1]["js_api"], launcher.SettingsApi)
    assert "Version 2.10.5" in created[0][1]["html"]
    first = controller.settings_window
    controller.open_settings()  # second time: focus, no new window
    assert len(created) == 1 and first.shown_count == 1
    # Closing Settings forgets it (next open creates fresh), no quit.
    for handler in first.events.closed.handlers:
        handler()
    assert controller.settings_window is None
    assert not controller.closed.is_set()


def test_restart_engine_stops_old_and_starts_new(tmp_path):
    controller, lock, stopped = _controller(tmp_path)
    proc = _FakeProc()
    controller.task = type("T", (), {"proc": proc, "failed": False})()
    started = []
    controller.start_engine = lambda prepare=None: started.append(prepare)
    controller._restart_engine()
    assert stopped == [proc]
    assert started == [launcher.ensure_font_cache]
    assert "Starting engine" in controller.window.loaded_html


def test_reload_and_zoom(tmp_path):
    controller, lock, stopped = _controller(tmp_path)
    controller.port = 9123
    proc = _FakeProc()
    controller.task = type("T", (), {"proc": proc, "failed": False})()
    controller.reload()
    assert controller.window.loaded_url == "http://127.0.0.1:9123/"
    controller.zoom_in()
    controller.zoom_in()
    assert controller.zoom == 1.2
    assert "zoom=1.2" in controller.window.js[-1]
    controller.zoom_reset()
    assert controller.zoom == 1.0
    controller.zoom_out()
    assert controller.zoom == 0.9


def test_startup_quit_during_create_stops_child(tmp_path, monkeypatch):
    import threading

    stopped = []
    monkeypatch.setattr(launcher, "stop_server",
                        lambda proc: stopped.append(proc))
    window, closed = _FakeWindow(), threading.Event()
    closed.set()
    proc = _FakeProc()
    task = _startup_task(tmp_path, window, closed, proc=proc)
    task.run()
    assert stopped == [proc]  # created after cleanup: not orphaned
    assert window.loaded_url is None


class _FakeMenuItem:
    def __init__(self):
        self.title = None
        self._submenu = None
        self.action = None
        self.key = None
        self.mask = None
        self.tag_value = 0
        self.target = "unset"

    @classmethod
    def alloc(cls):
        return cls()

    def init(self):
        return self

    @classmethod
    def separatorItem(cls):
        item = cls()
        item.title = "—"
        return item

    def setTitle_(self, title):
        self.title = title

    def setSubmenu_(self, menu):
        self._submenu = menu

    def submenu(self):
        return self._submenu

    def setAction_(self, action):
        self.action = action

    def setKeyEquivalentModifierMask_(self, mask):
        self.mask = mask

    def setTag_(self, tag):
        self.tag_value = tag

    def tag(self):
        return self.tag_value

    def setTarget_(self, target):
        self.target = target


class _FakeMenu:
    def __init__(self):
        self.title = None
        self.items = []

    @classmethod
    def alloc(cls):
        return cls()

    def init(self):
        return self

    def setTitle_(self, title):
        self.title = title

    def addItem_(self, item):
        self.items.append(item)

    def addItemWithTitle_action_keyEquivalent_(self, title, action, key):
        item = _FakeMenuItem()
        item.title, item.action, item.key = title, action, key
        self.items.append(item)
        return item

    def itemAtIndex_(self, index):
        return self.items[index]


def test_install_native_menu_builds_spec_with_shortcuts(tmp_path):
    class _NSObject:
        @classmethod
        def alloc(cls):
            return cls()

        def init(self):
            return self

    class _App:
        main_menu = None
        help_menu = None

        @classmethod
        def sharedApplication(cls):
            return cls

        @classmethod
        def setMainMenu_(cls, menu):
            cls.main_menu = menu

        @classmethod
        def setHelpMenu_(cls, menu):
            cls.help_menu = menu

    class _AppKit:
        NSObject = _NSObject
        NSMenu = _FakeMenu
        NSMenuItem = _FakeMenuItem
        NSApplication = _App
        NSCommandKeyMask = 1 << 20
        NSAlternateKeyMask = 1 << 19
        NSControlKeyMask = 1 << 18
        NSShiftKeyMask = 1 << 17

    controller, lock, stopped = _controller(tmp_path)
    assert launcher.install_native_menu(
        controller, appkit=_AppKit, foundation=object())
    top = _App.main_menu.items
    assert [i.title for i in top] == ["ColorMatch", "File", "Edit",
                                      "View", "Window", "Help"]
    app_items = {i.title: i for i in top[0].submenu().items}
    settings = app_items["Settings…"]
    assert settings.key == ","
    assert settings.mask == _AppKit.NSCommandKeyMask
    assert settings.target is controller._menu_target
    assert controller._menu_actions[settings.tag_value] == \
        controller.open_settings
    quit_item = app_items["Quit ColorMatch"]
    assert quit_item.key == "q"
    assert controller._menu_actions[quit_item.tag_value] == \
        controller.quit
    about = app_items["About ColorMatch"]
    assert about.action == "orderFrontStandardAboutPanel:"
    assert about.target is None
    view_items = {i.title: i for i in top[3].submenu().items}
    assert view_items["Reload"].key == "r"
    assert _App.help_menu is top[5].submenu()


def test_uploader_css_typography_and_button():
    css = launcher.UPLOADER_CSS
    assert '[data-testid="stFileUploaderDropzone"]' in css
    assert "stFileUploaderDropzoneInstructions" in css
    assert "font-size:16px" in css and "font-weight:550" in css
    assert "font-size:12px" in css and "line-height:1.4" in css
    assert "white-space:nowrap" in css
    assert "min-width:max-content" in css
    assert "-apple-system" in css


def test_uploader_css_injection_script_persists():
    script = launcher.uploader_css_script()
    assert "cm-mac-uploader-css" in script
    assert "MutationObserver" in script
    assert "stFileUploaderDropzone" in script
    window = _FakeWindow()
    launcher.inject_uploader_css(window)
    assert window.js == [script]

    class _Dead:
        def evaluate_js(self, code):
            raise RuntimeError("window gone")

    launcher.inject_uploader_css(_Dead())  # never raises


def test_main_wires_menu_settings_quit_and_css():
    src = (ROOT / "macos" / "launcher.py").read_text()
    assert "window.events.closed += controller.on_main_closed" in src
    assert "events.loaded" not in src  # desktop UI needs no CSS patch
    assert "_install_menu_when_shown(controller)" in src
    assert "atexit.register(controller.cleanup)" in src
    assert "signal.SIGTERM" in src
    assert '"webview.menu"' in src  # bundle-check covers menu deps


def test_full_standard_menu_bar_all_functional():
    menus = {title: items for title, items in launcher.MENU_SPEC}
    assert list(menus) == ["ColorMatch", "File", "Edit", "View",
                           "Window", "Help"]
    file_items = {t: (a, k) for t, a, k, m in menus["File"]}
    assert file_items["New Session"] == ("new_session", "n")
    assert file_items["Close Window"] == ("close_window", "w")
    assert "Open Logs Folder" in file_items
    edit = {t: (a, k, m) for t, a, k, m in menus["Edit"]}
    assert edit["Undo"] == ("native:undo:", "z", "cmd")
    assert edit["Redo"] == ("native:redo:", "z", "shift+cmd")
    assert edit["Cut"][0] == "native:cut:"
    assert edit["Copy"][0] == "native:copy:"
    assert edit["Paste"][0] == "native:paste:"
    assert edit["Select All"] == ("native:selectAll:", "a", "cmd")
    window_items = {t: a for t, a, k, m in menus["Window"]}
    assert window_items["Bring All to Front"] == "native:arrangeInFront:"
    assert window_items["Minimize"] == "native:performMiniaturize:"
    help_items = {t: a for t, a, k, m in menus["Help"]}
    assert help_items["ColorMatch Help"] == "open_help"
    assert help_items["Report an Issue…"] == "report_issue"
    app_items = {t: a for t, a, k, m in menus["ColorMatch"]}
    assert app_items["Check for Updates…"] == "check_updates"
    # No fake items: every action is a controller method or native.
    for items in menus.values():
        for title, action, key, mods in items:
            if action == "separator":
                continue
            if action.startswith("native:"):
                assert action.endswith(":")
            else:
                assert hasattr(launcher.AppController, action), action


def test_close_window_settings_vs_main(tmp_path, monkeypatch):
    controller, lock, stopped = _controller(tmp_path)
    controller.settings_window = _FakeAppWindow()
    quit_calls = []
    controller.quit = lambda: quit_calls.append(1)
    monkeypatch.setattr(controller, "_key_window_title",
                        lambda: "ColorMatch Settings")
    controller.close_window()  # Settings key: close only Settings
    assert controller.settings_window is None
    assert quit_calls == []
    controller.close_window()  # main: quit completely
    assert quit_calls == [1]


def test_new_session_and_help_actions(tmp_path, monkeypatch):
    controller, lock, stopped = _controller(tmp_path)
    restarted = []
    controller.restart_engine = lambda: restarted.append(1) or {}
    controller.new_session()
    assert restarted == [1]
    opened = []
    monkeypatch.setattr(launcher.webbrowser, "open", opened.append)
    controller.open_help()
    controller.report_issue()
    assert opened == [launcher.REPO_URL, launcher.ISSUES_URL]
