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
    # Lean bundle: unused/heavy packages excluded, binaries stripped.
    for excluded in ('"scipy"', '"skimage"', '"tkinter"', '"IPython"',
                     '"pytest"'):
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
