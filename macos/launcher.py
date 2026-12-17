"""ColorMatch macOS launcher.

Opens ColorMatch in a native macOS window (WKWebView via pywebview)
instead of Terminal + browser. The window appears instantly with a
branded splash while the exact same Streamlit app (app.py, v2.9
UI/engine unchanged) starts as a child process on a free localhost
port in parallel; when Streamlit answers its health check the same
window navigates to the app. The server child also pre-warms the
heavy imports (NumPy/OpenCV/matplotlib/...) in a background thread
so the first script run is fast. Closing the window (even during
loading) kills the server cleanly.

Frozen (PyInstaller .app) behaviour:
  * Resources (app.py, colormatch/) are read from sys._MEIPASS inside
    the .app bundle; nothing is ever written inside the bundle.
  * The server child is this same executable re-run with
    ``--streamlit-server <port>`` (there is no separate Python inside
    a PyInstaller bundle to call ``-m streamlit`` with).
  * Writable state stays where v2.9 already put it (~/.colormatch),
    plus ~/Library/Caches/ColorMatch for matplotlib/font caches and
    ~/Library/Logs/ColorMatch for the server log.
  * ffmpeg/ffprobe are found via PATH, augmented with the Homebrew
    locations (/opt/homebrew/bin on Apple Silicon, /usr/local/bin on
    Intel) because Finder-launched apps get a minimal PATH.

Development behaviour (``python macos/launcher.py``): same window,
server child is ``python -m streamlit run app.py``.

No autosave is added here; this is packaging only.
"""

from __future__ import annotations

import html as _html
import importlib
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

APP_NAME = "ColorMatch"
HEALTH_PATH = "/_stcore/health"
SERVER_FLAG = "--streamlit-server"
# Finder-launched apps inherit a minimal PATH without Homebrew.
EXTRA_PATH_DIRS = ("/opt/homebrew/bin", "/usr/local/bin")


# ---------------------------------------------------------------- paths
def is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def resource_root() -> Path:
    """Folder containing app.py and the colormatch package."""
    if is_frozen():
        return Path(getattr(sys, "_MEIPASS"))
    return Path(__file__).resolve().parent.parent


def app_script(root: Path | None = None) -> Path:
    return (root or resource_root()) / "app.py"


def support_dir(home: Path | None = None) -> Path:
    return (home or Path.home()) / "Library" / "Application Support" / APP_NAME


def cache_dir(home: Path | None = None) -> Path:
    return (home or Path.home()) / "Library" / "Caches" / APP_NAME


def log_dir(home: Path | None = None) -> Path:
    return (home or Path.home()) / "Library" / "Logs" / APP_NAME


def ensure_writable_dirs(home: Path | None = None) -> dict[str, Path]:
    """Create (outside the .app) every directory the app may write to."""
    dirs = {
        "support": support_dir(home),
        "cache": cache_dir(home),
        "logs": log_dir(home),
        "state": (home or Path.home()) / ".colormatch",  # v2.9 state, unchanged
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    (dirs["cache"] / "matplotlib").mkdir(parents=True, exist_ok=True)
    return dirs


# ---------------------------------------------------------------- server
def find_free_port(host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def health_url(port: int) -> str:
    return f"http://127.0.0.1:{port}{HEALTH_PATH}"


def app_url(port: int) -> str:
    return f"http://127.0.0.1:{port}/"


def wait_for_health(port: int, timeout: float = 60.0,
                    opener=None, sleep=time.sleep,
                    clock=time.monotonic, closed=None) -> bool:
    """Poll Streamlit's health endpoint until it answers or times out.

    ``closed`` (a threading.Event) aborts the wait promptly when the
    user quits during loading.
    """
    opener = opener or urllib.request.urlopen
    deadline = clock() + timeout
    while clock() < deadline:
        if closed is not None and closed.is_set():
            return False
        try:
            with opener(health_url(port), timeout=1) as resp:
                if getattr(resp, "status", 200) == 200:
                    return True
        except (urllib.error.URLError, OSError, ValueError):
            pass
        sleep(0.1)
    return False


def streamlit_args(port: int, script: Path) -> list[str]:
    return [
        "run", str(script),
        "--server.address", "127.0.0.1",
        "--server.port", str(port),
        "--server.headless", "true",
        "--server.fileWatcherType", "none",
        "--browser.gatherUsageStats", "false",
        "--global.developmentMode", "false",
        # Mac app only: hide Streamlit's Deploy/Stop toolbar chrome.
        # (The web version keeps its normal toolbar.)
        "--client.toolbarMode", "minimal",
    ]


def server_command(port: int, root: Path | None = None,
                   frozen: bool | None = None,
                   executable: str | None = None) -> list[str]:
    frozen = is_frozen() if frozen is None else frozen
    executable = executable or sys.executable
    if frozen:
        # Re-run ourselves; main() sees SERVER_FLAG and becomes Streamlit.
        return [executable, SERVER_FLAG, str(port)]
    return [executable, "-m", "streamlit",
            *streamlit_args(port, app_script(root))]


def server_env(base_env: dict | None = None,
               home: Path | None = None) -> dict:
    """Environment for the server child: ffmpeg on PATH, caches writable."""
    env = dict(os.environ if base_env is None else base_env)
    parts = [p for p in env.get("PATH", "").split(os.pathsep) if p]
    for extra in EXTRA_PATH_DIRS:
        if extra not in parts:
            parts.insert(0, extra)
    env["PATH"] = os.pathsep.join(parts)
    cache = cache_dir(home)
    env.setdefault("MPLCONFIGDIR", str(cache / "matplotlib"))
    env.setdefault("XDG_CACHE_HOME", str(cache))
    env["STREAMLIT_BROWSER_GATHER_USAGE_STATS"] = "false"
    env["STREAMLIT_SERVER_HEADLESS"] = "true"
    env["STREAMLIT_CLIENT_TOOLBAR_MODE"] = "minimal"
    env["PYTHONDONTWRITEBYTECODE"] = "1"  # never write inside the .app
    # Headless plotting backend, chosen before matplotlib ever imports
    # (avoids probing for a GUI toolkit at startup).
    env["MPLBACKEND"] = "Agg"
    # Cap BLAS/OpenMP thread pools: uncapped pools oversubscribe the
    # M1's cores during import and first render without helping.
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                "NUMEXPR_NUM_THREADS"):
        env.setdefault(var, "4")
    return env


# Heavy modules app.py pulls in on its first script run. Importing
# them in a background thread while Streamlit boots (socket, static
# frontend, websocket) means the first session finds them cached in
# sys.modules instead of paying ~1-2s of import time after the page
# already loaded. matplotlib.pyplot is the single biggest cost.
# (scikit-image/SciPy are not imported by the app, so not pre-warmed
# and not bundled.)
PREWARM_MODULES = (
    "numpy",
    "cv2",
    "PIL.Image",
    "matplotlib",
    "matplotlib.pyplot",
    "colormatch.config",
    "colormatch.analysis",
    "colormatch.color",
    "colormatch.diagnostics",
    "colormatch.drx",
    "colormatch.io",
    "colormatch.lut",
    "colormatch.masks",
    "colormatch.nodes",
    "colormatch.pipeline",
    "colormatch.recheck",
    "colormatch.reference",
    "colormatch.recipe",
    "colormatch.scopes",
    "colormatch.viewer",
)


def prewarm_imports(importer=None, clock=time.perf_counter) -> float:
    """Import PREWARM_MODULES; return seconds taken. Never raises:
    a failed pre-warm just means the script run imports it itself
    (and surfaces any real error there, as before)."""
    importer = importer or importlib.import_module
    os.environ.setdefault("MPLBACKEND", "Agg")
    start = clock()
    for name in PREWARM_MODULES:
        try:
            importer(name)
        except Exception:
            pass
    return clock() - start


def _prewarm_in_background() -> threading.Thread:
    def _run() -> None:
        elapsed = prewarm_imports()
        # Lands in ~/Library/Logs/ColorMatch/server.log.
        print(f"[colormatch] import pre-warm done in {elapsed:.2f}s",
              file=sys.stderr, flush=True)

    thread = threading.Thread(target=_run, name="cm-prewarm",
                              daemon=True)
    thread.start()
    return thread


def run_streamlit_server(port: int) -> int:
    """Entry point for the frozen child process: become Streamlit."""
    root = resource_root()
    script = app_script(root)
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    os.chdir(root)
    _prewarm_in_background()
    # Streamlit's own CLI entry; argv is exactly what `streamlit run`
    # would receive, so the v2.9 app runs unmodified.
    sys.argv = ["streamlit", *streamlit_args(port, script)]
    from streamlit.web import cli as stcli

    return int(stcli.main() or 0)


def stop_server(proc: subprocess.Popen, timeout: float = 5.0) -> None:
    """Terminate the server process group; escalate to SIGKILL."""
    if proc.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except (ProcessLookupError, PermissionError, OSError):
        proc.terminate()
    try:
        proc.wait(timeout=timeout)
        return
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        proc.kill()
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        pass


# ---------------------------------------------------------- single instance
class SingleInstance:
    """Best-effort one-window guard via an advisory file lock.

    LaunchServices already keeps a single instance of a .app; this is a
    backstop so two servers never fight over state.
    """

    def __init__(self, lock_path: Path):
        self.lock_path = lock_path
        self._handle = None

    def acquire(self) -> bool:
        try:
            import fcntl
        except ImportError:  # non-Unix: don't block launching
            return True
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = open(self.lock_path, "a+")
        try:
            fcntl.flock(self._handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self._handle.close()
            self._handle = None
            return False
        return True

    def release(self) -> None:
        if self._handle is not None:
            try:
                import fcntl

                fcntl.flock(self._handle, fcntl.LOCK_UN)
            except Exception:
                pass
            self._handle.close()
            self._handle = None


# ---------------------------------------------------------------- window
def splash_html() -> str:
    """Instant branded splash, shown while the engine starts.

    Pure inline HTML/CSS (no external assets), styled like the v2.9
    app: dark background, amber CM mark. The status line has id
    ``cm-status`` so the launcher can update it via evaluate_js.
    """
    return """<!DOCTYPE html>
<html><head><meta charset="utf-8"><style>
  html,body{margin:0;height:100%;background:#0e1117;color:#e8eaed;
    font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}
  .wrap{height:100%;display:flex;flex-direction:column;align-items:center;
    justify-content:center;gap:18px}
  .mark{width:76px;height:76px;border-radius:18px;display:flex;
    align-items:center;justify-content:center;font-size:30px;font-weight:700;
    color:#1a1206;background:linear-gradient(145deg,#f5c15c,#d98a1f);
    box-shadow:0 8px 32px rgba(217,138,31,.35)}
  h1{margin:0;font-size:30px;font-weight:650;letter-spacing:.2px}
  .sub{margin:-8px 0 0;color:#9aa3af;font-size:14px}
  .spinner{width:34px;height:34px;border-radius:50%;
    border:3px solid rgba(245,193,92,.18);border-top-color:#f5c15c;
    animation:cm-spin .8s linear infinite}
  @keyframes cm-spin{to{transform:rotate(360deg)}}
  #cm-status{color:#9aa3af;font-size:13px;min-height:18px}
  .pill{border:1px solid #2b3038;border-radius:999px;padding:4px 12px;
    font-size:11px;letter-spacing:1.2px;color:#9aa3af}
</style></head><body><div class="wrap">
  <div class="mark">CM</div>
  <h1>ColorMatch</h1>
  <p class="sub">Match a reference look to your clip</p>
  <div class="spinner"></div>
  <div id="cm-status">Starting engine…</div>
  <div class="pill">VERSION 2.9 · LOCAL · PRIVATE</div>
</div></body></html>"""


def set_splash_status(window, text: str) -> None:
    """Best-effort splash status update; never raises."""
    try:
        window.evaluate_js(
            "var e=document.getElementById('cm-status');"
            f"if(e){{e.textContent={json.dumps(text)};}}")
    except Exception:
        pass


def _error_html(message: str, log_path: Path) -> str:
    return (
        "<html><body style='font-family:-apple-system,sans-serif;"
        "background:#171717;color:#eee;padding:32px'>"
        f"<h2>{APP_NAME} could not start</h2>"
        f"<p>{_html.escape(message)}</p>"
        "<p>Details were written to:<br>"
        f"<code>{_html.escape(str(log_path))}</code></p>"
        "<p>Quit ColorMatch and open it again. If it keeps happening, "
        "send that log file back with a screenshot.</p></body></html>"
    )


class StartupTask:
    """Starts the server and navigates the splash window to the app.

    Runs on a background thread so the splash paints immediately.
    ``closed`` is set when the user quits during loading; the task
    then stops waiting and never navigates a dead window.
    """

    def __init__(self, window, port: int, log_path: Path,
                 closed: threading.Event, popen=None, wait=None):
        self.window = window
        self.port = port
        self.log_path = log_path
        self.closed = closed
        self.proc: subprocess.Popen | None = None
        self.failed = False
        self._popen = popen or subprocess.Popen
        self._wait = wait or wait_for_health

    def run(self) -> None:
        try:
            with open(self.log_path, "ab") as log:
                self.proc = self._popen(
                    server_command(self.port),
                    cwd=str(resource_root()),
                    env=server_env(),
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL,
                    start_new_session=True,  # own group -> clean kill
                )
        except Exception:
            self.failed = True
            self._show_error("The ColorMatch engine could not be started.")
            return
        if self.closed.is_set():
            return
        set_splash_status(self.window, "Loading workspace…")
        if self._wait(self.port, timeout=90.0, closed=self.closed):
            if not self.closed.is_set():
                try:
                    self.window.load_url(app_url(self.port))
                except Exception:
                    pass  # window went away mid-navigation
            return
        if self.closed.is_set():
            return  # user quit during load; nothing to show
        self.failed = True
        if self.proc is not None and self.proc.poll() is not None:
            message = "The ColorMatch engine stopped while starting."
        else:
            message = "The ColorMatch engine took too long to start."
        self._show_error(message)

    def _show_error(self, message: str) -> None:
        if self.closed.is_set():
            return
        try:
            self.window.load_html(_error_html(message, self.log_path))
        except Exception:
            pass


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == [SERVER_FLAG]:
        return run_streamlit_server(int(argv[1]))

    dirs = ensure_writable_dirs()
    lock = SingleInstance(dirs["support"] / "launcher.lock")
    if not lock.acquire():
        # Another ColorMatch window is already open; do nothing.
        return 0

    log_path = dirs["logs"] / "server.log"
    closed = threading.Event()
    task: StartupTask | None = None
    thread: threading.Thread | None = None
    try:
        import webview  # pywebview; lazy so unit tests need no GUI deps

        port = find_free_port()
        # Splash first: the window is on screen in well under a
        # second, while the engine boots behind it.
        window = webview.create_window(
            APP_NAME,
            html=splash_html(),
            width=1440,
            height=920,
            min_size=(1024, 700),
            background_color="#0e1117",
        )
        window.events.closed += lambda: closed.set()
        task = StartupTask(window, port, log_path, closed)
        thread = threading.Thread(target=task.run, name="cm-startup",
                                  daemon=True)
        thread.start()
        webview.start(gui="cocoa")  # WKWebView; returns when window closes
        closed.set()
        return 1 if task.failed else 0
    finally:
        closed.set()
        if thread is not None:
            thread.join(timeout=2.0)
        if task is not None and task.proc is not None:
            stop_server(task.proc)
        lock.release()


if __name__ == "__main__":
    raise SystemExit(main())
