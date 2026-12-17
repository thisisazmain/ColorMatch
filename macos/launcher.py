"""ColorMatch macOS launcher.

Opens ColorMatch in a native macOS window (WKWebView via pywebview)
instead of Terminal + browser. It starts the exact same Streamlit app
(app.py, v2.9 UI/engine unchanged) as a child process on a free
localhost port, waits until Streamlit answers its health check, shows
it in a native window, and kills the server cleanly when the window
closes.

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

import os
import signal
import socket
import subprocess
import sys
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
                    clock=time.monotonic) -> bool:
    """Poll Streamlit's health endpoint until it answers or times out."""
    opener = opener or urllib.request.urlopen
    deadline = clock() + timeout
    while clock() < deadline:
        try:
            with opener(health_url(port), timeout=2) as resp:
                if getattr(resp, "status", 200) == 200:
                    return True
        except (urllib.error.URLError, OSError, ValueError):
            pass
        sleep(0.25)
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
    env["PYTHONDONTWRITEBYTECODE"] = "1"  # never write inside the .app
    return env


def run_streamlit_server(port: int) -> int:
    """Entry point for the frozen child process: become Streamlit."""
    root = resource_root()
    script = app_script(root)
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    os.chdir(root)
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
def _error_html(message: str, log_path: Path) -> str:
    return (
        "<html><body style='font-family:-apple-system,sans-serif;"
        "background:#171717;color:#eee;padding:32px'>"
        f"<h2>{APP_NAME} could not start</h2><p>{message}</p>"
        f"<p>Details were written to:<br><code>{log_path}</code></p>"
        "<p>Quit ColorMatch and open it again. If it keeps happening, "
        "send that log file back with a screenshot.</p></body></html>"
    )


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
    proc: subprocess.Popen | None = None
    try:
        import webview  # pywebview; lazy so unit tests need no GUI deps

        port = find_free_port()
        with open(log_path, "ab") as log:
            proc = subprocess.Popen(
                server_command(port),
                cwd=str(resource_root()),
                env=server_env(),
                stdout=log,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                start_new_session=True,  # own group -> clean kill on quit
            )
        if not wait_for_health(port, timeout=90.0):
            if proc.poll() is not None:
                message = "The ColorMatch engine stopped while starting."
            else:
                message = "The ColorMatch engine took too long to start."
            webview.create_window(APP_NAME, html=_error_html(message, log_path),
                                  width=560, height=380)
            webview.start(gui="cocoa")
            return 1

        webview.create_window(
            APP_NAME,
            app_url(port),
            width=1440,
            height=920,
            min_size=(1024, 700),
            background_color="#171717",
        )
        webview.start(gui="cocoa")  # WKWebView; returns when window closes
        return 0
    finally:
        if proc is not None:
            stop_server(proc)
        lock.release()


if __name__ == "__main__":
    raise SystemExit(main())
