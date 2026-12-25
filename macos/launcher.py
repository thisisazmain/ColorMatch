"""ColorMatch macOS launcher.

Opens ColorMatch in a native macOS window (WKWebView via pywebview)
instead of Terminal + browser. The window appears instantly with a
branded splash while the desktop backend (desktop_server.py +
desktop/index.html single-window UI, same colormatch engine) starts
as a child process on a free localhost port in parallel; when it
answers its health check the same
window navigates to the app. Before the server starts, the launcher
seeds/validates matplotlib's font cache (see ensure_font_cache) so
the >5s system-font scan never runs at launch. The server child also
pre-warms the heavy imports (NumPy/OpenCV/matplotlib/...) in a
background thread so the first script run is fast. Closing the
window (even during loading), Cmd+Q, or Settings > Quit
kills the server cleanly and exits (no Dock dot, no orphan).

Frozen (PyInstaller .app) behaviour:
  * Resources (app.py, colormatch/) are read from sys._MEIPASS inside
    the .app bundle; nothing is ever written inside the bundle.
  * The server child is this same executable re-run with
    ``--desktop-server <port> <token>`` (there is no separate Python
    inside a PyInstaller bundle). The Streamlit app.py + run.sh stay
    in the repo as the emergency web fallback, unused by the Mac app.
  * Writable state stays where v2.9 already put it (~/.colormatch),
    plus ~/Library/Caches/ColorMatch for matplotlib/font caches and
    ~/Library/Logs/ColorMatch for the server log.
  * ffmpeg/ffprobe are found via PATH, augmented with the Homebrew
    locations (/opt/homebrew/bin on Apple Silicon, /usr/local/bin on
    Intel) because Finder-launched apps get a minimal PATH.

Development behaviour (``python macos/launcher.py``): same window,
server child is ``python desktop_server.py``.

No autosave is added here; this is packaging only.
"""

from __future__ import annotations

import atexit
import html as _html
import importlib
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path

APP_NAME = "ColorMatch"
HEALTH_PATH = "/api/health"
SERVER_FLAG = "--desktop-server"
# Build-time smoke check: build_mac_app.sh runs the built .app with
# this flag before creating the DMG; it imports everything the first
# script run needs and exits nonzero on any failure, so a bundle
# with a missing module can never ship again.
BUNDLE_CHECK_FLAG = "--bundle-check"
# Finder-launched apps inherit a minimal PATH without Homebrew.
EXTRA_PATH_DIRS = ("/opt/homebrew/bin", "/usr/local/bin")
# matplotlib 3.10.3 (pinned in requirements-macos.txt) caches its font
# list as fontlist-v390.json inside MPLCONFIGDIR. The build script
# records the exact version in the bundled seed metadata; this is the
# fallback when no seed metadata is present (dev runs).
FONTLIST_VERSION = 390
FONT_SEED_META = "fontlist-seed.meta.json"
APP_VERSION = "2.10.5"
RELEASES_URL = "https://github.com/thisisazmain/ColorMatch/releases"
REPO_URL = "https://github.com/thisisazmain/ColorMatch"
ISSUES_URL = REPO_URL + "/issues/new"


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


def mpl_config_dir(home: Path | None = None) -> Path:
    """MPLCONFIGDIR for the Mac app (forced, never inherited)."""
    return cache_dir(home) / "matplotlib"


# ------------------------------------------------------- font cache seed
# Why this exists: matplotlib scans every system font the first time
# font_manager imports and caches the result as
# $MPLCONFIGDIR/fontlist-v390.json. On macOS that scan takes >5s (it
# logs "Matplotlib is building the font cache..."). The cache is only
# reused when the file parses, its _version matches, AND the best
# matching font file still exists (findfont rebuilds otherwise); a
# stale .matplotlib-lock file or a truncated cache (quit mid-write)
# also forces a rebuild -- every launch. So before starting the
# server the launcher validates/repairs the cache, or installs the
# seed generated at build time on this same Mac (bundled in the .app),
# pruning entries whose font files no longer exist. All stdlib: the
# splash must not wait for a matplotlib import in this process.
def _mpl_data_candidates(root: Path) -> list[Path]:
    """Possible mpl-data locations (PyInstaller bundle / dev venv)."""
    return [
        root / "matplotlib" / "mpl-data",
        root / "mpl-data",
    ]


def _font_file_exists(fname: str, root: Path) -> bool:
    path = Path(fname)
    if path.is_absolute():
        return path.is_file()
    # Bundled fonts are stored relative to matplotlib's data path.
    return any((base / path).is_file()
               for base in _mpl_data_candidates(root))


def _validate_fontlist(data, root: Path, version: int):
    """Return (pruned_data, dropped, total) or None if unusable.

    Unusable = not a FontManager dict, wrong _version, no usable
    TrueType entries, or the default DejaVu Sans missing -- in those
    cases matplotlib would rebuild (or fail) anyway.
    """
    if not isinstance(data, dict):
        return None
    if data.get("__class__") != "FontManager":
        return None
    if data.get("_version") != version:
        return None
    total = dropped = 0
    for key in ("ttflist", "afmlist"):
        entries = data.get(key)
        if not isinstance(entries, list):
            return None
        kept = []
        for entry in entries:
            total += 1
            fname = entry.get("fname") if isinstance(entry, dict) else None
            if fname and _font_file_exists(str(fname), root):
                kept.append(entry)
            else:
                dropped += 1
        data[key] = kept
    if not data["ttflist"]:
        return None
    if not any(e.get("name") == "DejaVu Sans" for e in data["ttflist"]):
        return None
    return data, dropped, total


def _load_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _atomic_write_json(path: Path, data) -> None:
    """Write JSON via a temp file + os.replace (never truncated)."""
    fd, tmp = tempfile.mkstemp(dir=str(path.parent),
                               prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def font_seed_paths(root: Path, version: int) -> tuple[Path, Path]:
    """(seed fontlist, seed metadata) bundled inside the .app."""
    seed_dir = root / "macos"
    return (seed_dir / f"fontlist-v{version}.json",
            seed_dir / FONT_SEED_META)


def ensure_font_cache(home: Path | None = None,
                      root: Path | None = None) -> str:
    """Make sure a valid matplotlib font cache exists; return a log line.

    Never raises: worst case matplotlib builds the cache itself once,
    exactly as before this seeding existed.
    """
    root = root or resource_root()
    config_dir = mpl_config_dir(home)
    try:
        config_dir.mkdir(parents=True, exist_ok=True)
        # Seed metadata (written at build time) pins the cache version.
        version = FONTLIST_VERSION
        seed_path, meta_path = font_seed_paths(root, version)
        meta = _load_json(meta_path)
        if isinstance(meta, dict) and isinstance(
                meta.get("fontmanager_version"), int):
            version = meta["fontmanager_version"]
            seed_path, _ = font_seed_paths(root, version)
        cache_path = config_dir / f"fontlist-v{version}.json"

        # A leftover lock (quit mid-dump) makes every later cache save
        # fail, so the scan repeats forever. No server is running yet
        # (single-instance lock is held), so removing it is safe.
        removed_locks = 0
        for lock in config_dir.glob("fontlist-*.json.matplotlib-lock"):
            try:
                lock.unlink()
                removed_locks += 1
            except OSError:
                pass
        lock_note = (f", removed {removed_locks} stale lock(s)"
                     if removed_locks else "")

        existing = _load_json(cache_path) if cache_path.is_file() else None
        checked = (_validate_fontlist(existing, root, version)
                   if existing is not None else None)
        if checked is not None:
            data, dropped, total = checked
            entries = len(data["ttflist"]) + len(data["afmlist"])
            if dropped == 0:
                return (f"font cache: valid existing {cache_path} "
                        f"({entries} fonts{lock_note})")
            _atomic_write_json(cache_path, data)
            return (f"font cache: repaired {cache_path} "
                    f"(dropped {dropped}/{total} missing-font entries, "
                    f"{entries} fonts kept{lock_note})")

        seed = _load_json(seed_path) if seed_path.is_file() else None
        checked = (_validate_fontlist(seed, root, version)
                   if seed is not None else None)
        if checked is not None:
            data, dropped, total = checked
            _atomic_write_json(cache_path, data)
            entries = len(data["ttflist"]) + len(data["afmlist"])
            return (f"font cache: seeded {cache_path} from bundled "
                    f"seed ({entries} fonts, dropped {dropped}/{total} "
                    f"missing{lock_note})")

        # No usable seed (dev run): drop a corrupt cache so matplotlib
        # can write a clean one, then let it build once as before.
        if cache_path.is_file():
            try:
                cache_path.unlink()
            except OSError:
                pass
        return (f"font cache: no usable seed at {seed_path}; "
                f"matplotlib will build {cache_path} once{lock_note}")
    except Exception as exc:  # never block startup on the cache
        return f"font cache: seeding skipped ({exc!r})"


# ---------------------------------------------------------------- server
def find_free_port(host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def health_url(port: int) -> str:
    return f"http://127.0.0.1:{port}{HEALTH_PATH}"


def app_url(port: int, token: str = "") -> str:
    url = f"http://127.0.0.1:{port}/"
    return url + (f"?token={token}" if token else "")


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
                   executable: str | None = None,
                   token: str = "") -> list[str]:
    frozen = is_frozen() if frozen is None else frozen
    executable = executable or sys.executable
    if frozen:
        # Re-run ourselves; main() sees SERVER_FLAG and becomes the
        # desktop backend (custom UI, same engine).
        return [executable, SERVER_FLAG, str(port), token]
    root = root or resource_root()
    return [executable, str(root / "desktop_server.py"),
            "--port", str(port), "--token", token]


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
    # FORCED, not setdefault: an inherited MPLCONFIGDIR/XDG_CACHE_HOME
    # (e.g. from a shell profile) would point matplotlib at a cache
    # the launcher never seeded/validated, rebuilding fonts per launch.
    env["MPLCONFIGDIR"] = str(mpl_config_dir(home))
    env["XDG_CACHE_HOME"] = str(cache)
    env["STREAMLIT_BROWSER_GATHER_USAGE_STATS"] = "false"
    env["STREAMLIT_SERVER_HEADLESS"] = "true"
    env["STREAMLIT_CLIENT_TOOLBAR_MODE"] = "minimal"
    # Mac-app mode: app.py saves downloads straight to ~/Downloads
    # (WKWebView has no download delegate for blob downloads).
    env["COLORMATCH_MAC_APP"] = "1"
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
    "desktop_server",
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


# Modules the built .app must be able to import, checked by
# --bundle-check at build time. unittest/pyparsing.testing are here
# because excluding "unittest" in the spec once shipped a bundle
# that died on launch: colormatch.scopes -> matplotlib -> rcsetup ->
# _fontconfig_pattern -> pyparsing -> pyparsing.testing -> unittest.
# The colormatch.* entries come from PREWARM_MODULES so the check
# always covers every engine module the app imports.
BUNDLE_CHECK_MODULES = (
    "unittest",
    "pyparsing.testing",
    "matplotlib.pyplot",
    "numpy._core._exceptions",
    "cv2",
    "PIL.Image",
    "streamlit",
    "streamlit.web.cli",
    "webview",
    "webview.menu",
    "colormatch",
) + tuple(m for m in PREWARM_MODULES if m.startswith("colormatch."))


def _font_seed_version(root: Path) -> int:
    """FontManager cache version from the bundled seed metadata."""
    _, meta_path = font_seed_paths(root, FONTLIST_VERSION)
    meta = _load_json(meta_path)
    if isinstance(meta, dict) and isinstance(
            meta.get("fontmanager_version"), int):
        return meta["fontmanager_version"]
    return FONTLIST_VERSION


def run_bundle_check(importer=None, root: Path | None = None,
                     home: Path | None = None, out=None) -> int:
    """Import everything the app needs; return 0 only if all pass.

    Run by build_mac_app.sh against the built .app before the DMG is
    created. Also verifies the bundled matplotlib font-cache seed is
    present and usable. Prints one line per check plus a final
    "Bundle check OK: imports ..." / "Bundle check FAILED: ...".
    """
    importer = importer or importlib.import_module
    emit = out or (lambda line: print(line, flush=True))
    root = root or resource_root()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    # Same forced cache location as the real launch, seeded first so
    # importing matplotlib.pyplot here cannot trigger a font scan.
    os.environ["MPLCONFIGDIR"] = str(mpl_config_dir(home))
    os.environ["XDG_CACHE_HOME"] = str(cache_dir(home))
    os.environ["MPLBACKEND"] = "Agg"
    failures = []

    version = _font_seed_version(root)
    seed_path, meta_path = font_seed_paths(root, version)
    seed = _load_json(seed_path) if seed_path.is_file() else None
    if seed is not None and _validate_fontlist(
            seed, root, version) is not None and meta_path.is_file():
        emit(f"Bundle check: font cache seed present ({seed_path})")
    else:
        failures.append(f"font cache seed missing/unusable: {seed_path}")
        emit(f"Bundle check FAILED: font cache seed at {seed_path}")
    emit(f"Bundle check: {ensure_font_cache(home=home, root=root)}")

    for rel in ("desktop/index.html", "desktop_server.py", "app.py"):
        if (root / rel).is_file():
            emit(f"Bundle check: {rel} present")
        else:
            failures.append(f"missing bundled file: {rel}")
            emit(f"Bundle check FAILED: missing {rel}")
    modules = BUNDLE_CHECK_MODULES + (
        ("AppKit", "Foundation") if sys.platform == "darwin" else ())
    for name in modules:
        try:
            importer(name)
        except Exception as exc:
            failures.append(f"{name}: {exc!r}")
            emit(f"Bundle check FAILED: import {name}: {exc!r}")
        else:
            emit(f"Bundle check: import {name} OK")

    if failures:
        emit("Bundle check FAILED: " + "; ".join(failures))
        return 1
    emit(f"Bundle check OK: imports ({len(modules)} "
         "modules) + font cache seed")
    return 0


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


def run_desktop_server(port: int, token: str = "") -> int:
    """Entry point for the frozen child: become the desktop backend."""
    root = resource_root()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    os.chdir(root)
    os.environ["MPLCONFIGDIR"] = str(mpl_config_dir())
    os.environ["XDG_CACHE_HOME"] = str(cache_dir())
    os.environ["MPLBACKEND"] = "Agg"
    os.environ["COLORMATCH_MAC_APP"] = "1"
    print(f"[colormatch] MPLCONFIGDIR={os.environ['MPLCONFIGDIR']}",
          file=sys.stderr, flush=True)
    _prewarm_in_background()
    import desktop_server

    return desktop_server.serve(port, token)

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
  <div class="pill">VERSION 2.10.5 · LOCAL · PRIVATE</div>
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
                 closed: threading.Event, popen=None, wait=None,
                 prepare=None, token: str = ""):
        self.window = window
        self.port = port
        self.log_path = log_path
        self.closed = closed
        self.proc: subprocess.Popen | None = None
        self.failed = False
        self._popen = popen or subprocess.Popen
        self._wait = wait or wait_for_health
        # Optional pre-server step (font-cache seeding in main());
        # returns a status line written to the server log.
        self._prepare = prepare
        self.token = token

    def run(self) -> None:
        try:
            with open(self.log_path, "ab") as log:
                if self._prepare is not None:
                    try:
                        status = self._prepare()
                    except Exception as exc:  # never block startup
                        status = f"font cache: seeding skipped ({exc!r})"
                    log.write(f"[colormatch] {status}\n".encode())
                    log.flush()
                self.proc = self._popen(
                    server_command(self.port, token=self.token),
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
            # Quit landed while the server was being created (after
            # cleanup already looked): don't orphan the child.
            if self.proc is not None:
                try:
                    stop_server(self.proc)
                except Exception:
                    pass
            return
        set_splash_status(self.window, "Loading workspace…")
        if self._wait(self.port, timeout=90.0, closed=self.closed):
            if not self.closed.is_set():
                try:
                    self.window.load_url(app_url(self.port, self.token))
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



# ------------------------------------------------- menu / settings / quit
# Why this is hand-built with AppKit instead of webview.start(menu=...):
# pywebview 5.3.2 (pinned) clears the main menu in BrowserView.first_show
# and installs only its default app menu + View menu, wiping any custom
# menu passed to start(); its MenuAction also has no key equivalents.
# And its quit paths leak the server child: Cmd+Q in the WKWebView only
# calls NSApp.stop_ (run loop stops, process/Dock dot stay), while the
# default menu Quit calls NSApp.terminate_ which exits the process
# without running main()'s finally, orphaning the engine child
# (own session/group). So after the window is shown we install a real
# native menu (with Cmd+, / Cmd+Q / Cmd+R) whose Quit runs our cleanup
# first: stop the server process group, release the lock, destroy the
# windows, then exit. atexit cleanup covers terminate_ as a backstop.

# (menu title, [(item title, action, key equivalent, modifiers), ...])
# action: controller method name, "separator", or "native:<selector>".
# modifiers: subset of "cmd", "opt", "ctrl", "shift" (cmd is default
# for a non-empty key unless modifiers are given explicitly).
MENU_SPEC = (
    (APP_NAME, (
        (f"About {APP_NAME}", "native:orderFrontStandardAboutPanel:", "", ""),
        ("", "separator", "", ""),
        ("Settings…", "open_settings", ",", "cmd"),
        ("Check for Updates…", "check_updates", "", ""),
        ("", "separator", "", ""),
        (f"Hide {APP_NAME}", "native:hide:", "h", "cmd"),
        ("Hide Others", "native:hideOtherApplications:", "h", "opt+cmd"),
        ("Show All", "native:unhideAllApplications:", "", ""),
        ("", "separator", "", ""),
        (f"Quit {APP_NAME}", "quit", "q", "cmd"),
    )),
    ("File", (
        ("New Session", "new_session", "n", "cmd"),
        ("Reload", "reload", "r", "cmd"),
        ("", "separator", "", ""),
        ("Open Logs Folder", "open_logs", "", ""),
        ("Open Cache Folder", "open_cache", "", ""),
        ("", "separator", "", ""),
        ("Close Window", "close_window", "w", "cmd"),
    )),
    ("Edit", (
        # Native responder-chain selectors: WKWebView/text fields
        # handle these exactly like in a browser.
        ("Undo", "native:undo:", "z", "cmd"),
        ("Redo", "native:redo:", "z", "shift+cmd"),
        ("", "separator", "", ""),
        ("Cut", "native:cut:", "x", "cmd"),
        ("Copy", "native:copy:", "c", "cmd"),
        ("Paste", "native:paste:", "v", "cmd"),
        ("Select All", "native:selectAll:", "a", "cmd"),
    )),
    ("View", (
        ("Reload", "reload", "r", "cmd"),
        ("", "separator", "", ""),
        ("Actual Size", "zoom_reset", "0", "cmd"),
        ("Zoom In", "zoom_in", "=", "cmd"),
        ("Zoom Out", "zoom_out", "-", "cmd"),
        ("", "separator", "", ""),
        ("Enter Full Screen", "native:toggleFullScreen:", "f", "ctrl+cmd"),
    )),
    ("Window", (
        ("Minimize", "native:performMiniaturize:", "m", "cmd"),
        ("Zoom", "native:performZoom:", "", ""),
        ("", "separator", "", ""),
        ("Settings…", "open_settings", ",", "cmd"),
        ("", "separator", "", ""),
        ("Bring All to Front", "native:arrangeInFront:", "", ""),
    )),
    ("Help", (
        (f"{APP_NAME} Help", "open_help", "", ""),
        ("Report an Issue…", "report_issue", "", ""),
        ("", "separator", "", ""),
        ("Open Logs Folder", "open_logs", "", ""),
        ("Check for Updates…", "check_updates", "", ""),
        ("GitHub Releases", "check_updates", "", ""),
    )),
)


def settings_html(port: int, status: str) -> str:
    """Settings window page (local, offline, dark like the app)."""
    return f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><style>
  html,body{{margin:0;background:#14161a;color:#e8eaed;
    font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}}
  .wrap{{padding:26px 28px;display:flex;flex-direction:column;gap:16px}}
  .head{{display:flex;align-items:center;gap:14px}}
  .mark{{width:52px;height:52px;border-radius:13px;display:flex;
    align-items:center;justify-content:center;font-size:21px;font-weight:700;
    color:#1a1206;background:linear-gradient(145deg,#f5c15c,#d98a1f)}}
  h1{{margin:0;font-size:21px}} .sub{{margin:2px 0 0;color:#9aa3af;font-size:13px}}
  .card{{background:#1c1f25;border:1px solid #2b3038;border-radius:12px;
    padding:14px 16px;font-size:13.5px;line-height:1.55}}
  .row{{display:flex;justify-content:space-between;gap:12px}}
  .muted{{color:#9aa3af}} .ok{{color:#7dd87d;font-weight:600}}
  button{{appearance:none;border:1px solid #343a44;background:#23272f;
    color:#e8eaed;border-radius:9px;padding:9px 14px;font-size:13.5px;
    cursor:pointer;text-align:left;width:100%}}
  button:hover{{background:#2a2f38}}
  .grid{{display:grid;grid-template-columns:1fr 1fr;gap:10px}}
  .quit{{background:#5a1d1d;border-color:#8a2f2f;color:#ffd7d7;
    font-weight:650;text-align:center;padding:11px}}
  .quit:hover{{background:#6e2424}}
  #msg{{color:#9aa3af;font-size:12.5px;min-height:16px}}
</style></head><body><div class="wrap">
  <div class="head"><div class="mark">CM</div><div>
    <h1>{APP_NAME} Settings</h1>
    <p class="sub">Version {APP_VERSION} · Local · Private — your
    images never leave this Mac.</p></div></div>
  <div class="card">
    <div class="row"><span class="muted">Engine</span>
      <span id="status" class="ok">{_html.escape(status)}</span></div>
    <div class="row"><span class="muted">Local address</span>
      <span id="addr">127.0.0.1:{port}</span></div>
  </div>
  <div class="grid">
    <button onclick="act('restart_engine')">Restart Engine</button>
    <button onclick="act('check_updates')">Check for Updates</button>
    <button onclick="act('open_logs')">Open Logs Folder</button>
    <button onclick="act('open_cache')">Open Cache Folder</button>
  </div>
  <button class="quit" onclick="act('quit_app')">Quit {APP_NAME} Completely</button>
  <div id="msg"></div>
</div><script>
  async function act(name) {{
    const msg = document.getElementById('msg');
    msg.textContent = 'Working…';
    try {{
      const r = await window.pywebview.api[name]();
      msg.textContent = (r && r.message) || 'Done.';
      if (r && r.status) document.getElementById('status').textContent = r.status;
      if (r && r.port) document.getElementById('addr').textContent =
        '127.0.0.1:' + r.port;
    }} catch (e) {{ msg.textContent = 'Something went wrong: ' + e; }}
  }}
  setInterval(async () => {{
    try {{
      const r = await window.pywebview.api.get_status();
      document.getElementById('status').textContent = r.status;
      document.getElementById('addr').textContent = '127.0.0.1:' + r.port;
    }} catch (e) {{}}
  }}, 2000);
</script></body></html>"""


# Mac-app-only polish injected into the Streamlit page (web version
# untouched): the file-uploader title/limit text and Browse button
# render small, wrapped and stacked in WKWebView. A stylesheet in
# <head> survives Streamlit reruns (they patch the DOM, not the head);
# a MutationObserver re-adds it if anything ever removes it.
UPLOADER_CSS = """
[data-testid="stFileUploaderDropzone"]{
  font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;
  align-items:center;gap:14px;padding:16px 18px}
[data-testid="stFileUploaderDropzoneInstructions"]{
  flex:1 1 auto;min-width:0;align-items:center}
[data-testid="stFileUploaderDropzoneInstructions"] > div{
  min-width:0}
[data-testid="stFileUploaderDropzoneInstructions"] span{
  font-size:16px;font-weight:550;line-height:1.35;color:#e8eaed}
[data-testid="stFileUploaderDropzoneInstructions"] small{
  display:block;font-size:12px;line-height:1.4;color:#9aa3af;
  margin-top:3px;white-space:normal}
[data-testid="stFileUploaderDropzone"] button{
  white-space:nowrap;width:auto;min-width:max-content;flex:0 0 auto;
  padding:8px 18px;font-size:14px;line-height:1.2}
[data-testid="stFileUploaderDropzone"] button *{
  white-space:nowrap}
[data-testid="stFileUploaderDropzone"] svg{
  flex:0 0 auto;align-self:center}
"""


def uploader_css_script() -> str:
    """JS that installs UPLOADER_CSS once and keeps it installed."""
    return (
        "(function(){var ID='cm-mac-uploader-css';"
        "function install(){if(document.getElementById(ID))return;"
        "var s=document.createElement('style');s.id=ID;"
        f"s.textContent={json.dumps(UPLOADER_CSS)};"
        "(document.head||document.documentElement).appendChild(s);}"
        "install();"
        "if(window.__cmCssObserver)return;"
        "window.__cmCssObserver=new MutationObserver(install);"
        "window.__cmCssObserver.observe(document.documentElement,"
        "{childList:true,subtree:true});})();"
    )


def inject_uploader_css(window) -> None:
    """Best-effort CSS injection on page load/reload; never raises."""
    try:
        window.evaluate_js(uploader_css_script())
    except Exception:
        pass


class SettingsApi:
    """JS bridge for the Settings window (window.pywebview.api)."""

    def __init__(self, controller: "AppController"):
        self._controller = controller

    def get_status(self) -> dict:
        return self._controller.status()

    def restart_engine(self) -> dict:
        return self._controller.restart_engine()

    def open_logs(self) -> dict:
        return self._controller.open_logs()

    def open_cache(self) -> dict:
        return self._controller.open_cache()

    def check_updates(self) -> dict:
        return self._controller.check_updates()

    def quit_app(self) -> dict:
        self._controller.quit()
        return {"message": f"Quitting {APP_NAME}…"}


class AppController:
    """Owns the windows, engine child, lock, menu actions and quit.

    Every quit path (menu Quit / Cmd+Q, Settings Quit button, main
    window red close button, SIGTERM) funnels into quit(), which is
    idempotent: stop the engine process group (SIGTERM, then
    SIGKILL), release the single-instance lock, destroy both windows
    so the GUI loop returns and the process exits — Dock dot gone,
    no orphan server. A watchdog force-exits if window teardown
    hangs, but only after the server is already stopped.
    """

    def __init__(self, dirs: dict, lock: SingleInstance,
                 webview_module=None, opener=None, stopper=None,
                 exit_fn=None):
        self.dirs = dirs
        self.lock = lock
        self.log_path = dirs["logs"] / "server.log"
        self.closed = threading.Event()
        self.window = None
        self.settings_window = None
        self.task: StartupTask | None = None
        self.port = 0
        self.token = ""
        self.zoom = 1.0
        self._webview = webview_module
        self._opener = opener or self._open_path
        self._stopper = stopper or stop_server
        self._exit = exit_fn or os._exit
        self._quit_lock = threading.Lock()
        self._quitting = False
        self._cleaned = False
        self._menu_target = None  # retained AppKit target (no GC)
        self._menu_actions: dict[int, object] = {}

    # ---------------------------------------------------------- status
    def engine_status(self) -> str:
        if self._quitting:
            return "Stopping…"
        proc = self.task.proc if self.task else None
        if proc is not None and proc.poll() is None:
            return "Running"
        if self.task is not None and not self.task.failed \
                and not self.closed.is_set():
            return "Starting…"
        return "Stopped"

    def status(self) -> dict:
        return {"status": self.engine_status(), "port": self.port,
                "version": APP_VERSION}

    # ---------------------------------------------------------- engine
    def start_engine(self, prepare=None) -> threading.Thread:
        import secrets

        self.port = find_free_port()
        self.token = secrets.token_urlsafe(24)
        self.task = StartupTask(self.window, self.port, self.log_path,
                                self.closed, prepare=prepare,
                                token=self.token)
        thread = threading.Thread(target=self.task.run,
                                  name="cm-startup", daemon=True)
        thread.start()
        return thread

    def restart_engine(self) -> dict:
        if self._quitting:
            return {"message": "ColorMatch is quitting.",
                    **self.status()}
        threading.Thread(target=self._restart_engine,
                         name="cm-restart", daemon=True).start()
        return {"message": "Restarting engine…", "status": "Starting…",
                "port": self.port}

    def _restart_engine(self) -> None:
        old = self.task
        if old is not None and old.proc is not None:
            self._stopper(old.proc)
        if self._quitting or self.closed.is_set():
            return
        try:
            self.window.load_html(splash_html())
        except Exception:
            pass
        self.start_engine(prepare=ensure_font_cache)

    # ---------------------------------------------------------- actions
    @staticmethod
    def _open_path(path) -> None:
        if sys.platform == "darwin":
            subprocess.Popen(["open", str(path)])
        else:
            webbrowser.open(Path(path).as_uri())

    def open_logs(self) -> dict:
        self._opener(self.dirs["logs"])
        return {"message": "Opened Logs folder.", **self.status()}

    def open_cache(self) -> dict:
        self._opener(self.dirs["cache"])
        return {"message": "Opened Cache folder.", **self.status()}

    def check_updates(self) -> dict:
        webbrowser.open(RELEASES_URL)
        return {"message": "Opened GitHub Releases in your browser.",
                **self.status()}

    def open_help(self) -> dict:
        webbrowser.open(REPO_URL)
        return {"message": "Opened ColorMatch help on GitHub.",
                **self.status()}

    def report_issue(self) -> dict:
        webbrowser.open(ISSUES_URL)
        return {"message": "Opened GitHub issue form.", **self.status()}

    def new_session(self) -> dict:
        """Fresh session: restart the engine, back to a clean start.

        (No autosave exists to clear; the grade lives in the page,
        so a fresh engine + splash is a genuinely clean session.)
        """
        return self.restart_engine()

    def close_window(self) -> None:
        """Cmd+W: close Settings if it is key, else quit via main."""
        if self.settings_window is not None \
                and self._key_window_title() == f"{APP_NAME} Settings":
            try:
                self.settings_window.destroy()
            except Exception:
                pass
            self.settings_window = None
            return
        self.quit()

    @staticmethod
    def _key_window_title() -> str:
        try:
            import AppKit

            window = AppKit.NSApplication.sharedApplication().keyWindow()
            return str(window.title()) if window is not None else ""
        except Exception:
            return ""

    def reload(self) -> None:
        if self.window is None or self._quitting:
            return
        try:
            if self.engine_status() == "Running":
                self.window.load_url(app_url(self.port, self.token))
            # During splash/startup there is nothing to reload yet.
        except Exception:
            pass

    def _apply_zoom(self) -> None:
        if self.window is None:
            return
        try:
            self.window.evaluate_js(
                f"document.body.style.zoom={self.zoom!r}")
        except Exception:
            pass

    def zoom_in(self) -> None:
        self.zoom = min(2.0, round(self.zoom + 0.1, 2))
        self._apply_zoom()

    def zoom_out(self) -> None:
        self.zoom = max(0.5, round(self.zoom - 0.1, 2))
        self._apply_zoom()

    def zoom_reset(self) -> None:
        self.zoom = 1.0
        self._apply_zoom()

    def open_settings(self) -> None:
        """Open (or focus) the Settings window.

        Must run off the main thread: pywebview only creates a child
        window immediately when create_window is called from a
        non-main thread during the GUI loop. Menu actions and the JS
        bridge already run on worker threads.
        """
        if self._quitting or self._webview is None:
            return
        if self.settings_window is not None:
            try:
                self.settings_window.show()
                return
            except Exception:
                self.settings_window = None
        window = self._webview.create_window(
            f"{APP_NAME} Settings",
            html=settings_html(self.port, self.engine_status()),
            js_api=SettingsApi(self),
            width=480, height=520, min_size=(420, 460),
            resizable=False, background_color="#14161a",
        )
        self.settings_window = window

        def _forget():
            if self.settings_window is window:
                self.settings_window = None

        try:
            window.events.closed += _forget
        except Exception:
            pass

    # ---------------------------------------------------------- quit
    def cleanup(self) -> None:
        """Stop server + release lock. Idempotent; safe from atexit."""
        with self._quit_lock:
            if self._cleaned:
                return
            self._cleaned = True
        self.closed.set()
        if self.task is not None and self.task.proc is not None:
            try:
                self._stopper(self.task.proc)
            except Exception:
                pass
        try:
            self.lock.release()
        except Exception:
            pass

    def quit(self) -> None:
        with self._quit_lock:
            if self._quitting:
                return
            self._quitting = True
        threading.Thread(target=self._quit_sequence,
                         name="cm-quit", daemon=True).start()

    def _quit_sequence(self) -> None:
        self.cleanup()  # server group dead + lock released first
        for window in (self.settings_window, self.window):
            if window is not None:
                try:
                    window.destroy()
                except Exception:
                    pass
        # Destroying the last window stops the GUI loop and main()
        # returns, exiting normally. If teardown hangs (pywebview
        # Cmd+Q stop_ quirk), force-exit: cleanup is already done,
        # so nothing is orphaned.
        threading.Timer(3.0, lambda: self._exit(0)).start()

    def on_main_closed(self) -> None:
        """Red close button on the main window quits the whole app."""
        self.closed.set()
        self.quit()


def install_native_menu(controller: AppController, appkit=None,
                        foundation=None) -> bool:
    """Install the MENU_SPEC menu bar via AppKit. Returns success.

    Called after the main window is shown (pywebview installs its
    default menu during first_show, so earlier would be wiped).
    Actions dispatch on a worker thread, like pywebview's own menu.
    """
    try:
        if appkit is None:
            import AppKit as appkit
        if foundation is None:
            import Foundation as foundation
    except Exception:
        return False
    try:
        modifiers = {
            "cmd": appkit.NSCommandKeyMask,
            "opt": appkit.NSAlternateKeyMask,
            "ctrl": appkit.NSControlKeyMask,
            "shift": appkit.NSShiftKeyMask,
        }

        class _MenuTarget(appkit.NSObject):
            def menuAction_(self, sender):
                action = controller._menu_actions.get(sender.tag())
                if action is not None:
                    threading.Thread(target=action,
                                     name="cm-menu", daemon=True).start()

        target = _MenuTarget.alloc().init()
        controller._menu_target = target  # retain for app lifetime
        controller._menu_actions = {}
        tag = 0

        main_menu = appkit.NSMenu.alloc().init()
        for menu_title, items in MENU_SPEC:
            menu = appkit.NSMenu.alloc().init()
            menu.setTitle_(menu_title)
            menu_item = appkit.NSMenuItem.alloc().init()
            menu_item.setTitle_(menu_title)
            menu_item.setSubmenu_(menu)
            main_menu.addItem_(menu_item)
            for title, action, key, mods in items:
                if action == "separator":
                    menu.addItem_(appkit.NSMenuItem.separatorItem())
                    continue
                item = menu.addItemWithTitle_action_keyEquivalent_(
                    title, "menuAction:", key)
                if key:
                    mask = 0
                    for mod in (mods or "cmd").split("+"):
                        mask |= modifiers[mod]
                    item.setKeyEquivalentModifierMask_(mask)
                if action.startswith("native:"):
                    item.setAction_(action.split(":", 1)[1])
                    item.setTarget_(None)  # responder chain / NSApp
                else:
                    tag += 1
                    item.setTag_(tag)
                    item.setTarget_(target)
                    controller._menu_actions[tag] = getattr(
                        controller, action)
        app = appkit.NSApplication.sharedApplication()
        app.setMainMenu_(main_menu)
        # Help menu search field, like a normal Mac app.
        try:
            help_menu = main_menu.itemAtIndex_(
                len(MENU_SPEC) - 1).submenu()
            app.setHelpMenu_(help_menu)
        except Exception:
            pass
        return True
    except Exception:
        return False


def _install_menu_when_shown(controller: AppController) -> None:
    """Wait for first_show (default menu installed), then replace it."""
    def _run():
        try:
            controller.window.events.shown.wait(30)
        except Exception:
            pass
        # Menu must be built on the main thread.
        try:
            from PyObjCTools import AppHelper

            AppHelper.callAfter(install_native_menu, controller)
        except Exception:
            install_native_menu(controller)

    threading.Thread(target=_run, name="cm-menu-install",
                     daemon=True).start()


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == [SERVER_FLAG]:
        return run_desktop_server(int(argv[1]), argv[2] if len(argv) > 2 else "")
    if argv[:1] == [BUNDLE_CHECK_FLAG]:
        return run_bundle_check()

    dirs = ensure_writable_dirs()
    lock = SingleInstance(dirs["support"] / "launcher.lock")
    if not lock.acquire():
        # Another ColorMatch window is already open; do nothing.
        return 0

    import webview  # pywebview; lazy so unit tests need no GUI deps

    controller = AppController(dirs, lock, webview_module=webview)
    # Backstop: if NSApp.terminate_ ever exits the process directly
    # (default menu Quit / Dock Quit), atexit still stops the server
    # group instead of orphaning it.
    atexit.register(controller.cleanup)
    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(sig, lambda *_: controller.quit())
        except (ValueError, OSError):
            pass
    try:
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
        controller.window = window
        # Red close button = quit completely (server included).
        window.events.closed += controller.on_main_closed
        thread = controller.start_engine(prepare=ensure_font_cache)
        _install_menu_when_shown(controller)
        webview.start(gui="cocoa")  # WKWebView; returns when windows close
        return 1 if controller.task is not None \
            and controller.task.failed else 0
    finally:
        controller.cleanup()

if __name__ == "__main__":
    raise SystemExit(main())
