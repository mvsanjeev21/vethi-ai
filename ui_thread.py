"""One hidden tkinter root on one dedicated thread, shared by every window.

Windows cannot host several independent Tk interpreters in one process without
running into "image \"pyimageN\" doesn't exist" and similar cross-interpreter
errors, which is exactly what happened when the HUD, the overlay and the
humanoid view each created their own ``tk.Tk()`` on their own thread.

This module owns the single root:

* one daemon thread creates one hidden ``tk.Tk()`` and runs its mainloop;
* callers never touch Tk from their own thread - they queue work with
  :meth:`UiThread.post` or wait for a result with :meth:`UiThread.call`;
* the thread drains that queue every ``POLL_MS`` through ``root.after``;
* every window (HUD, overlay pill/glow, humanoid view, dialogs) is a
  ``tk.Toplevel(master=root)``, so all images and widgets live in one
  interpreter and PhotoImage references stay valid.

Headless machines (no tkinter) get a stub: ``available`` is False, ``post``
returns False and ``call`` returns None, so imports and tests still work.
"""

from __future__ import annotations

import logging
import queue
import sys
import threading
from typing import Any, Callable

try:
    import tkinter as tk
except Exception:  # pragma: no cover - headless builds
    tk = None  # type: ignore[assignment]

log = logging.getLogger("vethi.ui")

POLL_MS = 16
START_TIMEOUT = 4.0
CALL_TIMEOUT = 6.0
STOP_TIMEOUT = 3.0

_DPI_CONTEXT_PER_MONITOR_V2 = -4


def enable_dpi_awareness() -> bool:
    """Make the process DPI aware on Windows before the first window exists.

    A 96 DPI process gets its coordinates virtualised by Windows, which makes the
    overlay and the humanoid window blurry or mis-sized at 125%-150% scaling.
    Tries Per-Monitor V2 first, then system DPI awareness, then the legacy API.
    Returns True when an API accepted the call; always False off Windows.
    """
    if sys.platform != "win32":
        return False
    try:
        import ctypes
    except Exception:  # pragma: no cover - ctypes is always available
        return False

    attempts = (
        (
            "per-monitor-v2",
            lambda: ctypes.windll.user32.SetProcessDpiAwarenessContext(
                ctypes.c_void_p(_DPI_CONTEXT_PER_MONITOR_V2)
            ),
        ),
        ("system", lambda: ctypes.windll.shcore.SetProcessDpiAwareness(2)),
        ("legacy", lambda: ctypes.windll.user32.SetProcessDPIAware()),
    )
    for label, attempt in attempts:
        try:
            attempt()
        except Exception:
            continue
        log.info("DPI awareness enabled (%s).", label)
        return True
    log.debug("DPI awareness unavailable; continuing at the system scaling.")
    return False


class UiThread:
    """Single-root Tk dispatcher (see the module docstring)."""

    def __init__(self) -> None:
        self._queue: "queue.Queue[tuple[Callable[..., Any], tuple, dict]]" = queue.Queue()
        self._thread: threading.Thread | None = None
        self._root: Any = None
        self._stop = threading.Event()
        self._ready = threading.Event()
        self._lock = threading.Lock()
        self._failed = False
        self._closing = False
        self._tasks_run = 0

    # -- state --------------------------------------------------------------
    @property
    def available(self) -> bool:
        """True when tkinter can be imported at all."""
        return tk is not None

    @property
    def is_running(self) -> bool:
        thread = self._thread
        return bool(thread is not None and thread.is_alive())

    @property
    def root(self) -> Any:
        return self._root

    @property
    def tasks_run(self) -> int:
        return self._tasks_run

    def on_ui_thread(self) -> bool:
        return threading.current_thread() is self._thread

    # -- lifecycle ----------------------------------------------------------
    def start(self, timeout: float = START_TIMEOUT) -> bool:
        """Create the root on the UI thread (idempotent)."""
        if not self.available or self._failed or self._closing:
            return False
        with self._lock:
            if self.is_running:
                return self._root is not None
            self._stop.clear()
            self._ready.clear()
            self._thread = threading.Thread(target=self._run, name="vethi-ui", daemon=True)
            self._thread.start()
        self._ready.wait(timeout)
        return self._root is not None

    def stop(self, timeout: float = STOP_TIMEOUT) -> None:
        """Destroy the root and join the UI thread. No restart afterwards."""
        self._closing = True
        self._stop.set()
        thread = self._thread
        if thread is not None and thread.is_alive() and not self.on_ui_thread():
            self._queue.put((_noop, (), {}))
            thread.join(timeout=timeout)
            if thread.is_alive():
                log.warning("UI thread did not stop within %.1fs", timeout)
        self._thread = None
        self._root = None
        self._ready.clear()

    # -- work submission ----------------------------------------------------
    def post(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> bool:
        """Queue ``fn`` for the UI thread and return immediately."""
        if not self.available or self._failed or self._closing:
            return False
        if not self.is_running and not self.start():
            return False
        self._queue.put((fn, args, kwargs))
        return True

    def call(self, fn: Callable[..., Any], *args: Any, timeout: float = CALL_TIMEOUT, **kwargs: Any) -> Any:
        """Run ``fn`` on the UI thread and return its result (None on failure)."""
        if not self.available or self._failed:
            return None
        if self.on_ui_thread():
            try:
                return fn(*args, **kwargs)
            except Exception:
                log.warning("UI call failed", exc_info=True)
                return None

        done = threading.Event()
        box: dict[str, Any] = {}

        def _wrapper() -> None:
            try:
                box["value"] = fn(*args, **kwargs)
            except Exception as exc:  # pragma: no cover - defensive
                box["error"] = exc
            finally:
                done.set()

        if not self.post(_wrapper):
            return None
        if not done.wait(timeout):
            log.warning("UI call timed out after %.1fs", timeout)
            return None
        if "error" in box:
            log.warning("UI call failed: %s", box["error"])
            return None
        return box.get("value")

    # -- internals ----------------------------------------------------------
    def _run(self) -> None:  # pragma: no cover - needs a display
        enable_dpi_awareness()
        try:
            root = tk.Tk()
        except Exception as exc:
            log.warning("Tk root unavailable: %s", exc)
            self._failed = True
            self._ready.set()
            return
        try:
            root.withdraw()
        except Exception:
            pass
        try:
            root.title("Vethi AI")
        except Exception:
            pass
        self._root = root
        self._ready.set()
        try:
            root.after(0, self._drain)
            root.mainloop()
        except Exception as exc:
            log.warning("UI thread stopped: %s", exc)
        finally:
            self._root = None

    def _drain(self) -> None:  # pragma: no cover - needs a display
        self.execute_pending()
        if self._stop.is_set():
            self._quit()
            return
        root = self._root
        if root is None:
            return
        try:
            root.after(POLL_MS, self._drain)
        except Exception:
            pass

    def execute_pending(self, limit: int | None = None) -> int:
        """Run queued tasks in order; never raises. Returns how many ran."""
        count = 0
        while limit is None or count < limit:
            try:
                fn, args, kwargs = self._queue.get_nowait()
            except queue.Empty:
                break
            try:
                fn(*args, **kwargs)
            except Exception:
                log.debug("UI task failed", exc_info=True)
            count += 1
            self._tasks_run += 1
        return count

    def _quit(self) -> None:  # pragma: no cover - needs a display
        root = self._root
        self._root = None
        if root is None:
            return
        for action in ("quit", "destroy"):
            try:
                getattr(root, action)()
            except Exception:
                pass


def _noop() -> None:
    return None


# Process-wide instance: hud.py, overlay.py, humanoid_view.py and main.py share it.
ui_thread = UiThread()
