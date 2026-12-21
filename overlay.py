"""Lightweight always-on-top visual feedback for VETHI AI.

Three pieces of feedback, all click-through and independent of speech, so they
work the same in REPLY and SILENT mode:

* a compact status pill at the top-center with a pulsing waveform while
  listening, a brief "Done" on completion, then it fades away;
* a soft green glow around the screen edges while the agent is working;
* a short green sweep across the active window while it is scanning data.

The animation maths lives in OverlayAnimator: pure Python, no tkinter, unit
tested. The tkinter layer is a thin renderer around it. On non-Windows, or when
tkinter/color-key transparency is unavailable, the overlay degrades to a no-op
stub so tests and the agent keep working.
"""

from __future__ import annotations

import logging
import math
import os
import sys
import threading
import time
from dataclasses import dataclass

try:  # tkinter is missing in some headless builds
    import tkinter as tk
except Exception:  # pragma: no cover - depends on the machine
    tk = None

import config
import ui_thread as ui

logger = logging.getLogger("vethi.overlay")

LISTENING = "LISTENING"
WORKING = "WORKING"
SCANNING = "SCANNING"
DONE = "DONE"
IDLE = "IDLE"
OVERLAY_STATES: tuple[str, ...] = (LISTENING, WORKING, SCANNING, DONE, IDLE)

# Tray/HUD state -> overlay state. Kept here so it is testable without main.py.
TRAY_STATE_MAP: dict[str, str] = {
    "listening": LISTENING,
    "thinking": WORKING,
    "confirm": LISTENING,
    "paused": IDLE,
    "speaking": DONE,
    "followup": LISTENING,
}

GLOW_MAX_ALPHA = 0.55
FADE_IN_SECONDS = 0.18
FADE_OUT_SECONDS = 0.4
LISTENING_HOLD_SECONDS = 3.5
DONE_HOLD_SECONDS = 1.2
SWEEP_SECONDS = 0.85
SWEEP_GAP_SECONDS = 0.4
WAVEFORM_HZ = 1.5

ACCENT = "#22c55e"
ACCENT_BRIGHT = "#4ade80"
ACCENT_DIM = "#14532d"
PILL_BG = "#0b1220"
PILL_TEXT = "#e8f7ec"
TRANSPARENT_KEY = "#010203"

TICK_MS = 50
IDLE_TICK_MS = 150


def state_for_tray(tray_state: str) -> str:
    """Map a tray/HUD state name onto an overlay state."""
    return TRAY_STATE_MAP.get(str(tray_state or "").strip().lower(), IDLE)


def _approach(current: float, target: float, dt: float, tau: float) -> float:
    """Exponential approach, stable for any dt (used for all fades)."""
    if tau <= 0:
        return target
    step = min(1.0, max(0.0, dt) / tau)
    return current + (target - current) * step


@dataclass
class OverlayFrame:
    """One rendered frame. Values are 0..1 so the renderer stays dumb."""

    state: str = IDLE
    pill_visible: bool = False
    pill_alpha: float = 0.0
    pill_label: str = ""
    waveform_on: bool = False
    waveform_phase: float = 0.0
    glow_alpha: float = 0.0
    sweep_active: bool = False
    sweep_progress: float = 0.0
    idle: bool = True


class OverlayAnimator:
    """Time-driven state machine for the overlay. No tkinter, no threads."""

    def __init__(
        self,
        *,
        fade_in_seconds: float = FADE_IN_SECONDS,
        fade_out_seconds: float = FADE_OUT_SECONDS,
        listening_hold: float = LISTENING_HOLD_SECONDS,
        done_hold: float = DONE_HOLD_SECONDS,
        sweep_seconds: float = SWEEP_SECONDS,
        sweep_gap: float = SWEEP_GAP_SECONDS,
        waveform_hz: float = WAVEFORM_HZ,
        glow_peak: float = GLOW_MAX_ALPHA,
    ) -> None:
        self.fade_in_seconds = float(fade_in_seconds)
        self.fade_out_seconds = float(fade_out_seconds)
        self.listening_hold = float(listening_hold)
        self.done_hold = float(done_hold)
        self.sweep_seconds = max(0.05, float(sweep_seconds))
        self.sweep_gap = max(0.0, float(sweep_gap))
        self.waveform_hz = float(waveform_hz)
        self.glow_peak = float(glow_peak)

        self._now = 0.0
        self._state = IDLE
        self._state_since = 0.0
        self._sweep_started = 0.0
        self._label = ""
        self._pill_alpha = 0.0
        self._glow_alpha = 0.0

    @property
    def state(self) -> str:
        return self._state

    @property
    def now(self) -> float:
        return self._now

    def set_state(self, state: str, label: str = "") -> None:
        clean = str(state or IDLE).strip().upper()
        if clean not in OVERLAY_STATES:
            clean = IDLE
        if clean != self._state:
            self._state = clean
            self._state_since = self._now
            if clean == SCANNING:
                self._sweep_started = self._now
        if label:
            self._label = str(label)
        elif clean == DONE:
            self._label = "Done"
        elif clean == LISTENING:
            self._label = "Listening"

    def _fade(self, current: float, target: float, dt: float) -> float:
        """Snappy fade-in, gentler fade-out."""
        tau = self.fade_in_seconds if target > current else self.fade_out_seconds
        return _approach(current, target, dt, tau)

    def _pill_wanted(self, elapsed: float) -> bool:
        if self._state == LISTENING:
            return elapsed <= self.listening_hold
        if self._state == DONE:
            return elapsed <= self.done_hold
        return False

    def advance(self, dt: float) -> OverlayFrame:
        """Move the animation forward by dt seconds and return the new frame."""
        dt = max(0.0, min(float(dt), 0.25))  # clamp after a stall/suspend
        self._now += dt
        elapsed = self._now - self._state_since

        pill_target = 1.0 if self._pill_wanted(elapsed) else 0.0
        self._pill_alpha = self._fade(self._pill_alpha, pill_target, dt)

        glow_target = self.glow_peak if self._state in (WORKING, SCANNING) else 0.0
        self._glow_alpha = self._fade(self._glow_alpha, glow_target, dt)

        sweep_active = False
        sweep_progress = 0.0
        if self._state == SCANNING:
            cycle = self.sweep_seconds + self.sweep_gap
            offset = (self._now - self._sweep_started) % cycle
            if offset <= self.sweep_seconds:
                sweep_active = True
                sweep_progress = min(1.0, offset / self.sweep_seconds)

        waveform_on = self._state == LISTENING and pill_target > 0.5
        waveform_phase = (self._now * self.waveform_hz) % 1.0 if waveform_on else 0.0

        pill_visible = self._pill_alpha > 0.01
        glow_visible = self._glow_alpha > 0.01
        return OverlayFrame(
            state=self._state,
            pill_visible=pill_visible,
            pill_alpha=round(self._pill_alpha, 4),
            pill_label=self._label or self._state.title(),
            waveform_on=waveform_on,
            waveform_phase=round(waveform_phase, 4),
            glow_alpha=round(self._glow_alpha, 4),
            sweep_active=sweep_active,
            sweep_progress=round(sweep_progress, 4),
            idle=not (pill_visible or glow_visible or sweep_active),
        )


class VethiOverlay:
    """Thread-safe wrapper around the overlay windows.

    set_state() may be called from any thread; it only stores the target state.
    The windows are Toplevels on the shared root owned by ui_thread.py, and every
    Tk call happens on that one UI thread, so no Tk call ever crosses threads and
    no second Tk interpreter is created. close() destroys the windows and stops
    the animation loop.
    """

    def __init__(self) -> None:
        self.available = bool(
            tk is not None and ui.ui_thread.available and getattr(config, "OVERLAY_ENABLED", True)
        )
        self._lock = threading.Lock()
        self._state = IDLE
        self._label = ""
        self._stop = threading.Event()
        self._built = False
        self._glow: dict = {}
        self._pill: dict = {}
        self._screen: tuple[int, int] = (0, 0)
        self._animator = OverlayAnimator()
        self._applied = (IDLE, "")
        self._last_tick = time.monotonic()
        self._glow_supported = True
        self._shown_glow = False
        self._shown_pill = False

    # -- public API ---------------------------------------------------------
    @property
    def is_running(self) -> bool:
        return bool(self._built)

    def start(self) -> None:
        if not self.available:
            logger.info("Overlay disabled (tkinter or OVERLAY_ENABLED unavailable).")
            return
        if self._built:
            return
        self._stop.clear()
        self._last_tick = time.monotonic()
        ui.ui_thread.post(self._build)

    def set_state(self, state: str, label: str = "") -> None:
        clean = str(state or IDLE).strip().upper()
        if clean not in OVERLAY_STATES:
            clean = IDLE
        with self._lock:
            self._state = clean
            if label:
                self._label = str(label)

    def pending_state(self) -> tuple[str, str]:
        """Current target state, safe to call from any thread (used by tests)."""
        with self._lock:
            return self._state, self._label

    def close(self, timeout: float = 2.0) -> None:
        self._stop.set()
        if ui.ui_thread.available:
            ui.ui_thread.call(self._shutdown, timeout=min(timeout, 2.0))
        self._built = False
        self._glow = {}
        self._pill = {}
        self._shown_glow = False
        self._shown_pill = False

    # -- UI thread ----------------------------------------------------------
    def _build(self) -> None:
        """Create both overlay layers on the shared root. Runs on the UI thread."""
        if self._stop.is_set():
            return
        root = ui.ui_thread.root
        if root is None:
            self.available = False
            return
        try:
            width = root.winfo_screenwidth()
            height = root.winfo_screenheight()
            self._screen = (width, height)
            self._glow = self._make_glow_layer(root, width, height)
            self._pill = self._make_pill_layer(root, width)
            self._built = True
            self._schedule_tick()
        except Exception as exc:  # pragma: no cover - display dependent
            logger.warning("Overlay build failed: %s", exc)
            self.available = False

    def _make_window(self, root: tk.Tk, width: int, height: int, x: int, y: int) -> tk.Toplevel:
        window = tk.Toplevel(master=root)
        window.overrideredirect(True)
        window.geometry(f"{width}x{height}+{x}+{y}")
        try:
            window.attributes("-topmost", True)
        except Exception:
            pass
        try:
            window.attributes("-alpha", 0.0)
        except Exception:
            pass
        window.configure(bg=TRANSPARENT_KEY)
        window.withdraw()
        return window

    def _make_glow_layer(self, root: tk.Tk, width: int, height: int) -> dict:
        window = self._make_window(root, width, height, 0, 0)
        canvas = tk.Canvas(window, width=width, height=height, bg=TRANSPARENT_KEY, highlightthickness=0, bd=0)
        canvas.pack()
        self._glow_supported = self._enable_colour_key(window)
        for offset, colour in ((0, ACCENT), (3, ACCENT_BRIGHT), (6, ACCENT_DIM)):
            thickness = 3
            canvas.create_rectangle(0, offset, width, offset + thickness, fill=colour, outline="")
            canvas.create_rectangle(
                0, height - offset - thickness, width, height - offset, fill=colour, outline=""
            )
            canvas.create_rectangle(offset, 0, offset + thickness, height, fill=colour, outline="")
            canvas.create_rectangle(
                width - offset - thickness, 0, width, height, fill=colour, outline=""
            )
        sweep = {
            "core": canvas.create_rectangle(-400, 0, -100, 0, fill=ACCENT_BRIGHT, outline=""),
            "tail": canvas.create_rectangle(-400, 0, -100, 0, fill=ACCENT, outline=""),
        }
        self._apply_click_through(window)
        return {"window": window, "canvas": canvas, "sweep": sweep}

    def _make_pill_layer(self, root: tk.Tk, screen_width: int) -> dict:
        width, height = 250, 54
        x = max(0, (screen_width - width) // 2)
        window = self._make_window(root, width, height, x, 16)
        canvas = tk.Canvas(window, width=width, height=height, bg=TRANSPARENT_KEY, highlightthickness=0, bd=0)
        canvas.pack()
        colour_key = self._enable_colour_key(window)
        if not colour_key:
            # Without a colour key the window would show an opaque #010203 block;
            # paint the whole window as the pill so the fallback still looks right.
            try:
                window.configure(bg=PILL_BG)
                canvas.configure(bg=PILL_BG)
            except Exception:  # pragma: no cover - display dependent
                logger.debug("Could not restyle the pill window.")
            logger.info("Pill colour-key unavailable; using an opaque pill card.")
        canvas.create_rectangle(2, 2, width - 2, height - 2, fill=PILL_BG, outline=ACCENT, width=1)
        dot = canvas.create_oval(16, 23, 26, 33, fill=ACCENT, outline="")
        label = canvas.create_text(
            36, height // 2, text="Listening", anchor="w", fill=PILL_TEXT, font=("Segoe UI", 10, "bold")
        )
        bars = [
            canvas.create_rectangle(0, 0, 0, 0, fill=ACCENT_BRIGHT, outline="")
            for _ in range(5)
        ]
        self._apply_click_through(window)
        return {
            "window": window,
            "canvas": canvas,
            "dot": dot,
            "label": label,
            "bars": bars,
            "size": (width, height),
            "colour_key": colour_key,
        }

    def _schedule_tick(self, delay: int = TICK_MS) -> None:
        window = self._pill.get("window") if self._pill else None
        if window is None:
            return
        try:
            window.after(delay, self._tick)
        except Exception:
            pass

    def _tick(self) -> None:
        if self._stop.is_set():
            self._shutdown()
            return
        glow, pill = self._glow, self._pill
        width, height = self._screen

        now = time.monotonic()
        dt = now - self._last_tick
        self._last_tick = now

        state, label = self.pending_state()
        if (state, label) != self._applied:
            self._animator.set_state(state, label)
            self._applied = (state, label)

        frame = self._animator.advance(dt)
        try:
            self._render(frame, glow, pill, width, height)
        except Exception as exc:  # pragma: no cover - display dependent
            logger.debug("Overlay render failed: %s", exc)

        self._schedule_tick(IDLE_TICK_MS if frame.idle else TICK_MS)

    def _render(self, frame: OverlayFrame, glow: dict, pill: dict, width: int, height: int) -> None:
        glow_window = glow["window"]
        glow_visible = frame.glow_alpha > 0.01 and self._glow_supported
        if glow_visible != self._shown_glow:
            if glow_visible:
                glow_window.deiconify()
            else:
                glow_window.withdraw()
            self._shown_glow = glow_visible
        if glow_visible:
            try:
                glow_window.attributes("-alpha", max(0.05, min(1.0, frame.glow_alpha)))
            except Exception:
                pass
            self._render_sweep(glow, frame, width, height)

        pill_window = pill["window"]
        pill_visible = frame.pill_alpha > 0.01
        if pill_visible != self._shown_pill:
            if pill_visible:
                pill_window.deiconify()
            else:
                pill_window.withdraw()
            self._shown_pill = pill_visible
        if pill_visible:
            try:
                pill_window.attributes("-alpha", max(0.05, min(1.0, frame.pill_alpha)))
            except Exception:
                pass
            self._render_pill(pill, frame)

    def _render_sweep(self, glow: dict, frame: OverlayFrame, width: int, height: int) -> None:
        canvas: tk.Canvas = glow["canvas"]
        sweep = glow["sweep"]
        if not frame.sweep_active:
            canvas.itemconfigure(sweep["core"], state="hidden")
            canvas.itemconfigure(sweep["tail"], state="hidden")
            return

        left, top, right, bottom = self._active_region(width, height)
        span = max(1, right - left)
        bar_width = max(60, min(240, span // 6))
        x = left + int(span * frame.sweep_progress)
        y0 = top + max(0, (bottom - top) // 2 - 26)
        y1 = y0 + 52
        canvas.itemconfigure(sweep["core"], state="normal")
        canvas.coords(sweep["core"], x, y0 + 12, min(x + bar_width, right), y1 - 12)
        canvas.itemconfigure(sweep["tail"], state="normal")
        canvas.coords(sweep["tail"], x, y0, min(x + bar_width, right), y1)

    def _render_pill(self, pill: dict, frame: OverlayFrame) -> None:
        canvas: tk.Canvas = pill["canvas"]
        canvas.itemconfigure(pill["dot"], fill=ACCENT_BRIGHT if frame.state == DONE else ACCENT)
        canvas.itemconfigure(pill["label"], text=frame.pill_label[:28])
        bars = pill["bars"]
        base_x = 178
        gap = 12
        for index, bar in enumerate(bars):
            if frame.waveform_on:
                phase = frame.waveform_phase * 6.28318 + index * 0.9
                amplitude = 5 + 9 * abs(math.sin(phase))
            else:
                amplitude = 4
            x = base_x + index * gap
            canvas.coords(bar, x, 27 - amplitude, x + 5, 27 + amplitude)

    # -- helpers ------------------------------------------------------------
    def _enable_colour_key(self, window: tk.Toplevel) -> bool:
        """Make the window background fully transparent (Windows only)."""
        if sys.platform != "win32":
            return False
        try:
            window.attributes("-transparentcolor", TRANSPARENT_KEY)
            return str(window.attributes("-transparentcolor")).lower() == TRANSPARENT_KEY.lower()
        except Exception:
            logger.debug("Colour-key transparency unavailable; glow disabled.")
            return False

    def _apply_click_through(self, window: tk.Toplevel) -> None:
        """WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOPMOST so clicks pass through."""
        if sys.platform != "win32":
            return
        try:
            import ctypes

            user32 = ctypes.windll.user32
            gwl_exstyle = -20
            layered, transparent, topmost, toolwindow, noactivate = 0x80000, 0x20, 0x8, 0x80, 0x8000000

            handles = {window.winfo_id()}
            parent = user32.GetParent(window.winfo_id())
            if parent:
                handles.add(parent)
            for handle in handles:
                style = user32.GetWindowLongW(handle, gwl_exstyle)
                user32.SetWindowLongW(
                    handle, gwl_exstyle, style | layered | transparent | topmost | toolwindow | noactivate
                )
                user32.SetWindowPos(handle, -1, 0, 0, 0, 0, 0x0002 | 0x0001 | 0x0010)
        except Exception as exc:  # pragma: no cover - Windows only
            logger.debug("Click-through setup failed: %s", exc)

    def _active_region(self, width: int, height: int) -> tuple[int, int, int, int]:
        """Foreground window rect on Windows, else a sensible screen band."""
        rect = _foreground_window_rect()
        if rect is None:
            margin = max(40, width // 12)
            return margin, 0, max(margin + 1, width - margin), height
        left, top, right, bottom = rect
        left = max(0, left)
        top = max(0, top)
        right = min(width, right)
        bottom = min(height, bottom)
        if right - left < 120 or bottom - top < 80:
            margin = max(40, width // 12)
            return margin, 0, max(margin + 1, width - margin), height
        return left, top, right, bottom

    def _shutdown(self) -> None:
        for layer in (self._glow, self._pill):
            window = layer.get("window") if layer else None
            if window is not None:
                try:
                    window.destroy()
                except Exception:
                    pass
        self._glow = {}
        self._pill = {}
        self._built = False


def _foreground_window_rect() -> tuple[int, int, int, int] | None:
    """Rect of the focused window, ignoring our own overlay windows."""
    if sys.platform != "win32":
        return None
    try:
        import ctypes

        class RECT(ctypes.Structure):
            _fields_ = [
                ("left", ctypes.c_long),
                ("top", ctypes.c_long),
                ("right", ctypes.c_long),
                ("bottom", ctypes.c_long),
            ]

        user32 = ctypes.windll.user32
        hwnd = user32.GetForegroundWindow()
        if not hwnd:
            return None
        pid = ctypes.c_ulong(0)
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        if pid.value == os.getpid():
            return None
        rect = RECT()
        if not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
            return None
        return int(rect.left), int(rect.top), int(rect.right), int(rect.bottom)
    except Exception:
        return None
