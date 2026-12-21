"""Immersive "humanoid view" for VETHI AI: a CPU-only neon avatar window.

Opened only on command ("open humanoid" / "humanoid mode" / tray item) and closed
only on command ("close humanoid" / "normal view"), Escape, or the tray toggle.
It never closes itself.

Everything is tkinter Canvas + Pillow. No OpenGL, no shaders, no video files:

* a Pillow background (midnight-navy -> black vertical gradient, cobalt radial
  glow, violet outer bloom, vignette) rendered once per size;
* an ~11 s startup morph (plasma orb -> implode -> white core -> two-arm galaxy
  -> dotted wireframe bust -> sternum shockwave -> neon line-art bust);
* a persistent faceless bust (blank oval face, parallel neon hair strands,
  collarbones, chest V-seams) that breathes, shimmers and pulses with VETHI's
  states, with an occasional forked lightning arc on the left;
* a faint background HUD (clock, telemetry lines, margin micro-labels).

The timeline is pure Python (HumanoidTimeline) so it is unit tested without a
display. On non-Windows or without tkinter the view degrades to a no-op stub.

The window is a ``tk.Toplevel`` on the shared root owned by ui_thread.py, so the
process keeps exactly one Tk interpreter no matter how many views are open.
"""

from __future__ import annotations

import logging
import math
import random
import threading
import time
from dataclasses import dataclass

import ui_thread as ui

try:  # tkinter can be missing in headless builds
    import tkinter as tk
except Exception:  # pragma: no cover - depends on the machine
    tk = None

try:  # Pillow core works headless; ImageTk needs a display toolkit
    from PIL import Image
except Exception:  # pragma: no cover - depends on the machine
    Image = None  # type: ignore[assignment]

try:
    from PIL import ImageTk
except Exception:  # pragma: no cover - depends on the machine
    ImageTk = None  # type: ignore[assignment]

logger = logging.getLogger("vethi.humanoid")

# ---------------------------------------------------------------- palette ---
BG_TOP = (2, 4, 16)
BG_BOTTOM = (4, 8, 28)
COBALT = (37, 99, 235)
COBALT_DEEP = (17, 45, 120)
CYAN = (34, 211, 238)
CYAN_SOFT = (103, 232, 249)
VIOLET = (99, 102, 241)
WHITE = (255, 255, 255)
INK = "#020410"

HAIR_RAMP = ("#1e3a8a", "#2563eb", "#3b82f6", "#22d3ee", "#67e8f9")
RIM_RAMP = ("#155e75", "#0e7490", "#0891b2", "#22d3ee", "#a5f3fc")

# ------------------------------------------------------------------ states ---
LISTENING = "LISTENING"
WORKING = "WORKING"
SPEAKING = "SPEAKING"
IDLE = "IDLE"
HUMANOID_STATES: tuple[str, ...] = (LISTENING, WORKING, SPEAKING, IDLE)

TRAY_STATE_MAP: dict[str, str] = {
    "listening": LISTENING,
    "followup": LISTENING,
    "confirm": LISTENING,
    "thinking": WORKING,
    "speaking": SPEAKING,
    "paused": IDLE,
}

# amplitude / frequency of the reactive pulse per state
STATE_PULSE: dict[str, tuple[float, float]] = {
    LISTENING: (0.55, 0.45),
    WORKING: (0.95, 1.15),
    SPEAKING: (0.75, 0.85),
    IDLE: (0.25, 0.22),
}

PHASES: tuple[tuple[str, float], ...] = (
    ("orb", 2.2),
    ("implode", 1.4),
    ("core", 0.8),
    ("galaxy", 2.0),
    ("wireframe", 2.0),
    ("shockwave", 1.0),
    ("figure", 1.6),
)
MORPH_SECONDS = round(sum(duration for _, duration in PHASES), 3)  # 11.0

TICK_MS = 40
CLOCK_MS = 500


def state_for_tray(tray_state: str) -> str:
    """Map a tray/HUD state onto a humanoid view state."""
    return TRAY_STATE_MAP.get(str(tray_state or "").strip().lower(), IDLE)


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * _clamp(t)


def _rgb(color: tuple[int, int, int]) -> str:
    return "#%02x%02x%02x" % color


def _mix(a: tuple[int, int, int], b: tuple[int, int, int], t: float) -> str:
    t = _clamp(t)
    return _rgb((int(_lerp(a[0], b[0], t)), int(_lerp(a[1], b[1], t)), int(_lerp(a[2], b[2], t))))


@dataclass
class HumanoidFrame:
    """One animation frame, all values ready for the renderer."""

    phase: str = "orb"
    phase_progress: float = 0.0
    morph_progress: float = 0.0
    morph_done: bool = False
    figure_alpha: float = 0.0
    breath: float = 0.0
    pulse: float = 0.0
    lightning: float = 0.0
    lightning_seed: int = 0


class HumanoidTimeline:
    """Pure-python timing for the morph and the persistent animations."""

    def __init__(self, seed: int = 20240117) -> None:
        self._now = 0.0
        self._state = IDLE
        self._rng = random.Random(seed)
        self._lightning_at = self._rng.uniform(3.5, 6.0)
        self._lightning_start = -1.0
        self._lightning_seed = 0

    @property
    def now(self) -> float:
        return self._now

    @property
    def state(self) -> str:
        return self._state

    def set_state(self, state: str) -> None:
        clean = str(state or IDLE).strip().upper()
        if clean in HUMANOID_STATES:
            self._state = clean

    def _phase_at(self, moment: float) -> tuple[str, float, float]:
        cursor = 0.0
        for name, duration in PHASES:
            if moment < cursor + duration or (name, duration) == PHASES[-1]:
                progress = _clamp((moment - cursor) / duration)
                return name, progress, _clamp(moment / MORPH_SECONDS)
            cursor += duration
        return PHASES[-1][0], 1.0, 1.0

    def advance(self, dt: float) -> HumanoidFrame:
        dt = max(0.0, min(float(dt), 0.2))
        self._now += dt
        phase, progress, overall = self._phase_at(self._now)
        morph_done = self._now >= MORPH_SECONDS

        if phase == "figure":
            figure_alpha = _clamp(progress)
        else:
            figure_alpha = 1.0 if morph_done else 0.0

        amplitude, hz = STATE_PULSE.get(self._state, STATE_PULSE[IDLE])
        pulse = amplitude * (0.5 + 0.5 * math.sin(2 * math.pi * hz * self._now))
        breath = math.sin(2 * math.pi * 0.22 * self._now)

        lightning = 0.0
        if self._now >= self._lightning_at:
            if self._lightning_start < 0:
                self._lightning_start = self._now
                self._lightning_seed = self._rng.randrange(1, 1 << 30)
            age = self._now - self._lightning_start
            if age <= 0.28:
                lightning = 1.0 - age / 0.28
            else:
                self._lightning_start = -1.0
                self._lightning_at = self._now + self._rng.uniform(4.5, 9.5)

        return HumanoidFrame(
            phase=phase,
            phase_progress=round(progress, 4),
            morph_progress=round(overall, 4),
            morph_done=morph_done,
            figure_alpha=round(figure_alpha, 4),
            breath=round(breath, 4),
            pulse=round(pulse, 4),
            lightning=round(lightning, 4),
            lightning_seed=self._lightning_seed,
        )


def _background_image(width: int, height: int):
    """Midnight gradient + cobalt radial glow + violet bloom + vignette."""
    if Image is None:  # pragma: no cover - Pillow always present in practice
        return None
    try:
        import numpy as np
    except Exception:  # pragma: no cover - numpy is a hard dependency
        return Image.new("RGB", (width, height), BG_TOP)

    height = max(2, height)
    width = max(2, width)
    yy, xx = np.mgrid[0:height, 0:width]
    x = xx / (width - 1)
    y = yy / (height - 1)

    image = np.zeros((height, width, 3), dtype=float)
    for channel in range(3):
        image[..., channel] = BG_TOP[channel] + (BG_BOTTOM[channel] - BG_TOP[channel]) * y

    aspect = width / height
    distance = np.sqrt(((x - 0.5) * aspect) ** 2 + (y - 0.42) ** 2) / 0.52
    glow = np.clip(1.0 - distance, 0.0, 1.0) ** 2.2
    for channel in range(3):
        image[..., channel] += (COBALT_DEEP[channel] - image[..., channel]) * glow * 0.9

    bloom = np.clip(1.0 - np.abs(distance - 0.88) / 0.5, 0.0, 1.0) ** 2
    for channel in range(3):
        image[..., channel] += (VIOLET[channel] * 0.42 - image[..., channel]) * bloom * 0.45

    vignette = np.clip(1.18 - 0.62 * np.sqrt((x - 0.5) ** 2 + (y - 0.5) ** 2) / 0.72, 0.32, 1.0)
    image *= vignette[..., None]

    return Image.fromarray(np.clip(image, 0, 255).astype("uint8"), "RGB")


class HumanoidView:
    """Thread-safe owner of the humanoid window.

    open()/close()/toggle()/set_state() may be called from any thread. All
    drawing happens on the shared UI thread; close() destroys the window there
    and the shared root stays alive for the HUD and overlay.
    """

    @property
    def available(self) -> bool:
        """Computed per call so a late UI thread (or a test stub) is picked up."""
        return bool(
            tk is not None and Image is not None and ImageTk is not None and ui.ui_thread.available
        )

    def __init__(self, on_close=None) -> None:
        self._lock = threading.Lock()
        self._state = IDLE
        self._stop = threading.Event()
        self._window: "tk.Toplevel | None" = None
        self._open = False
        self._on_close = on_close
        self._timeline = HumanoidTimeline()
        self._last_tick = time.monotonic()
        self._morph_phase = ""
        self._morph_items: list[dict] = []
        self._figure_items: list[dict] = []
        self._figure_shown = False
        self._figure_dy = 0
        self._rim_step = -1
        self._lightning_item = None
        self._fullscreen = True
        self._clock_text = ""
        self._clock_at = 0.0
        self._canvas: "tk.Canvas | None" = None
        self._bg_photo = None
        self._width = 0
        self._height = 0
        self._applied_state = IDLE

    # -- public API ---------------------------------------------------------
    @property
    def is_open(self) -> bool:
        return bool(self._open and self._window is not None)

    def open(self) -> bool:
        if not self.available:
            logger.info("Humanoid view unavailable (tkinter or Pillow missing).")
            return False
        if self.is_open:
            return True
        self._stop.clear()
        self._timeline = HumanoidTimeline()
        self._last_tick = time.monotonic()
        if not ui.ui_thread.post(self._build_window):
            return False
        self._open = True
        return True

    def close(self, timeout: float = 2.5) -> None:
        self._stop.set()
        if ui.ui_thread.available:
            ui.ui_thread.call(self._destroy_window, timeout=min(timeout, 2.0))
        self._open = False
        self._window = None

    def toggle(self) -> bool:
        if self.is_open:
            self.close()
            return False
        return self.open()

    def set_state(self, state: str) -> None:
        with self._lock:
            self._state = state

    def pending_state(self) -> str:
        with self._lock:
            return self._state

    # -- tkinter thread -----------------------------------------------------
    def _build_window(self) -> None:
        """Create the humanoid window on the shared root. Runs on the UI thread."""
        if self._stop.is_set():
            return
        root = ui.ui_thread.root
        if root is None:
            return
        try:
            window = tk.Toplevel(master=root)
            self._window = window
            window.overrideredirect(True)
            window.configure(bg=INK)
            try:
                window.attributes("-topmost", True)
            except Exception:
                pass
            self._apply_fullscreen(window, True)
            canvas = tk.Canvas(window, highlightthickness=0, bd=0, bg=INK)
            canvas.pack(fill="both", expand=True)
            self._canvas = canvas
            window.bind("<Escape>", lambda _e: self._request_close())
            window.bind("<F11>", lambda _e: self._toggle_fullscreen())
            window.bind("<Double-Button-1>", lambda _e: self._toggle_fullscreen())
            # A Toplevel starts hidden only if withdrawn; show it explicitly so
            # the view is actually visible once built.
            window.deiconify()
            try:
                window.focus_force()
            except Exception:
                pass
            self._build_background(window, canvas)
            self._build_hud(canvas)
            self._schedule_tick()
        except Exception as exc:  # pragma: no cover - display dependent
            logger.warning("Humanoid view failed: %s", exc)
            self._destroy_window()

    def _apply_fullscreen(self, window: "tk.Toplevel", fullscreen: bool) -> None:
        screen_w = window.winfo_screenwidth()
        screen_h = window.winfo_screenheight()
        if fullscreen:
            width, height, x, y = screen_w, screen_h, 0, 0
        else:
            width = min(screen_w - 120, max(900, int(screen_w * 0.72)))
            height = min(screen_h - 120, max(600, int(screen_h * 0.72)))
            x = (screen_w - width) // 2
            y = (screen_h - height) // 2
        window.geometry(f"{width}x{height}+{x}+{y}")
        self._width, self._height = width, height
        self._fullscreen = fullscreen

    def _toggle_fullscreen(self) -> None:
        window = self._window
        canvas = self._canvas
        if window is None or canvas is None:
            return
        try:
            self._apply_fullscreen(window, not self._fullscreen)
            self._build_background(window, canvas)
            self._rebuild_figure()
        except Exception:
            logger.debug("Fullscreen toggle failed", exc_info=True)

    def _request_close(self) -> None:
        """Escape pressed in the window: close it and tell the owner."""
        self._stop.set()
        self._destroy_window()
        self._notify_closed()

    def _destroy_window(self) -> None:
        window = self._window
        self._window = None
        self._canvas = None
        self._open = False
        self._morph_items = []
        self._figure_items = []
        self._morph_phase = ""
        self._figure_shown = False
        self._lightning_item = None
        self._bg_photo = None
        if window is not None:
            try:
                window.destroy()
            except Exception:
                pass

    def _notify_closed(self) -> None:
        callback = self._on_close
        if callback is None:
            return
        try:
            callback()
        except Exception:
            logger.debug("Humanoid on_close callback failed", exc_info=True)

    def _schedule_tick(self) -> None:
        window = self._window
        if window is None:
            return
        try:
            window.after(TICK_MS, self._tick)
        except Exception:
            pass

    # -- background and HUD -------------------------------------------------
    def _build_background(self, root: "tk.Tk", canvas: "tk.Canvas") -> None:
        width = max(2, canvas.winfo_width() if canvas.winfo_width() > 1 else self._width)
        height = max(2, canvas.winfo_height() if canvas.winfo_height() > 1 else self._height)
        self._width, self._height = width, height
        image = _background_image(width, height)
        if image is None:
            canvas.configure(bg=INK)
            return
        try:
            photo = ImageTk.PhotoImage(image, master=self._window)
        except Exception:  # pragma: no cover - display dependent
            return
        self._bg_photo = photo
        canvas.delete("bg")
        canvas.create_image(0, 0, image=photo, anchor="nw", tags="bg")
        canvas.tag_lower("bg")

    def _build_hud(self, canvas: "tk.Canvas") -> None:
        width, height = self._width, self._height
        canvas.delete("hud")
        margin = max(18, width // 70)
        canvas.create_text(
            margin, margin + 6, text="00:00:00", anchor="nw", fill=_mix(CYAN, (0, 0, 0), 0.25),
            font=("Consolas", 13, "bold"), tags=("hud", "clock"),
        )
        canvas.create_text(
            margin, margin + 30, text="VETHI AI // NEURAL VIEW", anchor="nw",
            fill=_mix(COBALT, (0, 0, 0), 0.15), font=("Consolas", 8), tags=("hud", "label"),
        )
        canvas.create_line(
            margin, margin + 46, margin + width * 0.14, margin + 46,
            fill=_mix(COBALT_DEEP, (0, 0, 0), 0.1), width=1, tags="hud",
        )
        for index in range(3):
            y = margin + 54 + index * 9
            length = width * (0.10 - index * 0.022)
            canvas.create_line(
                margin, y, margin + length, y,
                fill=_mix(COBALT_DEEP, (0, 0, 0), 0.35), width=1, tags="hud",
            )
        canvas.create_line(
            margin, margin + 16, width - margin, margin + 16,
            fill=_mix(COBALT_DEEP, (0, 0, 0), 0.55), width=1, tags="hud",
        )
        canvas.create_text(
            width - margin, margin + 6, text="LINK  ACTIVE", anchor="ne",
            fill=_mix(CYAN, (0, 0, 0), 0.35), font=("Consolas", 8), tags=("hud", "status"),
        )
        canvas.create_text(
            width - margin, height - margin, text="ESC CLOSE   F11 WINDOW", anchor="se",
            fill=_mix(COBALT_DEEP, (0, 0, 0), 0.3), font=("Consolas", 8), tags="hud",
        )
        canvas.create_text(
            margin, height - margin, text="SYS 0.02 // IDLE", anchor="sw",
            fill=_mix(COBALT_DEEP, (0, 0, 0), 0.35), font=("Consolas", 8), tags=("hud", "telemetry"),
        )

    def _update_clock(self, canvas: "tk.Canvas") -> None:
        now = time.monotonic()
        if now - self._clock_at < 0.4:
            return
        self._clock_at = now
        text = time.strftime("%H:%M:%S")
        if text != self._clock_text:
            self._clock_text = text
            try:
                canvas.itemconfigure("clock", text=text)
            except Exception:
                pass

    # -- frame loop ---------------------------------------------------------
    def _tick(self) -> None:
        window = self._window
        canvas = self._canvas
        if window is None or canvas is None:
            return
        if self._stop.is_set():
            self._destroy_window()
            return
        now = time.monotonic()
        dt = now - self._last_tick
        self._last_tick = now

        state = self.pending_state()
        if state != self._applied_state:
            self._timeline.set_state(state)
            self._applied_state = state
            try:
                canvas.itemconfigure("status", text=f"LINK  {state}")
            except Exception:
                pass

        frame = self._timeline.advance(dt)
        try:
            self._render(canvas, frame)
            self._update_clock(canvas)
        except Exception:  # pragma: no cover - display dependent
            logger.debug("Humanoid render failed", exc_info=True)

        self._schedule_tick()

    def _render(self, canvas: "tk.Canvas", frame: HumanoidFrame) -> None:
        if not frame.morph_done:
            self._draw_morph(canvas, frame)
            if frame.phase == "figure":
                self._ensure_figure(canvas)
                self._fade_figure(canvas, frame.figure_alpha)
            return

        if not self._figure_shown:
            self._ensure_figure(canvas)
            self._fade_figure(canvas, 1.0)
        self._clear_morph(canvas)
        self._animate_figure(canvas, frame)
        self._animate_lightning(canvas, frame)

    # -- morph phases -------------------------------------------------------
    def _clear_morph(self, canvas: "tk.Canvas") -> None:
        for entry in self._morph_items:
            try:
                canvas.delete(entry["id"])
            except Exception:
                pass
        self._morph_items = []
        self._morph_phase = ""

    def _draw_morph(self, canvas: "tk.Canvas", frame: HumanoidFrame) -> None:
        if frame.phase == "figure":
            return  # the persistent figure is built and faded by _ensure_figure
        if frame.phase != self._morph_phase:
            self._clear_morph(canvas)
            self._morph_phase = frame.phase
            builder = getattr(self, f"_build_{frame.phase}", None)
            if builder is not None:
                builder(canvas)
        updater = getattr(self, f"_update_{frame.phase}", None)
        if updater is not None:
            updater(canvas, frame.phase_progress)

    def _orb_center(self) -> tuple[float, float]:
        return self._width / 2, self._height * 0.42

    def _build_orb(self, canvas: "tk.Canvas") -> None:
        cx, cy = self._orb_center()
        radius = min(self._width, self._height) * 0.20
        items = []
        for index, scale in enumerate((0.55, 0.76, 0.97)):
            items.append(
                {
                    "id": canvas.create_arc(
                        cx - radius * scale, cy - radius * scale, cx + radius * scale, cy + radius * scale,
                        start=0, extent=300, style="arc", outline=_rgb(COBALT), width=2 - index * 0.4,
                        dash=(5, 9),
                    ),
                    "kind": "ring",
                    "scale": scale,
                }
            )
        for index in range(6):
            items.append(
                {
                    "id": canvas.create_arc(
                        cx - radius * 0.9, cy - radius * 0.9, cx + radius * 0.9, cy + radius * 0.9,
                        start=0, extent=40, style="arc", outline=_rgb(CYAN), width=2,
                    ),
                    "kind": "swirl",
                    "phase": index * 60,
                }
            )
        self._morph_items = items

    def _update_orb(self, canvas: "tk.Canvas", progress: float) -> None:
        cx, cy = self._orb_center()
        radius = min(self._width, self._height) * 0.20 * (0.9 + 0.1 * math.sin(progress * math.pi * 2))
        fade = min(1.0, progress * 4.0) * (1.0 - max(0.0, progress - 0.85) / 0.15)
        for entry in self._morph_items:
            if entry["kind"] == "ring":
                wobble = 0.94 + 0.06 * math.sin(progress * math.pi * 3 + entry["scale"] * 4)
                scale = entry["scale"] * wobble
                canvas.coords(
                    entry["id"], cx - radius * scale, cy - radius * scale, cx + radius * scale, cy + radius * scale
                )
                canvas.itemconfigure(entry["id"], outline=_mix(COBALT_DEEP, CYAN, fade * 0.8))
            else:
                start = (entry["phase"] + progress * 360 * 1.6) % 360
                canvas.itemconfigure(entry["id"], start=start, outline=_mix(COBALT, CYAN_SOFT, fade))

    def _build_implode(self, canvas: "tk.Canvas") -> None:
        cx, cy = self._orb_center()
        radius = min(self._width, self._height) * 0.20
        items = []
        for index in range(10):
            angle = index * 36
            items.append(
                {
                    "id": canvas.create_arc(
                        cx - radius, cy - radius, cx + radius, cy + radius,
                        start=angle, extent=16, style="arc", outline=_rgb(COBALT), width=2,
                    ),
                    "kind": "wisp",
                    "angle": angle,
                }
            )
        items.append(
            {
                "id": canvas.create_oval(cx - 6, cy - 6, cx + 6, cy + 6, fill=_rgb(WHITE), outline=""),
                "kind": "core",
            }
        )
        self._morph_items = items

    def _update_implode(self, canvas: "tk.Canvas", progress: float) -> None:
        cx, cy = self._orb_center()
        radius = min(self._width, self._height) * 0.20 * (1.0 - progress * 0.82)
        for entry in self._morph_items:
            if entry["kind"] == "wisp":
                start = (entry["angle"] + progress * 540) % 360
                canvas.coords(
                    entry["id"], cx - radius, cy - radius, cx + radius, cy + radius
                )
                canvas.itemconfigure(
                    entry["id"], start=start, outline=_mix(COBALT, CYAN_SOFT, progress)
                )
            else:
                size = 4 + 22 * progress
                canvas.coords(entry["id"], cx - size, cy - size, cx + size, cy + size)

    def _build_core(self, canvas: "tk.Canvas") -> None:
        cx, cy = self._orb_center()
        items = []
        for index in range(5):
            items.append(
                {
                    "id": canvas.create_oval(cx, cy, cx, cy, fill=_rgb(WHITE), outline=""),
                    "kind": "halo",
                    "step": index,
                }
            )
        items.append(
            {
                "id": canvas.create_line(cx, cy, cx, cy, fill=_rgb(WHITE), width=2),
                "kind": "flare_h",
            }
        )
        items.append(
            {
                "id": canvas.create_line(cx, cy, cx, cy, fill=_rgb(WHITE), width=2),
                "kind": "flare_v",
            }
        )
        self._morph_items = items

    def _update_core(self, canvas: "tk.Canvas", progress: float) -> None:
        cx, cy = self._orb_center()
        base = min(self._width, self._height) * 0.02
        swell = math.sin(progress * math.pi)
        for entry in self._morph_items:
            if entry["kind"] == "halo":
                size = base * (1 + entry["step"] * 1.9) * (0.6 + 1.6 * swell)
                canvas.coords(entry["id"], cx - size, cy - size, cx + size, cy + size)
                canvas.itemconfigure(
                    entry["id"], fill=_mix(CYAN_SOFT, WHITE, 1.0 - entry["step"] * 0.18)
                )
            elif entry["kind"] == "flare_h":
                span = base * 14 * swell
                canvas.coords(entry["id"], cx - span, cy, cx + span, cy)
            else:
                span = base * 9 * swell
                canvas.coords(entry["id"], cx, cy - span, cx, cy + span)

    def _build_galaxy(self, canvas: "tk.Canvas") -> None:
        items = []
        for arm in range(2):
            items.append(
                {
                    "id": canvas.create_line(0, 0, 0, 0, fill=_rgb(COBALT), width=2, smooth=True),
                    "kind": "arm",
                    "arm": arm,
                }
            )
        for index in range(24):
            items.append(
                {
                    "id": canvas.create_oval(0, 0, 0, 0, fill=_rgb(CYAN), outline=""),
                    "kind": "star",
                    "index": index,
                }
            )
        self._morph_items = items

    def _update_galaxy(self, canvas: "tk.Canvas", progress: float) -> None:
        cx, cy = self._orb_center()
        span = min(self._width, self._height) * 0.30
        spin = progress * math.pi * 1.8
        fade = min(1.0, progress * 3.0) * (1.0 - max(0.0, progress - 0.85) / 0.15)
        for entry in self._morph_items:
            if entry["kind"] == "arm":
                offset = entry["arm"] * math.pi
                points: list[float] = []
                for step in range(36):
                    t = step / 35
                    angle = offset + spin + t * 3.4
                    radius = span * (0.06 + 0.94 * t)
                    points.extend((cx + math.cos(angle) * radius, cy + math.sin(angle) * radius * 0.72))
                canvas.coords(entry["id"], *points)
                canvas.itemconfigure(entry["id"], fill=_mix(COBALT_DEEP, CYAN_SOFT, fade * 0.9))
            else:
                t = (entry["index"] % 12) / 11
                offset = (entry["index"] // 12) * math.pi
                angle = offset + spin + t * 3.4
                radius = span * (0.06 + 0.94 * t)
                x = cx + math.cos(angle) * radius
                y = cy + math.sin(angle) * radius * 0.72
                size = 1.2 + 1.8 * (1 - t)
                canvas.coords(entry["id"], x - size, y - size, x + size, y + size)
                canvas.itemconfigure(entry["id"], fill=_mix(COBALT, WHITE, fade))

    def _figure_geometry(self) -> dict:
        width, height = self._width, self._height
        fh = height * 0.78
        cx = width / 2
        head_cy = height * 0.30
        head_rx = fh * 0.082
        head_ry = fh * 0.108
        chin = head_cy + head_ry
        neck_bottom = chin + fh * 0.052
        shoulder_y = neck_bottom + fh * 0.028
        shoulder_half = fh * 0.205
        sternum_y = shoulder_y + fh * 0.135
        return {
            "cx": cx,
            "fh": fh,
            "head_cy": head_cy,
            "head_rx": head_rx,
            "head_ry": head_ry,
            "chin": chin,
            "neck_bottom": neck_bottom,
            "shoulder_y": shoulder_y,
            "shoulder_half": shoulder_half,
            "sternum_y": sternum_y,
            "bottom": height,
        }

    def _wireframe_points(self, geo: dict) -> list[tuple[float, float]]:
        """Symmetric dotted contour of the faceless bust."""
        cx = geo["cx"]
        points: list[tuple[float, float]] = []
        for step in range(15):
            angle = -math.pi / 2 + math.pi * (step / 14)
            for sign in (-1, 1):
                points.append(
                    (
                        cx + sign * math.cos(angle) * geo["head_rx"],
                        geo["head_cy"] + math.sin(angle) * geo["head_ry"],
                    )
                )
        for step in range(4):
            t = step / 3
            for sign in (-1, 1):
                points.append(
                    (
                        cx + sign * (geo["head_rx"] * (0.42 + 0.18 * t)),
                        geo["chin"] + (geo["neck_bottom"] - geo["chin"]) * t,
                    )
                )
        for step in range(9):
            t = step / 8
            for sign in (-1, 1):
                points.append(
                    (
                        cx + sign * (geo["head_rx"] * 0.6 + (geo["shoulder_half"] - geo["head_rx"] * 0.6) * t),
                        geo["neck_bottom"] + (geo["shoulder_y"] - geo["neck_bottom"]) * t
                        + math.sin(t * math.pi) * geo["fh"] * 0.012,
                    )
                )
        for step in range(6):
            t = step / 5
            for sign in (-1, 1):
                points.append(
                    (
                        cx + sign * geo["shoulder_half"] * (1 - t),
                        geo["shoulder_y"] + (geo["sternum_y"] - geo["shoulder_y"]) * t,
                    )
                )
        return points

    def _build_wireframe(self, canvas: "tk.Canvas") -> None:
        geo = self._figure_geometry()
        points = self._wireframe_points(geo)
        items = []
        for index, (x, y) in enumerate(points):
            items.append(
                {
                    "id": canvas.create_oval(x - 1.6, y - 1.6, x + 1.6, y + 1.6, fill=_rgb(CYAN), outline=""),
                    "kind": "dot",
                    "index": index,
                }
            )
        self._morph_items = items
        self._wire_visible = -1

    def _update_wireframe(self, canvas: "tk.Canvas", progress: float) -> None:
        total = max(1, len(self._morph_items))
        visible = int(total * _clamp(progress * 1.15))
        if visible == getattr(self, "_wire_visible", -1):
            return
        self._wire_visible = visible
        for index, entry in enumerate(self._morph_items):
            canvas.itemconfigure(entry["id"], state="normal" if index < visible else "hidden")

    def _build_shockwave(self, canvas: "tk.Canvas") -> None:
        geo = self._figure_geometry()
        cx, cy = geo["cx"], geo["sternum_y"]
        items = [
            {
                "id": canvas.create_oval(cx, cy, cx, cy, outline=_rgb(WHITE), width=3),
                "kind": "ring",
            }
        ]
        for index in range(12):
            items.append(
                {
                    "id": canvas.create_line(cx, cy, cx, cy, fill=_rgb(CYAN_SOFT), width=1),
                    "kind": "spike",
                    "angle": index * 30,
                }
            )
        items.append(
            {
                "id": canvas.create_oval(cx, cy, cx, cy, fill=_rgb(WHITE), outline=""),
                "kind": "flash",
            }
        )
        self._morph_items = items

    def _update_shockwave(self, canvas: "tk.Canvas", progress: float) -> None:
        geo = self._figure_geometry()
        cx, cy = geo["cx"], geo["sternum_y"]
        span = min(self._width, self._height) * 0.62 * _clamp(progress * 1.25)
        for entry in self._morph_items:
            if entry["kind"] == "ring":
                canvas.coords(entry["id"], cx - span, cy - span, cx + span, cy + span)
                canvas.itemconfigure(entry["id"], width=max(1, int(3 * (1 - progress))))
            elif entry["kind"] == "spike":
                angle = math.radians(entry["angle"])
                length = span * 0.55
                canvas.coords(
                    entry["id"], cx, cy, cx + math.cos(angle) * length, cy + math.sin(angle) * length * 0.7
                )
            else:
                size = max(2.0, 26 * (1 - progress))
                canvas.coords(entry["id"], cx - size, cy - size, cx + size, cy + size)

    def _build_figure(self, canvas: "tk.Canvas") -> None:
        geo = self._figure_geometry()
        cx = geo["cx"]
        fh = geo["fh"]
        items: list[dict] = []

        def push(kind: str, item: int, color: str, points=(), width: float = 1.0, **extra) -> None:
            entry = {"id": item, "kind": kind, "color": color, "points": list(points), "width": width}
            entry.update(extra)
            items.append(entry)

        # blank oval face: nested ovals fake the shading, no eyes/nose/mouth
        for step, scale in enumerate((1.0, 0.86, 0.7, 0.52)):
            box = (
                cx - geo["head_rx"] * scale, geo["head_cy"] - geo["head_ry"] * scale,
                cx + geo["head_rx"] * scale, geo["head_cy"] + geo["head_ry"] * scale,
            )
            push(
                "head",
                canvas.create_oval(
                    *box,
                    fill=_mix(COBALT_DEEP, (2, 4, 16), 0.35 + step * 0.13),
                    outline=_mix(CYAN, COBALT_DEEP, 0.55 - step * 0.1),
                    width=1,
                ),
                _mix(COBALT_DEEP, (2, 4, 16), 0.35 + step * 0.13),
                box,
            )
        head_box = (
            cx - geo["head_rx"], geo["head_cy"] - geo["head_ry"],
            cx + geo["head_rx"], geo["head_cy"] + geo["head_ry"],
        )
        push("rim", canvas.create_oval(*head_box, outline=_rgb(CYAN), width=2), _rgb(CYAN), head_box, 2)
        soft_box = (
            cx - geo["head_rx"] * 1.05, geo["head_cy"] - geo["head_ry"] * 1.05,
            cx + geo["head_rx"] * 1.05, geo["head_cy"] + geo["head_ry"] * 1.05,
        )
        push("rim_soft", canvas.create_oval(*soft_box, outline=_rgb(COBALT), width=1), _rgb(COBALT), soft_box, 1)

        neck_points = [
            cx - geo["head_rx"] * 0.44, geo["chin"] - 2,
            cx - geo["head_rx"] * 0.58, geo["neck_bottom"],
            cx + geo["head_rx"] * 0.58, geo["neck_bottom"],
            cx + geo["head_rx"] * 0.44, geo["chin"] - 2,
        ]
        push(
            "neck",
            canvas.create_line(*neck_points, fill=_mix(CYAN, COBALT_DEEP, 0.45), width=2, smooth=True),
            _mix(CYAN, COBALT_DEEP, 0.45),
            neck_points,
            2,
        )

        blooms: list[dict] = []
        strands: list[dict] = []
        for sign in (-1, 1):
            shoulder = [
                cx + sign * geo["head_rx"] * 0.58, geo["neck_bottom"],
                cx + sign * geo["shoulder_half"] * 0.55, geo["neck_bottom"] + fh * 0.02,
                cx + sign * geo["shoulder_half"] * 0.92, geo["shoulder_y"],
                cx + sign * geo["shoulder_half"], geo["shoulder_y"] + fh * 0.03,
                cx + sign * geo["shoulder_half"] * 1.02, geo["bottom"],
            ]
            push(
                "silhouette",
                canvas.create_line(*shoulder, fill=_mix(CYAN, COBALT, 0.5), width=2, smooth=True, splinesteps=18),
                _mix(CYAN, COBALT, 0.5),
                shoulder,
                2,
            )
            clavicle = [
                cx + sign * geo["head_rx"] * 0.55, geo["neck_bottom"] - 2,
                cx + sign * geo["shoulder_half"] * 0.45, geo["shoulder_y"] - fh * 0.004,
            ]
            push(
                "clavicle",
                canvas.create_line(*clavicle, fill=_mix(CYAN_SOFT, COBALT_DEEP, 0.35), width=1, smooth=True),
                _mix(CYAN_SOFT, COBALT_DEEP, 0.35),
                clavicle,
                1,
            )
            seam = [
                cx + sign * geo["shoulder_half"] * 0.72, geo["shoulder_y"] + fh * 0.01,
                cx + sign * geo["head_rx"] * 0.5, geo["sternum_y"],
                cx, geo["sternum_y"] + fh * 0.055,
            ]
            push(
                "seam",
                canvas.create_line(*seam, fill=_mix(COBALT, CYAN, 0.55), width=2, smooth=True),
                _mix(COBALT, CYAN, 0.55),
                seam,
                2,
            )
            for index in range(9):
                spread = index / 8
                strand = [
                    cx + sign * geo["head_rx"] * (0.18 + 0.8 * spread),
                    geo["head_cy"] - geo["head_ry"] * (0.98 - 0.42 * spread),
                    cx + sign * geo["head_rx"] * (1.08 + 0.4 * spread),
                    geo["head_cy"] + geo["head_ry"] * 0.25,
                    cx + sign * geo["head_rx"] * (1.18 + 0.95 * spread),
                    geo["head_cy"] + geo["head_ry"] * 1.25,
                    cx + sign * geo["head_rx"] * (1.1 + 1.45 * spread),
                    geo["shoulder_y"] + fh * 0.14,
                    cx + sign * geo["head_rx"] * (0.95 + 1.75 * spread),
                    geo["shoulder_y"] + fh * 0.30,
                ]
                blooms.append(
                    {
                        "id": canvas.create_line(*strand, fill=_rgb(COBALT_DEEP), width=3, smooth=True, splinesteps=14),
                        "kind": "hair_bloom",
                        "color": _rgb(COBALT_DEEP),
                        "points": strand,
                        "width": 3,
                        "strand": index,
                        "sign": sign,
                    }
                )
                strands.append(
                    {
                        "id": canvas.create_line(
                            *strand, fill=HAIR_RAMP[(index + (0 if sign < 0 else 2)) % len(HAIR_RAMP)],
                            width=1, smooth=True, splinesteps=14,
                        ),
                        "kind": "hair",
                        "color": HAIR_RAMP[(index + (0 if sign < 0 else 2)) % len(HAIR_RAMP)],
                        "points": strand,
                        "width": 1,
                        "strand": index,
                        "sign": sign,
                    }
                )

        center_line = [cx, geo["sternum_y"] + fh * 0.03, cx, geo["bottom"]]
        push(
            "center",
            canvas.create_line(*center_line, fill=_mix(COBALT, CYAN, 0.3), width=1),
            _mix(COBALT, CYAN, 0.3),
            center_line,
            1,
        )

        self._figure_items = blooms + items + strands
        for entry in self._figure_items:
            try:
                canvas.itemconfigure(entry["id"], state="hidden")
            except Exception:
                pass

    def _ensure_figure(self, canvas: "tk.Canvas") -> None:
        if self._figure_shown:
            return
        self._build_figure(canvas)
        self._figure_shown = True
        for entry in self._figure_items:
            try:
                canvas.itemconfigure(entry["id"], state="normal")
            except Exception:
                pass

    def _rebuild_figure(self) -> None:
        canvas = self._canvas
        if canvas is None:
            return
        for entry in self._figure_items:
            try:
                canvas.delete(entry["id"])
            except Exception:
                pass
        self._figure_items = []
        self._figure_shown = False
        self._morph_phase = ""

    def _fade_figure(self, canvas: "tk.Canvas", alpha: float) -> None:
        for entry in self._figure_items:
            base = entry.get("color", _rgb(CYAN))
            try:
                canvas.itemconfigure(entry["id"], fill=_mix((2, 4, 16), _to_rgb(base), alpha))
            except Exception:
                pass

    def _animate_figure(self, canvas: "tk.Canvas", frame: HumanoidFrame) -> None:
        dy = int(round(frame.breath * 1.6))
        if dy != self._figure_dy:
            self._figure_dy = dy
            for entry in self._figure_items:
                points = entry.get("points") or []
                if not points:
                    continue
                shifted: list[float] = []
                for index, value in enumerate(points):
                    shifted.append(value + (dy if index % 2 else 0))
                try:
                    canvas.coords(entry["id"], *shifted)
                except Exception:
                    pass

        step = int(_clamp(frame.pulse) * (len(RIM_RAMP) - 1))
        if step != self._rim_step:
            self._rim_step = step
            for entry in self._figure_items:
                if entry["kind"] in ("rim", "seam", "center"):
                    try:
                        canvas.itemconfigure(entry["id"], fill=RIM_RAMP[step], outline=RIM_RAMP[step])
                    except Exception:
                        pass

        # shimmer two strands per frame (round robin) to keep the CPU light
        hair = [entry for entry in self._figure_items if entry["kind"] == "hair"]
        if hair:
            offset = int(self._timeline.now * 12)
            for index in range(2):
                entry = hair[(offset + index * 7) % len(hair)]
                shade = HAIR_RAMP[(int(self._timeline.now * 3) + entry["strand"]) % len(HAIR_RAMP)]
                try:
                    canvas.itemconfigure(entry["id"], fill=shade)
                except Exception:
                    pass

    def _animate_lightning(self, canvas: "tk.Canvas", frame: HumanoidFrame) -> None:
        if frame.lightning <= 0.01:
            if self._lightning_item is not None:
                try:
                    canvas.delete(self._lightning_item)
                except Exception:
                    pass
                self._lightning_item = None
            return

        rng = random.Random(frame.lightning_seed)
        geo = self._figure_geometry()
        cx = geo["cx"] - geo["head_rx"] * 1.35
        top = geo["head_cy"] - geo["head_ry"] * 0.9
        points: list[float] = [cx, top]
        x, y = cx, top
        for _ in range(5):
            x += rng.uniform(-14, -4)
            y += geo["head_ry"] * 0.42
            points.extend((x, y))
        color = _mix(COBALT_DEEP, WHITE, frame.lightning)
        if self._lightning_item is None:
            self._lightning_item = canvas.create_line(*points, fill=color, width=2, smooth=True)
        else:
            canvas.coords(self._lightning_item, *points)
            canvas.itemconfigure(self._lightning_item, fill=color)


def _to_rgb(color: str) -> tuple[int, int, int]:
    text = color.lstrip("#")
    if len(text) != 6:
        return CYAN
    return int(text[0:2], 16), int(text[2:4], 16), int(text[4:6], 16)
