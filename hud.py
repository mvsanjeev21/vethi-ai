"""Animated floating pixel-avatar HUD for Vethi AI.

Built strictly with stdlib tkinter + Pillow (no extra dependencies).
Displays vethi_avatar.png with a pulsing neon status ring, compact header,
and live status text (including active follow-up window feedback).

The window is a ``tk.Toplevel`` on the shared root owned by ui_thread.py, so it
never creates a second Tk interpreter. Every Tk call runs on that one UI thread;
the tray and the voice loop only queue work through ``ui_thread.post``.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Callable

try:
    import tkinter as tk
except Exception:  # pragma: no cover - headless builds
    tk = None  # type: ignore[assignment]

try:
    from PIL import Image
except Exception:  # pragma: no cover - depends on the machine
    Image = None  # type: ignore[assignment]

try:
    from PIL import ImageTk
except Exception:  # pragma: no cover - needs a display toolkit
    ImageTk = None  # type: ignore[assignment]

import config
import ui_thread as ui

log = logging.getLogger("vethi.hud")

STATE_RING_COLORS = {
    "listening": ("#10b981", "#059669"),  # emerald pulse
    "followup": ("#22d3ee", "#06b6d4"),   # bright cyan pulse
    "paused": ("#f59e0b", "#b45309"),     # amber
    "thinking": ("#60a5fa", "#2563eb"),   # blue pulse
    "speaking": ("#a78bfa", "#7c3aed"),   # violet pulse
    "confirm": ("#f87171", "#dc2626"),    # coral red pulse
}

HUD_WIDTH = 122
HUD_HEIGHT = 162
TICK_MS = 260


class VethiHUD:
    """Lightweight always-on-top mini overlay showing Vethi's pixel avatar & live state."""

    def __init__(
        self,
        get_state: Callable[[], tuple[str, str]],
        on_listen: Callable[[], None],
        on_type_cmd: Callable[[], None],
        on_briefing: Callable[[], None],
        avatar_path: Path | None = None,
    ) -> None:
        self._get_state = get_state
        self._on_listen = on_listen
        self._on_type_cmd = on_type_cmd
        self._on_briefing = on_briefing
        self._avatar_path = avatar_path or (config.BASE_DIR / "vethi_avatar.png")

        self._window: "tk.Toplevel | None" = None
        self._photo: "ImageTk.PhotoImage | None" = None
        self._widgets: dict[str, "tk.Widget"] = {}
        self._menu: "tk.Menu | None" = None
        self._visible = False
        self._drag_x = 0
        self._drag_y = 0
        self._pulse_step = 0
        self._pushed: tuple[str, str, float] | None = None

    # -- public API ---------------------------------------------------------
    @property
    def available(self) -> bool:
        return bool(tk is not None and ui.ui_thread.available and Image is not None)

    def push_state(self, state: str, label: str, ttl: float = 4.0) -> None:
        """Show an agent state immediately; falls back to get_state after ttl."""
        self._pushed = (state, label, time.monotonic() + float(ttl))

    def is_visible(self) -> bool:
        return bool(self._visible and self._window is not None)

    def show(self) -> None:
        self._visible = True
        if not self.available:
            return
        ui.ui_thread.post(self._build)

    def hide(self) -> None:
        self._visible = False
        ui.ui_thread.post(self._apply_visibility)

    def toggle(self) -> None:
        if self.is_visible():
            self.hide()
        else:
            self.show()

    def close(self, timeout: float = 2.0) -> None:
        """Destroy the window on the UI thread; the shared root stays alive."""
        self._visible = False
        if not self.available:
            self._window = None
            return
        ui.ui_thread.call(self._destroy, timeout=min(timeout, 2.0))
        self._window = None

    # -- UI thread ----------------------------------------------------------
    def _build(self) -> None:
        """Create (or re-show) the HUD window. Runs on the UI thread."""
        window = self._window
        if window is not None:
            try:
                window.deiconify()
                window.lift()
            except Exception:
                self._window = None
            else:
                self._apply_visibility()
                return
        root = ui.ui_thread.root
        if root is None:
            return

        window = tk.Toplevel(master=root)
        self._window = window
        window.title("Vethi AI HUD")
        window.overrideredirect(True)
        try:
            window.attributes("-topmost", True)
            window.attributes("-alpha", 0.95)
        except Exception:
            pass
        window.configure(bg="#0b1120")

        screen_w = window.winfo_screenwidth()
        screen_h = window.winfo_screenheight()
        window.geometry(
            f"{HUD_WIDTH}x{HUD_HEIGHT}+{screen_w - HUD_WIDTH - 24}+{screen_h - HUD_HEIGHT - 76}"
        )

        border = tk.Frame(window, bg="#10b981", padx=3, pady=3)
        border.pack(fill="both", expand=True)
        inner = tk.Frame(border, bg="#0b1120", padx=5, pady=4)
        inner.pack(fill="both", expand=True)
        header = tk.Frame(inner, bg="#0b1120")
        header.pack(fill="x", pady=(0, 3))

        dot_lbl = tk.Label(header, text="\u25cf", font=("Segoe UI", 8), fg="#10b981", bg="#0b1120")
        dot_lbl.pack(side="left", padx=(2, 3))
        title_lbl = tk.Label(
            header, text="VETHI AI", font=("Consolas", 8, "bold"), fg="#cbd5e1", bg="#0b1120"
        )
        title_lbl.pack(side="left")

        avatar_lbl: "tk.Label"
        if self._avatar_path.exists() and Image is not None and ImageTk is not None:
            try:
                img = Image.open(self._avatar_path).convert("RGBA")
                img = img.resize((98, 98), Image.Resampling.NEAREST)
                # master= keeps the image in this window's interpreter, and the
                # reference on self outlives every widget that shows it.
                self._photo = ImageTk.PhotoImage(img, master=window)
                avatar_lbl = tk.Label(inner, image=self._photo, bg="#0b1120", cursor="hand2")
            except Exception as exc:
                log.debug("HUD avatar failed: %s", exc)
                avatar_lbl = self._fallback_avatar(inner)
        else:
            avatar_lbl = self._fallback_avatar(inner)
        avatar_lbl.pack()

        status_lbl = tk.Label(
            inner,
            text="Listening",
            font=("Segoe UI", 8, "bold"),
            fg="#e2e8f0",
            bg="#0b1120",
            wraplength=106,
        )
        status_lbl.pack(pady=(4, 0))

        self._widgets = {"border": border, "dot": dot_lbl, "status": status_lbl}

        menu = tk.Menu(window, tearoff=0, bg="#0f172a", fg="#e2e8f0", activebackground="#10b981")
        menu.add_command(label="Listen Now", command=self._on_listen)
        menu.add_command(label="Type Command...", command=self._on_type_cmd)
        menu.add_command(label="Morning Briefing", command=self._on_briefing)
        menu.add_separator()
        menu.add_command(label="Hide HUD", command=self.hide)
        self._menu = menu

        def on_press(event: "tk.Event") -> None:
            self._drag_x = event.x_root - window.winfo_x()
            self._drag_y = event.y_root - window.winfo_y()

        def on_drag(event: "tk.Event") -> None:
            window.geometry(f"+{event.x_root - self._drag_x}+{event.y_root - self._drag_y}")

        def on_double_click(_event: "tk.Event") -> None:
            self._on_listen()

        def on_right_click(event: "tk.Event") -> None:
            try:
                menu.tk_popup(event.x_root, event.y_root)
            finally:
                menu.grab_release()

        for widget in (inner, header, dot_lbl, title_lbl, avatar_lbl, status_lbl):
            widget.bind("<ButtonPress-1>", on_press)
            widget.bind("<B1-Motion>", on_drag)
            widget.bind("<Double-Button-1>", on_double_click)
            widget.bind("<Button-3>", on_right_click)

        self._apply_visibility()
        self._schedule_tick()

    def _fallback_avatar(self, parent: "tk.Widget") -> "tk.Label":
        return tk.Label(
            parent,
            text="V",
            font=("Consolas", 28, "bold"),
            fg="#10b981",
            bg="#0b1120",
            width=4,
            height=2,
        )

    def _apply_visibility(self) -> None:
        window = self._window
        if window is None:
            return
        try:
            if self._visible:
                window.deiconify()
            else:
                window.withdraw()
        except Exception:
            self._window = None

    def _schedule_tick(self) -> None:
        window = self._window
        if window is None:
            return
        try:
            window.after(TICK_MS, self._tick)
        except Exception:
            pass

    def _tick(self) -> None:
        window = self._window
        if window is None:
            return
        try:
            pushed = self._pushed
            if pushed is not None and time.monotonic() < pushed[2]:
                state, label = pushed[0], pushed[1]
            else:
                state, label = self._get_state()
            color_hi, color_lo = STATE_RING_COLORS.get(state, STATE_RING_COLORS["listening"])
            self._pulse_step = (self._pulse_step + 1) % 4
            color = color_hi if self._pulse_step < 2 else color_lo
            border = self._widgets.get("border")
            dot = self._widgets.get("dot")
            status = self._widgets.get("status")
            if border is not None:
                border.configure(bg=color)
            if dot is not None:
                dot.configure(fg=color)
            if status is not None:
                status.configure(text=(label or state.title())[:18])
        except Exception:
            pass
        self._schedule_tick()

    def _destroy(self) -> None:
        window = self._window
        self._window = None
        self._widgets = {}
        self._menu = None
        self._photo = None
        if window is None:
            return
        try:
            window.destroy()
        except Exception:
            pass
