"""Animated floating pixel-avatar HUD for Vethi AI.

Built strictly with stdlib tkinter + Pillow (no extra dependencies).
Displays vethi_avatar.png with a pulsing neon status ring, compact header,
and live status text (including active follow-up window feedback).
"""

from __future__ import annotations

import logging
import threading
import time
import tkinter as tk
from pathlib import Path
from typing import Callable

from PIL import Image, ImageTk

import config

log = logging.getLogger("vethi.hud")

STATE_RING_COLORS = {
    "listening": ("#10b981", "#059669"),  # emerald pulse
    "followup": ("#22d3ee", "#06b6d4"),   # bright cyan pulse
    "paused": ("#f59e0b", "#b45309"),     # amber
    "thinking": ("#60a5fa", "#2563eb"),   # blue pulse
    "speaking": ("#a78bfa", "#7c3aed"),   # violet pulse
    "confirm": ("#f87171", "#dc2626"),    # coral red pulse
}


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

        self._thread: threading.Thread | None = None
        self._root: tk.Tk | None = None
        self._visible = False
        self._stop_flag = threading.Event()
        self._drag_x = 0
        self._drag_y = 0
        self._pulse_step = 0
        self._pushed: tuple[str, str, float] | None = None

    def push_state(self, state: str, label: str, ttl: float = 4.0) -> None:
        """Show an agent state immediately; falls back to get_state after ttl."""
        self._pushed = (state, label, time.monotonic() + float(ttl))

    def is_visible(self) -> bool:
        return self._visible and self._root is not None

    def show(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            if self._root is not None:
                try:
                    self._root.after(0, lambda: self._set_visibility(True))
                except Exception:
                    pass
            return
        self._stop_flag.clear()
        self._visible = True
        self._thread = threading.Thread(target=self._run_tk, name="vethi-hud", daemon=True)
        self._thread.start()

    def hide(self) -> None:
        self._visible = False
        if self._root is not None:
            try:
                self._root.after(0, lambda: self._set_visibility(False))
            except Exception:
                pass

    def toggle(self) -> None:
        if self.is_visible():
            self.hide()
        else:
            self.show()

    def close(self, timeout: float = 2.0) -> None:
        """Stop the tick loop, destroy the window and join the Tk thread."""
        self._stop_flag.set()
        self._visible = False
        root = self._root
        if root is not None:
            try:
                root.after(0, self._shutdown_root)
            except Exception:
                pass
        thread = self._thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=timeout)
        self._thread = None
        self._root = None

    def _shutdown_root(self) -> None:
        root = self._root
        self._root = None
        if root is None:
            return
        try:
            root.quit()
        except Exception:
            pass
        try:
            root.destroy()
        except Exception:
            pass

    def _set_visibility(self, visible: bool) -> None:
        self._visible = visible
        if self._root is None:
            return
        if visible:
            self._root.deiconify()
        else:
            self._root.withdraw()

    def _run_tk(self) -> None:
        try:
            root = tk.Tk()
            self._root = root
            root.title("Vethi AI HUD")
            root.overrideredirect(True)
            root.attributes("-topmost", True)
            root.attributes("-alpha", 0.95)
            root.configure(bg="#0b1120")

            # Position cleanly in bottom-right corner above taskbar
            w, h = 122, 162
            sw = root.winfo_screenwidth()
            sh = root.winfo_screenheight()
            root.geometry(f"{w}x{h}+{sw - w - 24}+{sh - h - 76}")

            border = tk.Frame(root, bg="#10b981", padx=3, pady=3)
            border.pack(fill="both", expand=True)

            inner = tk.Frame(border, bg="#0b1120", padx=5, pady=4)
            inner.pack(fill="both", expand=True)

            header = tk.Frame(inner, bg="#0b1120")
            header.pack(fill="x", pady=(0, 3))

            dot_lbl = tk.Label(
                header,
                text="●",
                font=("Segoe UI", 8),
                fg="#10b981",
                bg="#0b1120",
            )
            dot_lbl.pack(side="left", padx=(2, 3))

            title_lbl = tk.Label(
                header,
                text="VETHI AI",
                font=("Consolas", 8, "bold"),
                fg="#cbd5e1",
                bg="#0b1120",
            )
            title_lbl.pack(side="left")

            if self._avatar_path.exists():
                img = Image.open(self._avatar_path).convert("RGBA")
                img = img.resize((98, 98), Image.Resampling.NEAREST)
                photo = ImageTk.PhotoImage(img)
                avatar_lbl = tk.Label(inner, image=photo, bg="#0b1120", cursor="hand2")
                avatar_lbl.image = photo  # type: ignore[attr-defined]
            else:
                avatar_lbl = tk.Label(
                    inner,
                    text="V",
                    font=("Consolas", 28, "bold"),
                    fg="#10b981",
                    bg="#0b1120",
                    width=4,
                    height=2,
                )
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

            def on_press(event: tk.Event) -> None:
                self._drag_x = event.x_root - root.winfo_x()
                self._drag_y = event.y_root - root.winfo_y()

            def on_drag(event: tk.Event) -> None:
                root.geometry(f"+{event.x_root - self._drag_x}+{event.y_root - self._drag_y}")

            def on_double_click(_event: tk.Event) -> None:
                self._on_listen()

            menu = tk.Menu(root, tearoff=0, bg="#0f172a", fg="#e2e8f0", activebackground="#10b981")
            menu.add_command(label="Listen Now", command=self._on_listen)
            menu.add_command(label="Type Command...", command=self._on_type_cmd)
            menu.add_command(label="Morning Briefing", command=self._on_briefing)
            menu.add_separator()
            menu.add_command(label="Hide HUD", command=self.hide)

            def on_right_click(event: tk.Event) -> None:
                try:
                    menu.tk_popup(event.x_root, event.y_root)
                finally:
                    menu.grab_release()

            for widget in (inner, header, dot_lbl, title_lbl, avatar_lbl, status_lbl):
                widget.bind("<ButtonPress-1>", on_press)
                widget.bind("<B1-Motion>", on_drag)
                widget.bind("<Double-Button-1>", on_double_click)
                widget.bind("<Button-3>", on_right_click)

            def tick() -> None:
                if self._stop_flag.is_set():
                    self._shutdown_root()
                    return
                try:
                    pushed = self._pushed
                    if pushed is not None and time.monotonic() < pushed[2]:
                        state, label = pushed[0], pushed[1]
                    else:
                        state, label = self._get_state()
                    c_hi, c_lo = STATE_RING_COLORS.get(state, STATE_RING_COLORS["listening"])
                    self._pulse_step = (self._pulse_step + 1) % 4
                    color = c_hi if self._pulse_step < 2 else c_lo
                    border.configure(bg=color)
                    dot_lbl.configure(fg=color)
                    short_label = (label or state.title())[:18]
                    status_lbl.configure(text=short_label)
                except Exception:
                    pass
                if self._stop_flag.is_set():
                    return
                try:
                    root.after(260, tick)
                except Exception:
                    pass

            root.after(200, tick)
            root.mainloop()
        except Exception as exc:
            log.warning("HUD window exited: %s", exc)
        finally:
            self._root = None
            self._visible = False
