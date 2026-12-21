"""VETHI AI desktop - Continuous voice loop, tray icon, and single-instance runner."""

from __future__ import annotations

import argparse
import logging
import os
import re
import socket
import sys
import threading
import time
from pathlib import Path
from typing import Any, Optional

import pystray
from PIL import Image, ImageDraw

import actions
import app_registry
import brain
import config
import google_workspace
import humanoid_view
import overlay
import wake_word_engine
import ui_thread
from hud import VethiHUD
from memory_store import MemoryStore
import tools
import voice_engine

APP_TITLE = "VETHI AI desktop"
SHORT_NAME = "Vethi AI"
CONFIRM_TIMEOUT_SECONDS = 25.0
FOLLOW_UP_WINDOW_SECONDS = float(getattr(config, "FOLLOW_UP_WINDOW_SECONDS", 25.0))
MAX_SPOKEN_CHARS = 450

ICON_COLORS = {
    "listening": (16, 185, 129, 255),   # emerald green
    "paused": (245, 158, 11, 255),      # amber
    "thinking": (59, 130, 246, 255),    # blue
    "speaking": (139, 92, 246, 255),    # violet
    "confirm": (239, 68, 68, 255),      # coral red
}

YES_PHRASES = (
    "yes", "yeah", "yep", "sure", "confirm", "confirmed",
    "send it", "send", "go ahead", "do it", "proceed",
    "approve", "ok send", "okay send", "ok", "okay",
)
NO_PHRASES = (
    "no", "nope", "cancel", "stop", "abort",
    "don't", "dont", "never mind", "nevermind",
    "skip", "leave it", "forget it",
)
PAUSE_PHRASES = (
    "pause listening", "go to sleep", "stop listening", "mute yourself",
)
EXIT_PHRASES = (
    "exit vethi", "quit vethi", "close vethi", "shut down vethi",
    "exit vethi ai", "quit vethi ai", "close vethi ai", "shut down vethi ai",
    "exit vedhi", "quit vedhi", "close vedhi", "shut down vedhi",
    "exit vedhi ai", "quit vedhi ai", "close vedhi ai", "shut down vedhi ai",
)
# Words that turn the local router's generic stop_exit intent into a full shutdown
# instead of a pause.
EXIT_INTENT_WORDS = ("exit", "quit", "shut down")

log = logging.getLogger("vethi.main")


def _safe_print(msg: str) -> None:
    if sys.stdout is not None:
        try:
            print(msg, flush=True)
        except Exception:
            pass


def _configure_logging(console: bool = False) -> None:
    if hasattr(config, "setup_logging"):
        try:
            config.setup_logging()
        except Exception:
            pass

    root = logging.getLogger()
    root.setLevel(logging.INFO)
    log_path = Path(getattr(config, "LOG_PATH", Path(config.BASE_DIR) / "vedhi_ai.log"))
    log_path.parent.mkdir(parents=True, exist_ok=True)

    has_file_handler = any(isinstance(h, logging.FileHandler) for h in root.handlers)
    if not has_file_handler:
        fh = logging.FileHandler(log_path, encoding="utf-8")
        fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
        root.addHandler(fh)

    if console and sys.stdout is not None:
        has_stream = any(
            isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler)
            for h in root.handlers
        )
        if not has_stream:
            sh = logging.StreamHandler(sys.stdout)
            sh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
            root.addHandler(sh)


def make_tray_image(state: str = "listening", size: int = 64) -> Image.Image:
    color = ICON_COLORS.get(state, ICON_COLORS["listening"])
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    pad = max(2, size // 16)
    draw.ellipse((pad, pad, size - pad, size - pad), fill=color)
    # Minimal centered white "V" mark for VETHI AI desktop
    draw.line(
        [(size * 0.30, size * 0.33), (size * 0.50, size * 0.70), (size * 0.70, size * 0.33)],
        fill=(255, 255, 255, 255),
        width=max(3, size // 10),
        joint="curve",
    )
    return img


def ensure_app_icon(path: Path) -> Path:
    if not path.exists():
        img = make_tray_image("listening", size=128)
        img.save(path, format="ICO", sizes=[(16, 16), (32, 32), (48, 48), (64, 64)])
    return path


class SingleInstanceLock:
    def __init__(self, port: int) -> None:
        self.port = int(port)
        self._sock: Optional[socket.socket] = None

    def acquire(self) -> bool:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        try:
            sock.bind(("127.0.0.1", self.port))
            sock.listen(1)
            self._sock = sock
            return True
        except OSError:
            try:
                sock.close()
            except OSError:
                pass
            return False

    def release(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None


def _has_audio(audio: Any) -> bool:
    if audio is None:
        return False
    size = getattr(audio, "size", None)
    if size is not None:
        return int(size) > 0
    try:
        return len(audio) > 0
    except TypeError:
        return False


def _unpack_audio(raw: Any) -> Any:
    if isinstance(raw, (tuple, list)):
        return raw[0] if raw else None
    return raw


def _unpack_verify(raw: Any) -> tuple[bool, Optional[float]]:
    if isinstance(raw, (tuple, list)):
        ok = bool(raw[0])
        score = float(raw[1]) if len(raw) > 1 and isinstance(raw[1], (int, float)) else None
        return ok, score
    return bool(raw), None


def _strip_wake_words(text: str) -> str:
    cleaned = text.strip()
    wake_words = sorted(getattr(config, "WAKE_WORDS", ["vethi", "hey vethi"]), key=len, reverse=True)
    for word in wake_words:
        pattern = rf"^(?:hey\s+|hi\s+|ok\s+|okay\s+|hello\s+)?{re.escape(word.strip())}[\s,.:;!?-]*"
        updated = re.sub(pattern, "", cleaned, count=1, flags=re.IGNORECASE).strip()
        if updated != cleaned:
            return updated
    return cleaned


def _unpack_wake(raw: Any, raw_text: str) -> tuple[bool, str]:
    if isinstance(raw, (tuple, list)):
        matched = bool(raw[0])
        rem = str(raw[1]).strip() if len(raw) > 1 and raw[1] is not None else _strip_wake_words(raw_text)
        return matched, rem
    matched = bool(raw)
    return matched, (_strip_wake_words(raw_text) if matched else "")


def _normalize_phrase(text: str) -> str:
    norm = re.sub(r"[^a-z0-9'\s]", " ", text.lower())
    return re.sub(r"\s+", " ", norm).strip()


def _classify_confirmation(text: str) -> str:
    norm = _normalize_phrase(text)
    if not norm:
        return "unclear"
    # Check "no" first so safety always wins on mixed phrases.
    if norm in NO_PHRASES or any(norm.startswith(p + " ") for p in NO_PHRASES):
        return "no"
    if norm in YES_PHRASES or any(norm.startswith(p + " ") for p in YES_PHRASES):
        return "yes"
    return "unclear"


def _refresh_stt_terms(memory: MemoryStore | None) -> None:
    """Feed custom routine names into the Whisper prompt vocabulary."""
    terms: list[str] = []
    if memory is not None:
        try:
            terms = [str(row["trigger_phrase"]) for row in memory.list_custom_routines()]
        except Exception as exc:
            log.warning("Could not read routines for the STT prompt: %s", exc)
    try:
        voice_engine.set_dynamic_stt_terms(terms)
    except Exception as exc:
        log.warning("Could not update the STT vocabulary: %s", exc)


class VethiAssistant:
    def __init__(self, announce: bool = True) -> None:
        self.stop_event = threading.Event()
        self._wake_engine: Any = None
        self.force_listen_event = threading.Event()
        self.paused = False
        self.announce = announce

        self.state = "listening"
        self.status_text = "Starting..."
        self.icon: Optional[pystray.Icon] = None

        self.response = brain.ResponseModeController()
        self._silent = False
        self._overlay_state = overlay.IDLE
        self._unsubscribe_state = brain.subscribe_state(self._on_agent_state)

        self.voice_profile: Any = None
        self.pending_intent: Optional[dict[str, Any]] = None
        self.pending_expires_at: float = 0.0
        self.active_until: float = 0.0
        self._speak_lock = threading.Lock()
        self._worker: Optional[threading.Thread] = None
        self.hud: Optional[VethiHUD] = None
        self.overlay: Optional[overlay.VethiOverlay] = None
        self.humanoid: Optional[humanoid_view.HumanoidView] = None
        self._humanoid_lock = threading.Lock()
        tools.set_notify_callback(self.speak)

    def get_hud_state(self) -> tuple[str, str]:
        if self.state == "listening" and self.in_follow_up_window():
            return "followup", "Follow-up Active"
        return self.state, self.status_text

    def attach_hud(self, hud: VethiHUD) -> None:
        self.hud = hud

    def attach_overlay(self, overlay_view: overlay.VethiOverlay) -> None:
        self.overlay = overlay_view

    # -- humanoid view ------------------------------------------------------
    @property
    def humanoid_open(self) -> bool:
        return bool(self.humanoid is not None and self.humanoid.is_open)

    def open_humanoid(self) -> bool:
        """Open the immersive avatar window (never automatic, always on request)."""
        with self._humanoid_lock:
            try:
                if self.humanoid is None:
                    self.humanoid = humanoid_view.HumanoidView(on_close=self._on_humanoid_closed)
                opened = self.humanoid.open()
                if opened:
                    self.humanoid.set_state(humanoid_view.state_for_tray(self.state))
            except Exception as exc:
                log.warning("Could not open the humanoid view: %s", exc)
                opened = False
        log.info("DECISION humanoid_open: %s", opened)
        self._refresh_menu()
        return opened

    def close_humanoid(self) -> None:
        view = self.humanoid
        if view is None:
            return
        try:
            view.close()
        except Exception as exc:
            log.warning("Humanoid close failed: %s", exc)
        log.info("DECISION humanoid_close: window closed")
        self._refresh_menu()

    def toggle_humanoid(self) -> None:
        if self.humanoid_open:
            self.close_humanoid()
        else:
            self.open_humanoid()

    def _on_humanoid_closed(self) -> None:
        log.info("DECISION humanoid_close: window exited by the user")
        self._refresh_menu()

    def _refresh_menu(self) -> None:
        icon = self.icon
        if icon is None:
            return
        try:
            icon.update_menu()
        except Exception:
            pass

    def _push_humanoid(self, tray_state: str) -> None:
        view = self.humanoid
        if view is None:
            return
        try:
            view.set_state(humanoid_view.state_for_tray(tray_state))
        except Exception as exc:
            log.debug("Humanoid state push failed: %s", exc)

    def attach_icon(self, icon: pystray.Icon) -> None:
        self.icon = icon
        self._refresh_icon()

    def _set_state(self, state: str, label: str, overlay_state: str | None = None) -> None:
        target = overlay_state or overlay.state_for_tray(state)
        if state == self.state and label == self.status_text and target == self._overlay_state:
            return
        self.state = state
        self.status_text = label
        self._overlay_state = target
        self._refresh_icon()
        self._push_overlay(target, label)
        self._push_humanoid(state)

    def _push_overlay(self, state: str, label: str = "") -> None:
        """Mirror the current state onto the click-through overlay (visual only)."""
        if self.overlay is None:
            return
        try:
            self.overlay.set_state(state, label if state == overlay.LISTENING else "")
        except Exception as exc:
            log.debug("Overlay update failed: %s", exc)

    AGENT_STATE_LABELS = {
        brain.AgentState.LISTENING: ("listening", "Listening"),
        brain.AgentState.WORKING: ("thinking", "Working..."),
        brain.AgentState.SCANNING: ("thinking", "Scanning..."),
        brain.AgentState.DONE: ("listening", "Done"),
        brain.AgentState.IDLE: ("listening", "Idle"),
    }

    def _on_agent_state(self, state: Any) -> None:
        """Overlay/tray callback for the agent loop states."""
        mapping = self.AGENT_STATE_LABELS.get(state)
        if mapping is None:
            return
        icon_state, label = mapping
        self._set_state(icon_state, label, overlay_state=state.value)
        if self.hud is not None:
            self.hud.push_state(icon_state, label)

    def _refresh_icon(self) -> None:
        if self.icon is None:
            return
        try:
            self.icon.icon = make_tray_image(self.state)
            self.icon.title = f"{APP_TITLE} - {self.status_text}"
            self.icon.update_menu()
        except Exception:
            pass

    def speak(self, text: str, force: bool = False) -> None:
        msg = str(text or "").strip()
        if not msg:
            return
        if self._silent and not force:
            log.info("SILENT (no speech): %s", msg)
            return
        spoken = msg if len(msg) <= MAX_SPOKEN_CHARS else msg[: MAX_SPOKEN_CHARS - 3].rsplit(" ", 1)[0] + "... Details are in the log."
        log.info("SPEAK: %s", msg)
        _safe_print(f"[{SHORT_NAME}] {msg}")

        with self._speak_lock:
            self._set_state("speaking", "Speaking...")
            try:
                voice_engine.speak(spoken)
            except Exception as exc:
                log.exception("TTS failed: %s", exc)
            finally:
                if self.stop_event.is_set():
                    self._set_state("paused", "Stopping...")
                elif self.paused:
                    self._set_state("paused", "Paused")
                elif self.pending_intent is not None:
                    self._set_state("confirm", "Waiting for yes/no")
                else:
                    self._set_state("listening", "Listening")
        time.sleep(0.12)

    def start_follow_up_window(self) -> None:
        self.active_until = time.monotonic() + FOLLOW_UP_WINDOW_SECONDS

    def in_follow_up_window(self) -> bool:
        return time.monotonic() < self.active_until

    def run_text_command_async(self, text: str) -> None:
        cmd = (text or "").strip()
        if not cmd:
            return

        def _worker() -> None:
            db_path = Path(getattr(config, "MEMORY_DB_PATH", Path(config.BASE_DIR) / "vedhi_memory.db"))
            memory = MemoryStore(db_path=db_path)
            try:
                self._handle_command(cmd, memory)
            finally:
                try:
                    memory.close()
                except Exception:
                    pass

        threading.Thread(target=_worker, name="vethi-text-cmd", daemon=True).start()

    def refresh_apps_async(self) -> None:
        def _worker() -> None:
            try:
                idx = app_registry.refresh_index()
                self.speak(f"Connected {len(idx)} laptop applications.")
            except Exception as exc:
                log.exception("App index refresh failed: %s", exc)
                self.speak("Could not refresh app index.")

        threading.Thread(target=_worker, name="vethi-app-refresh", daemon=True).start()

    def prompt_text_command(self) -> None:
        """Ask for a typed command on the shared UI root (never a new Tk root)."""
        if not ui_thread.ui_thread.available:
            log.warning("Text command dialog unavailable (tkinter missing).")
            return
        if not ui_thread.ui_thread.post(self._ask_text_command):
            log.warning("Could not open the text command dialog.")

    def index_knowledge_folder(self) -> None:
        """Ask for a folder on the shared UI root, then index it off-thread."""
        if not ui_thread.ui_thread.available:
            log.warning("Knowledge folder dialog unavailable (tkinter missing).")
            return
        if not ui_thread.ui_thread.post(self._ask_knowledge_folder):
            log.warning("Could not open the knowledge folder dialog.")

    def _ask_knowledge_folder(self) -> None:
        """Runs on the UI thread; askdirectory gets the shared root as parent."""
        try:
            from tkinter import filedialog

            root = ui_thread.ui_thread.root
            if root is None:
                return
            folder = filedialog.askdirectory(parent=root, title="Choose a folder to index")
            if folder:
                threading.Thread(
                    target=self._index_knowledge_folder_worker,
                    args=(folder,),
                    name="vethi-kb-index",
                    daemon=True,
                ).start()
        except Exception as exc:
            log.warning("Knowledge folder dialog failed: %s", exc)

    def _index_knowledge_folder_worker(self, folder: str) -> None:
        try:
            import knowledge_base

            stats = knowledge_base.default_kb().index_folder(folder)
            log.info(
                "DECISION knowledge_indexed: %s indexed=%d chunks=%d skipped=%d pruned=%d rejected=%d",
                folder,
                stats["indexed"],
                stats["chunks"],
                stats["skipped"],
                stats["pruned"],
                stats["rejected"],
            )
            self.speak(f"Indexed {stats['indexed']} files from that folder.")
        except Exception as exc:
            log.exception("Knowledge indexing failed: %s", exc)

    def _index_configured_knowledge(self) -> None:
        """Re-index the folders listed in KNOWLEDGE_FOLDERS, in the background."""
        try:
            import knowledge_base

            index = knowledge_base.default_kb()
            for folder in getattr(config, "KNOWLEDGE_FOLDERS", []) or []:
                stats = index.index_folder(folder)
                log.info(
                    "DECISION knowledge_indexed: %s indexed=%d chunks=%d pruned=%d",
                    folder,
                    stats["indexed"],
                    stats["chunks"],
                    stats["pruned"],
                )
        except Exception as exc:
            log.warning("Startup knowledge indexing skipped: %s", exc)

    def _ask_text_command(self) -> None:
        """Runs on the UI thread; simpledialog gets the shared root as parent."""
        try:
            from tkinter import simpledialog

            root = ui_thread.ui_thread.root
            if root is None:
                return
            log.info("Text command dialog opened.")
            cmd = simpledialog.askstring(APP_TITLE, "Type a command for Vethi AI:", parent=root)
            if cmd and cmd.strip():
                self.run_text_command_async(cmd.strip())
        except Exception as exc:
            log.exception("Text command dialog failed: %s", exc)

    def start(self) -> None:
        if self._worker is not None and self._worker.is_alive():
            return
        self._worker = threading.Thread(target=self._run_loop, name="vethi-voice-loop", daemon=True)
        self._worker.start()

    def stop(self) -> None:
        self.stop_event.set()
        self.force_listen_event.set()
        try:
            self._unsubscribe_state()
        except Exception:
            pass
        if self._worker is not None:
            self._worker.join(timeout=2.5)

    def toggle_pause(self) -> None:
        self.paused = not self.paused
        if self.paused:
            self.pending_intent = None
            self.pending_expires_at = 0.0
            self._set_state("paused", "Paused")
            log.info("DECISION pause: tray toggle")
        else:
            self._set_state("listening", "Listening")
            log.info("DECISION resume: tray toggle")

    def trigger_listen_now(self) -> None:
        if self.paused:
            self.paused = False
        self.force_listen_event.set()
        log.info("Manual Listen Now triggered.")

    def connect_google_async(self) -> None:
        def _worker() -> None:
            if not google_workspace.is_google_configured():
                self.speak("credentials.json was not found in the vethi folder.")
                return
            self.speak("Opening browser to connect Gmail and Google Calendar.")
            try:
                creds = google_workspace.get_credentials(interactive=True)
                if creds and getattr(creds, "valid", False):
                    self.speak("Google Workspace is connected and ready.")
                else:
                    self.speak("Google sign-in did not complete. Please try again.")
            except Exception as exc:
                log.exception("Google OAuth failed: %s", exc)
                self.speak("Google connection failed. Please check the log file.")

        threading.Thread(target=_worker, name="vethi-google-auth", daemon=True).start()

    def _load_voice_profile(self) -> None:
        profile_path = Path(getattr(config, "VOICE_PROFILE_PATH", Path(config.BASE_DIR) / "owner_voice.npy"))
        if not profile_path.exists():
            warning = (
                f"Voice profile '{profile_path.name}' not found. Speaker verification is DISABLED: "
                "any voice can control VETHI AI. Run enroll_voice.py to fix this."
            )
            log.warning(warning)
            _safe_print(f"[{SHORT_NAME}] WARNING: {warning}")
            self.voice_profile = None
            return
        try:
            self.voice_profile = voice_engine.load_voice_profile(profile_path)
            log.info("Loaded owner voice profile from %s", profile_path)
        except Exception as exc:
            log.exception("Could not load voice profile: %s", exc)
            self.voice_profile = None

    def _record_once(self) -> Any:
        raw = voice_engine.record_utterance(
            max_seconds=getattr(config, "MAX_COMMAND_SECONDS", 10),
            device=getattr(config, "MIC_DEVICE_INDEX", None),
        )
        return _unpack_audio(raw)

    def _verify_owner(self, audio: Any) -> bool:
        if self.voice_profile is None:
            return True
        try:
            threshold = float(getattr(config, "VOICE_SIMILARITY_THRESHOLD", 0.72))
            res = voice_engine.verify_speaker(audio, self.voice_profile, threshold)
            ok, score = _unpack_verify(res)
            shown = f"{score:.3f}" if score is not None else "n/a"
            if ok:
                log.info("DECISION speaker_accepted: similarity=%s >= threshold=%.3f", shown, threshold)
            else:
                log.info("DECISION speaker_rejected: similarity=%s < threshold=%.3f", shown, threshold)
            return ok
        except Exception as exc:
            log.exception("Speaker verification error: %s", exc)
            return False

    def _handle_confirmation(self, transcript: str, memory: MemoryStore) -> bool:
        if self.pending_intent is None:
            return False
        decision = _classify_confirmation(transcript)
        intent_to_run = self.pending_intent

        if decision == "yes":
            self.pending_intent = None
            self.pending_expires_at = 0.0
            self._set_state("thinking", "Executing...")
            try:
                reply = actions.execute_intent(intent_to_run, memory_store=memory, confirmed=True)
            except Exception as exc:
                log.exception("Confirmed action failed: %s", exc)
                reply = "Sorry, that action failed. Please check the log file."
            self._safe_log(memory, transcript, f"{intent_to_run.get('intent', 'unknown')}_confirmed", reply)
            self.speak(reply)
            return True

        if decision == "no":
            self.pending_intent = None
            self.pending_expires_at = 0.0
            self._safe_log(memory, transcript, "confirmation_cancelled", "Action cancelled.")
            self.speak("Okay, cancelled.")
            return True

        # Unclear reply: if it contains the wake word, treat as a fresh command instead.
        matched, _ = _unpack_wake(voice_engine.matches_wake_word(transcript), transcript)
        if matched:
            self.pending_intent = None
            self.pending_expires_at = 0.0
            return False

        self.speak("Please say yes to confirm, or no to cancel.")
        return True

    def _safe_log(self, memory: MemoryStore, user_text: str, intent: str, summary: str) -> None:
        try:
            memory.log_command(user_text, intent, str(summary)[:250])
        except Exception as exc:
            log.warning("Could not write command history: %s", exc)

    def _stop_exit(self, command_text: str) -> None:
        """Honor the local router's stop/exit/quit/goodbye/sleep commands."""
        norm = _normalize_phrase(command_text)
        if any(re.search(rf"\b{re.escape(word)}\b", norm) for word in EXIT_INTENT_WORDS):
            log.info("DECISION exit: stop/exit intent from %r", command_text)
            self.speak(f"Closing {APP_TITLE}. Goodbye.")
            self.stop_event.set()
            if self.icon is not None:
                try:
                    self.icon.stop()
                except Exception:
                    pass
            return

        log.info("DECISION sleep: going to sleep from %r", command_text)
        self.paused = True
        self.pending_intent = None
        self.pending_expires_at = 0.0
        self._set_state("paused", "Paused")
        self.speak("Going to sleep. Resume from the tray icon or double-click the HUD when you need me.")

    def _handle_command(self, command_text: str, memory: MemoryStore) -> None:
        cmd = command_text.strip()
        if not cmd:
            return

        mode, cleaned = self.response.parse(cmd)
        previous_mode = "SILENT" if self._silent else "REPLY"
        self._silent = mode is brain.ResponseMode.SILENT
        current_mode = "SILENT" if self._silent else "REPLY"
        if current_mode != previous_mode:
            log.info("DECISION mode_change: %s -> %s (command=%r)", previous_mode, current_mode, cmd)
        command = cleaned or cmd

        norm = _normalize_phrase(cmd)
        log.info("COMMAND: %s", cmd)
        log.info("RESPONSE MODE: %s", mode.value)
        _safe_print(f"[YOU] {cmd}")

        if self.response.cue_only(cmd):
            self.speak("Silent mode on." if mode is brain.ResponseMode.SILENT else "Response mode back on.")
            self._set_state("listening", "Listening")
            return

        if any(p in norm for p in PAUSE_PHRASES):
            log.info("DECISION pause: phrase matched in %r", cmd)
            self.paused = True
            self.pending_intent = None
            self.pending_expires_at = 0.0
            self.speak("Paused listening. Click Resume from the tray icon whenever you need me.", force=True)
            return

        if any(p in norm for p in EXIT_PHRASES):
            log.info("DECISION exit: phrase matched in %r", cmd)
            self.speak(f"Closing {APP_TITLE}. Goodbye.", force=True)
            self.stop_event.set()
            if self.icon is not None:
                try:
                    self.icon.stop()
                except Exception:
                    pass
            return

        self._set_state("thinking", "Thinking...")

        routine: dict[str, Any] | None = None
        try:
            routine = memory.find_custom_routine(command)
        except Exception as exc:
            log.warning("Routine lookup failed: %s", exc)
        if routine:
            log.info(
                "DECISION routine_matched: %r -> %r", command, routine["instruction_or_steps"]
            )
            memory.bump_routine_hit(str(routine["trigger_phrase"]))
            self.speak(f"Running your {routine['trigger_phrase']} routine.")
            command = str(routine["instruction_or_steps"])

        shortcut: Any = None
        try:
            shortcut = brain.try_local_shortcut(command)
        except Exception as exc:
            log.warning("Local shortcut check failed: %s", exc)

        if isinstance(shortcut, dict) and shortcut.get("intent"):
            self._run_shortcut(shortcut, command, memory)
            return

        self._run_agent_command(command, memory)

    def _handle_learning_intent(self, intent_data: dict[str, Any], memory: MemoryStore) -> str:
        """Apply a personal-training phrase locally, with no API call."""
        intent = str(intent_data.get("intent", ""))
        target = str(intent_data.get("target", "")).strip()
        message = str(intent_data.get("message", "")).strip()
        try:
            if intent == "save_rule":
                rule_type = target or "preference"
                memory.save_learned_rule(message[:60], message, rule_type)
                log.info("DECISION rule_saved: type=%s rule=%r", rule_type, message)
                return f"Saved. I will remember: {message}."
            if intent == "save_routine":
                memory.save_custom_routine(target, message)
                log.info("DECISION routine_saved: trigger=%r instruction=%r", target, message)
                _refresh_stt_terms(memory)
                return f"Got it. When you say {target}, I will {message}."
            if intent == "speech_fix":
                if not target or not message:
                    return "I need both parts. Say: when I say X I mean Y."
                config.save_speech_correction(target, message)
                log.info("DECISION speech_fix_saved: %r -> %r", target, message)
                _refresh_stt_terms(memory)
                return f"Learned. I will hear {message} when you say {target}."
            if intent == "delete_rule":
                if target == "routine":
                    removed = memory.delete_custom_routine(message)
                elif target == "rule":
                    removed = memory.delete_learned_rule(message)
                else:
                    removed = memory.delete_learned_rule(message) or memory.delete_custom_routine(message)
                log.info("DECISION rule_deleted: kind=%s name=%r removed=%s", target, message, removed)
                return f"Forgot {message}." if removed else f"I had nothing saved as {message}."
            if intent == "list_learned":
                rules = memory.list_learned_rules()
                routines = memory.list_custom_routines()
                log.info("DECISION learned_listed: rules=%d routines=%d", len(rules), len(routines))
                if not rules and not routines:
                    return "You have not taught me anything yet."
                parts: list[str] = []
                if routines:
                    triggers = ", ".join(str(r["trigger_phrase"]) for r in routines[:6])
                    parts.append(f"{len(routines)} routine{'s' if len(routines) != 1 else ''}: {triggers}")
                if rules:
                    detail = "; ".join(
                        f"{r['trigger_or_topic']}: {str(r['rule_text'])[:60]}" for r in rules[:4]
                    )
                    parts.append(f"{len(rules)} rule{'s' if len(rules) != 1 else ''}: {detail}")
                return "I have learned " + ". ".join(parts) + "."
        except Exception as exc:
            log.exception("Learning intent failed: %s", exc)
            return "Sorry, I could not save that."
        return "Nothing to do."

    def _run_shortcut(self, intent_data: dict[str, Any], cmd: str, memory: MemoryStore) -> None:
        """Execute a zero-API local shortcut (the fast path)."""
        intent_name = str(intent_data.get("intent", "unknown"))
        log.info("INTENT: %s -> %s", intent_name, {k: v for k, v in intent_data.items() if k != "reply"})

        if intent_name == "stop_exit":
            self._safe_log(memory, cmd, "stop_exit", "Voice loop stop/sleep requested.")
            self._stop_exit(cmd)
            return

        if intent_name == "open_humanoid":
            reply = (
                "Opening the humanoid view."
                if self.open_humanoid()
                else "The humanoid view is not available on this system."
            )
        elif intent_name == "close_humanoid":
            self.close_humanoid()
            reply = "Back to the compact view."
        elif intent_name in {"save_rule", "save_routine", "delete_rule", "list_learned", "speech_fix"}:
            reply = self._handle_learning_intent(intent_data, memory)
        else:
            try:
                reply = actions.execute_intent(intent_data, memory_store=memory, confirmed=False)
            except Exception as exc:
                log.exception("Action execution failed: %s", exc)
                reply = "Sorry, something went wrong running that action."

        reply_str = str(reply or "Done.")
        needs_confirm = bool(intent_data.get("needs_confirmation")) or "please confirm" in reply_str.lower()
        if needs_confirm and "confirm" in reply_str.lower():
            self.pending_intent = intent_data
            self.pending_expires_at = time.monotonic() + CONFIRM_TIMEOUT_SECONDS
            self._set_state("confirm", "Waiting for yes/no")

        self._safe_log(memory, cmd, intent_name, reply_str)
        self.speak(reply_str)
        self._set_state("listening", "Done", overlay_state=overlay.DONE)

    def _run_agent_command(self, cmd: str, memory: MemoryStore) -> None:
        """Open-ended path: the planner chains tools until the task is really done."""
        log.info("AGENT: %s", cmd)
        try:
            result = brain.run_agent(
                cmd,
                confirm_cb=self._voice_confirm,
                yield_check=self._should_yield,
                memory_store=memory,
            )
        except Exception as exc:
            log.exception("Agent loop crashed: %s", exc)
            result = brain.AgentResult("error", "Sorry, I could not run that task.")

        if result.status == "error":
            log.warning("Agent unavailable (%s); falling back to single-shot routing.", result.summary)
            self._run_single_shot(cmd, memory)
            return

        if result.status == "yielded":
            log.info("Agent yielded after %s turn(s).", result.turns)
            self._safe_log(memory, cmd, "agent_yielded", "Stopped by user.")
            self.speak("Stopped.")
            self._set_state("listening", "Stopped", overlay_state=overlay.DONE)
            return

        log.info("AGENT %s after %s turn(s): %s", result.status, result.turns, result.transcript)
        self._safe_log(memory, cmd, f"agent_{result.status}", result.summary)
        self.speak(result.summary)
        self._set_state("listening", "Done", overlay_state=overlay.DONE)

    def _run_single_shot(self, cmd: str, memory: MemoryStore) -> None:
        """Legacy fixed-intent path, used only when tool calling is unavailable."""
        try:
            intent_data = brain.parse_intent(cmd, memory_store=memory)
        except Exception as exc:
            log.exception("Intent parsing failed: %s", exc)
            self.speak("Sorry, I could not process that right now.")
            return
        if not isinstance(intent_data, dict) or not intent_data.get("intent"):
            self.speak("Sorry, I did not understand that command.")
            return
        self._run_shortcut(intent_data, cmd, memory)

    def _voice_confirm(self, prompt: str) -> bool:
        """Speak a safety question and listen for a yes/no answer."""
        self.speak(prompt, force=True)
        self._set_state("confirm", "Waiting for yes/no")
        try:
            audio = self._record_once()
        except Exception as exc:
            log.warning("Confirmation capture failed: %s", exc)
            return False
        if not _has_audio(audio) or not self._verify_owner(audio):
            return False
        self._set_state("thinking", "Transcribing...")
        try:
            transcript = str(voice_engine.transcribe_audio(audio) or "").strip()
        except Exception as exc:
            log.warning("Confirmation transcription failed: %s", exc)
            return False
        log.info("CONFIRM HEARD: %s", transcript)
        return _classify_confirmation(transcript) == "yes"

    def _should_yield(self) -> bool:
        """True when the user asked to stop or took over the mouse/keyboard."""
        if self.stop_event.is_set() or self.paused:
            return True
        return actions.activity.user_active()

    def _load_wake_engine(self) -> Any:
        """Build the optional offline wake word engine (logs one line either way)."""
        try:
            self._wake_engine = wake_word_engine.create_engine()
        except Exception as exc:
            log.warning("Local wake word engine could not start: %s", exc)
            self._wake_engine = None
        return self._wake_engine

    def _run_loop(self) -> None:
        self._load_voice_profile()
        self._load_wake_engine()
        # Pre-warm local app index in background without slowing startup
        threading.Thread(target=app_registry.load_index, name="vethi-app-preload", daemon=True).start()
        db_path = Path(getattr(config, "MEMORY_DB_PATH", Path(config.BASE_DIR) / "vedhi_memory.db"))
        memory = MemoryStore(db_path=db_path)
        _refresh_stt_terms(memory)
        if getattr(config, "KNOWLEDGE_FOLDERS", None):
            threading.Thread(
                target=self._index_configured_knowledge,
                name="vethi-kb-preload",
                daemon=True,
            ).start()

        try:
            self._set_state("listening", "Listening")
            if self.announce:
                self.speak(f"{APP_TITLE} is online and listening.")

            while not self.stop_event.is_set():
                if self.pending_intent is not None and time.monotonic() > self.pending_expires_at:
                    log.info("Pending confirmation timed out.")
                    self.pending_intent = None
                    self.pending_expires_at = 0.0
                    self.speak("Confirmation timed out. Action cancelled.")

                force_now = self.force_listen_event.is_set()
                if force_now:
                    self.force_listen_event.clear()

                if self.paused and not force_now:
                    time.sleep(0.25)
                    continue

                self._set_state("listening", "Listening")
                local_wake = bool(self._wake_engine is not None and self._wake_engine.available)
                if local_wake:
                    try:
                        if not wake_word_engine.listen_for_wake_word(
                            self._wake_engine, stop_event=self.stop_event
                        ):
                            continue
                    except Exception as exc:
                        log.warning("Local wake word listen failed: %s", exc)
                        time.sleep(0.5)
                        continue
                    log.info("DECISION local_wake_word: detected, capturing the command")
                try:
                    audio = self._record_once()
                except Exception as exc:
                    log.warning("Microphone capture error: %s", exc)
                    time.sleep(0.6)
                    continue

                if not _has_audio(audio):
                    continue

                if not self._verify_owner(audio):
                    continue

                self._set_state("thinking", "Transcribing...")
                try:
                    transcript = str(voice_engine.transcribe_audio(audio) or "").strip()
                except Exception as exc:
                    log.warning("Transcription failed: %s", exc)
                    self._set_state("listening", "Listening")
                    continue

                if not transcript:
                    self._set_state("listening", "Listening")
                    continue

                log.info("HEARD: %s", transcript)

                if self.pending_intent is not None:
                    handled = self._handle_confirmation(transcript, memory)
                    if handled:
                        continue

                if force_now or local_wake:
                    command_text = _strip_wake_words(transcript) or transcript
                    self._handle_command(command_text, memory)
                    self.start_follow_up_window()
                    continue

                matched, remainder = _unpack_wake(voice_engine.matches_wake_word(transcript), transcript)
                if not matched:
                    if self.in_follow_up_window():
                        log.info("FOLLOW-UP: %s", transcript)
                        self._handle_command(transcript, memory)
                        self.start_follow_up_window()
                        continue
                    log.info("DECISION skip_utterance: no wake word in %r", transcript)
                    self._set_state("listening", "Listening")
                    continue

                if not remainder:
                    self.start_follow_up_window()
                    self.speak("Hi! I'm listening.")
                    try:
                        follow_audio = self._record_once()
                    except Exception as exc:
                        log.warning("Follow-up capture error: %s", exc)
                        continue
                    if not _has_audio(follow_audio) or not self._verify_owner(follow_audio):
                        continue
                    self._set_state("thinking", "Transcribing...")
                    try:
                        remainder = str(voice_engine.transcribe_audio(follow_audio) or "").strip()
                    except Exception as exc:
                        log.warning("Follow-up transcription failed: %s", exc)
                        continue
                    if not remainder:
                        continue
                    # Ignore if the user accidentally repeated only the wake word
                    _, cleaned_rem = _unpack_wake(voice_engine.matches_wake_word(remainder), remainder)
                    if cleaned_rem:
                        remainder = cleaned_rem

                self._handle_command(remainder, memory)
                self.start_follow_up_window()
        finally:
            try:
                memory.close()
            except Exception:
                pass
            log.info("Voice loop stopped cleanly.")


def _open_path(path: Path) -> None:
    try:
        if path.exists():
            os.startfile(str(path))  # type: ignore[attr-defined]
    except Exception as exc:
        log.warning("Could not open %s: %s", path, exc)


def run_app(console: bool = False, no_tray: bool = False, quiet: bool = False) -> int:
    _configure_logging(console=console)
    port = int(getattr(config, "SINGLE_INSTANCE_PORT", 47652))
    lock = SingleInstanceLock(port)
    if not lock.acquire():
        msg = f"{APP_TITLE} is already running (port {port} in use)."
        log.warning(msg)
        _safe_print(msg)
        return 0

    assistant = VethiAssistant(announce=not quiet)
    # One hidden Tk root for the whole process: HUD, overlay, humanoid view and
    # dialogs are all Toplevels on it, so no second interpreter can appear.
    if not ui_thread.ui_thread.start():
        log.warning("UI thread unavailable; running without windows.")
    overlay_view = overlay.VethiOverlay()
    overlay_view.start()
    assistant.attach_overlay(overlay_view)
    base_dir = Path(getattr(config, "BASE_DIR", Path(__file__).resolve().parent))
    log_path = Path(getattr(config, "LOG_PATH", base_dir / "vedhi_ai.log"))
    ensure_app_icon(base_dir / "vethi_icon.ico")

    try:
        if no_tray:
            _safe_print(f"=== {APP_TITLE} running (console mode, Ctrl+C to exit) ===")
            assistant.start()
            while not assistant.stop_event.is_set():
                time.sleep(0.3)
            return 0

        def on_exit(icon: pystray.Icon, _item: pystray.MenuItem) -> None:
            log.info("DECISION exit: tray menu")
            assistant.stop_event.set()
            icon.stop()

        menu = pystray.Menu(
            pystray.MenuItem(lambda _i: f"{APP_TITLE} ({assistant.status_text})", None, enabled=False),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem("Listen Now", lambda _i, _m: assistant.trigger_listen_now()),
            pystray.MenuItem("Type Command...", lambda _i, _m: assistant.prompt_text_command()),
            pystray.MenuItem("Morning Briefing", lambda _i, _m: assistant.run_text_command_async("morning briefing")),
            pystray.MenuItem(
                lambda _i: "Hide Vethi HUD" if (assistant.hud and assistant.hud.is_visible()) else "Show Vethi HUD",
                lambda _i, _m: assistant.hud.toggle() if assistant.hud else None,
            ),
            pystray.MenuItem(
                lambda _i: "Close Humanoid View" if assistant.humanoid_open else "Open Humanoid View",
                lambda _i, _m: assistant.toggle_humanoid(),
            ),
            pystray.MenuItem(
                lambda _i: "Resume Listening" if assistant.paused else "Pause Listening",
                lambda _i, _m: assistant.toggle_pause(),
            ),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem("Refresh App Index", lambda _i, _m: assistant.refresh_apps_async()),
            pystray.MenuItem("Index Knowledge Folder...", lambda _i, _m: assistant.index_knowledge_folder()),
            pystray.MenuItem("Connect Google (Gmail & Calendar)", lambda _i, _m: assistant.connect_google_async()),
            pystray.MenuItem("Test Voice", lambda _i, _m: threading.Thread(target=assistant.speak, args=(f"{APP_TITLE} is online and ready.",), daemon=True).start()),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem("View Vethi Avatar", lambda _i, _m: _open_path(base_dir / "vethi_avatar.png")),
            pystray.MenuItem("Open Progress Log", lambda _i, _m: _open_path(base_dir / "PROGRESS.txt")),
            pystray.MenuItem("Open Project Folder", lambda _i, _m: _open_path(base_dir)),
            pystray.MenuItem("Open Log File", lambda _i, _m: _open_path(log_path)),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem(f"Exit {APP_TITLE}", on_exit),
        )

        hud = VethiHUD(
            get_state=assistant.get_hud_state,
            on_listen=assistant.trigger_listen_now,
            on_type_cmd=assistant.prompt_text_command,
            on_briefing=lambda: assistant.run_text_command_async("morning briefing"),
            avatar_path=base_dir / "vethi_avatar.png",
        )
        assistant.attach_hud(hud)
        hud.show()

        icon = pystray.Icon(
            "vethi_ai_desktop",
            make_tray_image("listening"),
            f"{APP_TITLE} - Starting...",
            menu,
        )
        assistant.attach_icon(icon)
        assistant.start()
        icon.run()
        return 0
    except KeyboardInterrupt:
        return 0
    finally:
        if assistant.hud is not None:
            assistant.hud.close()
        if assistant.overlay is not None:
            assistant.overlay.close()
        if assistant.humanoid is not None:
            assistant.humanoid.close()
        assistant.stop()
        ui_thread.ui_thread.stop()
        lock.release()
        log.info("DECISION exit: shutdown complete")


def main() -> int:
    parser = argparse.ArgumentParser(description=APP_TITLE)
    parser.add_argument("--console", action="store_true", help="Print logs to console.")
    parser.add_argument("--no-tray", action="store_true", help="Run without system tray icon.")
    parser.add_argument("--quiet", action="store_true", help="Skip startup spoken greeting.")
    args = parser.parse_args()
    return run_app(console=args.console, no_tray=args.no_tray, quiet=args.quiet)


if __name__ == "__main__":
    raise SystemExit(main())
