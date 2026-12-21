"""Windows 11 desktop automation and intent execution engine for Vedhi AI."""

from __future__ import annotations

import ctypes
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.parse
import urllib.request
import webbrowser
from datetime import datetime
from pathlib import Path
from typing import Any

import comtypes
import psutil
import pyautogui
import pygetwindow as gw
import pyperclip
import screen_brightness_control as sbc
from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume

import app_connectors
import app_registry
import brain
import config
import deliverables
import google_workspace
import tools
from memory_store import MemoryStore

logger = config.setup_logging()

pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0.05

_DEFAULT_URLS: dict[str, str] = {
    "gmail": "https://mail.google.com/",
    "youtube": "https://www.youtube.com/",
    "gemini": "https://gemini.google.com/",
    "linkedin": "https://www.linkedin.com/feed/",
    "calendar": "https://calendar.google.com/",
    "google calendar": "https://calendar.google.com/",
    "whatsapp": "https://web.whatsapp.com/",
    "whatsapp web": "https://web.whatsapp.com/",
    "github": "https://github.com/",
}

_DEFAULT_ALLOWED_TYPING_APPS = [
    "whatsapp",
    "notepad",
    "chrome",
    "edge",
    "cursor",
    "grok build",
    "word",
    "linkedin",
]

_SENSITIVE_WINDOW_KEYWORDS = (".env", "keys.txt", "credentials.json", "token.json", "password", "1password", "bitwarden")
_SENSITIVE_FILE_NAMES = {".env", "keys.txt", "credentials.json", "token.json"}

_ALLOWED_KEYS: set[str] = (
    {"ctrl", "alt", "shift", "win", "enter", "tab", "esc", "space", "backspace", "delete",
     "up", "down", "left", "right", "home", "end", "pageup", "pagedown", "insert"}
    | {f"f{n}" for n in range(1, 13)}
    | set("abcdefghijklmnopqrstuvwxyz")
    | set("0123456789")
)


class _POINT(ctypes.Structure):
    _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]


class UserActivityMonitor:
    """Detect real user input so a running agent can yield immediately.

    Cursor movement or Escape counts as "the user took over". Input our own
    automation produces is ignored for a short cooldown after each tool call.
    No-ops on non-Windows platforms.
    """

    def __init__(self, move_threshold: int = 25, automation_cooldown: float = 0.9) -> None:
        self.move_threshold = int(move_threshold)
        self.automation_cooldown = float(automation_cooldown)
        self._user32 = ctypes.windll.user32 if sys.platform == "win32" else None
        self._baseline: tuple[int, int] | None = None
        self._ignore_until = 0.0
        self._resync_pending = False

    def mark_automation(self, seconds: float | None = None) -> None:
        """Ignore input for the cooldown and re-anchor the cursor baseline.

        The baseline is refreshed now and again when the cooldown expires, so a
        tool that moves the cursor for longer than the cooldown cannot look like
        the user taking over.
        """
        cooldown = self.automation_cooldown if seconds is None else float(seconds)
        self._ignore_until = time.monotonic() + cooldown
        self._baseline = self._cursor()
        self._resync_pending = True

    def snapshot(self) -> None:
        self._baseline = self._cursor()
        self._resync_pending = False

    def _cursor(self) -> tuple[int, int] | None:
        if self._user32 is None:
            return None
        try:
            point = _POINT()
            if not self._user32.GetCursorPos(ctypes.byref(point)):
                return None
            return int(point.x), int(point.y)
        except Exception:
            return None

    def _escape_pressed(self) -> bool:
        if self._user32 is None:
            return False
        try:
            return bool(self._user32.GetAsyncKeyState(0x1B) & 0x8000)
        except Exception:
            return False

    def user_active(self) -> bool:
        if time.monotonic() < self._ignore_until:
            # Track our own movement so the cooldown ends on the real position.
            self._baseline = self._cursor()
            return False
        position = self._cursor()
        if position is None:
            return False
        if self._resync_pending:
            # First look after automation: adopt this position as the baseline,
            # but still honour Escape on this poll.
            self._resync_pending = False
            self._baseline = position
            return self._escape_pressed()
        if self._baseline is None:
            self._baseline = position
            return False
        moved = abs(position[0] - self._baseline[0]) + abs(position[1] - self._baseline[1])
        if moved >= self.move_threshold:
            self._baseline = position
            return True
        return self._escape_pressed()


activity = UserActivityMonitor()


def describe_environment(include_screen: bool = True) -> str:
    """Local OBSERVE snapshot: clock, active window, open windows, screen size."""
    parts = [f"[OBSERVE] {datetime.now():%Y-%m-%d %H:%M:%S} ({datetime.now():%A})"]
    try:
        active = gw.getActiveWindow()
        title = (getattr(active, "title", "") or "").strip() if active else ""
        parts.append(f"active window: {title or 'unknown'}")
    except Exception as exc:
        parts.append(f"active window: unavailable ({exc})")
    try:
        titles = [t.strip() for t in gw.getAllTitles() if t and t.strip()]
        parts.append("open windows: " + (", ".join(titles[:8]) if titles else "none"))
    except Exception:
        pass
    if include_screen:
        try:
            width, height = pyautogui.size()
            parts.append(f"screen: {width}x{height}")
        except Exception:
            pass
    return "\n".join(parts)


def _get_url_map() -> dict[str, str]:
    merged = dict(_DEFAULT_URLS)
    configured = getattr(config, "URL_SHORTCUTS", {})
    if isinstance(configured, dict):
        for k, v in configured.items():
            if isinstance(k, str) and isinstance(v, str) and v.startswith(("http://", "https://")):
                merged[k.strip().lower()] = v.strip()
    return merged


def _get_allowed_typing_apps() -> list[str]:
    configured = getattr(config, "ALLOWED_TYPING_APPS", _DEFAULT_ALLOWED_TYPING_APPS)
    apps = [str(a).strip().lower() for a in configured if str(a).strip()]
    if "cursor" in apps and "grok build" not in apps:
        apps.append("grok build")
    return apps or list(_DEFAULT_ALLOWED_TYPING_APPS)


def _normalize_phone(phone: str) -> str:
    digits = re.sub(r"\D", "", phone or "")
    if len(digits) == 10:
        return "91" + digits
    if 11 <= len(digits) <= 15:
        return digits
    return ""


def _resolve_app_executable(candidates: list[str]) -> str | None:
    for item in candidates:
        expanded = os.path.expandvars(item)
        if Path(expanded).exists():
            return expanded
        found = shutil.which(expanded)
        if found:
            return found
    return None


def _is_sensitive_path(path: Path) -> bool:
    name = path.name.lower()
    return (
        name in _SENSITIVE_FILE_NAMES
        or (name.startswith(".env.") and name != ".env.example")
        or name.endswith((".npy", ".pem", ".key"))
    )


def open_url(target: str) -> str:
    clean = (target or "").strip()
    if not clean:
        return "Please tell me which website to open."

    url_map = _get_url_map()
    key = clean.lower().replace("www.", "").strip()
    url = url_map.get(key)

    if not url:
        for alias, mapped in url_map.items():
            if alias in key:
                url = mapped
                break

    if not url:
        if key.startswith(("http://", "https://")):
            url = clean
        elif re.match(r"^[a-z0-9.-]+\.[a-z]{2,}(/.*)?$", key):
            url = "https://" + clean
        else:
            return f"I don't recognize the website '{clean}'."

    try:
        webbrowser.open(url, new=2)
        return f"Opening {clean}."
    except Exception as exc:
        logger.error("Failed to open URL %s: %s", url, exc)
        return f"Sorry, I could not open {clean}."


def _find_first_youtube_video_id(query: str) -> str | None:
    search_url = "https://www.youtube.com/results?search_query=" + urllib.parse.quote_plus(query)
    req = urllib.request.Request(
        search_url,
        headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"},
    )
    try:
        with urllib.request.urlopen(req, timeout=4.0) as resp:
            html = resp.read().decode("utf-8", errors="ignore")
        match = re.search(r'"videoId":"([a-zA-Z0-9_-]{11})"', html)
        return match.group(1) if match else None
    except Exception as exc:
        logger.warning("YouTube video ID lookup failed: %s", exc)
        return None


def youtube_search(query: str, play: bool = False) -> str:
    clean = (query or "").strip()
    if not clean:
        return open_url("youtube")
    if play:
        video_id = _find_first_youtube_video_id(clean)
        if video_id:
            watch_url = f"https://www.youtube.com/watch?v={video_id}&autoplay=1"
            try:
                webbrowser.open(watch_url, new=2)
                return f"Playing {clean} on YouTube."
            except Exception as exc:
                logger.error("YouTube play failed: %s", exc)
    url = "https://www.youtube.com/results?search_query=" + urllib.parse.quote_plus(clean)
    try:
        webbrowser.open(url, new=2)
        return f"Searching YouTube for {clean}."
    except Exception as exc:
        logger.error("YouTube search failed: %s", exc)
        return "Sorry, I could not open YouTube search."


def _wait_for_window(keyword: str, timeout: float = 5.0, interval: float = 0.15) -> Any | None:
    """Poll until a window containing keyword becomes active or exists, then focus it."""
    target = (keyword or "").strip().lower()
    if not target:
        return None
    deadline = time.monotonic() + max(0.5, timeout)
    while time.monotonic() < deadline:
        try:
            active = gw.getActiveWindow()
            if active and target in (getattr(active, "title", "") or "").lower():
                return active
            for win in gw.getAllWindows():
                title = (getattr(win, "title", "") or "").lower()
                if target in title:
                    try:
                        if getattr(win, "isMinimized", False):
                            win.restore()
                        win.activate()
                    except Exception:
                        pass
                    time.sleep(0.08)
                    return win
        except Exception:
            pass
        time.sleep(interval)
    return None


def focus_window(query: str) -> str:
    """Bring an already-open window matching query to the front."""
    clean = (query or "").strip()
    if not clean:
        return "Which window should I switch to?"
    win = _wait_for_window(clean, timeout=0.6, interval=0.1)
    if win is not None:
        return f"Switched to {getattr(win, 'title', clean)}."
    return f"I couldn't find an open window matching '{clean}'."


def maximize_window(title: str = "") -> str:
    """Maximize the window matching title, else the active window."""
    clean = (title or "").strip()
    win = _wait_for_window(clean, timeout=0.8, interval=0.1) if clean else None
    if win is None:
        try:
            win = gw.getActiveWindow()
        except Exception as exc:
            logger.warning("getActiveWindow failed: %s", exc)
            win = None
    if win is None:
        return "There is no window to maximize."

    try:
        if getattr(win, "isMinimized", False):
            win.restore()
        win.maximize()
        win.activate()
        label = (getattr(win, "title", "") or clean or "the active window").strip()
        return f"Maximized {label}."
    except Exception as exc:
        logger.error("Maximize failed: %s", exc)
        return "Sorry, I could not maximize that window."


def web_search(query: str, engine: str = "google") -> str:
    """Open an instant web search on Google, GitHub, Wikipedia, Maps, or YouTube."""
    clean = (query or "").strip()
    if not clean:
        return "What should I search for?"
    eng = (engine or "google").strip().lower()
    encoded = urllib.parse.quote_plus(clean)
    if eng == "youtube":
        return youtube_search(clean, play=False)
    urls = {
        "google": f"https://www.google.com/search?q={encoded}",
        "github": f"https://github.com/search?q={encoded}",
        "wikipedia": f"https://en.wikipedia.org/wiki/Special:Search?search={encoded}",
        "maps": f"https://www.google.com/maps/search/{encoded}",
        "stackoverflow": f"https://stackoverflow.com/search?q={encoded}",
        "reddit": f"https://www.reddit.com/search/?q={encoded}",
        "perplexity": f"https://www.perplexity.ai/search?q={encoded}",
    }
    url = urls.get(eng, urls["google"])
    try:
        webbrowser.open(url, new=2)
        return f"Searching {eng.title()} for {clean}."
    except Exception as exc:
        logger.error("Web search failed (%s): %s", eng, exc)
        return f"Sorry, I could not search {eng} right now."


def ask_ai_app(app_name: str, prompt: str = "") -> str:
    """Connect Vethi internally to other AI apps (Claude, ChatGPT, Gemini, Copilot)."""
    app_key = (app_name or "claude").strip().lower()
    clean_prompt = (prompt or "").strip()

    if clean_prompt:
        try:
            pyperclip.copy(clean_prompt)
        except Exception as exc:
            logger.warning("Could not copy prompt to clipboard: %s", exc)

    # Prefer desktop app when installed, else open web app
    launch_reply = open_app(app_key)
    if "couldn't find" in launch_reply.lower() or "could not" in launch_reply.lower():
        if app_key in {"claude", "chatgpt", "gemini", "perplexity"}:
            open_url(app_key)
        else:
            open_url("chatgpt")
        label = app_key.title()
    else:
        label = app_key.title()

    if clean_prompt:
        # Try fast paste if an allowed AI window comes into focus quickly
        win = _wait_for_window(app_key, timeout=2.2, interval=0.15)
        if win is not None and is_typing_allowed_in_window(getattr(win, "title", "")):
            return f"Opened {label} and copied your prompt to the clipboard. Press Ctrl+V and Enter."
        return f"Opened {label} and copied your prompt to the clipboard."
    return f"Opened {label}."


def take_screenshot() -> str:
    """Save a timestamped PNG screenshot to Pictures/VethiScreenshots."""
    try:
        import mss
        from PIL import Image

        out_dir = Path.home() / "Pictures" / "VethiScreenshots"
        out_dir.mkdir(parents=True, exist_ok=True)
        fname = f"vethi_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
        out_path = out_dir / fname
        with mss.mss() as sct:
            mon = sct.monitors[1] if len(sct.monitors) > 1 else sct.monitors[0]
            shot = sct.grab(mon)
            img = Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX")
            img.save(out_path, format="PNG")
        return f"Screenshot saved as {fname}."
    except Exception as exc:
        logger.error("Screenshot failed: %s", exc)
        return "Sorry, I could not take a screenshot."


def morning_briefing(memory_store: MemoryStore | None = None) -> str:
    """Concise spoken daily briefing: time, date, PC health, and unread Gmail count."""
    now = datetime.now()
    time_str = now.strftime("%I:%M %p").lstrip("0")
    date_str = now.strftime("%A, %B %d")
    status = get_system_status()
    parts = [f"It is {time_str} on {date_str}.", status]

    if google_workspace.is_google_configured():
        try:
            mail_creds = google_workspace.get_credentials(interactive=False)
            if mail_creds and getattr(mail_creds, "valid", False):
                mail_summary = google_workspace.check_gmail(max_results=3)
                parts.append(mail_summary)
        except Exception as exc:
            logger.debug("Briefing Gmail skipped: %s", exc)

    try:
        app_count = len(app_registry.load_index())
        parts.append(f"{app_count} laptop apps are connected.")
    except Exception:
        pass

    return " ".join(parts)


def open_app(target: str) -> str:
    key = (target or "").strip().lower()
    if not key:
        return "Please tell me which app to open."

    local_app = os.environ.get("LOCALAPPDATA", "")
    prog_files = os.environ.get("PROGRAMFILES", r"C:\Program Files")
    prog_x86 = os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)")

    try:
        if any(name in key for name in ("cursor", "grok build", "grok")):
            exe = _resolve_app_executable([
                "grok-build",
                "cursor",
                rf"{local_app}\Programs\Grok Build\Grok Build.exe",
                rf"{local_app}\Programs\cursor\Cursor.exe",
                rf"{local_app}\Programs\Cursor\Cursor.exe",
            ])
            if exe:
                subprocess.Popen([exe], shell=False)
                return "Opening Cursor."
            return "I could not find Cursor or Grok Build installed."

        if any(name in key for name in ("vscode", "vs code", "visual studio code")):
            exe = _resolve_app_executable([
                "code",
                "code.cmd",
                rf"{local_app}\Programs\Microsoft VS Code\Code.exe",
                rf"{prog_files}\Microsoft VS Code\Code.exe",
            ])
            if exe:
                subprocess.Popen([exe], shell=False)
                return "Opening VS Code."
            return "I could not find VS Code installed."

        if "chrome" in key:
            exe = _resolve_app_executable([
                "chrome",
                rf"{prog_files}\Google\Chrome\Application\chrome.exe",
                rf"{prog_x86}\Google\Chrome\Application\chrome.exe",
            ])
            if exe:
                subprocess.Popen([exe], shell=False)
            else:
                os.startfile("chrome")
            return "Opening Google Chrome."

        if "edge" in key:
            exe = _resolve_app_executable([
                "msedge",
                rf"{prog_x86}\Microsoft\Edge\Application\msedge.exe",
                rf"{prog_files}\Microsoft\Edge\Application\msedge.exe",
            ])
            if exe:
                subprocess.Popen([exe], shell=False)
            else:
                os.startfile("msedge")
            return "Opening Microsoft Edge."

        if "whatsapp" in key:
            try:
                os.startfile("whatsapp:")
                return "Opening WhatsApp Desktop."
            except OSError:
                return open_url("whatsapp")

        if "phone link" in key or "phonelink" in key or "your phone" in key:
            os.startfile("ms-phone:")
            return "Opening Phone Link."

        if "kde connect" in key or "kdeconnect" in key:
            exe = _resolve_app_executable([
                "kdeconnect-app",
                rf"{prog_files}\KDE Connect\bin\kdeconnect-app.exe",
            ])
            if exe:
                subprocess.Popen([exe], shell=False)
                return "Opening KDE Connect."

        if "notepad" in key:
            subprocess.Popen(["notepad.exe"], shell=False)
            return "Opening Notepad."

        if "calc" in key:
            subprocess.Popen(["calc.exe"], shell=False)
            return "Opening Calculator."

        if "explorer" in key or "files" in key or "file manager" in key:
            subprocess.Popen(["explorer.exe"], shell=False)
            return "Opening File Explorer."

        if "terminal" in key or "powershell" in key:
            exe = _resolve_app_executable(["wt.exe", "powershell.exe"]) or "powershell.exe"
            subprocess.Popen([exe], shell=False)
            return "Opening Windows Terminal."

        # Dynamic discovery via cached local app_registry (covers all installed Windows apps)
        ok, reg_msg = app_registry.launch_app(key)
        if ok:
            return reg_msg

        if key in _get_url_map():
            return open_url(key)

        return reg_msg
    except Exception as exc:
        logger.error("Failed to open app %s: %s", target, exc)
        return f"Sorry, I could not open {target}."


def _paste_text_safely(text: str) -> None:
    prev_clip = None
    try:
        prev_clip = pyperclip.paste()
    except Exception:
        prev_clip = None

    pyperclip.copy(text)
    time.sleep(0.08)
    pyautogui.hotkey("ctrl", "v")
    time.sleep(0.15)

    if prev_clip is not None:
        try:
            pyperclip.copy(prev_clip)
        except Exception:
            pass


def is_typing_allowed_in_window(title: str) -> bool:
    clean = (title or "").strip().lower()
    if not clean:
        return False
    if any(secret in clean for secret in _SENSITIVE_WINDOW_KEYWORDS):
        return False
    return any(app in clean for app in _get_allowed_typing_apps())


def type_text_in_active_app(text: str, press_enter: bool = False) -> str:
    """Safely type dictated text only into user-allowed active foreground windows."""
    payload = (text or "").strip()
    if not payload:
        return "There is no text to type."

    try:
        win = gw.getActiveWindow()
    except Exception as exc:
        logger.error("getActiveWindow failed: %s", exc)
        return "I couldn't verify the active window."

    title = getattr(win, "title", "") if win else ""
    if not is_typing_allowed_in_window(title):
        return f"Typing blocked for safety in '{title or 'unknown window'}'. Switch to an allowed app first."

    try:
        _paste_text_safely(payload)
        if press_enter:
            pyautogui.press("enter")
        return f"Typed text into {title}."
    except Exception as exc:
        logger.error("Typing failed: %s", exc)
        return "Sorry, I could not type into that app."


def press_keys_in_active_app(keys: str) -> str:
    """Send a whitelisted key combination to the active allowlisted window."""
    combo = [part.strip().lower() for part in re.split(r"[+\s]+", keys or "") if part.strip()]
    if not combo:
        return "Which keys should I press?"
    unknown = [key for key in combo if key not in _ALLOWED_KEYS]
    if unknown:
        return f"I won't send the key(s) {', '.join(unknown)}."

    try:
        win = gw.getActiveWindow()
    except Exception as exc:
        logger.error("getActiveWindow failed: %s", exc)
        return "I couldn't verify the active window."

    title = (getattr(win, "title", "") or "") if win else ""
    if not is_typing_allowed_in_window(title):
        return f"Key presses are blocked for safety in '{title or 'unknown window'}'. Switch to an allowed app first."

    try:
        pyautogui.hotkey(*combo)
        return f"Pressed {'+'.join(combo)} in {title}."
    except Exception as exc:
        logger.error("Key press failed: %s", exc)
        return "Sorry, I could not send those keys."


def whatsapp_action(
    target: str,
    message: str,
    memory_store: MemoryStore | None = None,
    send_now: bool = False,
    confirmed: bool = False,
) -> str:
    """Draft or (when explicitly confirmed + enabled) send a WhatsApp message."""
    clean_msg = (message or "").strip()
    clean_target = (target or "").strip()
    if not clean_msg:
        return "What message should I prepare for WhatsApp?"

    contact = memory_store.find_contact(clean_target) if (memory_store and clean_target) else None
    display_name = contact["name"] if contact else (clean_target or "your contact")
    phone = _normalize_phone(contact["phone"]) if (contact and contact.get("phone")) else _normalize_phone(clean_target)

    auto_send_enabled = bool(getattr(config, "AUTO_SEND_WHATSAPP", False))
    require_confirm = bool(getattr(config, "REQUIRE_CONFIRM_BEFORE_SEND", True))

    if send_now and require_confirm and not confirmed:
        return f"Ready to send WhatsApp to {display_name}: '{clean_msg}'. Please confirm first."

    can_auto_send = send_now and auto_send_enabled and (confirmed or not require_confirm)

    try:
        pyperclip.copy(clean_msg)
    except Exception:
        pass

    encoded_msg = urllib.parse.quote(clean_msg)
    poll_timeout = float(getattr(config, "WHATSAPP_POLL_TIMEOUT", 5.0))
    poll_interval = float(getattr(config, "WHATSAPP_POLL_INTERVAL", 0.15))

    already_open = _wait_for_window("whatsapp", timeout=0.2, interval=0.05) is not None
    try:
        if phone:
            os.startfile(f"whatsapp://send?phone={phone}&text={encoded_msg}")
        elif not already_open:
            os.startfile("whatsapp:")
    except OSError:
        if phone:
            webbrowser.open(f"https://web.whatsapp.com/send?phone={phone}&text={encoded_msg}", new=2)
        else:
            webbrowser.open("https://web.whatsapp.com/", new=2)

    if can_auto_send and phone:
        wait_cap = 1.6 if already_open else poll_timeout
        win = _wait_for_window("whatsapp", timeout=wait_cap, interval=poll_interval)
        if win is not None:
            time.sleep(0.35 if already_open else 0.75)
            try:
                pyautogui.press("enter")
                return f"Sent WhatsApp message to {display_name}."
            except Exception as exc:
                logger.error("WhatsApp auto-send press Enter failed: %s", exc)
        return f"Opened WhatsApp for {display_name}, please press Enter to send."

    if can_auto_send and not phone and clean_target:
        win = _wait_for_window("whatsapp", timeout=poll_timeout, interval=poll_interval)
        if win is not None:
            try:
                pyautogui.hotkey("ctrl", "f")
                time.sleep(0.18)
                _paste_text_safely(display_name)
                time.sleep(0.45)
                pyautogui.press("enter")
                time.sleep(0.25)
                _paste_text_safely(clean_msg)
                time.sleep(0.12)
                pyautogui.press("enter")
                return f"Sent WhatsApp message to {display_name}."
            except Exception as exc:
                logger.error("WhatsApp contact-search auto-send failed: %s", exc)

    if phone:
        return f"Opened WhatsApp draft for {display_name}. Review and press Enter to send."
    return (
        f"Opened WhatsApp and copied the message for {display_name} to your clipboard. "
        f"Select the chat, paste with Ctrl+V, and press Enter."
    )


def draft_linkedin_post(topic_or_text: str) -> str:
    """Draft a LinkedIn post, copy to clipboard, and open LinkedIn for manual review."""
    raw = (topic_or_text or "").strip()
    if not raw:
        return "What should the LinkedIn post be about?"

    draft = raw
    if len(raw) < 120 and config.GEMINI_API_KEY and config.is_key_configured(config.GEMINI_API_KEY):
        generated = brain._gemini_generate(
            "Write a short, professional, authentic LinkedIn post (under 120 words, 3 concise hashtags, "
            f"no placeholder brackets) based on this idea:\n{raw}"
        )
        if generated and not generated.startswith(("Gemini ", "Sorry,")):
            draft = generated

    try:
        pyperclip.copy(draft)
    except Exception as exc:
        logger.warning("Clipboard copy failed for LinkedIn draft: %s", exc)

    open_url("linkedin")
    return "Drafted your LinkedIn post, copied it to the clipboard, and opened LinkedIn for review."


def draft_gmail(target: str, message: str) -> str:
    """Create a Gmail draft from a recipient and body. Never sends anything."""
    to_addr = (target or "").strip()
    body = (message or "").strip()

    if "@" not in to_addr:
        return "Tell me the email address to draft to, for example 'draft an email to name@example.com about the invoice'."

    subject = ""
    if "|" in body:
        subject, body = (part.strip() for part in body.split("|", 1))
    if not subject:
        subject = " ".join(body.split()[:8]).strip(" .,:;") or "Message from VETHI AI"
    if not body:
        body = subject

    return google_workspace.create_gmail_draft(to_addr, subject, body)


def delete_file_safe(path: str) -> str:
    """Delete one file, only inside the safe search folders. Callers must confirm first."""
    raw = (path or "").strip()
    if not raw:
        return "Which file should I delete?"

    candidate = Path(os.path.expandvars(os.path.expanduser(raw)))
    if not candidate.exists():
        return f"I couldn't find '{raw}'."
    if _is_sensitive_path(candidate):
        return "That file is protected, so I won't delete it."

    search_dirs = [Path(directory).resolve() for directory in getattr(config, "SAFE_SEARCH_DIRS", [])]
    if not search_dirs:
        return "No safe folders are configured, so I won't delete anything."
    try:
        resolved = candidate.resolve()
    except OSError:
        resolved = candidate
    if not any(str(resolved).startswith(str(directory) + os.sep) for directory in search_dirs):
        return "I only delete files inside Desktop, Documents or Downloads."

    if not resolved.is_file():
        return "I only delete single files, not folders."

    try:
        resolved.unlink()
        return f"Deleted {resolved.name}."
    except OSError as exc:
        logger.error("Delete failed for %s: %s", resolved, exc)
        return f"Sorry, I could not delete {resolved.name}."


def open_in_foreground(path: Path) -> str:
    """Open a file with its default app, then bring that window to the front."""
    try:
        os.startfile(str(path))  # type: ignore[attr-defined]
    except Exception as exc:
        logger.error("Could not open %s: %s", path, exc)
        return "I saved it, but could not open it automatically."

    win = _wait_for_window(path.stem[:24], timeout=8.0, interval=0.2)
    if win is None:
        return "It should be open in front of you now."
    try:
        if getattr(win, "isMinimized", False):
            win.restore()
        win.maximize()
        win.activate()
    except Exception as exc:
        logger.warning("Could not maximize %s: %s", path.name, exc)
    return "It is open in the foreground."


def compile_deliverable(
    kind: str,
    filename: str = "",
    title: str = "",
    columns: list[str] | None = None,
    rows: list[list[Any]] | None = None,
    sections: list[dict[str, Any]] | None = None,
) -> str:
    """Build an .xlsx/.docx deliverable from verified data and open it in front."""
    try:
        path = deliverables.compile_deliverable(
            kind,
            filename=filename,
            title=title,
            columns=columns,
            rows=rows,
            sections=sections,
        )
    except ValueError as exc:
        return str(exc)
    except Exception as exc:
        logger.error("Deliverable build failed: %s", exc)
        return "Sorry, I could not build that file."

    return f"Saved {path.name} in {path.parent}. {open_in_foreground(path)}"


def _get_volume_interface():
    speakers = AudioUtilities.GetSpeakers()
    endpoint = getattr(speakers, "EndpointVolume", None)
    if endpoint is not None:
        return endpoint
    interface = speakers.Activate(IAudioEndpointVolume._iid_, comtypes.CLSCTX_ALL, None)
    return ctypes.cast(interface, ctypes.POINTER(IAudioEndpointVolume))


def get_system_status() -> str:
    cpu = psutil.cpu_percent(interval=0.2)
    ram = psutil.virtual_memory().percent
    batt = psutil.sensors_battery()
    if batt is not None:
        plugged = "charging" if batt.power_plugged else "on battery"
        return f"CPU is at {cpu:.0f}%, RAM at {ram:.0f}%, battery at {batt.percent:.0f}% ({plugged})."
    return f"CPU is at {cpu:.0f}%, RAM at {ram:.0f}%."


def safe_search_files(query: str, max_results: int = 5) -> list[Path]:
    """Search for matching files strictly inside SAFE_SEARCH_DIRS, skipping ignored/sensitive entries."""
    q = (query or "").strip().lower()
    if not q:
        return []

    search_dirs = list(getattr(config, "SAFE_SEARCH_DIRS", []))
    if not search_dirs:
        home = Path.home()
        search_dirs = [p for p in (home / "Desktop", home / "Documents", home / "Downloads") if p.exists()]

    ignored = {d.lower() for d in getattr(config, "IGNORED_DIR_NAMES", {"venv", ".venv", ".git", "node_modules", "__pycache__", "AppData"})}
    matches: list[Path] = []

    for base in search_dirs:
        base_path = Path(base)
        if not base_path.exists():
            continue
        for root, dirs, files in os.walk(base_path):
            dirs[:] = [d for d in dirs if d.lower() not in ignored]
            for fname in files:
                fpath = Path(root) / fname
                if _is_sensitive_path(fpath):
                    continue
                if q in fname.lower():
                    matches.append(fpath)
                    if len(matches) >= max_results:
                        return matches
    return matches


def system_control(action: str, value: str = "") -> str:
    """Execute Windows audio, brightness, battery/status, media, window, or safe file actions."""
    act = (action or "").strip().lower()
    val = (value or "").strip()

    try:
        if act in {"mute", "unmute", "volume_up", "volume_down", "volume_set"}:
            comtypes.CoInitialize()
            try:
                vol = _get_volume_interface()
                if act == "mute":
                    vol.SetMute(1, None)
                    return "Audio muted."
                if act == "unmute":
                    vol.SetMute(0, None)
                    return "Audio unmuted."
                current = float(vol.GetMasterVolumeLevelScalar())
                if act == "volume_up":
                    new_level = min(1.0, current + 0.1)
                elif act == "volume_down":
                    new_level = max(0.0, current - 0.1)
                else:
                    match = re.search(r"\d+", val)
                    pct = max(0, min(100, int(match.group(0)))) if match else 50
                    new_level = pct / 100.0
                vol.SetMasterVolumeLevelScalar(new_level, None)
                return f"Volume set to {int(round(new_level * 100))}%."
            finally:
                comtypes.CoUninitialize()

        if act in {"brightness_up", "brightness_down", "brightness_set"}:
            current_list = sbc.get_brightness(display=0)
            curr = int(current_list[0]) if isinstance(current_list, list) and current_list else int(current_list)
            if act == "brightness_up":
                new_b = min(100, curr + 15)
            elif act == "brightness_down":
                new_b = max(10, curr - 15)
            else:
                match = re.search(r"\d+", val)
                new_b = max(10, min(100, int(match.group(0)))) if match else curr
            sbc.set_brightness(new_b, display=0)
            return f"Brightness set to {new_b}%."

        if act in {"battery", "status", "system_status", "cpu", "ram"}:
            return get_system_status()

        if act in {"play_pause", "media_play_pause", "pause", "play"}:
            pyautogui.press("playpause")
            return "Toggled media playback."
        if act in {"next", "next_track", "media_next"}:
            pyautogui.press("nexttrack")
            return "Skipped to next track."
        if act in {"prev", "previous", "previous_track", "media_prev"}:
            pyautogui.press("prevtrack")
            return "Went to previous track."

        if act == "minimize":
            win = gw.getActiveWindow()
            if win:
                win.minimize()
                return "Minimized the active window."
            return "No active window found."

        if act == "maximize":
            win = gw.getActiveWindow()
            if win:
                win.maximize()
                return "Maximized the active window."
            return "No active window found."

        if act == "close_window":
            win = gw.getActiveWindow()
            if win:
                title = win.title
                win.close()
                return f"Closed {title}."
            return "No active window found."

        if act in {"list_windows", "windows"}:
            titles = [t.strip() for t in gw.getAllTitles() if t and t.strip()]
            return "Open windows: " + (", ".join(titles[:8]) if titles else "none detected.")

        if act in {"focus_window", "switch_window", "switch_to"}:
            return focus_window(val)

        if act == "show_desktop":
            pyautogui.hotkey("win", "d")
            return "Toggled desktop view."

        if act == "snap_left":
            pyautogui.hotkey("win", "left")
            return "Snapped window to the left."

        if act == "snap_right":
            pyautogui.hotkey("win", "right")
            return "Snapped window to the right."

        if act == "screenshot":
            return take_screenshot()

        if act == "lock_pc":
            ctypes.windll.user32.LockWorkStation()
            return "Locking your PC."

        if act == "refresh_apps":
            index = app_registry.refresh_index()
            return f"Refreshed app index. {len(index)} laptop apps are now connected."

        if act == "list_apps":
            apps = app_registry.list_apps(val, limit=12)
            return ("Connected apps: " + ", ".join(apps)) if apps else "No matching apps found."

        if act == "timer":
            return tools.start_timer(val, label="Timer")
        if act == "pomodoro":
            return tools.start_timer(val or "25 minutes", label="Focus Pomodoro")
        if act == "reminder":
            if "|" in val:
                dur, label = val.split("|", 1)
                return tools.start_timer(dur.strip(), label=label.strip() or "Reminder")
            return tools.start_timer(val, label="Reminder")
        if act == "list_timers":
            return tools.list_active_timers()
        if act == "cancel_timers":
            return tools.cancel_all_timers()
        if act == "calculate":
            return tools.safe_calculate(val)
        if act == "read_clipboard":
            return tools.read_clipboard_local()
        if act == "copy_timestamp":
            return tools.copy_timestamp()
        if act == "open_folder":
            return tools.open_folder(val)
        if act == "open_settings":
            return app_connectors.open_settings_page(val)
        if act == "spotify_search":
            return app_connectors.spotify_search(val)
        if act == "open_in_editor":
            if "|" in val:
                ed, fkey = val.split("|", 1)
                return app_connectors.open_in_editor(ed.strip(), fkey.strip())
            return app_connectors.open_in_editor(val, "vethi")
        if act == "telegram_prepare":
            return app_connectors.telegram_prepare(val)
        if act == "is_app_running":
            return app_connectors.is_app_running(val)
        if act == "running_apps":
            return app_connectors.list_running_apps()

        if act == "open_file":
            found = safe_search_files(val, max_results=3)
            if not found:
                return f"I couldn't find a safe file matching '{val}'."
            os.startfile(str(found[0]))
            return f"Opening {found[0].name}."

        return f"I don't recognize system action '{action}'."
    except Exception as exc:
        logger.error("System control '%s' failed: %s", action, exc)
        return f"Sorry, I could not complete '{action}'."


def phone_control(action: str, message: str = "") -> str:
    """Control paired Android phone via KDE Connect CLI or Windows Phone Link."""
    act = (action or "open").strip().lower()
    msg = (message or "").strip()

    prog_files = os.environ.get("PROGRAMFILES", r"C:\Program Files")
    kde_cli = _resolve_app_executable([
        "kdeconnect-cli",
        rf"{prog_files}\KDE Connect\bin\kdeconnect-cli.exe",
    ])

    if kde_cli:
        try:
            if act in {"ring", "find", "find_phone"}:
                subprocess.Popen([kde_cli, "--ring"], shell=False)
                return "Ringing your Android phone via KDE Connect."
            if act == "ping":
                args = [kde_cli, "--ping-msg", msg or "Hello from VETHI AI"]
                subprocess.Popen(args, shell=False)
                return "Pinged your Android phone."
            if act == "send_sms":
                # Expect "number: text" or fall back to opening Phone Link
                if ":" in msg:
                    dest, body = msg.split(":", 1)
                    subprocess.Popen(
                        [kde_cli, "--send-sms", body.strip(), "--destination", dest.strip()],
                        shell=False,
                    )
                    return f"Sending SMS to {dest.strip()} via KDE Connect."
        except Exception as exc:
            logger.error("KDE Connect command failed: %s", exc)

    try:
        os.startfile("ms-phone:")
        if act in {"ring", "find", "find_phone"}:
            return "Opened Phone Link. Install KDE Connect on PC and Android for one-command phone ringing."
        return "Opened Phone Link for your Android device."
    except Exception as exc:
        logger.error("Phone Link launch failed: %s", exc)
        return "Could not open Phone Link or KDE Connect."


def execute_intent(
    intent_data: dict[str, Any],
    memory_store: MemoryStore | None = None,
    confirmed: bool = False,
) -> str:
    """Dispatch a parsed brain intent dictionary to the matching automation handler."""
    intent = str(intent_data.get("intent", "unknown")).strip().lower()
    target = str(intent_data.get("target", "")).strip()
    message = str(intent_data.get("message", "")).strip()
    datetime_text = str(intent_data.get("datetime_text", "")).strip()
    reply = str(intent_data.get("reply", "")).strip()

    if intent == "open_url":
        return open_url(target or message)
    if intent == "open_app":
        return open_app(target or message)
    if intent == "youtube_search":
        return youtube_search(message or target, play=(target.lower() == "play"))
    if intent == "web_search":
        return web_search(message, engine=target or "google")
    if intent == "ask_ai_app":
        return ask_ai_app(target or "claude", message)
    if intent == "briefing":
        return morning_briefing(memory_store=memory_store)
    if intent == "calendar_add":
        return google_workspace.add_calendar_event(message or target or "VETHI AI Reminder", datetime_text)
    if intent == "gmail_check":
        return google_workspace.check_gmail(max_results=5)
    if intent == "gmail_draft":
        return draft_gmail(target, message)
    if intent == "whatsapp_draft":
        return whatsapp_action(target, message, memory_store=memory_store, send_now=False, confirmed=False)
    if intent == "whatsapp_send":
        return whatsapp_action(target, message, memory_store=memory_store, send_now=True, confirmed=confirmed)
    if intent == "linkedin_draft":
        return draft_linkedin_post(message or target)
    if intent == "type_text":
        return type_text_in_active_app(message, press_enter=False)
    if intent == "screen_vision":
        return brain.analyze_screen(message or "Briefly describe what is on my screen.")
    if intent == "summarize_file":
        candidate = Path(target)
        if not candidate.exists():
            matches = safe_search_files(target, max_results=1)
            if not matches:
                return f"I couldn't find the file '{target}'."
            candidate = matches[0]
        try:
            return brain.summarize_document(candidate, message or "Summarize the key points briefly.")
        except PermissionError as pe:
            return str(pe)
        except Exception as exc:
            logger.error("Document summarize failed: %s", exc)
            return "Sorry, I could not summarize that file."
    if intent == "clipboard_action":
        return brain.analyze_clipboard(message or "Summarize this concisely.")
    if intent == "system_control":
        return system_control(target, message)
    if intent == "tool_action":
        if target == "note_save":
            return tools.save_note(message, memory_store=memory_store)
        if target == "note_read":
            return tools.read_notes(memory_store=memory_store)
        if target == "note_clear":
            return tools.clear_notes(memory_store=memory_store)
        if target == "save_contact" and memory_store:
            # Expect "name|phone"
            if "|" in message:
                c_name, c_phone = message.split("|", 1)
                c_name, c_phone = c_name.strip(), c_phone.strip()
                if c_name and c_phone:
                    memory_store.save_contact(name=c_name, phone=c_phone, app="whatsapp")
                    return f"Saved contact {c_name} ({c_phone})."
            return "Please say the contact name and phone number."
        if target == "vethi_status":
            app_count = len(app_registry.load_index())
            t_count = tools.active_timer_count()
            notes_count = len([f for f in (memory_store.list_facts() if memory_store else []) if str(f.get("key", "")).startswith("note:")])
            g_ok = "connected" if google_workspace.is_google_configured() else "not connected"
            return (
                f"Vethi AI is healthy. {app_count} laptop apps connected, "
                f"{notes_count} saved notes, {t_count} active timers, Google is {g_ok}. "
                f"{get_system_status()}"
            )
        return system_control(target, message)
    if intent == "phone_control":
        return phone_control(target, message)
    if intent == "memory_save":
        if memory_store and target and message:
            memory_store.save_fact(target, message)
            return reply or f"Saved {target}."
        return "Please tell me what key and value to remember."
    if intent == "memory_recall":
        if memory_store and target:
            fact = memory_store.get_fact(target)
            if fact is not None:
                return f"{target} is {fact}."
            contact = memory_store.find_contact(target)
            if contact:
                return f"Contact {contact['name']} (phone: {contact['phone'] or 'not set'}, app: {contact['app']})."
            return f"I don't have anything saved for '{target}'."
        return reply or "I don't have that saved yet."
    if intent in {"chat", "stop_exit", "error", "unknown"}:
        return reply or "Okay."

    return reply or "I'm not sure how to handle that yet."
