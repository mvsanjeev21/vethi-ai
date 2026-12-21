"""Internal Windows application connectors for Vethi AI.

Connects Vethi internally to installed laptop apps (WhatsApp, Telegram, Spotify,
VS Code, Cursor, Windows Settings, AI apps, Developer tools) using safe local
protocols, CLI flags, and read-only psutil checks. Strictly local, no secrets.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import urllib.parse
from pathlib import Path

import psutil
import pyperclip

import app_registry
import config

logger = config.setup_logging()

# Safe Windows Settings deep links (ms-settings:*)
SETTINGS_PAGES: dict[str, str] = {
    "wifi": "ms-settings:network-wifi",
    "wi-fi": "ms-settings:network-wifi",
    "network": "ms-settings:network-status",
    "bluetooth": "ms-settings:bluetooth",
    "display": "ms-settings:display",
    "screen": "ms-settings:display",
    "sound": "ms-settings:sound",
    "audio": "ms-settings:sound",
    "battery": "ms-settings:batterysaver",
    "power": "ms-settings:powersleep",
    "update": "ms-settings:windowsupdate",
    "windows update": "ms-settings:windowsupdate",
    "apps": "ms-settings:appsfeatures",
    "storage": "ms-settings:storagesense",
    "privacy": "ms-settings:privacy",
    "microphone": "ms-settings:privacy-microphone",
    "camera": "ms-settings:privacy-webcam",
    "notifications": "ms-settings:notifications",
    "startup": "ms-settings:startupapps",
    "time": "ms-settings:dateandtime",
    "date": "ms-settings:dateandtime",
    "wallpaper": "ms-settings:personalization-background",
    "theme": "ms-settings:personalization-colors",
}


def open_settings_page(topic: str = "") -> str:
    """Open a specific Windows 11 Settings page via ms-settings: URI."""
    key = (topic or "").strip().lower()
    if not key:
        try:
            os.startfile("ms-settings:")  # type: ignore[attr-defined]
            return "Opening Windows Settings."
        except OSError as exc:
            logger.error("Failed to open Settings: %s", exc)
            return "Sorry, I could not open Windows Settings."

    uri = SETTINGS_PAGES.get(key)
    if not uri:
        for alias, target in SETTINGS_PAGES.items():
            if alias in key:
                uri = target
                break

    if not uri:
        uri = "ms-settings:"
        label = "Windows Settings"
    else:
        label = f"{key.title()} Settings"

    try:
        os.startfile(uri)  # type: ignore[attr-defined]
        return f"Opening {label}."
    except OSError as exc:
        logger.error("Failed to open %s (%s): %s", label, uri, exc)
        return f"Sorry, I could not open {label}."


def spotify_search(query: str) -> str:
    """Search directly inside the Spotify desktop app via spotify: URI."""
    clean = (query or "").strip()
    if not clean:
        ok, msg = app_registry.launch_app("spotify")
        return msg if ok else "Opening Spotify."
    encoded = urllib.parse.quote(clean)
    try:
        os.startfile(f"spotify:search:{encoded}")  # type: ignore[attr-defined]
        return f"Searching Spotify for {clean}."
    except OSError:
        import webbrowser

        webbrowser.open(f"https://open.spotify.com/search/{encoded}", new=2)
        return f"Searching Spotify Web for {clean}."


def open_in_editor(editor: str, folder_key: str = "vethi") -> str:
    """Open a local project folder directly inside VS Code or Cursor."""
    ed = (editor or "vscode").strip().lower()
    fkey = (folder_key or "vethi").strip().lower()

    folders: dict[str, Path] = {
        "vethi": config.BASE_DIR,
        "vedhi": config.BASE_DIR,
        "project": config.BASE_DIR,
        "desktop": Path.home() / "Desktop",
        "documents": Path.home() / "Documents",
        "downloads": Path.home() / "Downloads",
    }
    target = folders.get(fkey, config.BASE_DIR)

    if "cursor" in ed:
        cli_names = ["cursor", "cursor.cmd"]
        label = "Cursor"
    else:
        cli_names = ["code", "code.cmd"]
        label = "VS Code"

    exe = None
    for name in cli_names:
        found = shutil.which(name)
        if found:
            exe = found
            break

    if exe:
        try:
            subprocess.Popen([exe, str(target)], shell=False)
            return f"Opening {target.name} in {label}."
        except Exception as exc:
            logger.error("Failed opening %s in %s: %s", target, label, exc)

    ok, msg = app_registry.launch_app(label)
    return msg if ok else f"Could not launch {label}."


def telegram_prepare(message: str = "") -> str:
    """Open Telegram desktop app and copy message to clipboard ready to send."""
    clean = (message or "").strip()
    if clean:
        try:
            pyperclip.copy(clean)
        except Exception:
            pass
    try:
        os.startfile("tg://")  # type: ignore[attr-defined]
    except OSError:
        ok, msg = app_registry.launch_app("telegram")
        if not ok:
            return msg
    if clean:
        return "Opened Telegram and copied your message to the clipboard."
    return "Opening Telegram."


def is_app_running(app_name: str) -> str:
    """Read-only check whether an application process is currently running."""
    q = (app_name or "").strip().lower()
    if not q:
        return "Which app should I check?"
    matches: list[str] = []
    seen: set[str] = set()
    for proc in psutil.process_iter(["name"]):
        try:
            pname = str(proc.info.get("name") or "")
            if q in pname.lower() and pname.lower() not in seen:
                seen.add(pname.lower())
                matches.append(pname)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    if matches:
        return f"Yes, {matches[0]} is currently running."
    return f"No, {app_name} doesn't appear to be running right now."


def list_running_apps(limit: int = 10) -> str:
    """Return a concise list of common running user apps (read-only)."""
    interesting = (
        "whatsapp", "telegram", "chrome", "msedge", "firefox", "opera",
        "code", "cursor", "claude", "chatgpt", "spotify", "vlc",
        "notepad", "winword", "excel", "powerpnt", "teams", "zoom",
        "antigravity", "xampp", "python",
    )
    found: list[str] = []
    seen: set[str] = set()
    for proc in psutil.process_iter(["name"]):
        try:
            pname = str(proc.info.get("name") or "")
            low = pname.lower()
            if low in seen:
                continue
            if any(k in low for k in interesting):
                seen.add(low)
                found.append(pname.removesuffix(".exe"))
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    if not found:
        return "No tracked desktop apps are running right now."
    found.sort(key=str.lower)
    return "Running apps: " + ", ".join(found[: max(1, limit)]) + "."
