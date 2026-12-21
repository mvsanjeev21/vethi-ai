"""Local Windows application registry for Vedhi AI.

Discovers installed Start Apps and Start Menu shortcuts once, caches them to
app_index.json (strictly local, gitignored, no secrets, no network calls), and
provides fast exact/alias/fuzzy launching for every app on this laptop.
"""

from __future__ import annotations

import difflib
import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import config

logger = config.setup_logging()

# Friendly voice aliases -> canonical app name (lowercased)
APP_ALIASES: dict[str, str] = {
    "vs code": "visual studio code",
    "vscode": "visual studio code",
    "code": "visual studio code",
    "insta": "instagram",
    "ig": "instagram",
    "yt": "youtube",
    "wp": "whatsapp",
    "whats app": "whatsapp",
    "tg": "telegram",
    "tele": "telegram",
    "calc": "calculator",
    "files": "file explorer",
    "explorer": "file explorer",
    "file manager": "file explorer",
    "my computer": "file explorer",
    "cmd": "command prompt",
    "powershell": "windows powershell",
    "ps": "windows powershell",
    "wt": "terminal",
    "windows terminal": "terminal",
    "chrome": "google chrome",
    "edge": "microsoft edge",
    "msedge": "microsoft edge",
    "opera": "opera browser",
    "firefox": "firefox",
    "mozilla": "firefox",
    "ppt": "powerpoint",
    "ms word": "word",
    "ms excel": "excel",
    "doc": "word",
    "spreadsheet": "excel",
    "teams": "microsoft teams",
    "todo": "microsoft to do",
    "to do": "microsoft to do",
    "clipchamp": "microsoft clipchamp",
    "store": "microsoft store",
    "defender": "microsoft defender",
    "security": "windows security",
    "task manager": "task manager",
    "taskmgr": "task manager",
    "control panel": "control panel",
    "vlc": "vlc media player",
    "kmp": "kmplayer 64x",
    "kmplayer": "kmplayer 64x",
    "zoom": "zoom workplace",
    "xampp": "xampp control panel",
    "n8n": "welcome to n8n - n8n",
    "arduino": "arduino ide",
    "dev cpp": "dev-c++",
    "devc++": "dev-c++",
    "mysql": "mysql 8.0 command line client",
    "chatgpt": "chatgpt classic",
    "chat gpt": "chatgpt classic",
    "cloud": "claude",
    "the cloud": "claude",
    "snip": "snipping tool",
    "screenshot tool": "snipping tool",
    "notes": "sticky notes",
    "audio center": "hp audio center",
    "hp smart": "hp smart",
    "phonelink": "phone link",
    "your phone": "phone link",
    "grok": "cursor",
    "grok build": "cursor",
}

_INDEX_CACHE: dict[str, dict[str, str]] | None = None


def _index_path() -> Path:
    return Path(getattr(config, "APP_INDEX_PATH", config.BASE_DIR / "app_index.json"))


def _normalize(text: str) -> str:
    clean = re.sub(r"[^a-z0-9+]+", " ", (text or "").lower()).strip()
    return re.sub(r"\s+", " ", clean)


def _scan_start_menu_shortcuts() -> dict[str, dict[str, str]]:
    found: dict[str, dict[str, str]] = {}
    roots = [
        Path(os.environ.get("APPDATA", "")) / "Microsoft" / "Windows" / "Start Menu" / "Programs",
        Path(os.environ.get("PROGRAMDATA", r"C:\ProgramData")) / "Microsoft" / "Windows" / "Start Menu" / "Programs",
    ]
    skip_words = ("uninstall", "help", "manual", "faq", "release notes", "what is new", "documentation", "website")
    for root in roots:
        if not root.exists():
            continue
        try:
            for item in root.rglob("*"):
                if item.suffix.lower() not in {".lnk", ".url"}:
                    continue
                stem = item.stem.strip()
                norm = _normalize(stem)
                if not norm or any(w in norm for w in skip_words):
                    continue
                if norm not in found:
                    found[norm] = {
                        "name": stem,
                        "kind": "shortcut",
                        "target": str(item),
                    }
        except OSError as exc:
            logger.warning("Start menu scan warning: %s", exc)
    return found


def _scan_uwp_apps() -> dict[str, dict[str, str]]:
    found: dict[str, dict[str, str]] = {}
    try:
        proc = subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "Get-StartApps | Select-Object Name,AppID | ConvertTo-Json -Compress",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if proc.returncode == 0 and proc.stdout.strip():
            raw = json.loads(proc.stdout)
            items = raw if isinstance(raw, list) else [raw]
            for entry in items:
                name = str(entry.get("Name", "")).strip()
                appid = str(entry.get("AppID", "")).strip()
                norm = _normalize(name)
                if not norm or not appid:
                    continue
                if norm not in found:
                    found[norm] = {
                        "name": name,
                        "kind": "uwp",
                        "target": appid,
                    }
    except Exception as exc:
        logger.warning("Get-StartApps scan failed: %s", exc)
    return found


def refresh_index() -> dict[str, dict[str, str]]:
    """Scan installed Windows apps and save strictly local cache to app_index.json."""
    global _INDEX_CACHE
    index: dict[str, dict[str, str]] = {}
    # Prefer direct Start Menu shortcuts first, then fill with Get-StartApps UWP/Win32 entries
    index.update(_scan_start_menu_shortcuts())
    for norm, entry in _scan_uwp_apps().items():
        if norm not in index:
            index[norm] = entry

    _INDEX_CACHE = index
    path = _index_path()
    try:
        path.write_text(json.dumps(index, indent=2, sort_keys=True), encoding="utf-8")
        logger.info("Indexed %d local Windows apps to %s", len(index), path.name)
    except OSError as exc:
        logger.warning("Could not save app index: %s", exc)
    return index


def load_index(force_refresh: bool = False) -> dict[str, dict[str, str]]:
    """Load cached app index from disk, refreshing only if missing or forced."""
    global _INDEX_CACHE
    if force_refresh:
        return refresh_index()
    if _INDEX_CACHE is not None:
        return _INDEX_CACHE

    path = _index_path()
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data:
                _INDEX_CACHE = data
                return data
        except Exception as exc:
            logger.warning("Could not read app index cache: %s", exc)

    return refresh_index()


def find_app(query: str) -> dict[str, str] | None:
    """Resolve an app name using aliases, exact match, substring, then fuzzy matching."""
    raw = _normalize(query)
    if not raw:
        return None

    # Strip polite filler words
    raw = re.sub(r"^(?:the|my|app)\s+", "", raw).strip()
    raw = re.sub(r"\s+(?:app|application|desktop|program)$", "", raw).strip()
    if not raw:
        return None

    index = load_index()
    alias_target = APP_ALIASES.get(raw)
    candidates = [alias_target, raw] if alias_target else [raw]

    # 1. Exact key match
    for cand in candidates:
        nc = _normalize(cand)
        if nc in index:
            return index[nc]

    # 2. Substring match (prefer shortest matching app name)
    for cand in candidates:
        nc = _normalize(cand)
        if len(nc) < 3:
            continue
        subs = [entry for k, entry in index.items() if nc in k]
        if subs:
            subs.sort(key=lambda e: len(e["name"]))
            return subs[0]

    # 3. Fuzzy match via stdlib difflib
    all_keys = list(index.keys())
    for cand in candidates:
        nc = _normalize(cand)
        matches = difflib.get_close_matches(nc, all_keys, n=1, cutoff=0.72)
        if matches:
            return index[matches[0]]

    return None


def launch_app(query: str) -> tuple[bool, str]:
    """Launch an installed Windows app by name. Returns (ok, message)."""
    entry = find_app(query)
    if entry is None:
        on_path = shutil.which(query.strip())
        if on_path:
            try:
                subprocess.Popen([on_path], shell=False)
                return True, f"Opening {query.strip()}."
            except Exception as exc:
                logger.error("PATH launch failed for %s: %s", query, exc)
                return False, f"Sorry, I could not open {query.strip()}."
        return False, f"I couldn't find '{query}' installed on this PC."

    name = entry.get("name", query)
    kind = entry.get("kind", "")
    target = entry.get("target", "")

    try:
        if kind == "shortcut" and target and Path(target).exists():
            os.startfile(target)  # type: ignore[attr-defined]
            return True, f"Opening {name}."
        if kind == "uwp" and target:
            subprocess.Popen(["explorer.exe", f"shell:AppsFolder\\{target}"], shell=False)
            return True, f"Opening {name}."
        if target:
            os.startfile(target)  # type: ignore[attr-defined]
            return True, f"Opening {name}."
    except Exception as exc:
        logger.error("Failed to launch %s (%s): %s", name, kind, exc)
        return False, f"Sorry, I could not open {name}."

    return False, f"I couldn't launch {name}."


def list_apps(filter_text: str = "", limit: int = 25) -> list[str]:
    """Return sorted human-readable installed app names."""
    index = load_index()
    q = _normalize(filter_text)
    names = sorted(
        {entry["name"] for key, entry in index.items() if (not q or q in key)},
        key=lambda n: n.lower(),
    )
    return names[: max(1, limit)]
