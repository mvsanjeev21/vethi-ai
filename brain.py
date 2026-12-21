"""AI brain, intent routing, screen vision, document and clipboard intelligence for Vedhi AI."""

from __future__ import annotations

import io
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import mss
import pyperclip
from docx import Document
from google import genai
from google.genai import types
from groq import Groq
from PIL import Image
from pypdf import PdfReader

import config
from memory_store import MemoryStore

logger = config.setup_logging()

_GROQ_CLIENT: Groq | None = None


def _get_groq_client() -> Groq:
    global _GROQ_CLIENT
    if _GROQ_CLIENT is None:
        _GROQ_CLIENT = Groq(api_key=config.GROQ_API_KEY)
    return _GROQ_CLIENT


def _correct_text(text: str) -> str:
    result = (text or "").strip()
    for pattern, replacement in getattr(config, "SPEECH_CORRECTIONS", []):
        result = re.sub(pattern, replacement, result, flags=re.IGNORECASE)
    return result.strip()


INTENT_NAMES: list[str] = [
    "open_url",
    "open_app",
    "youtube_search",
    "web_search",
    "ask_ai_app",
    "briefing",
    "calendar_add",
    "gmail_check",
    "gmail_draft",
    "whatsapp_draft",
    "whatsapp_send",
    "linkedin_draft",
    "type_text",
    "screen_vision",
    "summarize_file",
    "clipboard_action",
    "system_control",
    "tool_action",
    "phone_control",
    "memory_save",
    "memory_recall",
    "chat",
    "stop_exit",
    "unknown",
    "error",
]

INTENT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "intent": {
            "type": "string",
            "enum": INTENT_NAMES,
            "description": "Primary action category for the user request.",
        },
        "target": {
            "type": "string",
            "description": "App, site, contact name, file path, system action, or memory key; empty string if unused.",
        },
        "message": {
            "type": "string",
            "description": "Text to type, send, search, draft, save, or summarize; empty string if unused.",
        },
        "datetime_text": {
            "type": "string",
            "description": "Date/time text for calendar events; empty string if unused.",
        },
        "reply": {
            "type": "string",
            "description": "Concise 1-2 sentence spoken response for the user.",
        },
        "needs_confirmation": {
            "type": "boolean",
            "description": "True if action should be confirmed before executing (e.g., sending messages or posting).",
        },
    },
    "required": [
        "intent",
        "target",
        "message",
        "datetime_text",
        "reply",
        "needs_confirmation",
    ],
}

SENSITIVE_FILENAMES: set[str] = {
    ".env",
    "keys.txt",
    "credentials.json",
    "token.json",
}


def _make_intent(
    intent: str,
    target: str = "",
    message: str = "",
    datetime_text: str = "",
    reply: str = "",
    needs_confirmation: bool = False,
) -> dict[str, Any]:
    return {
        "intent": intent if intent in INTENT_NAMES else "unknown",
        "target": target,
        "message": message,
        "datetime_text": datetime_text,
        "reply": reply,
        "needs_confirmation": bool(needs_confirmation),
    }


def _check_not_sensitive(file_path: Path) -> None:
    name_lower = file_path.name.lower()
    if (
        name_lower in SENSITIVE_FILENAMES
        or (name_lower.startswith(".env.") and name_lower != ".env.example")
        or name_lower.endswith((".npy", ".pem", ".key"))
    ):
        raise PermissionError(f"Access to sensitive file '{file_path.name}' is blocked.")


def _gemini_generate(contents: Any) -> str:
    if not config.GEMINI_API_KEY or not config.is_key_configured(config.GEMINI_API_KEY):
        return "Gemini API key is not configured in .env."
    try:
        client = genai.Client(api_key=config.GEMINI_API_KEY)
        thinking_level = getattr(getattr(types, "ThinkingLevel", None), "MINIMAL", "minimal")
        gen_config = types.GenerateContentConfig(
            thinking_config=types.ThinkingConfig(thinking_level=thinking_level)
        )
        response = client.models.generate_content(
            model=config.GEMINI_VISION_MODEL,
            contents=contents,
            config=gen_config,
        )
        text = (getattr(response, "text", None) or "").strip()
        return text or "Gemini returned an empty response."
    except Exception as exc:
        logger.error("Gemini request failed: %s", exc)
        err_text = str(exc).lower()
        if "429" in err_text or "quota" in err_text or "rate" in err_text:
            return "Gemini rate limit reached. Please wait a moment and try again."
        if "503" in err_text or "demand" in err_text or "unavailable" in err_text:
            return "Gemini is temporarily busy. Please try again in a moment."
        return "Sorry, I could not reach Gemini right now."


def try_local_shortcut(text: str) -> dict[str, Any] | None:
    """Instant zero-API matcher for common commands to minimize latency & preserve Groq quota."""
    corrected = _correct_text(text)
    raw = corrected.strip()
    clean = " ".join(re.sub(r"[^\w\s+]", " ", raw.lower()).split())
    if not clean:
        return None

    now = datetime.now()

    if clean in {
        "stop",
        "stop listening",
        "sleep",
        "go to sleep",
        "exit",
        "quit",
        "goodbye",
        "bye",
        "shut down vedhi",
        "shut down vethi",
    }:
        return _make_intent("stop_exit", target="assistant", reply="Going to sleep now.")

    if any(
        phrase in clean
        for phrase in (
            "what time",
            "what is the time",
            "whats the time",
            "current time",
            "time is it",
            "tell me the time",
        )
    ):
        time_str = now.strftime("%I:%M %p").lstrip("0")
        return _make_intent("chat", target="time", reply=f"It is {time_str}.")

    if any(
        phrase in clean
        for phrase in (
            "what date",
            "what is the date",
            "whats the date",
            "todays date",
            "today s date",
            "today date",
            "what day is it",
        )
    ):
        date_str = now.strftime("%A, %B %d, %Y")
        return _make_intent("chat", target="date", reply=f"Today is {date_str}.")

    if any(phrase in clean for phrase in ("who are you", "explain about you", "what can you do", "introduce yourself")):
        return _make_intent(
            "chat",
            target="about",
            reply=(
                "I am VETHI AI, your personal Windows assistant. I can open any app on your laptop, "
                "send fast WhatsApp messages, search the web and YouTube, ask AI apps like Claude or ChatGPT, "
                "control volume and windows, check Gmail and Calendar, read your screen, and give your daily briefing."
            ),
        )

    if any(phrase in clean for phrase in ("morning briefing", "daily briefing", "my briefing", "give me briefing")):
        return _make_intent("briefing", reply="Preparing your briefing.")

    if any(phrase in clean for phrase in ("vethi status", "vedhi status", "assistant status", "how many apps connected")):
        return _make_intent("tool_action", target="vethi_status", reply="Checking Vethi AI status.")

    # Quick local timers, pomodoro, reminders
    if any(phrase in clean for phrase in ("start pomodoro", "focus mode", "start focus")):
        m_dur = re.search(r"(\d+\s*(?:minutes?|mins?|hours?|hrs?))", raw, flags=re.IGNORECASE)
        dur = m_dur.group(1) if m_dur else "25 minutes"
        return _make_intent("system_control", target="pomodoro", message=dur, reply=f"Starting focus timer for {dur}.")

    if any(phrase in clean for phrase in ("cancel timer", "cancel timers", "stop timer", "clear timers")):
        return _make_intent("system_control", target="cancel_timers", reply="Cancelling timers.")

    if any(phrase in clean for phrase in ("active timers", "list timers", "show timers", "check timers", "how much time left")):
        return _make_intent("system_control", target="list_timers", reply="Checking timers.")

    m_remind = re.match(
        r"^remind\s+me\s+in\s+(\d+\s*(?:hours?|hrs?|hr|minutes?|mins?|min|seconds?|secs?|sec)(?:\s+\d+\s*(?:minutes?|mins?|seconds?|secs?))?)\s+(?:to\s+)?(.+)$",
        raw,
        flags=re.IGNORECASE,
    )
    if m_remind:
        return _make_intent(
            "system_control",
            target="reminder",
            message=f"{m_remind.group(1).strip()}|{m_remind.group(2).strip(' .')}",
            reply=f"Setting reminder in {m_remind.group(1).strip()}.",
        )

    m_timer = re.match(
        r"^(?:set\s+(?:a\s+)?)?timer\s+(?:for\s+)?(\d+\s*(?:hours?|hrs?|hr|minutes?|mins?|min|seconds?|secs?|sec)(?:\s+\d+\s*(?:minutes?|mins?|seconds?|secs?))?)$",
        raw.strip(" .!?"),
        flags=re.IGNORECASE,
    )
    if m_timer:
        return _make_intent("system_control", target="timer", message=m_timer.group(1).strip(), reply="Starting timer.")

    # Quick local notes
    m_note = re.match(r"^(?:take\s+a\s+note|note\s+down|note|add\s+note)[:\s]+(.+)$", raw, flags=re.IGNORECASE)
    if m_note:
        return _make_intent("tool_action", target="note_save", message=m_note.group(1).strip(), reply="Saving note.")

    if any(phrase in clean for phrase in ("read my notes", "show my notes", "list notes", "my notes")):
        return _make_intent("tool_action", target="note_read", reply="Reading your notes.")

    if any(phrase in clean for phrase in ("clear notes", "delete all notes", "clear my notes")):
        return _make_intent("tool_action", target="note_clear", reply="Clearing notes.")

    # Save contact directly via voice
    m_contact = re.match(r"^save\s+contact\s+([A-Za-z][A-Za-z ]+?)\s+([\d+\-\s]{7,18})$", raw.strip(" ."), flags=re.IGNORECASE)
    if m_contact:
        return _make_intent(
            "tool_action",
            target="save_contact",
            message=f"{m_contact.group(1).strip()}|{m_contact.group(2).strip()}",
            reply=f"Saving contact {m_contact.group(1).strip()}.",
        )

    # Safe local calculator
    m_calc = re.match(r"^(?:calculate|calc|compute)\s+(.+)$", raw, flags=re.IGNORECASE)
    if m_calc:
        return _make_intent("system_control", target="calculate", message=m_calc.group(1).strip(" .?"), reply="Calculating.")

    m_pct = re.match(r"^what(?:'s|\s+is)\s+(\d+(?:\.\d+)?\s*(?:%|percent)\s+of\s+\d+(?:\.\d+)?)$", raw, flags=re.IGNORECASE)
    if m_pct:
        return _make_intent("system_control", target="calculate", message=m_pct.group(1).strip(), reply="Calculating.")

    # Local clipboard helpers
    if any(phrase in clean for phrase in ("read clipboard", "whats in my clipboard", "what is in my clipboard", "show clipboard")):
        return _make_intent("system_control", target="read_clipboard", reply="Reading clipboard.")

    if any(phrase in clean for phrase in ("copy timestamp", "copy time", "copy date")):
        return _make_intent("system_control", target="copy_timestamp", reply="Copying timestamp.")

    # Windows Settings deep links
    m_settings = re.match(
        r"^(?:open\s+)?(wifi|wi-fi|network|bluetooth|display|screen|sound|audio|battery|power|update|windows update|storage|privacy|microphone|camera|notifications|startup|wallpaper|theme)\s+settings$",
        clean,
    )
    if m_settings:
        return _make_intent("system_control", target="open_settings", message=m_settings.group(1), reply=f"Opening {m_settings.group(1)} settings.")

    # Spotify in-app search
    m_spotify = re.match(r"^(?:search\s+spotify\s+(?:for\s+)?|play\s+(.+?)\s+on\s+spotify)(.*)$", raw, flags=re.IGNORECASE)
    if m_spotify:
        q = (m_spotify.group(1) or m_spotify.group(2) or "").strip(" .")
        if q:
            return _make_intent("system_control", target="spotify_search", message=q, reply=f"Searching Spotify for {q}.")

    # Open project in VS Code / Cursor
    m_editor = re.match(r"^open\s+(vethi|vedhi|project|desktop|documents|downloads)\s+in\s+(vscode|vs code|code|cursor)$", clean)
    if m_editor:
        return _make_intent(
            "system_control",
            target="open_in_editor",
            message=f"{m_editor.group(2)}|{m_editor.group(1)}",
            reply=f"Opening {m_editor.group(1)} in {m_editor.group(2)}.",
        )

    # Check running apps
    if any(phrase in clean for phrase in ("running apps", "what apps are running", "list running apps")):
        return _make_intent("system_control", target="running_apps", reply="Checking running apps.")

    m_running = re.match(r"^is\s+([a-z0-9 ]+?)\s+running$", clean)
    if m_running:
        return _make_intent("system_control", target="is_app_running", message=m_running.group(1).strip(), reply="Checking process status.")

    # Quick Telegram message prep
    m_tg = re.match(r"^(?:open\s+)?telegram\s+(?:and\s+)?(?:send|copy|message)\s+(.+)$", raw, flags=re.IGNORECASE)
    if m_tg:
        return _make_intent("system_control", target="telegram_prepare", message=m_tg.group(1).strip(" ."), reply="Preparing Telegram message.")

    # Quick folder shortcuts
    m_folder = re.match(
        r"^open\s+(vethi|vedhi|project|downloads|desktop|documents|pictures|screenshots|music|videos)(?:\s+folder)?$",
        clean,
    )
    if m_folder:
        return _make_intent("system_control", target="open_folder", message=m_folder.group(1), reply=f"Opening {m_folder.group(1)} folder.")

    # Compound "open youtube and search X"
    m_yt_combo = re.match(r"^open\s+youtube\s+and\s+(?:search|play)\s+(.+)$", raw, flags=re.IGNORECASE)
    if m_yt_combo:
        is_play = "play" in raw.lower().split("and", 1)[1][:8]
        return _make_intent("youtube_search", target="play" if is_play else "", message=m_yt_combo.group(1).strip(" ."), reply="Opening YouTube.")

    # Compound "open chrome/google and search X"
    m_web_combo = re.match(r"^open\s+(?:chrome|google|edge|browser)\s+and\s+search\s+(.+)$", raw, flags=re.IGNORECASE)
    if m_web_combo:
        return _make_intent("web_search", target="google", message=m_web_combo.group(1).strip(" ."), reply="Searching Google.")

    if any(phrase in clean for phrase in ("refresh apps", "scan apps", "rescan apps", "update app index")):
        return _make_intent("system_control", target="refresh_apps", reply="Refreshing laptop app index.")

    if clean in {"list apps", "what apps are connected", "show apps"}:
        return _make_intent("system_control", target="list_apps", reply="Listing connected apps.")

    if any(phrase in clean for phrase in ("take screenshot", "take a screenshot", "capture screen", "save screenshot")):
        return _make_intent("system_control", target="screenshot", reply="Taking screenshot.")

    if any(phrase in clean for phrase in ("show desktop", "minimize all", "go to desktop")):
        return _make_intent("system_control", target="show_desktop", reply="Showing desktop.")

    if any(phrase in clean for phrase in ("lock pc", "lock computer", "lock laptop", "lock screen")):
        return _make_intent("system_control", target="lock_pc", reply="Locking your PC.")

    if any(phrase in clean for phrase in ("minimize window", "minimize this")):
        return _make_intent("system_control", target="minimize", reply="Minimizing window.")

    if any(phrase in clean for phrase in ("maximize window", "maximize this", "full screen")):
        return _make_intent("system_control", target="maximize", reply="Maximizing window.")

    if clean in {"close window", "close this window", "close this app"}:
        return _make_intent("system_control", target="close_window", reply="Closing window.")

    if any(phrase in clean for phrase in ("snap left", "move window left")):
        return _make_intent("system_control", target="snap_left", reply="Snapping window left.")

    if any(phrase in clean for phrase in ("snap right", "move window right")):
        return _make_intent("system_control", target="snap_right", reply="Snapping window right.")

    if any(phrase in clean for phrase in ("system status", "pc status", "battery status", "cpu status", "ram status", "check battery")):
        return _make_intent("system_control", target="status", reply="Checking system status.")

    if re.search(r"\bunmute\b", clean):
        return _make_intent("system_control", target="unmute", reply="Unmuting audio.")

    if re.search(r"\bmute\b", clean):
        return _make_intent("system_control", target="mute", reply="Muting audio.")

    if any(phrase in clean for phrase in ("volume up", "increase volume", "turn up volume", "louder")):
        return _make_intent("system_control", target="volume_up", reply="Turning volume up.")

    if any(phrase in clean for phrase in ("volume down", "decrease volume", "turn down volume", "quieter")):
        return _make_intent("system_control", target="volume_down", reply="Turning volume down.")

    if any(phrase in clean for phrase in ("brightness up", "increase brightness", "brighter")):
        return _make_intent("system_control", target="brightness_up", reply="Increasing brightness.")

    if any(phrase in clean for phrase in ("brightness down", "decrease brightness", "dimmer", "dim screen")):
        return _make_intent("system_control", target="brightness_down", reply="Decreasing brightness.")

    if clean in {"pause", "pause music", "play music", "play pause", "resume music"}:
        return _make_intent("system_control", target="play_pause", reply="Toggling playback.")

    if clean in {"next song", "next track", "skip song", "skip track"}:
        return _make_intent("system_control", target="next", reply="Skipping to next track.")

    if clean in {"previous song", "previous track", "last song"}:
        return _make_intent("system_control", target="prev", reply="Going to previous track.")

    # "open claude and search X" / "ask chatgpt X"
    m_ai_open = re.match(
        r"^(?:open|launch)\s+(claude|chatgpt|gemini|copilot|perplexity)\s+and\s+(?:search|ask|type)\s+(.+)$",
        raw,
        flags=re.IGNORECASE,
    )
    if m_ai_open:
        ai_app = m_ai_open.group(1).lower()
        prompt = m_ai_open.group(2).strip(" .")
        return _make_intent("ask_ai_app", target=ai_app, message=prompt, reply=f"Opening {ai_app.title()} with your prompt.")

    m_ask_ai = re.match(
        r"^ask\s+(claude|chatgpt|gemini|copilot|perplexity)\s+(?:to\s+|about\s+)?(.+)$",
        raw,
        flags=re.IGNORECASE,
    )
    if m_ask_ai:
        ai_app = m_ask_ai.group(1).lower()
        prompt = m_ask_ai.group(2).strip(" .")
        return _make_intent("ask_ai_app", target=ai_app, message=prompt, reply=f"Asking {ai_app.title()}.")

    # "switch to <window>"
    m_switch = re.match(r"^(?:switch|focus|go)\s+to\s+([a-z0-9 .+\-]+)$", clean)
    if m_switch:
        target_win = m_switch.group(1).strip()
        if target_win not in {"sleep", "desktop"}:
            return _make_intent("system_control", target="focus_window", message=target_win, reply=f"Switching to {target_win}.")

    # Fast YouTube play/search
    m_yt_play = re.match(r"^play\s+(.+?)(?:\s+on\s+youtube)?$", raw, flags=re.IGNORECASE)
    if m_yt_play and "on youtube" in raw.lower():
        q = m_yt_play.group(1).strip(" .")
        return _make_intent("youtube_search", target="play", message=q, reply=f"Playing {q} on YouTube.")

    m_yt_search = re.match(r"^search\s+youtube\s+(?:for\s+)?(.+)$", raw, flags=re.IGNORECASE)
    if m_yt_search:
        q = m_yt_search.group(1).strip(" .")
        return _make_intent("youtube_search", target="", message=q, reply=f"Searching YouTube for {q}.")

    # Fast web search
    m_web = re.match(r"^search\s+(google|github|wikipedia|maps|reddit|stackoverflow|perplexity)\s+(?:for\s+)?(.+)$", raw, flags=re.IGNORECASE)
    if m_web:
        eng = m_web.group(1).lower()
        q = m_web.group(2).strip(" .")
        return _make_intent("web_search", target=eng, message=q, reply=f"Searching {eng.title()} for {q}.")

    m_google = re.match(r"^google\s+(.+)$", raw, flags=re.IGNORECASE)
    if m_google:
        q = m_google.group(1).strip(" .")
        return _make_intent("web_search", target="google", message=q, reply=f"Searching Google for {q}.")

    # Draft a Gmail message. Only a draft is created; nothing is ever sent.
    m_gmail_draft = re.match(
        r"^(?:draft|write|compose)\s+(?:an?\s+)?email\s+to\s+(\S+@\S+?)"
        r"(?:\s+(?:about|saying|regarding|with subject)\s+(.+))?$",
        raw,
        flags=re.IGNORECASE,
    )
    if m_gmail_draft:
        return _make_intent(
            "gmail_draft",
            target=m_gmail_draft.group(1),
            message=(m_gmail_draft.group(2) or "").strip(" ."),
            reply="Drafting that Gmail message.",
        )

    # Open a local file from the safe search folders
    m_open_file = re.match(
        r"^(?:open|find|locate)\s+(?:the\s+)?file\s+(?!explorer|manager)(.+)$",
        raw,
        flags=re.IGNORECASE,
    )
    if m_open_file:
        return _make_intent(
            "system_control",
            target="open_file",
            message=m_open_file.group(1).strip(" ."),
            reply="Looking for that file.",
        )

    # Fast local "open <app or website>" (zero API call!)
    m_open = re.match(r"^(?:open|launch|start)\s+([a-z0-9 .+\-]+)$", raw.strip(" .!?"), flags=re.IGNORECASE)
    if m_open:
        target = m_open.group(1).strip()
        # Avoid intercepting compound commands like "open notepad and write hi"
        if " and " not in target.lower() and len(target.split()) <= 4:
            t_low = target.lower()
            url_map = getattr(config, "URL_SHORTCUTS", {})
            if t_low in url_map and t_low not in {"whatsapp", "instagram", "youtube", "claude", "chatgpt", "spotify"}:
                return _make_intent("open_url", target=t_low, reply=f"Opening {target}.")
            if t_low in {"youtube", "gmail", "github", "linkedin", "calendar", "drive", "docs", "sheets", "maps", "translate", "netflix", "reddit", "twitter", "x", "news", "stackoverflow"}:
                return _make_intent("open_url", target=t_low, reply=f"Opening {target}.")
            return _make_intent("open_app", target=target, reply=f"Opening {target}.")

    return None


def parse_intent(user_text: str, memory_store: MemoryStore | None = None) -> dict[str, Any]:
    """Parse user intent via local shortcut router first, then Groq GPT-OSS 20B strict JSON."""
    shortcut = try_local_shortcut(user_text)
    if shortcut is not None:
        if memory_store is not None:
            memory_store.log_command(user_text, shortcut["intent"], shortcut["reply"])
        return shortcut

    if not config.GROQ_API_KEY or not config.is_key_configured(config.GROQ_API_KEY):
        fallback = _make_intent("error", reply="Groq API key is not configured in .env.")
        if memory_store is not None:
            memory_store.log_command(user_text, "error", fallback["reply"])
        return fallback

    memory_ctx = memory_store.build_memory_context() if memory_store is not None else "No saved memory."
    recent_lines: list[str] = []
    if memory_store is not None:
        for row in reversed(memory_store.get_recent_history(4)):
            u_txt = str(row.get("user_text", "")).strip()
            s_txt = str(row.get("summary", "")).strip()
            if u_txt:
                recent_lines.append(f"- User: {u_txt} -> {s_txt}")
    recent_ctx = "\n".join(recent_lines) if recent_lines else "None yet."
    current_dt = datetime.now().strftime("%Y-%m-%d %H:%M:%S (%A)")
    auto_send = bool(getattr(config, "AUTO_SEND_WHATSAPP", False))
    require_confirm = bool(getattr(config, "REQUIRE_CONFIRM_BEFORE_SEND", True))

    system_prompt = (
        f"You are {config.ASSISTANT_NAME}, a warm, loyal, intelligent Jarvis-like personal AI companion, friend, and guide on Windows 11.\n"
        f"Current local date/time: {current_dt}\n\n"
        f"Saved Memory Context:\n{memory_ctx}\n\n"
        f"Recent Conversation:\n{recent_ctx}\n\n"
        f"Map the user command to one intent from: {INTENT_NAMES}\n"
        "Rules:\n"
        "- Resolve contact names or aliases from Saved Memory Context (e.g., Bala -> Balaji).\n"
        "- For opening ANY laptop app (Claude, ChatGPT, Copilot, Antigravity, VS Code, Cursor, Telegram, Spotify, Canva, Word, Excel, PowerPoint, Instagram, GitHub, Chrome, WhatsApp, n8n, XAMPP, Phone Link, etc.), use 'open_app' with target=app name (or 'open_url' for websites).\n"
        "- For asking another AI app (Claude, ChatGPT, Gemini, Copilot, Perplexity), use 'ask_ai_app' with target=ai app name and message=prompt.\n"
        "- For web searches (Google, GitHub, Wikipedia, Maps, Reddit), use 'web_search' with target=engine and message=search query.\n"
        "- For daily/morning briefing, use 'briefing'.\n"
        "- For Gmail drafts, use 'gmail_draft' with target=the recipient email address and message=the body text (or 'Subject|body'); this only creates a draft and never sends.\n"
        "- To open or find a file inside the user's Desktop/Documents/Downloads, use 'system_control' with target='open_file' and message=the file name.\n"
        "- For YouTube: use 'youtube_search' with message=search query; set target='play' if the user says play/watch/put on a video, else target=''.\n"
        "- For WhatsApp: use 'whatsapp_send' if asked to send a message (set target=contact, message=body); use 'whatsapp_draft' only if asked to draft or unsure.\n"
        f"- Set needs_confirmation={str(require_confirm and not auto_send).lower()} for WhatsApp sends unless it's a risky/destructive action.\n"
        "- For Android phone actions (ring/find phone, send SMS, ping phone, open Phone Link/KDE Connect), use 'phone_control' with target=action ('ring', 'send_sms', 'ping', 'open') and message=details/number.\n"
        "- For greetings, advice, or friendly conversation, use 'chat' with a warm, helpful, concise 1-2 sentence reply suitable for speech.\n"
        "- Use empty string '' for unused string fields."
    )

    try:
        client = _get_groq_client()
        completion = client.chat.completions.create(
            model=config.GROQ_FAST_MODEL,
            reasoning_effort="low",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_text.strip()},
            ],
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "vedhi_intent",
                    "strict": True,
                    "schema": INTENT_SCHEMA,
                },
            },
        )
        raw_content = (completion.choices[0].message.content or "").strip()
        parsed = json.loads(raw_content)
        result = _make_intent(
            intent=str(parsed.get("intent", "unknown")),
            target=str(parsed.get("target", "")),
            message=str(parsed.get("message", "")),
            datetime_text=str(parsed.get("datetime_text", "")),
            reply=str(parsed.get("reply", "")),
            needs_confirmation=bool(parsed.get("needs_confirmation", False)),
        )
        if memory_store is not None:
            memory_store.log_command(user_text, result["intent"], result["reply"])
        return result
    except Exception as exc:
        logger.error("Groq intent parsing failed: %s", exc)
        err_text = str(exc).lower()
        if "429" in err_text or "rate" in err_text:
            msg = "Groq rate limit reached. Please wait a moment and try again."
        else:
            msg = "Sorry, I had trouble understanding that request right now."
        fallback = _make_intent("error", reply=msg)
        if memory_store is not None:
            memory_store.log_command(user_text, "error", fallback["reply"])
        return fallback


def capture_screen_bytes(max_width: int | None = None) -> bytes:
    """Capture the primary monitor to resized PNG bytes strictly in memory."""
    target_width = int(max_width or getattr(config, "MAX_SCREEN_WIDTH", 1280))
    with mss.mss() as sct:
        monitor = sct.monitors[1] if len(sct.monitors) > 1 else sct.monitors[0]
        shot = sct.grab(monitor)
        img = Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX")

    if img.width > target_width:
        ratio = target_width / float(img.width)
        new_height = max(1, int(img.height * ratio))
        img = img.resize((target_width, new_height), Image.Resampling.LANCZOS)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def analyze_screen(
    question: str = "Briefly describe what is on my screen and help me with anything important.",
) -> str:
    """Send an in-memory PNG screenshot to Gemini 3.5 Flash-Lite with minimal thinking."""
    try:
        png_bytes = capture_screen_bytes()
    except Exception as exc:
        logger.error("Screen capture failed: %s", exc)
        return "Sorry, I could not capture the screen."

    contents = [
        types.Part.from_bytes(data=png_bytes, mime_type="image/png"),
        question,
    ]
    return _gemini_generate(contents)


def read_document_text(file_path: Path | str) -> str:
    """Read text from .txt, .md, .pdf, or .docx files while blocking sensitive files."""
    path = Path(file_path)
    _check_not_sensitive(path)

    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Document not found: {path}")

    suffix = path.suffix.lower()
    if suffix in {".txt", ".md"}:
        return path.read_text(encoding="utf-8", errors="replace")

    if suffix == ".pdf":
        reader = PdfReader(str(path))
        pages = [(page.extract_text() or "") for page in reader.pages]
        return "\n".join(pages).strip()

    if suffix == ".docx":
        doc = Document(str(path))
        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
        return "\n".join(paragraphs).strip()

    raise ValueError(f"Unsupported document type: {suffix}")


def summarize_document(
    file_path: Path | str,
    instruction: str = "Summarize the key points briefly for spoken playback.",
) -> str:
    """Summarize a local document; sends scanned PDFs directly as bytes to Gemini."""
    path = Path(file_path)
    _check_not_sensitive(path)

    max_chars = int(getattr(config, "MAX_DOC_CHARS", 12000))
    text = read_document_text(path)

    if path.suffix.lower() == ".pdf" and not text.strip():
        pdf_bytes = path.read_bytes()
        if len(pdf_bytes) > 20 * 1024 * 1024:
            return "That PDF is too large to analyze directly right now."
        contents = [
            types.Part.from_bytes(data=pdf_bytes, mime_type="application/pdf"),
            instruction,
        ]
        return _gemini_generate(contents)

    if not text.strip():
        return "That document appears to be empty."

    clipped = text[:max_chars]
    prompt = f"{instruction}\n\nDocument content:\n{clipped}"
    return _gemini_generate(prompt)


def analyze_clipboard(instruction: str = "Summarize this concisely.") -> str:
    """Read and summarize clipboard text safely with truncation."""
    try:
        raw_text = (pyperclip.paste() or "").strip()
    except Exception as exc:
        logger.error("Clipboard read failed: %s", exc)
        return "Sorry, I could not read the clipboard."

    if not raw_text:
        return "Your clipboard is empty."

    max_chars = int(getattr(config, "MAX_CLIPBOARD_CHARS", 8000))
    clipped = raw_text[:max_chars]

    if len(clipped) <= 2000 and config.GROQ_API_KEY and config.is_key_configured(config.GROQ_API_KEY):
        try:
            client = _get_groq_client()
            completion = client.chat.completions.create(
                model=config.GROQ_FAST_MODEL,
                reasoning_effort="low",
                messages=[
                    {"role": "system", "content": "Reply concisely in 1-3 short sentences for spoken playback."},
                    {"role": "user", "content": f"{instruction}\n\nClipboard text:\n{clipped}"},
                ],
            )
            reply = (completion.choices[0].message.content or "").strip()
            if reply:
                return reply
        except Exception as exc:
            logger.warning("Groq clipboard analysis failed, falling back to Gemini: %s", exc)

    return _gemini_generate(f"{instruction}\n\nClipboard text:\n{clipped}")
