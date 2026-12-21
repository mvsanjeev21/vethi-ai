"""AI brain for VETHI AI: intent routing, screen vision, documents, clipboard and the agent loop."""

from __future__ import annotations

import io
import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Callable

import mss
import pyperclip
from docx import Document
from google import genai
from google.genai import types
from groq import Groq
from PIL import Image
from pypdf import PdfReader

import agent_tools
import config
from memory_store import MemoryStore

logger = config.setup_logging()

_GROQ_CLIENT: Groq | None = None


def _get_groq_client() -> Groq:
    global _GROQ_CLIENT
    if _GROQ_CLIENT is None:
        _GROQ_CLIENT = Groq(api_key=config.GROQ_API_KEY)
    return _GROQ_CLIENT


def _strip_punctuation(text: str) -> str:
    """Lower-case and drop commas/periods so spoken punctuation never blocks a match."""
    return " ".join(re.sub(r"[^\w\s+]", " ", str(text or "").lower()).split())


def _speech_correction_rules() -> list[tuple[str, str]]:
    """Built-in mishear fixes plus the hot-reloaded personal dictionary."""
    rules = list(getattr(config, "SPEECH_CORRECTIONS", []))
    try:
        rules.extend(config.load_speech_corrections())
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning("Could not load personal speech corrections: %s", exc)
    return rules


def _correct_text(text: str) -> str:
    result = (text or "").strip()
    for pattern, replacement in _speech_correction_rules():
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


def _gemini_generate(contents: Any, thinking: str = "minimal") -> str:
    """Run one Gemini call.

    thinking="minimal" for single-shot quick checks, "medium" when the model has
    to reason across several steps of a visual verification. No sampling
    parameters are sent: gemini-3.5-flash-lite rejects custom temperature/top_p/
    top_k and frequency/presence penalties.
    """
    if not config.GEMINI_API_KEY or not config.is_key_configured(config.GEMINI_API_KEY):
        return "Gemini API key is not configured in .env."
    try:
        client = genai.Client(api_key=config.GEMINI_API_KEY)
        level = getattr(getattr(types, "ThinkingLevel", None), str(thinking).upper(), thinking)
        gen_config = types.GenerateContentConfig(
            thinking_config=types.ThinkingConfig(thinking_level=level)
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


def _match_learning_phrase(raw: str, clean: str) -> dict[str, Any] | None:
    """Recognise the phrases that teach VETHI a routine, rule or correction."""
    low = raw.strip().lower()

    if clean in {
        "what have you learned",
        "what have you learnt",
        "list my routines",
        "list my rules",
        "list my learned rules",
        "what do you know about me",
    }:
        return {"intent": "list_learned", "reply": "Here is what you have taught me."}

    match = re.match(r"^forget (rule|routine)\s+(.+)$", clean)
    if match:
        kind = match.group(1)
        name = match.group(2).strip(" .")
        if name:
            return {
                "intent": "delete_rule",
                "target": kind,
                "message": name,
                "reply": f"Forgetting that {kind}.",
            }

    # "when I say <misheard> I mean <intended>" -> personal speech dictionary.
    match = re.match(r"^when i say\s+(.+?)\s+i mean\s+(.+)$", low)
    if match:
        heard = match.group(1).strip(" ,.:;")
        meant = match.group(2).strip(" ,.:;")
        if heard and meant:
            return {
                "intent": "speech_fix",
                "target": heard,
                "message": meant,
                "reply": f"Got it. When you say {heard}, I will hear {meant}.",
            }

    match = re.match(r"^speech fix\s+(.+?)\s+to\s+(.+)$", clean)
    if match:
        heard = match.group(1).strip(" .")
        meant = match.group(2).strip(" .")
        if heard and meant:
            return {
                "intent": "speech_fix",
                "target": heard,
                "message": meant,
                "reply": f"Got it. When you say {heard}, I will hear {meant}.",
            }

    # "when I say <trigger>, <instruction>" -> custom routine.
    if " i mean " not in low:
        match = re.match(r"^when i say\s+(.+?)\s*(?:,|:|\bthen\b)\s*(.+)$", low)
        if match:
            trigger = match.group(1).strip(" ,.:;")
            instruction = match.group(2).strip(" ,.:;")
            if trigger and instruction and len(trigger.split()) <= 6:
                return {
                    "intent": "save_routine",
                    "target": trigger,
                    "message": instruction,
                    "reply": f"Got it. When you say {trigger}, I will {instruction}.",
                }

    match = re.match(r"^remember (?:that )?(.+)$", clean)
    if match:
        rule = match.group(1).strip(" .")
        if len(rule.split()) >= 2:
            return {
                "intent": "save_rule",
                "target": "preference",
                "message": rule,
                "reply": "Noted. I will remember that.",
            }

    match = re.match(r"^next time (.+)$", clean)
    if match:
        rule = match.group(1).strip(" .")
        if len(rule.split()) >= 2:
            return {
                "intent": "save_rule",
                "target": "correction",
                "message": rule,
                "reply": "Understood. I will do it that way next time.",
            }

    match = re.match(r"^always (.+)$", clean)
    if match:
        rule = match.group(1).strip(" .")
        if len(rule.split()) >= 3:
            return {
                "intent": "save_rule",
                "target": "preference",
                "message": rule,
                "reply": "Noted. I will always do that.",
            }

    return None


def try_local_shortcut(text: str) -> dict[str, Any] | None:
    """Instant zero-API matcher for common commands to minimize latency & preserve Groq quota."""
    original = str(text or "").strip()
    corrected = _correct_text(text)
    raw = corrected.strip()
    clean = _strip_punctuation(raw)
    if not clean:
        return None

    # Humanoid view toggles are pure UI: answer them before any app-name matching.
    if "humanoid" in clean:
        if any(word in clean for word in ("close", "exit", "stop", "hide", "shut", "off")):
            return {"intent": "close_humanoid", "reply": "Back to the compact view."}
        return {
            "intent": "open_humanoid",
            "reply": "Opening the humanoid view. Say close humanoid or press Escape to come back.",
        }
    if clean in {"normal view", "back to normal view", "normal mode"}:
        return {"intent": "close_humanoid", "reply": "Back to the compact view."}

    # Teaching phrases are read from the raw transcript: "when I say replay mode
    # I mean reply mode" must not be pre-corrected into "reply mode".
    learning = _match_learning_phrase(original, _strip_punctuation(original))
    if learning is not None:
        return learning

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
    return _gemini_generate(contents, thinking="minimal")


def verify_screen(expectation: str) -> str:
    """Check that an action actually produced the expected result on screen.

    Uses medium thinking because the model has to reason over several visual
    details (window title, content, dialogs) rather than answer one quick
    question.
    """
    goal = (expectation or "").strip()
    if not goal:
        return "Tell me what I should verify on screen."
    try:
        png_bytes = capture_screen_bytes()
    except Exception as exc:
        logger.error("Screen capture failed: %s", exc)
        return "Sorry, I could not capture the screen."

    contents = [
        types.Part.from_bytes(data=png_bytes, mime_type="image/png"),
        (
            "You are verifying the result of a desktop action. Expected outcome: "
            f"{goal}\n"
            "Look at the screenshot and answer in at most three short lines: "
            "1) is the expected outcome visible (yes/no), "
            "2) the evidence you see, "
            "3) the single next step if it is not visible yet."
        ),
    ]
    return _gemini_generate(contents, thinking="medium")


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


# ---------------------------------------------------------------------------
# Response modes (REPLY vs SILENT)
# ---------------------------------------------------------------------------

class ResponseMode(str, Enum):
    """How the assistant should respond to one command."""

    REPLY = "REPLY"
    SILENT = "SILENT"


_SILENT_CUES: tuple[str, ...] = (
    "no need response",
    "no need for a response",
    "no need to respond",
    "no response needed",
    "no reply needed",
    "no reply",
    "don't respond",
    "dont respond",
    "do not respond",
    "don't reply",
    "dont reply",
    "do not reply",
    "don't say anything",
    "dont say anything",
    "stay silent",
    "stay quiet",
    "silently",
    "just do it",
    "no talking",
)

_REPLY_CUES: tuple[str, ...] = (
    "reply back",
    "respond back",
    "reply to me",
    "answer me",
    "tell me",
    "let me know",
    "say it out loud",
    "speak the result",
)

_STICKY_SILENT_CUES: tuple[str, ...] = (
    "keep silent mode on",
    "keep silent mode",
    "stay silent from now",
    "always stay silent",
    "silent mode on",
    "turn silent mode on",
    "enable silent mode",
)

_STICKY_REPLY_CUES: tuple[str, ...] = (
    "turn response back on",
    "turn responses back on",
    "response back on",
    "turn silent mode off",
    "disable silent mode",
    "reply mode on",
    "normal mode on",
    "speak again",
)

# Bare two-word toggles ("silent mode", "reply mode"). Matched exactly so that
# "turn silent mode off" still resolves through _STICKY_REPLY_CUES.
_BARE_SILENT_CUES: tuple[str, ...] = ("silent mode", "silence mode", "stay silent")
_BARE_REPLY_CUES: tuple[str, ...] = ("reply mode", "response mode", "normal mode", "speak mode")

_ALL_MODE_CUES: tuple[str, ...] = tuple(
    sorted(
        set(
            _SILENT_CUES
            + _REPLY_CUES
            + _STICKY_SILENT_CUES
            + _STICKY_REPLY_CUES
            + _BARE_SILENT_CUES
            + _BARE_REPLY_CUES
        ),
        key=len,
        reverse=True,
    )
)


class ResponseModeController:
    """Decide per command whether to speak, and remember sticky silent toggles."""

    def __init__(self) -> None:
        self.sticky: ResponseMode | None = None
        self.mode: ResponseMode = ResponseMode.REPLY

    @staticmethod
    def _strip_cues_raw(text: str) -> str:
        cleaned = str(text or "")
        for cue in _ALL_MODE_CUES:
            cleaned = re.sub(re.escape(cue), " ", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s+", " ", cleaned).strip(" ,.;:-")
        return re.sub(r"\b(and|then|please)\s*$", "", cleaned, flags=re.IGNORECASE).strip(" ,.;:-")

    def strip_cues(self, text: str) -> str:
        """Remove mode cues; keeps the original text when nothing else is left."""
        return self._strip_cues_raw(text) or str(text or "").strip()

    def cue_only(self, text: str) -> bool:
        """True when the utterance is only a mode toggle, not a task."""
        return not self._strip_cues_raw(text)

    def parse(self, text: str) -> tuple[ResponseMode, str]:
        """Return the effective mode for this command plus the command without cues."""
        raw = str(text or "").strip()
        low = raw.lower()
        bare = low.strip(" .,!?")
        mode = self.sticky or ResponseMode.REPLY

        if bare in _BARE_SILENT_CUES:
            self.sticky = ResponseMode.SILENT
            mode = ResponseMode.SILENT
        elif bare in _BARE_REPLY_CUES:
            self.sticky = ResponseMode.REPLY
            mode = ResponseMode.REPLY
        elif any(cue in low for cue in _STICKY_SILENT_CUES):
            self.sticky = ResponseMode.SILENT
            mode = ResponseMode.SILENT
        elif any(cue in low for cue in _STICKY_REPLY_CUES):
            self.sticky = ResponseMode.REPLY
            mode = ResponseMode.REPLY

        if any(cue in low for cue in _SILENT_CUES):
            mode = ResponseMode.SILENT
        elif any(cue in low for cue in _REPLY_CUES):
            mode = ResponseMode.REPLY
        elif raw.endswith("?"):
            mode = ResponseMode.REPLY

        self.mode = mode
        return mode, self.strip_cues(raw)


# ---------------------------------------------------------------------------
# Agent loop: OBSERVE -> ACT -> VERIFY -> ADVANCE
# ---------------------------------------------------------------------------

class AgentState(str, Enum):
    """States emitted to the overlay so it can follow the agent."""

    LISTENING = "LISTENING"
    WORKING = "WORKING"
    SCANNING = "SCANNING"
    DONE = "DONE"
    IDLE = "IDLE"


_STATE_SUBSCRIBERS: list[Callable[[AgentState], None]] = []


def subscribe_state(callback: Callable[[AgentState], None]) -> Callable[[], None]:
    """Register an overlay/UI callback. Returns an unsubscribe function."""
    if callback not in _STATE_SUBSCRIBERS:
        _STATE_SUBSCRIBERS.append(callback)

    def unsubscribe() -> None:
        if callback in _STATE_SUBSCRIBERS:
            _STATE_SUBSCRIBERS.remove(callback)

    return unsubscribe


def _emit_state(state: AgentState) -> None:
    for callback in list(_STATE_SUBSCRIBERS):
        try:
            callback(state)
        except Exception as exc:  # a broken overlay must never break a task
            logger.warning("Agent state callback failed: %s", exc)


@dataclass
class AgentResult:
    """Outcome of one run_agent() call."""

    status: str
    summary: str
    turns: int = 0
    transcript: list[tuple[str, str]] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.status == "done"


_AGENT_SYSTEM_PROMPT = """You are VETHI AI, an autonomous Windows 11 desktop operator.
You control the user's laptop through tools and you keep working until the task is really done.

Work in four phases, every turn:
1. OBSERVE - read the observation lines ([OBSERVE] ...) and tool results. Never assume the screen state.
2. ACT - call the smallest set of tools that moves the task forward.
3. VERIFY - after acting, use the observation or the verify_screen tool to check the result really happened.
4. ADVANCE - if the result is not there, fix it; if it is, finish the task.

Rules:
- The newest instruction wins. If the user corrects themselves mid-sentence or a later instruction contradicts an earlier step, drop the old plan and follow the newest instruction.
- Prefer chaining: open the app, focus it, type, then verify. Never claim success without evidence from a tool result or a screen check.
- Read-only by default on accounts, dashboards and settings. Do not change settings, publish, post, pay, or delete anything unless the user explicitly asked; the runtime will ask them to confirm those actions.
- If a critical target is missing (no such contact, no such file, app not installed), stop and use finish() to ask one short question instead of guessing.
- Never narrate your steps. The runtime speaks only your finish() summary.
- finish() summary must be ONE short natural sentence describing the finished result, e.g. "Your sales spreadsheet is open on screen."
- If the user asked for silence, the runtime suppresses that sentence; do not mention silence yourself.
"""


def _agent_model() -> str:
    return str(getattr(config, "AGENT_MODEL", "") or config.GROQ_FAST_MODEL)


def _create_agent_completion(client: Any, messages: list[dict[str, Any]]) -> Any:
    """Call Groq with native tool calling and medium reasoning effort."""
    kwargs: dict[str, Any] = {
        "model": _agent_model(),
        "messages": messages,
        "tools": agent_tools.TOOL_SPECS,
        "tool_choice": "auto",
    }
    try:
        return client.chat.completions.create(**kwargs, reasoning_effort="medium")
    except TypeError:  # older groq SDK without reasoning_effort
        logger.warning("Groq SDK rejected reasoning_effort; retrying without it.")
        return client.chat.completions.create(**kwargs)


def _assistant_message(content: str, tool_calls: list[Any]) -> dict[str, Any]:
    """Normalize a Groq assistant turn into a plain dict we can append to history."""
    payload: dict[str, Any] = {"role": "assistant", "content": content or ""}
    if tool_calls:
        payload["tool_calls"] = [
            {
                "id": str(getattr(call, "id", "") or f"call_{index}"),
                "type": "function",
                "function": {
                    "name": str(getattr(getattr(call, "function", None), "name", "") or ""),
                    "arguments": str(getattr(getattr(call, "function", None), "arguments", "") or "{}"),
                },
            }
            for index, call in enumerate(tool_calls)
        ]
    return payload


def _parse_tool_arguments(raw_arguments: Any) -> dict[str, Any]:
    if isinstance(raw_arguments, dict):
        return dict(raw_arguments)
    text = str(raw_arguments or "").strip() or "{}"
    try:
        parsed = json.loads(text)
    except (TypeError, ValueError):
        logger.warning("Planner sent invalid JSON arguments: %s", text[:200])
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _yield_requested(yield_check: Callable[[], bool] | None) -> bool:
    if yield_check is None:
        return False
    try:
        return bool(yield_check())
    except Exception as exc:
        logger.warning("Yield check failed: %s", exc)
        return False


_KNOWLEDGE_HINTS: tuple[str, ...] = (
    "my file",
    "my files",
    "my note",
    "my notes",
    "my document",
    "my documents",
    "my spreadsheet",
    "my sheet",
    "my folder",
    "my resume",
    "my invoice",
    "in my files",
    "from my files",
    "search my",
    "look in my",
)


def _wants_own_files(text: str) -> bool:
    low = str(text or "").lower()
    return any(hint in low for hint in _KNOWLEDGE_HINTS)


def _knowledge_context(goal: str, limit: int = 3) -> str:
    """Top-k snippets from the local index, or "" when nothing matches."""
    try:
        db_path = Path(getattr(config, "KNOWLEDGE_DB_PATH", Path("knowledge_base.db")))
        if not db_path.exists():
            return ""
        import knowledge_base

        kb = knowledge_base.default_kb()
        if not kb.has_sources():
            return ""
        return kb.build_context(goal, limit=limit)
    except Exception as exc:  # pragma: no cover - index is optional
        logger.debug("Knowledge lookup unavailable: %s", exc)
        return ""


def _agent_system_content(memory_store: MemoryStore | None = None, goal: str = "") -> str:
    """Base operator prompt plus what the user taught VETHI (phone-scrubbed)."""
    content = _AGENT_SYSTEM_PROMPT + "\n" + agent_tools.observe_environment()
    snippets = _knowledge_context(goal) if goal else ""
    if snippets:
        content += "\n\n" + snippets
    if memory_store is None:
        return content
    try:
        learned = memory_store.build_learned_context()
    except Exception as exc:
        logger.warning("Learned context unavailable: %s", exc)
        return content
    if learned:
        content += "\n\nWhat the user taught you (follow these):\n" + learned
    return content


def run_agent(
    goal: str,
    *,
    max_turns: int = 8,
    confirm_cb: Callable[[str], bool] | None = None,
    yield_check: Callable[[], bool] | None = None,
    memory_store: MemoryStore | None = None,
    max_calls_per_turn: int = 4,
) -> AgentResult:
    """Plan and execute an open-ended desktop task with Groq native tool calling.

    confirm_cb(prompt) -> bool is called for actions that need user approval;
    yield_check() -> bool lets the caller stop the loop (stop word, pause, or
    real mouse/keyboard activity).
    """
    text = str(goal or "").strip()
    if not text:
        return AgentResult("error", "I didn't catch a command.")
    if not config.GROQ_API_KEY or not config.is_key_configured(config.GROQ_API_KEY):
        return AgentResult("error", "Groq API key is not configured in .env.")

    turns_allowed = max(1, int(max_turns))
    transcript: list[tuple[str, str]] = []
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": _agent_system_content(memory_store, text)},
        {"role": "user", "content": text},
    ]

    try:
        client = _get_groq_client()
    except Exception as exc:
        logger.error("Groq client unavailable: %s", exc)
        return AgentResult("error", "I can't reach the planner right now.")

    _emit_state(AgentState.WORKING)
    for turn in range(1, turns_allowed + 1):
        if _yield_requested(yield_check):
            _emit_state(AgentState.IDLE)
            return AgentResult("yielded", "Stopped.", turn - 1, transcript)

        try:
            completion = _create_agent_completion(client, messages)
        except Exception as exc:
            logger.error("Agent planning call failed: %s", exc)
            _emit_state(AgentState.IDLE)
            return AgentResult("error", "Sorry, I couldn't plan that task.", turn - 1, transcript)

        try:
            message = completion.choices[0].message
        except (AttributeError, IndexError, TypeError):
            logger.error("Unexpected planner response: %r", completion)
            _emit_state(AgentState.IDLE)
            return AgentResult("error", "Sorry, I got an unexpected planning response.", turn - 1, transcript)

        calls = list(getattr(message, "tool_calls", None) or [])
        content = str(getattr(message, "content", "") or "").strip()

        if not calls:
            _emit_state(AgentState.DONE)
            return AgentResult("done", content or "Done.", turn, transcript)

        messages.append(_assistant_message(content, calls))

        for call in calls[: max(1, int(max_calls_per_turn))]:
            if _yield_requested(yield_check):
                _emit_state(AgentState.IDLE)
                return AgentResult("yielded", "Stopped.", turn, transcript)

            name = str(getattr(getattr(call, "function", None), "name", "") or "").strip()
            call_id = str(getattr(call, "id", "") or f"call_{turn}")
            arguments = _parse_tool_arguments(getattr(getattr(call, "function", None), "arguments", "{}"))

            if name == "finish":
                summary = str(arguments.get("summary") or content or "Done.").strip()
                _emit_state(AgentState.DONE)
                return AgentResult("done", summary, turn, transcript)

            question = agent_tools.needs_confirmation(name, arguments)
            if question:
                _emit_state(AgentState.LISTENING)
                approved = False
                if confirm_cb is not None:
                    try:
                        approved = bool(confirm_cb(question))
                    except Exception as exc:
                        logger.warning("Confirmation callback failed: %s", exc)
                        approved = False
                _emit_state(AgentState.WORKING)
                if not approved:
                    observation = (
                        "The user did not approve this action. Do not retry it; "
                        "pick a safer approach or finish and say what you need."
                    )
                    transcript.append((name, observation))
                    messages.append({"role": "tool", "tool_call_id": call_id, "content": observation})
                    continue

            _emit_state(AgentState.SCANNING if agent_tools.is_observation_tool(name) else AgentState.WORKING)
            result = agent_tools.dispatch(name, arguments, memory_store=memory_store)
            transcript.append((name, result))
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": agent_tools.format_tool_result(name, result),
                }
            )

    _emit_state(AgentState.DONE)
    return AgentResult(
        "max_turns",
        "I stopped after several steps; the last result is on screen.",
        turns_allowed,
        transcript,
    )
