"""Foundation settings for Vedhi AI. Paths stay anchored to this file."""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR: Path = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


def _env(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


def _env_int_optional(name: str) -> int | None:
    val = os.getenv(name, "").strip()
    if val:
        try:
            return int(val)
        except ValueError:
            return None
    return None


def _env_int(name: str, default: int) -> int:
    value = _env_int_optional(name)
    return default if value is None else value


ASSISTANT_NAME: str = "VETHI AI"
WAKE_WORDS: list[str] = [
    "hey vedhi ai",
    "hey vedhi",
    "ok vedhi",
    "okay vedhi",
    "hello vedhi",
    "vedhi ai",
    "vedhi",
    "hey vethi ai",
    "hey vethi",
    "ok vethi",
    "okay vethi",
    "hello vethi",
    "vethi ai",
    "vethi",
    "hey vedi ai",
    "hey vedi",
    "ok vedi",
    "okay vedi",
    "hello vedi",
    "vedi ai",
    "vedi",
    "hey vedy",
    "ok vedy",
    "okay vedy",
    "vedy",
    "vaidhi",
    "vedha",
]

SPEECH_CORRECTIONS: list[tuple[str, str]] = [
    (r"\bopen the cloud\b", "open claude"),
    (r"\bask the cloud\b", "ask claude"),
    (r"\bthe cloud\b(?=\s+(?:and|to)\s+search\b)", "claude"),
    (r"\bbala\s+aids\s+j\b", "balaji"),
    (r"\bbala\s+aji\b", "balaji"),
    (r"\bbalaji\s+j\b", "balaji"),
    (r"\bwhat'?s\s+app\b", "whatsapp"),
    (r"\bwatsapp\b", "whatsapp"),
    (r"\byou\s+tube\b", "youtube"),
    (r"\bvs\s*code\b", "vscode"),
    (r"\bvisual\s+studio\s+code\b", "vscode"),
    (r"\binsta\s+gram\b", "instagram"),
    (r"\bchat\s+gpt\b", "chatgpt"),
    (r"\bg\s*mail\b", "gmail"),
    (r"\bgit\s+hub\b", "github"),
    (r"\blinked\s+in\b", "linkedin"),
    (r"\bpower\s+point\b", "powerpoint"),
    (r"\banti\s+gravity\b", "antigravity"),
    # Live Whisper mishears of the mode commands. Deliberately narrow: only whole
    # phrases are rewritten, so an ambiguous word like "top" is never remapped.
    (r"\breplay\s+mode\b", "reply mode"),
    (r"\bno\s+need\s+reason\b", "no need response"),
    (r"\bsilence\s+mode\b", "silent mode"),
    (r"\bhuman\s+oid\b", "humanoid"),
]

WHISPER_HALLUCINATIONS: set[str] = {
    "thank you",
    "thanks for watching",
    "thank you for watching",
    "thanks for listening",
    "please subscribe",
    "subtitles by",
    "you",
    "bye",
    "bye bye",
    "mbc",
    "...",
    ".",
}

STT_LANGUAGE: str = _env("STT_LANGUAGE") or "en"
STT_PROMPT: str = (
    _env("STT_PROMPT")
    or (
        "Hey Vethi, Hey Vedhi AI, Okay Vethi, stop, sleep, reply mode, "
        "silent mode, no need response, open humanoid, close humanoid, "
        "normal view, morning briefing, open WhatsApp, YouTube, Gmail, "
        "Google Calendar, Claude, ChatGPT, Copilot, Gemini, Cursor, VS Code, "
        "Antigravity, GitHub, Instagram, LinkedIn, Telegram, Spotify, Canva, "
        "Word, Excel, PowerPoint, Notepad, Chrome, Edge, Firefox, Phone Link, "
        "File Explorer, Settings, Task Manager, n8n, XAMPP, VLC, Balaji, Bala, Amma."
    )
)

SAMPLE_RATE: int = 16000
CHANNELS: int = 1
RMS_SPEECH_THRESHOLD: float = 0.015
MIN_SPEECH_SECONDS: float = 0.25
# Hard floor for an accepted capture. Short one-word commands ("stop", "sleep")
# run about 0.2 s, so this must stay below MIN_SPEECH_SECONDS.
MIN_AUDIO_SECONDS: float = 0.12
# Audio kept from just before the trigger so the first consonant is not clipped.
PREROLL_SECONDS: float = 0.30
MAX_COMMAND_SECONDS: float = 8.0
SILENCE_ENDPOINT_SECONDS: float = 0.65
# A desk click or a cough can cross the RMS threshold for a single block. Require
# a couple of active frames and a little voiced audio before paying for a Whisper
# call; a spoken "stop" (~0.2 s) still passes both.
MIN_SPEECH_FRAMES: int = 2
MIN_ACTIVE_SPEECH_SECONDS: float = 0.08
FOLLOW_UP_WINDOW_SECONDS: float = 25.0

VOICE_PROFILE_PATH: Path = BASE_DIR / "owner_voice.npy"
VOICE_SIMILARITY_THRESHOLD: float = 0.72

MEMORY_DB_PATH: Path = BASE_DIR / "vedhi_memory.db"
LOG_PATH: Path = BASE_DIR / "vedhi_ai.log"
APP_INDEX_PATH: Path = BASE_DIR / "app_index.json"
TTS_CACHE_DIR: Path = BASE_DIR / "tts_cache"
SINGLE_INSTANCE_PORT: int = 47652

TTS_VOICE: str = _env("TTS_VOICE") or "en-IN-NeerjaNeural"
MIC_DEVICE_INDEX: int | None = _env_int_optional("MIC_DEVICE_INDEX")

GROQ_API_KEY: str = _env("GROQ_API_KEY")
GEMINI_API_KEY: str = _env("GEMINI_API_KEY")
GROQ_FAST_MODEL: str = _env("GROQ_FAST_MODEL") or "openai/gpt-oss-20b"
GROQ_STT_MODEL: str = _env("GROQ_STT_MODEL") or "whisper-large-v3-turbo"
GEMINI_VISION_MODEL: str = _env("GEMINI_VISION_MODEL") or "gemini-3.5-flash-lite"

# Click-through visual overlay (status pill, screen-edge glow, scanning sweep).
OVERLAY_ENABLED: bool = (_env("OVERLAY_ENABLED") or "true").strip().lower() not in {"0", "false", "no", "off"}

# Agent loop (open-ended tool calling). GROQ_FAST_MODEL is reused as the planner.
AGENT_MODEL: str = _env("AGENT_MODEL") or GROQ_FAST_MODEL
AGENT_MAX_TURNS: int = _env_int("AGENT_MAX_TURNS", 8)
AGENT_MAX_CALLS_PER_TURN: int = _env_int("AGENT_MAX_CALLS_PER_TURN", 4)

GOOGLE_CREDENTIALS_PATH: Path = BASE_DIR / (
    _env("GOOGLE_CREDENTIALS_FILE") or "credentials.json"
)
GOOGLE_TOKEN_PATH: Path = BASE_DIR / (_env("GOOGLE_TOKEN_FILE") or "token.json")
GOOGLE_SCOPES: list[str] = [
    "https://www.googleapis.com/auth/gmail.readonly",
    "https://www.googleapis.com/auth/gmail.compose",
    "https://www.googleapis.com/auth/calendar.events",
]

AUTO_SEND_WHATSAPP: bool = False
REQUIRE_CONFIRM_BEFORE_SEND: bool = True
WHATSAPP_POLL_TIMEOUT: float = 5.0
WHATSAPP_POLL_INTERVAL: float = 0.15

ALLOWED_TYPING_APPS: list[str] = [
    "whatsapp",
    "telegram",
    "notepad",
    "chrome",
    "edge",
    "firefox",
    "opera",
    "cursor",
    "code",
    "antigravity",
    "claude",
    "chatgpt",
    "copilot",
    "word",
    "onenote",
    "linkedin",
    "teams",
    "discord",
    "slack",
]

URL_SHORTCUTS: dict[str, str] = {
    "gmail": "https://mail.google.com",
    "youtube": "https://www.youtube.com",
    "gemini": "https://gemini.google.com",
    "chatgpt": "https://chatgpt.com",
    "claude": "https://claude.ai",
    "perplexity": "https://www.perplexity.ai",
    "linkedin": "https://www.linkedin.com",
    "calendar": "https://calendar.google.com",
    "drive": "https://drive.google.com",
    "google drive": "https://drive.google.com",
    "docs": "https://docs.google.com",
    "sheets": "https://sheets.google.com",
    "maps": "https://maps.google.com",
    "translate": "https://translate.google.com",
    "whatsapp": "https://web.whatsapp.com",
    "github": "https://github.com",
    "instagram": "https://www.instagram.com",
    "spotify": "https://open.spotify.com",
    "netflix": "https://www.netflix.com",
    "reddit": "https://www.reddit.com",
    "twitter": "https://x.com",
    "x": "https://x.com",
    "news": "https://news.google.com",
    "stackoverflow": "https://stackoverflow.com",
}

APP_SHORTCUTS: dict[str, str] = {
    "cursor": "cursor",
    "vscode": "code",
    "chrome": "chrome",
    "edge": "msedge",
    "whatsapp": "whatsapp",
    "notepad": "notepad",
    "calculator": "calc",
    "explorer": "explorer",
    "terminal": "wt",
    "phonelink": "ms-phone:",
}

SAFE_SEARCH_DIRS: list[Path] = [
    path
    for path in (
        Path.home() / "Desktop",
        Path.home() / "Documents",
        Path.home() / "Downloads",
    )
    if path.is_dir()
]

IGNORED_DIR_NAMES: set[str] = {
    "venv",
    ".venv",
    ".git",
    "node_modules",
    "__pycache__",
    "AppData",
}

# Phase 3 additions
MAX_DOC_CHARS: int = 12000
MAX_CLIPBOARD_CHARS: int = 8000
MAX_SCREEN_WIDTH: int = 1280
MAX_HISTORY_ROWS: int = 20


def is_key_configured(key_value: str) -> bool:
    """Return True when a key looks like a real secret, not a template."""
    value = key_value.strip()
    return bool(value) and not value.startswith("your_") and len(value) >= 15


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    """Log to vedhi_ai.log. Attach a console handler only when stdout exists."""
    logger = logging.getLogger("vedhi")
    logger.setLevel(level)
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")

    log_path = str(LOG_PATH)
    has_file = any(
        isinstance(handler, logging.FileHandler)
        and getattr(handler, "baseFilename", None) == log_path
        for handler in logger.handlers
    )
    if not has_file:
        file_handler = logging.FileHandler(LOG_PATH, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    if sys.stdout is not None:
        has_stream = any(
            type(handler) is logging.StreamHandler for handler in logger.handlers
        )
        if not has_stream:
            stream_handler = logging.StreamHandler(sys.stdout)
            stream_handler.setFormatter(formatter)
            logger.addHandler(stream_handler)

    return logger

