# VETHI AI

A Windows 11 voice assistant: wake word, speaker check, Groq Whisper STT, Groq intent
routing, Gemini vision, Edge-TTS, Gmail and Calendar, app launching, WhatsApp and
LinkedIn drafting, plus a floating HUD and tray icon.

Requires Windows 11, Python 3.10+, a microphone and speakers.

## Install

```
git clone https://github.com/mvsanjeev21/vethi-ai.git
cd vethi-ai
py -3 -m venv venv
.\venv\Scripts\python.exe -m pip install --upgrade pip
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Configure `.env`

Copy `.env.example` to `.env` and fill in the two keys:

```
copy .env.example .env
```

- `GROQ_API_KEY` - speech to text and intent routing.
- `GEMINI_API_KEY` - screen vision, document summaries, LinkedIn drafts.

Optional keys: `GROQ_FAST_MODEL`, `GROQ_STT_MODEL`, `GEMINI_VISION_MODEL`, `TTS_VOICE`,
`MIC_DEVICE_INDEX`, `STT_LANGUAGE`, `STT_PROMPT`. See `.env.example` for defaults.

Never commit `.env`, `credentials.json`, `token.json`, `owner_voice.npy`, the SQLite
database or the log file. `.gitignore` already covers them.

## Enroll your voice

```
.\venv\Scripts\python.exe enroll_voice.py
```

Pick your microphone index, then repeat the three phrases when prompted. The result is
written to `owner_voice.npy` and is used to ignore other speakers. Until this file exists
the assistant warns at startup and accepts any speaker.

## Run

```
.\venv\Scripts\python.exe main.py
```

Useful flags: `--console` (log to console), `--no-tray` (no tray icon), `--quiet` (skip
the spoken greeting). The tray menu has Listen Now, Type Command, Morning Briefing,
pause/resume, app index refresh and the Google connection.

## Optional setup

- **Google Workspace** - download an OAuth desktop client and save it as
  `credentials.json` in this folder, then use the tray item
  `Connect Google (Gmail & Calendar)`. `token.json` is written on first sign-in.
- **Start with Windows** - `.\venv\Scripts\python.exe setup_startup.py`
  (needs `pywin32`; remove with `--remove`).
- **Health check** - `.\venv\Scripts\python.exe check_foundation.py` prints a PASS/WARN/FAIL
  table for dependencies, keys, microphone and screen capture.

## Privacy defaults

WhatsApp messages are drafted, never auto-sent, until you change
`AUTO_SEND_WHATSAPP` / `REQUIRE_CONFIRM_BEFORE_SEND` in `config.py`. Contact phone
numbers stay in the local SQLite database and are not sent to any model.

## Tests

Offline scripts: `test_brain.py`, `test_actions.py`, `test_upgrades.py`, `test_voice.py`.
They need Windows, a microphone, a populated Start Menu and a live `.env`, so run them on
the target laptop:

```
.\venv\Scripts\python.exe test_brain.py
.\venv\Scripts\python.exe test_actions.py
.\venv\Scripts\python.exe test_upgrades.py
.\venv\Scripts\python.exe test_voice.py
```
