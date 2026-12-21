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

## Agent mode

Simple commands (time, timers, volume, brightness, pause/stop) are answered by the local
router in `brain.try_local_shortcut()` with zero API calls. Anything else goes to the
agent loop, which plans with Groq native tool calling (`openai/gpt-oss-20b`,
`reasoning_effort="medium"`) and repeats OBSERVE -> ACT -> VERIFY -> ADVANCE until the
task is done or `AGENT_MAX_TURNS` (default 8) runs out.

- Tools cover app launching, window focus/maximize, safe typing and key presses, file
  search, screen inspection (`inspect_screen` = quick, `verify_screen` = multi-step
  Gemini check), Gmail/Calendar, and `compile_deliverable`, which writes a styled
  `.xlsx` (openpyxl) or `.docx` and leaves it open in the foreground.
- Destructive steps (deleting a file, sending a WhatsApp message) pause the loop and ask
  you out loud before they run. Everything else is read-only by default.
- Say "stop", press Escape or move the mouse and the loop yields immediately.
- Reply mode: one short sentence after the result is on screen, never step narration.
  Add "no need response" / "stay silent" / "just do it" for a silent run, or
  "keep silent mode on" / "turn response back on" to make silence sticky.
- The loop emits LISTENING, WORKING, SCANNING, DONE and IDLE to the overlay through
  `brain.subscribe_state()`.

## Visual feedback

`overlay.py` adds three click-through layers (`WS_EX_LAYERED | WS_EX_TRANSPARENT |
WS_EX_TOPMOST`) that are driven by the same state machine as the tray, so they work in
both REPLY and SILENT mode:

- a compact pill at the top-center with a pulsing waveform while listening, a brief
  "Done" on completion, then it fades;
- a soft green glow around the screen edges while the agent is working;
- a short green sweep across the focused window while it is scanning.

It is a no-op stub when tkinter or Windows colour-key transparency is unavailable, and
`OVERLAY_ENABLED=false` turns it off entirely. `hud.py` keeps its own small window; both
close cleanly on shutdown (they destroy the window and join their thread).

## Humanoid view

An optional immersive avatar window, opened only when you ask for it:

- say **"open humanoid"** / **"humanoid mode"**, use the tray item
  **Open Humanoid View**, or press it again to close;
- close with **"close humanoid"** / **"exit humanoid"** / **"normal view"**,
  `Esc`, or the same tray item. It never closes on a timer.

Both intents are answered by `brain.try_local_shortcut()` with zero API calls, so
they work even without a Groq key. The window is borderless and fullscreen;
`F11` or a double-click toggles a windowed size, `Esc` closes it.

It renders with tkinter Canvas + Pillow only (no OpenGL, no shaders, no video
file): an ~11 s morph (plasma orb -> implode -> white core -> two-arm galaxy ->
dotted wireframe bust -> sternum shockwave -> neon line-art bust), then a
faceless bust with flowing hair strands, breathing shimmer, an occasional forked
lightning arc, and a pulse tied to LISTENING / WORKING / SPEAKING / IDLE. Voice
commands keep working while it is open because it runs on its own thread.

## One UI thread

Windows cannot host several independent Tk interpreters in one process: the
second `tk.Tk()` fails with `image "pyimageN" doesn't exist`. So `ui_thread.py`
owns exactly one hidden root on one daemon thread, and the HUD, the overlay
layers, the humanoid view and the text-command dialog are all
`tk.Toplevel(master=root)` children of it. Other threads only call
`ui_thread.post()` (fire and forget) or `ui_thread.call()` (wait for a result);
the UI thread drains that queue every 16 ms. Every `PhotoImage` is created with
an explicit `master=` and kept on its widget's owner. On shutdown the windows
close, the voice loop stops, then the root is destroyed and the thread joined.

## Privacy defaults

WhatsApp messages are drafted, never auto-sent, until you change
`AUTO_SEND_WHATSAPP` / `REQUIRE_CONFIRM_BEFORE_SEND` in `config.py`. Contact phone
numbers stay in the local SQLite database and are not sent to any model.

## Training VETHI (4 Ways)

Everything below is local: nothing is uploaded, and every artifact is gitignored.

**1. Habits, routines and corrections** - just talk:

| Say | What happens |
|---|---|
| "when I say morning setup, open Chrome and Excel" | saves a routine; saying "morning setup" runs it |
| "remember that I like filter coffee" | saves a preference used in every agent prompt |
| "next time open notepad instead" | saves a correction |
| "forget routine morning setup" | deletes it |
| "what have you learned" | reads your rules and routines back |

**2. Your voice** - run `python enroll_voice.py` once (six short phrases). Use
`--append` to blend a new session into the old profile and `--check` to see a
live similarity score. Fix a repeated mishear by saying
"when I say replay mode I mean reply mode"; it is saved to
`speech_corrections.json` and reloaded without a restart.

**3. Your files** - right-click the tray icon -> **Index Knowledge Folder...**,
or list folders in `KNOWLEDGE_FOLDERS` in `.env`. Then ask
"what did I write in my notes about the plumber" and VETHI searches your own
txt, md, csv, pdf, docx and xlsx files offline (FTS5 + BM25). Secrets, keys,
databases and logs are never indexed.

**4. A local wake word** - optional and free: follow
[`training/README_WAKEWORD.md`](training/README_WAKEWORD.md) to train
"Hey Vethi" with the openWakeWord Colab trainer, drop the three `.onnx` files in
`models/`, install `requirements-wakeword.txt` and set
`USE_LOCAL_WAKEWORD=true`. Without it VETHI keeps using the Whisper text check.

## Tests

Cross-platform unit tests (no keys, no microphone, no Windows): `test_agent.py` mocks the
Groq planner and Gemini client and covers tool dispatch, confirmations, yielding, state
callbacks, REPLY/SILENT parsing and the .xlsx/.docx builders.

```
python -m unittest test_agent -v
```

The rest of the cross-platform suites run the same way: `test_overlay`, `test_humanoid`,
`test_ui_thread`, `test_ui_windows`, `test_phrases`, `test_activity` (user-takeover
detection), `test_safety` (the confirmation gate) and one suite per training layer:
`test_training_memory`, `test_training_voice`, `test_knowledge_base`, `test_wake_word`.

```
python -m unittest test_agent test_overlay test_humanoid test_ui_thread test_ui_windows ^
  test_phrases test_activity test_safety test_training_memory test_training_voice ^
  test_knowledge_base test_wake_word
```

282 tests, all offline (no keys, no microphone, no Windows).

Offline scripts: `test_brain.py`, `test_actions.py`, `test_upgrades.py`, `test_voice.py`.
They need Windows, a microphone, a populated Start Menu and a live `.env`, so run them on
the target laptop:

```
.\venv\Scripts\python.exe test_brain.py
.\venv\Scripts\python.exe test_actions.py
.\venv\Scripts\python.exe test_upgrades.py
.\venv\Scripts\python.exe test_voice.py
```
