# Vedhi AI

This repo only. Windows 11 HP laptop, 2GB GPU. Local work stays on CPU/RAM. No Ollama, local LLMs/VLMs, PyTorch, CUDA, `pyaudio`, `resemblyzer`, `webrtcvad`, or `dlib`.

STT: `groq`, `whisper-large-v3-turbo`. Routing and text: `groq`, `openai/gpt-oss-20b` (JSON). Free tier is 10 RPM / 100 RPD for both (Dec 14, 2026): wake word and silence stay on CPU; call Groq only after a real command. Vision and PDFs: `google-genai`, `gemini-3.5-flash-lite`, default minimal thinking (`thinking_level="minimal"` only if set). Never pass `temperature`, `top_p`, `top_k`, `frequency_penalty`, or `presence_penalty`. TTS: `edge-tts` via `pygame-ce` (import `pygame`; do not install original `pygame`), `pyttsx3` fallback. Gmail and Calendar: `google-api-python-client`, `google-auth-httplib2`, `google-auth-oauthlib`; OAuth files `credentials.json` and `token.json`.

`pythonw.exe`: `BASE_DIR = Path(__file__).resolve().parent`, never `os.getcwd()`. Utf-8 `FileHandler` to `vedhi_ai.log`; `StreamHandler` only if `sys.stdout is not None`. COM (`pycaw`, `comtypes`, `pyttsx3`) on a background thread with `CoInitialize()` and `finally: CoUninitialize()`. Call `pygame.mixer.music.unload()` before deleting a temp `.mp3`. Wrap API and OS calls in `try/except` and log them.

Phases: 1 foundation. 2 voice auth (`owner_voice.npy`, Groq STT, TTS). 3 brain, `mss` vision, docs, clipboard, `vedhi_memory.db`. 4 apps, Gmail, Calendar, WhatsApp gated by `AUTO_SEND_WHATSAPP`, LinkedIn drafts, permitted typing, system controls. 5 silent startup, `pystray`, single-instance lock, tests. Later phases only when asked.
