"""Verify the Vedhi AI foundation. Exit 0 when nothing FAILs."""

from __future__ import annotations

import contextlib
import importlib
import io
import logging
import py_compile
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

IMPORT_NAMES = {
    "groq": "groq",
    "google-genai": "google.genai",
    "python-dotenv": "dotenv",
    "sounddevice": "sounddevice",
    "numpy": "numpy",
    "scipy": "scipy",
    "edge-tts": "edge_tts",
    "pygame-ce": "pygame",
    "pyttsx3": "pyttsx3",
    "pyautogui": "pyautogui",
    "pyperclip": "pyperclip",
    "pygetwindow": "pygetwindow",
    "pystray": "pystray",
    "Pillow": "PIL",
    "mss": "mss",
    "psutil": "psutil",
    "screen-brightness-control": "screen_brightness_control",
    "pycaw": "pycaw",
    "comtypes": "comtypes",
    "pywin32": "pythoncom",
    "pypdf": "pypdf",
    "python-docx": "docx",
    "openpyxl": "openpyxl",
    "google-api-python-client": "googleapiclient",
    "google-auth-httplib2": "google_auth_httplib2",
    "google-auth-oauthlib": "google_auth_oauthlib",
}


def _row(name: str, status: str, detail: str) -> tuple[str, str, str]:
    return (name, status, detail)


def _import_quietly(module_name: str):
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer), contextlib.redirect_stderr(buffer):
        return importlib.import_module(module_name)


def collect_results() -> list[tuple[str, str, str]]:
    rows: list[tuple[str, str, str]] = []

    version = ".".join(str(part) for part in sys.version_info[:3])
    if sys.version_info >= (3, 10):
        rows.append(_row("Python >= 3.10", "PASS", version))
    else:
        rows.append(_row("Python >= 3.10", "FAIL", f"{version} is too old"))

    for filename in ("config.py", "check_foundation.py"):
        path = BASE_DIR / filename
        try:
            py_compile.compile(str(path), doraise=True)
            rows.append(_row(f"Syntax {filename}", "PASS", "compiles"))
        except py_compile.PyCompileError as exc:
            rows.append(_row(f"Syntax {filename}", "FAIL", str(exc.msg).splitlines()[0]))
        except Exception as exc:
            rows.append(_row(f"Syntax {filename}", "FAIL", exc.__class__.__name__))

    rule_path = BASE_DIR / ".cursor" / "rules" / "vedhi-ai.mdc"
    try:
        rule_text = rule_path.read_text(encoding="utf-8")
        if "alwaysApply: true" in rule_text:
            rows.append(_row("Project rule", "PASS", "alwaysApply: true"))
        else:
            rows.append(_row("Project rule", "FAIL", "missing alwaysApply: true"))
    except Exception as exc:
        rows.append(_row("Project rule", "FAIL", exc.__class__.__name__))

    try:
        sys.path.insert(0, str(BASE_DIR))
        import config
    except Exception as exc:
        rows.append(_row("config import", "FAIL", exc.__class__.__name__))
        config = None

    requirements = (BASE_DIR / "requirements.txt").read_text(encoding="utf-8").splitlines()
    for line in requirements:
        package = line.strip()
        if not package or package.startswith("#"):
            continue
        module_name = IMPORT_NAMES.get(package)
        if module_name is None:
            rows.append(_row(f"Import {package}", "FAIL", "no import name mapped"))
            continue
        try:
            module = _import_quietly(module_name)
            if package == "pygame-ce":
                is_ce = getattr(module, "IS_CE", False)
                if is_ce:
                    rows.append(_row("Import pygame-ce", "PASS", f"pygame.IS_CE={is_ce!r}"))
                else:
                    rows.append(_row("Import pygame-ce", "FAIL", "pygame.IS_CE is missing"))
            else:
                rows.append(_row(f"Import {package}", "PASS", module_name))
        except Exception as exc:
            rows.append(_row(f"Import {package}", "FAIL", exc.__class__.__name__))

    # Optional offline wake word: never a FAIL, it is an opt-in extra.
    try:
        _import_quietly("onnxruntime")
        onnx_status, onnx_detail = "PASS", "onnxruntime importable"
    except Exception:
        onnx_status, onnx_detail = "WARN", "optional: pip install -r requirements-wakeword.txt"
    rows.append(_row("Local wake word runtime", onnx_status, onnx_detail))

    model_dir = BASE_DIR / "models"
    model_file = model_dir / "hey_vethi.onnx"
    base_models = [model_dir / "melspectrogram.onnx", model_dir / "embedding_model.onnx"]
    missing_models = [path.name for path in [model_file, *base_models] if not path.is_file()]
    if not missing_models:
        rows.append(_row("Local wake word models", "PASS", "models/hey_vethi.onnx"))
    else:
        rows.append(
            _row(
                "Local wake word models",
                "WARN",
                "optional: " + ", ".join(missing_models) + " (see training/README_WAKEWORD.md)",
            )
        )

    env_path = BASE_DIR / ".env"
    if not env_path.is_file():
        rows.append(_row(".env keys", "FAIL", ".env is missing"))
    elif config is None:
        rows.append(_row(".env keys", "FAIL", "config did not load"))
    else:
        groq_ok = config.is_key_configured(config.GROQ_API_KEY)
        gemini_ok = config.is_key_configured(config.GEMINI_API_KEY)
        if groq_ok and gemini_ok:
            rows.append(_row(".env keys", "PASS", "Groq and Gemini keys are set"))
        else:
            missing = []
            if not groq_ok:
                missing.append("GROQ_API_KEY")
            if not gemini_ok:
                missing.append("GEMINI_API_KEY")
            rows.append(_row(".env keys", "WARN", "placeholder: " + ", ".join(missing)))

    if config is None:
        rows.append(_row("Google credentials", "FAIL", "config did not load"))
    elif config.GOOGLE_CREDENTIALS_PATH.is_file():
        rows.append(_row("Google credentials", "PASS", config.GOOGLE_CREDENTIALS_PATH.name))
    else:
        rows.append(
            _row("Google credentials", "WARN", "missing until Phase 4 (expected)")
        )

    if config is None:
        rows.append(_row("Logging", "FAIL", "config did not load"))
    else:
        try:
            logger = config.setup_logging()
            for handler in logger.handlers:
                if type(handler) is logging.StreamHandler:
                    handler.setLevel(logging.ERROR)
            logger.info("foundation log check")
            for handler in logger.handlers:
                handler.flush()
            if config.LOG_PATH.is_file() and config.LOG_PATH.stat().st_size > 0:
                rows.append(_row("Logging", "PASS", config.LOG_PATH.name))
            else:
                rows.append(_row("Logging", "FAIL", "log file was not written"))
        except Exception as exc:
            rows.append(_row("Logging", "FAIL", exc.__class__.__name__))

    try:
        sounddevice = _import_quietly("sounddevice")
        devices = sounddevice.query_devices()
        inputs = [device for device in devices if device["max_input_channels"] > 0]
        if inputs:
            rows.append(_row("Microphone", "PASS", f"{len(inputs)} input device(s)"))
        else:
            rows.append(_row("Microphone", "WARN", "no input device found"))
    except Exception as exc:
        rows.append(_row("Microphone", "WARN", exc.__class__.__name__))

    try:
        mss = _import_quietly("mss")
        with mss.MSS() as capture:
            monitor = capture.monitors[1] if len(capture.monitors) > 1 else capture.monitors[0]
            shot = capture.grab(monitor)
            width, height = shot.width, shot.height
            del shot
        rows.append(_row("Screen capture", "PASS", f"{width}x{height}"))
    except Exception as exc:
        rows.append(_row("Screen capture", "FAIL", exc.__class__.__name__))

    return rows


def main() -> int:
    rows = collect_results()
    name_width = max(len(row[0]) for row in rows)
    print(f"{'Check':<{name_width}}  Status  Detail")
    print(f"{'-' * name_width}  ------  ------")
    for name, status, detail in rows:
        print(f"{name:<{name_width}}  {status:<6}  {detail}")

    counts = {"PASS": 0, "WARN": 0, "FAIL": 0}
    for _, status, _ in rows:
        counts[status] = counts.get(status, 0) + 1
    print()
    print(
        f"Summary: {counts['PASS']} PASS, {counts['WARN']} WARN, {counts['FAIL']} FAIL"
    )
    return 1 if counts["FAIL"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
