"""Local zero-API productivity tools for Vedhi AI: timers, reminders, math, notes, clipboard."""

from __future__ import annotations

import ast
import operator
import os
import re
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Callable

import pyperclip

import config
from memory_store import MemoryStore

logger = config.setup_logging()

# Active timers stored in memory: id -> (label, fire_at_monotonic, timer_obj)
_ACTIVE_TIMERS: dict[int, tuple[str, float, threading.Timer]] = {}
_TIMER_LOCK = threading.Lock()
_NEXT_TIMER_ID = 1

_NOTIFY_CALLBACK: Callable[[str], None] | None = None


def set_notify_callback(cb: Callable[[str], None] | None) -> None:
    """Register a spoken notification callback (wired to assistant.speak in main.py)."""
    global _NOTIFY_CALLBACK
    _NOTIFY_CALLBACK = cb


def _safe_notify(message: str) -> None:
    logger.info("TIMER/REMINDER: %s", message)
    if _NOTIFY_CALLBACK is not None:
        try:
            _NOTIFY_CALLBACK(message)
        except Exception as exc:
            logger.warning("Timer notification callback failed: %s", exc)


def parse_duration_seconds(text: str) -> tuple[int, str] | None:
    """Parse spoken durations like '5 minutes', '30 sec', '1 hour 15 minutes'."""
    clean = (text or "").lower()
    total = 0
    matched = False
    for num_str, unit in re.findall(r"(\d+)\s*(hours?|hrs?|hr|h|minutes?|mins?|min|m|seconds?|secs?|sec|s)\b", clean):
        matched = True
        val = int(num_str)
        if unit.startswith("h"):
            total += val * 3600
        elif unit.startswith("m"):
            total += val * 60
        else:
            total += val
    if not matched or total <= 0:
        return None
    if total >= 3600:
        hrs, rem = divmod(total, 3600)
        mins = rem // 60
        label = f"{hrs} hour{'s' if hrs != 1 else ''}" + (f" and {mins} minute{'s' if mins != 1 else ''}" if mins else "")
    elif total >= 60:
        mins, secs = divmod(total, 60)
        label = f"{mins} minute{'s' if mins != 1 else ''}" + (f" and {secs} second{'s' if secs != 1 else ''}" if secs else "")
    else:
        label = f"{total} second{'s' if total != 1 else ''}"
    return total, label


def start_timer(duration_text: str, label: str = "Timer") -> str:
    """Start a lightweight background timer that speaks when finished."""
    global _NEXT_TIMER_ID
    parsed = parse_duration_seconds(duration_text)
    if parsed is None:
        return "Please tell me a clear duration, like 5 minutes or 30 seconds."
    seconds, human = parsed
    if seconds > 12 * 3600:
        return "Please keep timers under 12 hours."

    clean_label = (label or "Timer").strip().capitalize()

    with _TIMER_LOCK:
        tid = _NEXT_TIMER_ID
        _NEXT_TIMER_ID += 1

        def _fire() -> None:
            with _TIMER_LOCK:
                _ACTIVE_TIMERS.pop(tid, None)
            _safe_notify(f"{clean_label} complete! Your {human} timer is up.")

        timer = threading.Timer(float(seconds), _fire)
        timer.daemon = True
        _ACTIVE_TIMERS[tid] = (clean_label, time.monotonic() + seconds, timer)
        timer.start()

    return f"Started {clean_label} for {human}."


def list_active_timers() -> str:
    """Report active timers and remaining time."""
    now = time.monotonic()
    with _TIMER_LOCK:
        items = sorted(_ACTIVE_TIMERS.values(), key=lambda x: x[1])
    if not items:
        return "You have no active timers."
    parts: list[str] = []
    for label, fire_at, _ in items[:5]:
        left = max(0, int(round(fire_at - now)))
        if left >= 60:
            parts.append(f"{label}: {left // 60}m {left % 60}s left")
        else:
            parts.append(f"{label}: {left}s left")
    return "Active timers: " + "; ".join(parts) + "."


def cancel_all_timers() -> str:
    """Cancel all active background timers."""
    with _TIMER_LOCK:
        count = len(_ACTIVE_TIMERS)
        for _, _, t in _ACTIVE_TIMERS.values():
            t.cancel()
        _ACTIVE_TIMERS.clear()
    if count == 0:
        return "There were no active timers to cancel."
    return f"Cancelled {count} timer{'s' if count != 1 else ''}."


def active_timer_count() -> int:
    with _TIMER_LOCK:
        return len(_ACTIVE_TIMERS)


# Safe AST arithmetic evaluator (no eval())
_SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPS:
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("Exponent too large")
        return float(_SAFE_OPS[type(node.op)](left, right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPS:
        return float(_SAFE_OPS[type(node.op)](_eval_node(node.operand)))
    raise ValueError("Unsupported expression")


def safe_calculate(expression: str) -> str:
    """Safely evaluate basic arithmetic and percentage expressions."""
    raw = (expression or "").strip().lower()
    if not raw:
        return "Please tell me what to calculate."

    # Handle "15% of 2400" / "15 percent of 2400"
    m_pct = re.match(r"(\d+(?:\.\d+)?)\s*(?:%|percent)\s+of\s+(\d+(?:\.\d+)?)", raw)
    if m_pct:
        pct = float(m_pct.group(1))
        base = float(m_pct.group(2))
        val = (pct / 100.0) * base
        return f"{pct:g}% of {base:g} is {val:g}."

    expr = raw
    for word, sym in (
        ("plus", "+"),
        ("minus", "-"),
        ("times", "*"),
        ("multiplied by", "*"),
        ("divided by", "/"),
        ("over", "/"),
        ("x", "*"),
        ("^", "**"),
    ):
        expr = re.sub(rf"\b{re.escape(word)}\b", sym, expr)
    expr = re.sub(r"[^0-9+\-*/().%\s]", "", expr).strip()
    if not expr:
        return "I couldn't understand that math expression."

    try:
        tree = ast.parse(expr, mode="eval")
        result = _eval_node(tree)
        if abs(result - round(result)) < 1e-9:
            return f"The answer is {int(round(result))}."
        return f"The answer is {result:.4f}".rstrip("0").rstrip(".") + "."
    except ZeroDivisionError:
        return "You cannot divide by zero."
    except Exception:
        return "Sorry, I couldn't calculate that."


def save_note(text: str, memory_store: MemoryStore | None = None) -> str:
    """Save a quick note inside vedhi_memory.db using facts namespace 'note:*'."""
    clean = (text or "").strip()
    if not clean:
        return "What should I note down?"
    if memory_store is None:
        return "Memory store is unavailable right now."
    key = f"note:{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
    memory_store.save_fact(key, clean)
    return f"Noted: {clean}"


def read_notes(memory_store: MemoryStore | None = None, limit: int = 5) -> str:
    """Read back recent quick notes stored locally."""
    if memory_store is None:
        return "Memory store is unavailable right now."
    notes = [f for f in memory_store.list_facts() if str(f.get("key", "")).startswith("note:")]
    if not notes:
        return "You have no saved notes yet."
    recent = notes[-max(1, limit) :]
    lines = [f"{i}. {n['value']}" for i, n in enumerate(recent, start=1)]
    return f"You have {len(notes)} note{'s' if len(notes) != 1 else ''}. " + " | ".join(lines)


def clear_notes(memory_store: MemoryStore | None = None) -> str:
    """Delete all quick notes from vedhi_memory.db."""
    if memory_store is None:
        return "Memory store is unavailable right now."
    notes = [f for f in memory_store.list_facts() if str(f.get("key", "")).startswith("note:")]
    for n in notes:
        memory_store.delete_fact(str(n["key"]))
    return f"Cleared {len(notes)} note{'s' if len(notes) != 1 else ''}."


def read_clipboard_local() -> str:
    """Read clipboard text aloud locally with zero API calls."""
    try:
        text = (pyperclip.paste() or "").strip()
    except Exception as exc:
        logger.warning("Clipboard read failed: %s", exc)
        return "Sorry, I couldn't read your clipboard."
    if not text:
        return "Your clipboard is empty."
    if len(text) > 220:
        return f"Your clipboard has {len(text)} characters. Starting with: {text[:200]}..."
    return f"Clipboard says: {text}"


def copy_timestamp() -> str:
    """Copy the current formatted timestamp to the clipboard."""
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    try:
        pyperclip.copy(stamp)
        return f"Copied timestamp {stamp} to clipboard."
    except Exception as exc:
        logger.warning("Clipboard copy failed: %s", exc)
        return "Sorry, I couldn't copy the timestamp."


def open_folder(name: str) -> str:
    """Open common local user folders safely."""
    clean = (name or "").strip().lower()
    mapping = {
        "vethi": config.BASE_DIR,
        "vedhi": config.BASE_DIR,
        "project": config.BASE_DIR,
        "downloads": Path.home() / "Downloads",
        "desktop": Path.home() / "Desktop",
        "documents": Path.home() / "Documents",
        "pictures": Path.home() / "Pictures",
        "screenshots": Path.home() / "Pictures" / "VethiScreenshots",
        "music": Path.home() / "Music",
        "videos": Path.home() / "Videos",
    }
    target = mapping.get(clean)
    if target is None:
        return f"I don't have a shortcut for the folder '{name}'."
    try:
        target.mkdir(parents=True, exist_ok=True)
        os.startfile(str(target))  # type: ignore[attr-defined]
        return f"Opening {clean} folder."
    except Exception as exc:
        logger.error("Could not open folder %s: %s", target, exc)
        return f"Sorry, I could not open the {clean} folder."
