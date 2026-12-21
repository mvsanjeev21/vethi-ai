"""Offline verification tests for all Vethi AI upgrades (app registry, voice, tools, HUD)."""

from __future__ import annotations

import py_compile
import tempfile
from pathlib import Path

import actions
import app_connectors
import app_registry
import brain
import config
import hud
from memory_store import MemoryStore
import tools
import voice_engine


def run() -> None:
    print("=== Running Full Vethi AI Upgrade Tests ===")

    # 1. Compile every module cleanly
    for fname in (
        "config.py",
        "app_registry.py",
        "app_connectors.py",
        "voice_engine.py",
        "brain.py",
        "actions.py",
        "tools.py",
        "hud.py",
        "google_workspace.py",
        "memory_store.py",
        "main.py",
    ):
        py_compile.compile(str(config.BASE_DIR / fname), doraise=True)
    print("[1/7] py_compile on all 11 modules: PASS")

    # 2. Refresh & verify local Windows app registry
    idx = app_registry.refresh_index()
    assert len(idx) > 20, f"Expected >20 apps, got {len(idx)}"
    for q in ["claude", "the cloud", "vscode", "whatsapp", "instagram", "telegram", "spotify", "calculator", "notepad", "chrome"]:
        hit = app_registry.find_app(q)
        assert hit is not None, f"Could not resolve installed app {q!r}"
    print(f"[2/7] Local app registry ({len(idx)} apps indexed): PASS")

    # 3. Wake word improvements
    cases = [
        ("Hey Vethi open YouTube", True, "open YouTube"),
        ("Okay, Vedi.", True, ""),
        ("Hey Vedi, Hey Vedi.", True, ""),
        ("Hey Vedy open Claude", True, "open Claude"),
        ("Ok Vethi message Amma hi", True, "message Amma hi"),
        ("random background talk", False, ""),
    ]
    for raw, exp_m, exp_r in cases:
        m, r = voice_engine.matches_wake_word(raw)
        assert m == exp_m and r == exp_r, f"{raw!r}: got ({m}, {r!r}) expected ({exp_m}, {exp_r!r})"
    print("[3/7] Wake word fuzzy & repeated-phrase matching: PASS")

    # 4. Hallucination filter & speech corrections
    assert voice_engine.is_hallucination("Thank you.") is True
    assert voice_engine.is_hallucination("Thanks for watching!") is True
    assert voice_engine.is_hallucination("Open WhatsApp") is False
    assert "claude" in voice_engine.correct_speech_text("Open the cloud and search Hi").lower()
    assert "balaji" in voice_engine.correct_speech_text("Message to Bala Aids J that Vethi is ready").lower()
    print("[4/7] Hallucination filter & speech corrections: PASS")

    # 5. Zero-API local shortcut router (all commands)
    assert brain.try_local_shortcut("Open the cloud and search Hi")["intent"] == "ask_ai_app"
    assert brain.try_local_shortcut("ask chatgpt explain python decorators")["intent"] == "ask_ai_app"
    assert brain.try_local_shortcut("search google for weather in Erode")["intent"] == "web_search"
    assert brain.try_local_shortcut("open claude")["intent"] == "open_app"
    assert brain.try_local_shortcut("open youtube")["intent"] == "open_url"
    assert brain.try_local_shortcut("open youtube and search lo-fi music")["intent"] == "youtube_search"
    assert brain.try_local_shortcut("open chrome and search python tips")["intent"] == "web_search"
    assert brain.try_local_shortcut("morning briefing")["intent"] == "briefing"
    assert brain.try_local_shortcut("vethi status")["intent"] == "tool_action"
    assert brain.try_local_shortcut("take screenshot")["intent"] == "system_control"
    assert brain.try_local_shortcut("switch to chrome")["intent"] == "system_control"
    assert brain.try_local_shortcut("refresh apps")["intent"] == "system_control"
    assert brain.try_local_shortcut("set a timer for 5 minutes")["target"] == "timer"
    assert brain.try_local_shortcut("remind me in 10 minutes to drink water")["target"] == "reminder"
    assert brain.try_local_shortcut("start pomodoro")["target"] == "pomodoro"
    assert brain.try_local_shortcut("note buy milk")["target"] == "note_save"
    assert brain.try_local_shortcut("read my notes")["target"] == "note_read"
    assert brain.try_local_shortcut("calculate 125 * 48")["target"] == "calculate"
    assert brain.try_local_shortcut("what is 15% of 2400")["target"] == "calculate"
    assert brain.try_local_shortcut("save contact Mom 9876543210")["target"] == "save_contact"
    assert brain.try_local_shortcut("open downloads folder")["target"] == "open_folder"
    assert brain.try_local_shortcut("open wifi settings")["target"] == "open_settings"
    assert brain.try_local_shortcut("search spotify for lo-fi")["target"] == "spotify_search"
    assert brain.try_local_shortcut("open vethi in vscode")["target"] == "open_in_editor"
    assert brain.try_local_shortcut("running apps")["target"] == "running_apps"
    assert brain.try_local_shortcut("is chrome running")["target"] == "is_app_running"
    assert brain.try_local_shortcut("telegram send hello world")["target"] == "telegram_prepare"
    print("[5/7] Zero-API local shortcut router (27 commands): PASS")

    # 6. Local productivity tools & read-only connectors
    assert isinstance(app_connectors.list_running_apps(), str)
    assert isinstance(app_connectors.is_app_running("python"), str)
    assert tools.safe_calculate("125 * 48") == "The answer is 6000."
    assert tools.safe_calculate("15% of 2400") == "15% of 2400 is 360."
    assert tools.parse_duration_seconds("1 hour 15 minutes") == (4500, "1 hour and 15 minutes")
    assert "Started" in tools.start_timer("2 minutes", label="Test")
    assert tools.active_timer_count() == 1
    assert "Test" in tools.list_active_timers()
    assert "Cancelled" in tools.cancel_all_timers()
    assert tools.active_timer_count() == 0

    with tempfile.TemporaryDirectory() as tmpdir:
        mem = MemoryStore(db_path=Path(tmpdir) / "t.db")
        assert "Noted:" in actions.execute_intent({"intent": "tool_action", "target": "note_save", "message": "Drink water"}, memory_store=mem)
        assert "Drink water" in actions.execute_intent({"intent": "tool_action", "target": "note_read"}, memory_store=mem)
        assert "Saved contact Mom" in actions.execute_intent({"intent": "tool_action", "target": "save_contact", "message": "Mom|9876543210"}, memory_store=mem)
        assert mem.find_contact("Mom")["phone"] == "9876543210"
        assert "healthy" in actions.execute_intent({"intent": "tool_action", "target": "vethi_status"}, memory_store=mem).lower()
        assert "Cleared 1 note" in actions.execute_intent({"intent": "tool_action", "target": "note_clear"}, memory_store=mem)
        mem.close()
    print("[6/7] Productivity tools (math, timers, notes, contacts, status): PASS")

    # 7. Avatar image & HUD state map sanity check
    avatar_path = config.BASE_DIR / "vethi_avatar.png"
    assert avatar_path.exists() and avatar_path.stat().st_size > 1000
    assert "followup" in hud.STATE_RING_COLORS and "listening" in hud.STATE_RING_COLORS
    print("[7/7] Pixel avatar PNG & HUD state colors: PASS")

    print("\n=== ALL 7/7 FULL UPGRADE TESTS PASSED! ===\n")


if __name__ == "__main__":
    run()
