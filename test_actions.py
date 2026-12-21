"""Safe offline test suite for Vedhi AI Phase 4 (Automation & Google Workspace)."""

from __future__ import annotations

import py_compile
import tempfile
from datetime import datetime
from pathlib import Path

import actions
import config
import google_workspace
from memory_store import MemoryStore


def run_offline_tests() -> None:
    print("=== Running Offline Tests (Phase 4) ===")

    # 1. py_compile
    print("[1/7] Checking py_compile on Phase 4 files...")
    for fname in ("config.py", "google_workspace.py", "actions.py", "test_actions.py"):
        py_compile.compile(str(config.BASE_DIR / fname), doraise=True)
        print(f"  -> Compiled cleanly: {fname}")

    # 2. Calendar date parsing
    print("[2/7] Testing natural date/time parsing...")
    anchor = datetime(2026, 12, 20, 14, 0).astimezone()
    s1, e1, all_day_1 = google_workspace.parse_event_datetime("tomorrow at 5:30 pm", now=anchor)
    assert not all_day_1 and s1.date().day == 21 and s1.hour == 17 and s1.minute == 30 and (e1 - s1).seconds == 3600
    s2, _, all_day_2 = google_workspace.parse_event_datetime("2026-12-25", now=anchor)
    assert all_day_2 and s2.year == 2026 and s2.month == 12 and s2.day == 25
    s3, _, all_day_3 = google_workspace.parse_event_datetime("monday 9 am", now=anchor)
    assert not all_day_3 and s3.weekday() == 0 and s3.hour == 9
    print("  -> Date parsing verified (tomorrow 5:30 pm, 2026-12-25 all-day, monday 9 am).")

    # 3. Phone normalization
    print("[3/7] Testing phone normalization...")
    assert actions._normalize_phone("98765 43210") == "919876543210"
    assert actions._normalize_phone("+91-9876543210") == "919876543210"
    assert actions._normalize_phone("invalid") == ""
    print("  -> Phone normalization verified.")

    # 4. Authorized app typing safety guard
    print("[4/7] Testing typing allowlist & sensitive window blocking...")
    assert actions.is_typing_allowed_in_window("WhatsApp - Balaji") is True
    assert actions.is_typing_allowed_in_window("Grok Build - vethi") is True
    assert actions.is_typing_allowed_in_window(".env - Notepad") is False
    assert actions.is_typing_allowed_in_window("Bitwarden Vault") is False
    assert actions.is_typing_allowed_in_window("Random Unknown Game") is False
    print("  -> Window typing guard verified.")

    # 5. WhatsApp confirmation gate (no window launched)
    print("[5/7] Testing WhatsApp confirmation safety gate...")
    orig_req_confirm = getattr(config, "REQUIRE_CONFIRM_BEFORE_SEND", True)
    try:
        config.REQUIRE_CONFIRM_BEFORE_SEND = True
        with tempfile.TemporaryDirectory() as tmpdir:
            mem = MemoryStore(db_path=Path(tmpdir) / "t.db")
            mem.save_contact(name="Balaji", alias="Bala", phone="9876543210", app="whatsapp")
            reply = actions.execute_intent(
                {"intent": "whatsapp_send", "target": "Bala", "message": "On my way", "datetime_text": "", "reply": "", "needs_confirmation": True},
                memory_store=mem,
                confirmed=False,
            )
            assert "confirm" in reply.lower() and "Balaji" in reply
            mem.close()
    finally:
        config.REQUIRE_CONFIRM_BEFORE_SEND = orig_req_confirm
    print(f"  -> Confirmation gate verified: {reply}")

    # 6. Safe file search blocks sensitive files
    print("[6/7] Testing safe file search filtering...")
    with tempfile.TemporaryDirectory() as tmpdir:
        orig_dirs = getattr(config, "SAFE_SEARCH_DIRS", [])
        try:
            config.SAFE_SEARCH_DIRS = [Path(tmpdir)]
            (Path(tmpdir) / "project_notes.txt").write_text("hello", encoding="utf-8")
            (Path(tmpdir) / ".env").write_text("SECRET=1", encoding="utf-8")
            (Path(tmpdir) / "keys.txt").write_text("SECRET=2", encoding="utf-8")
            res = actions.safe_search_files("notes")
            assert len(res) == 1 and res[0].name == "project_notes.txt"
            assert actions.safe_search_files("env") == []
            assert actions.safe_search_files("keys") == []
        finally:
            config.SAFE_SEARCH_DIRS = orig_dirs
    print("  -> Safe file search & secret filtering verified.")

    # 7. Read-only system status & memory save/recall dispatch
    print("[7/7] Testing read-only system status & memory dispatch...")
    status = actions.system_control("status")
    assert "CPU" in status and "RAM" in status
    with tempfile.TemporaryDirectory() as tmpdir:
        mem = MemoryStore(db_path=Path(tmpdir) / "m.db")
        save_msg = actions.execute_intent({"intent": "memory_save", "target": "city", "message": "Erode"}, memory_store=mem)
        recall_msg = actions.execute_intent({"intent": "memory_recall", "target": "city"}, memory_store=mem)
        assert "Erode" in recall_msg and save_msg
        mem.close()
    print(f"  -> System status OK: {status}")
    print(f"  -> Memory dispatch OK: {recall_msg}")

    # Google OAuth status note (non-failing)
    print(f"  -> Google credentials.json present: {google_workspace.is_google_configured()} (optional until you connect Gmail/Calendar)")
    print("\n=== ALL PHASE 4 OFFLINE TESTS PASSED! ===\n")


if __name__ == "__main__":
    run_offline_tests()
