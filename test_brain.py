"""Test suite for Vedhi AI Phase 3 (Brain, Memory, Vision & Docs)."""

from __future__ import annotations

import argparse
import py_compile
import sys
import tempfile
from pathlib import Path

import config
from memory_store import MemoryStore
from brain import (
    INTENT_SCHEMA,
    try_local_shortcut,
    parse_intent,
    capture_screen_bytes,
    analyze_screen,
    read_document_text,
    summarize_document,
)


def run_offline_tests() -> None:
    print("=== Running Offline Tests (Phase 3) ===")

    # 1. py_compile check
    print("[1/6] Checking py_compile on python files...")
    files_to_check = ["config.py", "memory_store.py", "brain.py", "test_brain.py"]
    for f in files_to_check:
        path = config.BASE_DIR / f
        if path.exists():
            py_compile.compile(str(path), doraise=True)
            print(f"  -> Compiled cleanly: {f}")
        else:
            print(f"  -> WARNING: File missing: {f}")

    # 2. Memory Store CRUD & Alias Matcher test with temp DB
    print("[2/6] Testing MemoryStore CRUD & alias matching...")
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_db = Path(tmpdir) / "test_memory.db"
        mem = MemoryStore(db_path=tmp_db)

        # Facts
        mem.save_fact("project", "Vedhi AI Phase 3")
        assert mem.get_fact("project") == "Vedhi AI Phase 3"
        facts = mem.list_facts()
        assert len(facts) == 1
        assert mem.delete_fact("project") is True
        assert mem.get_fact("project") is None

        # Contacts & Alias matching ("Bala" -> "Balaji")
        mem.save_contact(name="Balaji", alias="Bala", phone="+919876543210", app="whatsapp", notes="Best friend")
        found = mem.find_contact("Bala")
        assert found is not None
        assert found["name"] == "Balaji"
        assert found["alias"] == "Bala"
        print("  -> Contact alias matching verified ('Bala' matched 'Balaji')")

        # Preferences & History
        mem.set_preference("theme", "dark")
        assert mem.get_preference("theme") == "dark"
        mem.log_command("open youtube", "open_url", "Opening YouTube")
        history = mem.get_recent_history(5)
        assert len(history) == 1
        assert history[0]["intent"] == "open_url"

        # Build memory context
        ctx = mem.build_memory_context()
        assert "Balaji" in ctx
        print("  -> MemoryStore CRUD & context building verified successfully.")

    # 3. try_local_shortcut checks
    print("[3/6] Testing local shortcut router...")
    assert try_local_shortcut("mute volume") is not None
    assert try_local_shortcut("what time is it") is not None
    assert try_local_shortcut("stop listening") is not None
    assert try_local_shortcut("message Balaji I am on the way") is None
    print("  -> Local shortcuts tested successfully.")

    # 4. INTENT_SCHEMA validation check
    print("[4/6] Verifying INTENT_SCHEMA strict mode compliance...")
    assert INTENT_SCHEMA.get("type") == "object"
    assert INTENT_SCHEMA.get("additionalProperties") is False
    req = set(INTENT_SCHEMA.get("required", []))
    props = set(INTENT_SCHEMA.get("properties", {}).keys())
    assert req.issubset(props), "All required properties must exist in properties."
    print(f"  -> INTENT_SCHEMA strictly valid with required keys: {sorted(req)}")

    # 5. capture_screen_bytes test (in-memory, no file on disk)
    print("[5/6] Testing capture_screen_bytes...")
    png_bytes = capture_screen_bytes(max_width=800)
    assert isinstance(png_bytes, bytes)
    assert len(png_bytes) > 100
    print(f"  -> Captured screen successfully ({len(png_bytes)} bytes PNG in memory, no disk file).")

    # 6. read_document_text test & sensitive file refusal
    print("[6/6] Testing document reader & sensitive file security block...")
    with tempfile.TemporaryDirectory() as tmpdir:
        # Normal txt file
        txt_path = Path(tmpdir) / "notes.txt"
        txt_path.write_text("Vedhi AI local test document content.", encoding="utf-8")
        doc_text = read_document_text(txt_path)
        assert "Vedhi AI local test document" in doc_text
        print("  -> Read .txt document successfully.")

        # Sensitive file refusal
        env_path = Path(tmpdir) / ".env"
        env_path.write_text("GROQ_API_KEY=super_secret", encoding="utf-8")
        try:
            read_document_text(env_path)
            raise AssertionError("Should have raised PermissionError for sensitive .env file!")
        except PermissionError as pe:
            print(f"  -> Successfully blocked sensitive file access: {pe}")

    print("\n=== ALL OFFLINE TESTS PASSED SUCCESSFULLY! ===\n")


def run_live_tests() -> None:
    print("=== Running Live API Tests (Phase 3) ===")
    
    if not config.GROQ_API_KEY or not config.is_key_configured(config.GROQ_API_KEY):
        print("ERROR: GROQ_API_KEY not configured in .env. Skipping live Groq test.")
    else:
        print("[Live 1/2] Testing parse_intent with Groq openai/gpt-oss-20b...")
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_db = Path(tmpdir) / "live_memory.db"
            mem = MemoryStore(db_path=tmp_db)
            mem.save_contact(name="Balaji", alias="Bala", phone="+919876543210")
            
            intent_res = parse_intent("Message Bala that I am on the way", memory_store=mem)
            print(f"  -> Result intent dict: {intent_res}")
            assert isinstance(intent_res, dict)
            assert "intent" in intent_res

    if not config.GEMINI_API_KEY or not config.is_key_configured(config.GEMINI_API_KEY):
        print("ERROR: GEMINI_API_KEY not configured in .env. Skipping live Gemini test.")
    else:
        print("[Live 2/2] Testing analyze_screen with Gemini gemini-3.5-flash-lite...")
        screen_reply = analyze_screen("In one short sentence, name the main app window visible on this screen.")
        print(f"  -> Gemini vision reply: {screen_reply}")
        assert isinstance(screen_reply, str)
        assert len(screen_reply) > 0

    print("\n=== LIVE TESTS COMPLETED ==-\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Test Vedhi AI Phase 3 Brain & Memory")
    parser.add_argument("--live", action="store_true", help="Run live API tests (Groq & Gemini)")
    parser.add_argument("--offline", action="store_true", help="Run offline tests only (default)")
    args = parser.parse_args()

    run_offline_tests()
    if args.live:
        run_live_tests()


if __name__ == "__main__":
    main()
