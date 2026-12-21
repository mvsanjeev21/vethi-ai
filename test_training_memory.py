"""Tests for Pillar 1: habit, routine and correction learning.

Everything here is local: SQLite in a temp dir, the phrase router, and the agent
prompt builder. No API key, no microphone, no Windows.

    python -m unittest test_training_memory -v
"""

from __future__ import annotations

import sqlite3
import tempfile
import unittest
from pathlib import Path

import test_support  # noqa: F401  (headless stubs before the app imports)

import agent_tools
import brain
import main
from memory_store import MemoryStore, normalize_trigger, scrub_phone_numbers


class MemoryTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.db_path = Path(self._tmp.name) / "memory.db"
        self.memory = MemoryStore(db_path=self.db_path)
        self.addCleanup(self.memory.close)


class TriggerNormalisationTests(unittest.TestCase):
    def test_punctuation_and_case_are_ignored(self) -> None:
        self.assertEqual(normalize_trigger("Morning Setup!"), "morning setup")
        self.assertEqual(normalize_trigger("  morning,   setup. "), "morning setup")

    def test_phone_numbers_are_scrubbed(self) -> None:
        self.assertEqual(scrub_phone_numbers("call +91 98765 43210 now"), "call [number] now")
        self.assertEqual(scrub_phone_numbers("no numbers here"), "no numbers here")


class LearnedRuleCrudTests(MemoryTestCase):
    def test_save_and_list_rules(self) -> None:
        rule_id = self.memory.save_learned_rule("coffee", "user likes filter coffee")
        self.assertGreater(rule_id, 0)
        rules = self.memory.list_learned_rules()
        self.assertEqual(len(rules), 1)
        self.assertEqual(rules[0]["rule_text"], "user likes filter coffee")
        self.assertEqual(rules[0]["rule_type"], "preference")

    def test_saving_the_same_topic_updates_instead_of_duplicating(self) -> None:
        first = self.memory.save_learned_rule("coffee", "weak coffee")
        second = self.memory.save_learned_rule("coffee", "strong coffee")
        self.assertEqual(first, second)
        self.assertEqual(len(self.memory.list_learned_rules()), 1)
        self.assertEqual(self.memory.list_learned_rules()[0]["rule_text"], "strong coffee")

    def test_rule_types_are_validated(self) -> None:
        self.memory.save_learned_rule("editor", "use vs code", "path_default")
        self.memory.save_learned_rule("bala", "call him Bala", "nickname")
        self.memory.save_learned_rule("weird", "fallback", "not-a-type")
        types = {r["trigger_or_topic"]: r["rule_type"] for r in self.memory.list_learned_rules()}
        self.assertEqual(types["editor"], "path_default")
        self.assertEqual(types["bala"], "nickname")
        self.assertEqual(types["weird"], "preference")

    def test_empty_rule_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.memory.save_learned_rule("", "something")
        with self.assertRaises(ValueError):
            self.memory.save_learned_rule("topic", "   ")

    def test_find_and_delete(self) -> None:
        self.memory.save_learned_rule("morning drink", "filter coffee")
        self.assertIsNotNone(self.memory.find_learned_rule("Morning Drink"))
        self.assertTrue(self.memory.delete_learned_rule("morning drink"))
        self.assertIsNone(self.memory.find_learned_rule("morning drink"))
        self.assertFalse(self.memory.delete_learned_rule("morning drink"))

    def test_hit_counter(self) -> None:
        rule_id = self.memory.save_learned_rule("coffee", "filter coffee")
        self.memory.bump_rule_hit(rule_id)
        self.assertEqual(self.memory.list_learned_rules()[0]["hit_count"], 1)


class CustomRoutineTests(MemoryTestCase):
    def test_save_and_find_with_punctuation(self) -> None:
        self.memory.save_custom_routine("Morning Setup,", "open chrome and excel")
        found = self.memory.find_custom_routine("morning setup")
        self.assertIsNotNone(found)
        self.assertEqual(found["instruction_or_steps"], "open chrome and excel")
        self.assertEqual(found["trigger_phrase"], "morning setup")

    def test_trigger_match_ignores_case_and_punctuation(self) -> None:
        self.memory.save_custom_routine("work mode", "open slack and vs code")
        self.assertIsNotNone(self.memory.find_custom_routine("Work Mode!"))
        self.assertIsNotNone(self.memory.find_custom_routine("work, mode."))

    def test_unknown_trigger_is_not_matched(self) -> None:
        self.memory.save_custom_routine("work mode", "open slack")
        self.assertIsNone(self.memory.find_custom_routine("weekend mode"))

    def test_reteaching_the_same_trigger_replaces_it(self) -> None:
        self.memory.save_custom_routine("work mode", "open slack")
        self.memory.save_custom_routine("work mode", "open slack and mail")
        routines = self.memory.list_custom_routines()
        self.assertEqual(len(routines), 1)
        self.assertEqual(routines[0]["instruction_or_steps"], "open slack and mail")

    def test_delete_and_hit_counter(self) -> None:
        self.memory.save_custom_routine("work mode", "open slack")
        self.memory.bump_routine_hit("work mode")
        self.assertEqual(self.memory.list_custom_routines()[0]["hit_count"], 1)
        self.assertTrue(self.memory.delete_custom_routine("work mode"))
        self.assertFalse(self.memory.delete_custom_routine("work mode"))

    def test_routine_needs_both_parts(self) -> None:
        with self.assertRaises(ValueError):
            self.memory.save_custom_routine("", "open chrome")
        with self.assertRaises(ValueError):
            self.memory.save_custom_routine("work mode", "")


class CorrectionHistoryTests(MemoryTestCase):
    def test_log_and_read_recent(self) -> None:
        self.memory.log_correction("open note pad", "open notepad")
        self.memory.log_correction("play music", "play jazz")
        recent = self.memory.recent_corrections(5)
        self.assertEqual(len(recent), 2)
        self.assertEqual(recent[0]["user_correction"], "play jazz")
        self.assertEqual(recent[1]["wrong_action_or_text"], "open note pad")

    def test_limit_is_respected(self) -> None:
        for index in range(6):
            self.memory.log_correction(f"wrong {index}", f"right {index}")
        self.assertEqual(len(self.memory.recent_corrections(3)), 3)


class LearnedContextTests(MemoryTestCase):
    def test_empty_context_is_blank(self) -> None:
        self.assertEqual(self.memory.build_learned_context(), "")

    def test_context_lists_rules_routines_and_corrections(self) -> None:
        self.memory.save_learned_rule("coffee", "filter coffee only")
        self.memory.save_custom_routine("morning setup", "open chrome and excel")
        self.memory.log_correction("open note pad", "open notepad")
        context = self.memory.build_learned_context()
        self.assertIn("filter coffee only", context)
        self.assertIn("morning setup", context)
        self.assertIn("open notepad", context)

    def test_context_never_leaks_phone_numbers(self) -> None:
        self.memory.save_learned_rule("bala", "call Bala on +91 98765 43210")
        self.memory.log_correction("call 9876543210", "call the office")
        context = self.memory.build_learned_context()
        self.assertNotIn("98765", context)
        self.assertNotIn("43210", context)
        self.assertIn("[number]", context)

    def test_context_is_capped(self) -> None:
        for index in range(40):
            self.memory.save_learned_rule(f"topic {index}", "x" * 200)
        context = self.memory.build_learned_context()
        self.assertLessEqual(len(context), 1200)


class PhraseRoutingTests(unittest.TestCase):
    def test_when_i_say_saves_a_routine(self) -> None:
        result = brain.try_local_shortcut("when I say morning setup, open chrome and excel")
        self.assertEqual(result["intent"], "save_routine")
        self.assertEqual(result["target"], "morning setup")
        self.assertEqual(result["message"], "open chrome and excel")

    def test_remember_that_saves_a_rule(self) -> None:
        result = brain.try_local_shortcut("remember that I like filter coffee")
        self.assertEqual(result["intent"], "save_rule")
        self.assertEqual(result["target"], "preference")
        self.assertEqual(result["message"], "i like filter coffee")

    def test_always_saves_a_rule(self) -> None:
        result = brain.try_local_shortcut("always open chrome on the second monitor")
        self.assertEqual(result["intent"], "save_rule")
        self.assertIn("second monitor", result["message"])

    def test_short_always_phrase_is_not_a_rule(self) -> None:
        self.assertIsNone(brain.try_local_shortcut("always on"))

    def test_next_time_saves_a_correction_rule(self) -> None:
        result = brain.try_local_shortcut("next time open notepad instead")
        self.assertEqual(result["intent"], "save_rule")
        self.assertEqual(result["target"], "correction")

    def test_forget_rule_and_routine(self) -> None:
        rule = brain.try_local_shortcut("forget rule coffee")
        self.assertEqual(rule["intent"], "delete_rule")
        self.assertEqual(rule["target"], "rule")
        self.assertEqual(rule["message"], "coffee")

        routine = brain.try_local_shortcut("forget routine morning setup")
        self.assertEqual(routine["intent"], "delete_rule")
        self.assertEqual(routine["target"], "routine")
        self.assertEqual(routine["message"], "morning setup")

    def test_list_phrases(self) -> None:
        for phrase in ("what have you learned", "list my routines", "list my rules"):
            with self.subTest(phrase=phrase):
                self.assertEqual(brain.try_local_shortcut(phrase)["intent"], "list_learned")

    def test_normal_commands_are_not_hijacked(self) -> None:
        self.assertEqual(brain.try_local_shortcut("open notepad")["intent"], "open_app")
        self.assertEqual(brain.try_local_shortcut("what is the time")["intent"], "chat")
        self.assertEqual(brain.try_local_shortcut("open note pad")["intent"], "open_app")


class LearningIntentHandlerTests(MemoryTestCase):
    def run_intent(self, intent: dict) -> str:
        return main.VethiAssistant._handle_learning_intent(None, intent, self.memory)

    def test_save_rule(self) -> None:
        reply = self.run_intent({"intent": "save_rule", "target": "preference", "message": "I like tea"})
        self.assertIn("I like tea", reply)
        self.assertEqual(self.memory.list_learned_rules()[0]["rule_text"], "I like tea")

    def test_save_routine(self) -> None:
        reply = self.run_intent(
            {"intent": "save_routine", "target": "morning setup", "message": "open chrome"}
        )
        self.assertIn("morning setup", reply)
        self.assertIsNotNone(self.memory.find_custom_routine("morning setup"))

    def test_delete_rule_and_routine(self) -> None:
        self.memory.save_learned_rule("coffee", "filter coffee")
        self.memory.save_custom_routine("work mode", "open slack")
        self.assertIn("Forgot", self.run_intent({"intent": "delete_rule", "target": "rule", "message": "coffee"}))
        self.assertIn("Forgot", self.run_intent({"intent": "delete_rule", "target": "routine", "message": "work mode"}))
        self.assertIn("nothing saved", self.run_intent({"intent": "delete_rule", "target": "rule", "message": "coffee"}))

    def test_list_learned(self) -> None:
        self.assertEqual(
            self.run_intent({"intent": "list_learned"}),
            "You have not taught me anything yet.",
        )
        self.memory.save_custom_routine("morning setup", "open chrome")
        self.memory.save_learned_rule("coffee", "filter coffee")
        reply = self.run_intent({"intent": "list_learned"})
        self.assertIn("morning setup", reply)
        self.assertIn("filter coffee", reply)


class AgentToolTests(MemoryTestCase):
    def test_tools_are_registered(self) -> None:
        for name in (
            "save_learned_rule",
            "save_custom_routine",
            "list_learned_knowledge",
            "delete_learned_rule",
        ):
            with self.subTest(tool=name):
                self.assertIn(name, agent_tools.TOOL_NAMES)

    def test_dispatch_round_trip(self) -> None:
        saved = agent_tools.dispatch(
            "save_learned_rule",
            {"topic": "editor", "rule": "use VS Code", "rule_type": "path_default"},
            memory_store=self.memory,
        )
        self.assertIn("VS Code", saved)
        routine = agent_tools.dispatch(
            "save_custom_routine",
            {"trigger": "work mode", "instruction": "open slack"},
            memory_store=self.memory,
        )
        self.assertIn("work mode", routine)
        listed = agent_tools.dispatch("list_learned_knowledge", {"kind": "all"}, memory_store=self.memory)
        self.assertIn("VS Code", listed)
        self.assertIn("work mode", listed)
        deleted = agent_tools.dispatch(
            "delete_learned_rule", {"name": "work mode"}, memory_store=self.memory
        )
        self.assertIn("Forgot", deleted)

    def test_dispatch_without_memory_is_an_error(self) -> None:
        reply = agent_tools.dispatch("save_learned_rule", {"topic": "a", "rule": "b"})
        self.assertTrue(reply.startswith("ERROR"))


class PromptInjectionTests(MemoryTestCase):
    def test_learned_rules_reach_the_agent_prompt(self) -> None:
        self.memory.save_learned_rule("coffee", "filter coffee only")
        self.memory.save_custom_routine("morning setup", "open chrome")
        content = brain._agent_system_content(self.memory)
        self.assertIn("What the user taught you", content)
        self.assertIn("filter coffee only", content)
        self.assertIn("morning setup", content)

    def test_prompt_has_no_phone_numbers(self) -> None:
        self.memory.save_learned_rule("bala", "call Bala on 9876543210")
        content = brain._agent_system_content(self.memory)
        self.assertNotIn("9876543210", content)

    def test_prompt_without_memory_is_the_base_prompt(self) -> None:
        content = brain._agent_system_content(None)
        self.assertNotIn("What the user taught you", content)
        self.assertIn("VETHI AI", content)


class MigrationSafetyTests(unittest.TestCase):
    def test_old_database_keeps_its_rows_and_gains_new_tables(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "legacy.db"
            conn = sqlite3.connect(db_path)
            conn.execute(
                "CREATE TABLE facts (id INTEGER PRIMARY KEY AUTOINCREMENT, key TEXT UNIQUE NOT NULL, "
                "value TEXT NOT NULL, updated_at TEXT NOT NULL)"
            )
            conn.execute(
                "INSERT INTO facts (key, value, updated_at) VALUES ('city', 'Erode', '2026-01-01T00:00:00+00:00')"
            )
            conn.commit()
            conn.close()

            memory = MemoryStore(db_path=db_path)
            try:
                self.assertEqual(memory.get_fact("city"), "Erode")
                memory.save_learned_rule("coffee", "filter coffee")
                memory.save_custom_routine("morning setup", "open chrome")
                memory.log_correction("open note pad", "open notepad")
                self.assertEqual(len(memory.list_learned_rules()), 1)
                self.assertEqual(len(memory.list_custom_routines()), 1)
                self.assertEqual(len(memory.recent_corrections()), 1)
            finally:
                memory.close()

            conn = sqlite3.connect(db_path)
            tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            conn.close()
            self.assertTrue({"facts", "learned_rules", "custom_routines", "correction_history"} <= tables)


if __name__ == "__main__":
    unittest.main(verbosity=2)
