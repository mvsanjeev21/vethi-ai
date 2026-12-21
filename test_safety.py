"""Tests for the confirmation gate that guards irreversible and external actions.

The gate is the only thing between the planner and a destructive tool call, so
it is tested directly: no agent loop, no API, no Windows.

    python -m unittest test_safety -v
"""

from __future__ import annotations

import unittest

import test_support  # noqa: F401  (headless stubs before the app imports)

import agent_tools


class ConfirmationGateTests(unittest.TestCase):
    def test_delete_file_needs_confirmation(self) -> None:
        question = agent_tools.needs_confirmation("delete_file", {"path": "C:/notes.txt"})
        self.assertIsNotNone(question)
        self.assertIn("notes.txt", question)

    def test_calendar_event_needs_confirmation(self) -> None:
        question = agent_tools.needs_confirmation(
            "add_calendar_event", {"title": "Dentist", "when": "tomorrow 10am"}
        )
        self.assertIsNotNone(question)
        self.assertIn("Dentist", question)

    def test_whatsapp_send_needs_confirmation(self) -> None:
        question = agent_tools.needs_confirmation(
            "send_whatsapp", {"contact": "Bala", "message": "hi", "send_now": True}
        )
        self.assertIsNotNone(question)

    def test_whatsapp_draft_stays_fluid(self) -> None:
        self.assertIsNone(
            agent_tools.needs_confirmation("send_whatsapp", {"contact": "Bala", "message": "hi"})
        )

    def test_destructive_system_actions_need_confirmation(self) -> None:
        for action in ("shutdown", "restart", "reboot", "sleep", "hibernate", "lock", "lock_pc", "logoff"):
            with self.subTest(action=action):
                question = agent_tools.needs_confirmation("system_control", {"action": action})
                self.assertIsNotNone(question)
                self.assertIn(action, question)

    def test_harmless_system_actions_stay_fluid(self) -> None:
        for action in ("mute", "unmute", "volume_up", "brightness_down", "show_desktop", "minimize", "open_file"):
            with self.subTest(action=action):
                self.assertIsNone(agent_tools.needs_confirmation("system_control", {"action": action}))

    def test_typing_and_keys_stay_fluid(self) -> None:
        self.assertIsNone(agent_tools.needs_confirmation("type_text", {"text": "hello"}))
        self.assertIsNone(agent_tools.needs_confirmation("press_keys", {"keys": "ctrl+s"}))

    def test_launching_things_stays_fluid(self) -> None:
        for name, args in (
            ("open_app", {"app": "notepad"}),
            ("open_file", {"name": "report.xlsx"}),
            ("open_url", {"site": "example.com"}),
            ("find_files", {"query": "invoice"}),
        ):
            with self.subTest(tool=name):
                self.assertIsNone(agent_tools.needs_confirmation(name, args))

    def test_unknown_tool_is_not_gated(self) -> None:
        self.assertIsNone(agent_tools.needs_confirmation("no_such_tool", {}))

    def test_missing_arguments_still_produce_a_question(self) -> None:
        self.assertIsNotNone(agent_tools.needs_confirmation("delete_file", {}))
        self.assertIsNotNone(agent_tools.needs_confirmation("add_calendar_event", {}))

    def test_every_gated_tool_exists(self) -> None:
        for name in agent_tools.CONFIRMATION_PROMPTS:
            with self.subTest(tool=name):
                self.assertIn(name, agent_tools.TOOL_NAMES)


if __name__ == "__main__":
    unittest.main(verbosity=2)
