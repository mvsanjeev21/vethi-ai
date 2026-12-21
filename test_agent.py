"""Unit tests for the VETHI AI agent loop, tool dispatch and response modes.

Everything is mocked or local: no Groq/Gemini keys, no microphone, no Windows
hardware. Run with:

    python -m unittest test_agent -v
"""

from __future__ import annotations

import test_support  # noqa: F401  (headless stubs before the app imports)

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import agent_tools
import brain
import config
import deliverables


class FakeFunction:
    def __init__(self, name: str, arguments: str) -> None:
        self.name = name
        self.arguments = arguments


class FakeToolCall:
    def __init__(self, name: str, arguments: dict | str, call_id: str = "") -> None:
        self.id = call_id or f"call_{name}"
        self.function = FakeFunction(name, arguments if isinstance(arguments, str) else json.dumps(arguments))


class FakeMessage:
    def __init__(self, content: str | None = None, tool_calls: list[FakeToolCall] | None = None) -> None:
        self.content = content
        self.tool_calls = tool_calls


class FakeCompletion:
    def __init__(self, message: FakeMessage) -> None:
        self.choices = [SimpleNamespace(message=message)]


class FakeGroq:
    """Scripted stand-in for groq.Groq that records every planner request."""

    def __init__(self, script: list[object]) -> None:
        self.script = list(script)
        self.requests: list[dict] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.requests.append(kwargs)
        if not self.script:
            raise RuntimeError("script exhausted")
        nxt = self.script.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return FakeCompletion(nxt)


def tool_turn(*calls: FakeToolCall) -> FakeMessage:
    return FakeMessage(content="", tool_calls=list(calls))


def final_turn(summary: str) -> FakeMessage:
    return FakeMessage(content=summary, tool_calls=[])


class FakeActions:
    """Records action calls instead of touching the real desktop."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple, dict]] = []
        self.activity = SimpleNamespace(mark_automation=lambda *a, **k: None)

    def _record(self, name: str, result: str):
        def inner(*args, **kwargs):
            self.calls.append((name, args, kwargs))
            return result

        return inner

    def __getattr__(self, name: str):
        if name.startswith("_"):
            raise AttributeError(name)
        return self._record(name, f"{name} ok")

    def describe_environment(self, include_screen: bool = True) -> str:
        self.calls.append(("describe_environment", (include_screen,), {}))
        return "[OBSERVE] active window: Notepad"


class AgentLoopTests(unittest.TestCase):
    def setUp(self) -> None:
        self.actions = FakeActions()
        self._patches = [
            patch.object(agent_tools, "_actions", lambda: self.actions),
            patch.object(config, "GROQ_API_KEY", "test-key"),
            patch.object(config, "is_key_configured", lambda _key: True),
        ]
        for patcher in self._patches:
            patcher.start()
        self.addCleanup(lambda: [patcher.stop() for patcher in self._patches])

    def run_agent(self, script: list[object], **kwargs) -> tuple[brain.AgentResult, FakeGroq]:
        fake = FakeGroq(script)
        with patch.object(brain, "_get_groq_client", return_value=fake):
            result = brain.run_agent("do the thing", **kwargs)
        return result, fake

    def test_chains_tools_then_finishes(self) -> None:
        result, fake = self.run_agent(
            [
                tool_turn(FakeToolCall("open_app", {"app": "notepad"})),
                tool_turn(
                    FakeToolCall("type_text", {"text": "hello"}),
                    FakeToolCall("finish", {"summary": "Notepad is open with your text."}),
                ),
            ]
        )
        self.assertTrue(result.ok)
        self.assertEqual(result.summary, "Notepad is open with your text.")
        self.assertEqual([name for name, _ in result.transcript], ["open_app", "type_text"])
        self.assertEqual(len(fake.requests), 2)

    def test_uses_native_tools_and_medium_reasoning(self) -> None:
        _, fake = self.run_agent([final_turn("Done.")])
        request = fake.requests[0]
        self.assertEqual(request["tools"], agent_tools.TOOL_SPECS)
        self.assertEqual(request["tool_choice"], "auto")
        self.assertEqual(request["reasoning_effort"], "medium")
        self.assertEqual(request["model"], config.AGENT_MODEL)
        self.assertNotIn("temperature", request)

    def test_history_carries_tool_results_and_observation(self) -> None:
        _, fake = self.run_agent(
            [
                tool_turn(FakeToolCall("open_app", {"app": "notepad"})),
                final_turn("Done."),
            ]
        )
        second_messages = fake.requests[1]["messages"]
        tool_messages = [message for message in second_messages if message.get("role") == "tool"]
        self.assertEqual(len(tool_messages), 1)
        self.assertIn("open_app ok", tool_messages[0]["content"])
        self.assertIn("[OBSERVE]", tool_messages[0]["content"])
        assistant = [m for m in second_messages if m.get("role") == "assistant"][0]
        self.assertEqual(assistant["tool_calls"][0]["function"]["name"], "open_app")

    def test_yields_when_user_takes_over(self) -> None:
        checks = {"count": 0}

        def yield_check() -> bool:
            checks["count"] += 1
            return checks["count"] > 2

        result, fake = self.run_agent(
            [
                tool_turn(FakeToolCall("open_app", {"app": "notepad"})),
                tool_turn(FakeToolCall("type_text", {"text": "hello"})),
                final_turn("should not reach"),
            ],
            yield_check=yield_check,
        )
        self.assertEqual(result.status, "yielded")
        self.assertEqual(len(fake.requests), 1)
        self.assertEqual([name for name, _ in result.transcript], ["open_app"])

    def test_declined_confirmation_blocks_the_action(self) -> None:
        result, _ = self.run_agent(
            [
                tool_turn(FakeToolCall("send_whatsapp", {"contact": "Amma", "message": "hi", "send_now": True})),
                tool_turn(FakeToolCall("finish", {"summary": "I did not send it."})),
            ],
            confirm_cb=lambda _prompt: False,
        )
        self.assertTrue(result.ok)
        self.assertIn("did not approve", result.transcript[0][1])
        self.assertFalse(any(name == "whatsapp_action" for name, _, _ in self.actions.calls))

    def test_approved_confirmation_runs_the_action(self) -> None:
        prompts: list[str] = []
        result, _ = self.run_agent(
            [
                tool_turn(FakeToolCall("send_whatsapp", {"contact": "Amma", "message": "hi", "send_now": True})),
                final_turn("Sent."),
            ],
            confirm_cb=lambda prompt: (prompts.append(prompt) or True),
        )
        self.assertTrue(result.ok)
        self.assertEqual(len(prompts), 1)
        self.assertIn("Amma", prompts[0])
        self.assertIn("send_whatsapp", [name for name, _ in result.transcript])

    def test_draft_whatsapp_does_not_need_confirmation(self) -> None:
        def refuse_to_ask(_prompt: str) -> bool:
            raise AssertionError("a draft must not ask for confirmation")

        result, _ = self.run_agent(
            [
                tool_turn(FakeToolCall("send_whatsapp", {"contact": "Amma", "message": "hi", "send_now": False})),
                final_turn("Drafted."),
            ],
            confirm_cb=refuse_to_ask,
        )
        self.assertTrue(result.ok)
        self.assertIn("send_whatsapp", [name for name, _ in result.transcript])
        self.assertIn("whatsapp_action", [name for name, _, _ in self.actions.calls])

    def test_max_turns_cap(self) -> None:
        script = [tool_turn(FakeToolCall("open_app", {"app": "notepad"})) for _ in range(5)]
        result, fake = self.run_agent(script, max_turns=2)
        self.assertEqual(result.status, "max_turns")
        self.assertEqual(result.turns, 2)
        self.assertEqual(len(fake.requests), 2)

    def test_planner_failure_returns_error(self) -> None:
        result, _ = self.run_agent([RuntimeError("boom")])
        self.assertEqual(result.status, "error")
        self.assertFalse(result.ok)

    def test_unknown_tool_is_reported_not_fatal(self) -> None:
        result, _ = self.run_agent(
            [
                tool_turn(FakeToolCall("launch_rocket", {})),
                final_turn("I could not do that."),
            ]
        )
        self.assertTrue(result.ok)
        self.assertIn("unknown tool", result.transcript[0][1])

    def test_missing_key_short_circuits(self) -> None:
        with patch.object(config, "GROQ_API_KEY", ""):
            result, fake = self.run_agent([final_turn("nope")])
        self.assertEqual(result.status, "error")
        self.assertEqual(fake.requests, [])

    def test_state_callbacks_fire_and_unsubscribe(self) -> None:
        states: list[brain.AgentState] = []
        unsubscribe = brain.subscribe_state(states.append)
        try:
            self.run_agent([final_turn("Done.")])
        finally:
            unsubscribe()
        self.assertIn(brain.AgentState.WORKING, states)
        self.assertIn(brain.AgentState.DONE, states)

        states.clear()
        self.run_agent([final_turn("Done again.")])
        self.assertEqual(states, [])

    def test_observation_tool_emits_scanning(self) -> None:
        states: list[brain.AgentState] = []
        unsubscribe = brain.subscribe_state(states.append)
        try:
            with patch.object(brain, "analyze_screen", return_value="Notepad is open."):
                result, _ = self.run_agent(
                    [
                        tool_turn(FakeToolCall("inspect_screen", {"question": "what is open?"})),
                        final_turn("Checked."),
                    ]
                )
        finally:
            unsubscribe()
        self.assertTrue(result.ok)
        self.assertIn(brain.AgentState.SCANNING, states)
        self.assertIn("Notepad is open.", result.transcript[0][1])


class DispatchTests(unittest.TestCase):
    def setUp(self) -> None:
        self.actions = FakeActions()
        self.patcher = patch.object(agent_tools, "_actions", lambda: self.actions)
        self.patcher.start()
        self.addCleanup(self.patcher.stop)

    def test_unknown_tool(self) -> None:
        self.assertIn("unknown tool", agent_tools.dispatch("nope", {}))

    def test_compile_deliverable_passes_structured_arguments(self) -> None:
        rows = [["a", "b"], ["c", "d"]]
        agent_tools.dispatch(
            "compile_deliverable",
            {"kind": "xlsx", "filename": "sales", "title": "Sales", "columns": ["x", "y"], "rows": rows},
        )
        name, args, kwargs = self.actions.calls[-1]
        self.assertEqual(name, "compile_deliverable")
        self.assertEqual(kwargs["columns"], ["x", "y"])
        self.assertEqual(kwargs["rows"], rows)

    def test_press_keys_and_type_text_are_routed(self) -> None:
        agent_tools.dispatch("press_keys", {"keys": "ctrl+s"})
        agent_tools.dispatch("type_text", {"text": "hello", "press_enter": True})
        names = [name for name, _, _ in self.actions.calls]
        self.assertIn("press_keys_in_active_app", names)
        self.assertIn("type_text_in_active_app", names)
        self.assertEqual(self.actions.calls[-1][2], {"press_enter": True})

    def test_find_files_reports_empty_result(self) -> None:
        self.actions.safe_search_files = lambda *_a, **_k: []
        self.assertEqual(agent_tools.dispatch("find_files", {"query": "zzz"}), "No matching files found.")

    def test_confirmation_policy(self) -> None:
        self.assertIsNone(agent_tools.needs_confirmation("open_app", {"app": "notepad"}))
        self.assertIsNone(agent_tools.needs_confirmation("send_whatsapp", {"contact": "A", "send_now": False}))
        self.assertIn("Amma", agent_tools.needs_confirmation("send_whatsapp", {"contact": "Amma", "send_now": True}))
        self.assertIn("report.pdf", agent_tools.needs_confirmation("delete_file", {"path": "report.pdf"}))

    def test_every_schema_has_a_handler(self) -> None:
        names = {spec["function"]["name"] for spec in agent_tools.TOOL_SPECS}
        self.assertEqual(names, set(agent_tools.TOOL_NAMES))
        for spec in agent_tools.TOOL_SPECS:
            self.assertEqual(spec["type"], "function")
            self.assertTrue(spec["function"]["description"])
            self.assertEqual(spec["function"]["parameters"]["type"], "object")


class ResponseModeTests(unittest.TestCase):
    def test_default_is_reply(self) -> None:
        controller = brain.ResponseModeController()
        mode, cleaned = controller.parse("open notepad")
        self.assertIs(mode, brain.ResponseMode.REPLY)
        self.assertEqual(cleaned, "open notepad")

    def test_silent_cues(self) -> None:
        for phrase in (
            "open notepad no need response",
            "open notepad don't respond",
            "open notepad, stay silent",
            "open notepad just do it",
        ):
            controller = brain.ResponseModeController()
            mode, cleaned = controller.parse(phrase)
            self.assertIs(mode, brain.ResponseMode.SILENT, phrase)
            self.assertEqual(cleaned, "open notepad", phrase)

    def test_reply_cues_and_questions(self) -> None:
        controller = brain.ResponseModeController()
        self.assertIs(controller.parse("open chrome reply back")[0], brain.ResponseMode.REPLY)
        self.assertIs(controller.parse("what is on my screen?")[0], brain.ResponseMode.REPLY)

    def test_sticky_toggle_persists(self) -> None:
        controller = brain.ResponseModeController()
        self.assertIs(controller.parse("keep silent mode on")[0], brain.ResponseMode.SILENT)
        self.assertIs(controller.parse("open notepad")[0], brain.ResponseMode.SILENT)
        self.assertIs(controller.parse("open chrome")[0], brain.ResponseMode.SILENT)
        self.assertIs(controller.parse("turn response back on")[0], brain.ResponseMode.REPLY)
        self.assertIs(controller.parse("open chrome")[0], brain.ResponseMode.REPLY)

    def test_per_command_silent_does_not_stick(self) -> None:
        controller = brain.ResponseModeController()
        self.assertIs(controller.parse("open notepad no need response")[0], brain.ResponseMode.SILENT)
        self.assertIs(controller.parse("open chrome")[0], brain.ResponseMode.REPLY)

    def test_cue_only_utterance_is_a_toggle(self) -> None:
        controller = brain.ResponseModeController()
        self.assertTrue(controller.cue_only("keep silent mode on"))
        self.assertTrue(controller.cue_only("turn response back on"))
        self.assertFalse(controller.cue_only("open notepad no need response"))

    def test_cue_stripping_keeps_the_goal(self) -> None:
        controller = brain.ResponseModeController()
        _, cleaned = controller.parse("type hello in notepad and just do it silently")
        self.assertNotIn("just do it", cleaned.lower())
        self.assertIn("type hello in notepad", cleaned.lower())


class GeminiThinkingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.recorded: list[dict] = []
        recorded = self.recorded

        class FakeModels:
            def generate_content(self, **kwargs):
                recorded.append(kwargs)
                return SimpleNamespace(text="ok")

        class FakeClient:
            def __init__(self, *args, **kwargs):
                self.models = FakeModels()

        self.patches = [
            patch.object(config, "GEMINI_API_KEY", "test-key"),
            patch.object(config, "is_key_configured", lambda _key: True),
            patch.object(brain.genai, "Client", FakeClient),
        ]
        for patcher in self.patches:
            patcher.start()
        self.addCleanup(lambda: [patcher.stop() for patcher in self.patches])

    def _level(self, request: dict) -> str:
        return str(request["config"].thinking_config.thinking_level).lower()

    def test_minimal_for_quick_checks(self) -> None:
        brain._gemini_generate("hello", thinking="minimal")
        request = self.recorded[-1]
        self.assertIn("minimal", self._level(request))
        for banned in ("temperature", "top_p", "top_k", "frequency_penalty", "presence_penalty"):
            self.assertIsNone(getattr(request["config"], banned, None), banned)

    def test_medium_for_visual_verification(self) -> None:
        with patch.object(brain, "capture_screen_bytes", return_value=b"png"):
            brain.verify_screen("the spreadsheet is open")
        self.assertIn("medium", self._level(self.recorded[-1]))

    def test_analyze_screen_stays_minimal(self) -> None:
        with patch.object(brain, "capture_screen_bytes", return_value=b"png"):
            brain.analyze_screen("what is this?")
        self.assertIn("minimal", self._level(self.recorded[-1]))


class DeliverableTests(unittest.TestCase):
    def test_kind_normalization(self) -> None:
        self.assertEqual(deliverables.normalize_kind("Excel"), "xlsx")
        self.assertEqual(deliverables.normalize_kind("word"), "docx")
        with self.assertRaises(ValueError):
            deliverables.normalize_kind("pdf")

    def test_builds_xlsx(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = deliverables.compile_deliverable(
                "xlsx",
                filename="sales",
                title="Sales report",
                columns=["item", "qty"],
                rows=[["apples", "3"], ["pears", "5"]],
                out_dir=tmp,
            )
            self.assertTrue(path.exists())
            self.assertEqual(path.suffix, ".xlsx")

            from openpyxl import load_workbook

            sheet = load_workbook(path).active
            self.assertEqual(sheet.cell(row=1, column=1).value, "Sales report")
            self.assertEqual(sheet.cell(row=2, column=1).value, "item")
            self.assertEqual(sheet.cell(row=4, column=2).value, "5")
            self.assertEqual(sheet.freeze_panes, "A3")

    def test_builds_docx(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = deliverables.compile_deliverable(
                "docx",
                filename="summary",
                title="Weekly summary",
                sections=[{"heading": "Done", "body": "Shipped the agent loop."}],
                columns=["day", "work"],
                rows=[["mon", "planning"]],
                out_dir=tmp,
            )
            self.assertTrue(path.exists())

            from docx import Document

            text = "\n".join(paragraph.text for paragraph in Document(path).paragraphs)
            self.assertIn("Weekly summary", text)
            self.assertIn("Shipped the agent loop.", text)

    def test_sanitizes_filenames(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = deliverables.compile_deliverable("xlsx", filename="../../etc/pass wd", rows=[["x"]], out_dir=tmp)
            self.assertEqual(path.parent, Path(tmp))
            self.assertNotIn("..", path.name)


if __name__ == "__main__":
    unittest.main(verbosity=2)
