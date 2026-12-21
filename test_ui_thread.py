"""Tests for the single-root UI dispatcher (ui_thread.py).

The real dispatcher needs a display, so these tests drive it with a fake tkinter
module: one fake root, an after() queue and a mainloop that runs the callbacks.
That exercises the actual threading, ordering, exception isolation and shutdown
logic without opening a window.

    python -m unittest test_ui_thread -v
"""

from __future__ import annotations

import ctypes
import threading
import time
import types
import unittest
from unittest.mock import patch

import test_support  # noqa: F401  (headless stubs before the app imports)

import ui_thread as ui


class FakeRoot:
    def __init__(self) -> None:
        self.after_calls: list = []
        self.destroyed = False
        self.quitting = False
        self.withdrawn = False
        self.titles: list[str] = []

    def withdraw(self) -> None:
        self.withdrawn = True

    def title(self, text: str) -> None:
        self.titles.append(text)

    def after(self, _ms: int, callback) -> None:
        self.after_calls.append(callback)

    def quit(self) -> None:
        self.quitting = True

    def destroy(self) -> None:
        self.destroyed = True

    def mainloop(self) -> None:
        deadline = time.monotonic() + 10.0
        while not self.destroyed and time.monotonic() < deadline:
            if self.after_calls:
                self.after_calls.pop(0)()
            else:
                time.sleep(0.001)
            if self.quitting and not self.after_calls:
                break


class FakeTk:
    """Stand-in for the tkinter module: records how many roots get created."""

    def __init__(self) -> None:
        self.roots: list[FakeRoot] = []

    def Tk(self) -> FakeRoot:
        root = FakeRoot()
        self.roots.append(root)
        return root


class DispatcherTests(unittest.TestCase):
    def setUp(self) -> None:
        self.fake_tk = FakeTk()
        self.patcher = patch.object(ui, "tk", self.fake_tk)
        self.patcher.start()
        self.addCleanup(self.patcher.stop)
        self.thread = ui.UiThread()
        self.addCleanup(self.thread.stop)

    def test_one_root_for_many_tasks(self) -> None:
        self.assertTrue(self.thread.start())
        for index in range(25):
            self.assertTrue(self.thread.post(lambda i=index: i))
        self.thread.call(lambda: None)
        self.assertEqual(len(self.fake_tk.roots), 1, "only one Tk root may ever exist")
        self.assertTrue(self.fake_tk.roots[0].withdrawn, "the root stays hidden")

    def test_tasks_run_in_order_on_one_thread(self) -> None:
        seen: list[int] = []
        ids: set[int] = set()

        def record(value: int) -> None:
            seen.append(value)
            ids.add(threading.get_ident())

        for index in range(20):
            self.thread.post(record, index)
        self.thread.call(lambda: None)
        self.assertEqual(seen, list(range(20)))
        self.assertEqual(len(ids), 1, "every task runs on the same UI thread")
        self.assertNotIn(threading.get_ident(), ids, "the caller thread never runs Tk work")

    def test_call_returns_the_result(self) -> None:
        self.assertEqual(self.thread.call(lambda: "done"), "done")
        self.assertEqual(self.thread.call(lambda a, b: a + b, 2, 3), 5)

    def test_call_from_the_ui_thread_runs_inline(self) -> None:
        box: dict = {}

        def on_ui() -> None:
            box["value"] = self.thread.call(lambda: "inline")

        self.thread.post(on_ui)
        self.thread.call(lambda: None)
        self.assertEqual(box.get("value"), "inline")

    def test_a_failing_task_does_not_stop_the_queue(self) -> None:
        done: list[str] = []

        def boom() -> None:
            raise RuntimeError("boom")

        self.thread.post(boom)
        self.thread.post(done.append, "after")
        self.thread.call(lambda: None)
        self.assertEqual(done, ["after"])
        self.assertTrue(self.thread.is_running)

    def test_failed_call_returns_none(self) -> None:
        def boom() -> None:
            raise RuntimeError("boom")

        self.assertIsNone(self.thread.call(boom))

    def test_stop_destroys_the_root_and_joins(self) -> None:
        self.thread.start()
        root = self.fake_tk.roots[0]
        self.thread.stop()
        self.assertFalse(self.thread.is_running)
        self.assertTrue(root.destroyed)
        self.assertFalse(threading.active_count() > 1 and any(
            t.name == "vethi-ui" for t in threading.enumerate()
        ), "the UI thread must be gone")

    def test_start_is_idempotent(self) -> None:
        self.assertTrue(self.thread.start())
        self.assertTrue(self.thread.start())
        self.assertEqual(len(self.fake_tk.roots), 1)

    def test_stop_prevents_restart(self) -> None:
        self.thread.start()
        self.thread.stop()
        self.assertFalse(self.thread.post(lambda: None), "a stopped dispatcher must stay stopped")
        self.assertFalse(self.thread.start())
        self.assertEqual(len(self.fake_tk.roots), 1)

    def test_execute_pending_runs_and_isolates(self) -> None:
        order: list[int] = []
        self.thread.post(order.append, 1)

        def boom() -> None:
            raise ValueError("x")

        self.thread.post(boom)
        self.thread.post(order.append, 2)
        self.assertEqual(self.thread.execute_pending(), 3)
        self.assertEqual(order, [1, 2])
        self.assertEqual(self.thread.execute_pending(), 0)

    def test_execute_pending_limit(self) -> None:
        order: list[int] = []
        for index in range(5):
            self.thread.post(order.append, index)
        self.assertEqual(self.thread.execute_pending(limit=2), 2)
        self.assertEqual(order, [0, 1])
        self.assertEqual(self.thread.execute_pending(), 3)


class HeadlessTests(unittest.TestCase):
    """With no tkinter at all the dispatcher must be inert, not broken."""

    def setUp(self) -> None:
        self.patcher = patch.object(ui, "tk", None)
        self.patcher.start()
        self.addCleanup(self.patcher.stop)
        self.thread = ui.UiThread()

    def test_unavailable(self) -> None:
        self.assertFalse(self.thread.available)
        self.assertFalse(self.thread.start())
        self.assertFalse(self.thread.post(lambda: None))
        self.assertIsNone(self.thread.call(lambda: "x"))
        self.assertFalse(self.thread.is_running)

    def test_stop_is_safe(self) -> None:
        self.thread.stop()
        self.thread.stop()
        self.assertFalse(self.thread.is_running)


class FakeDpiApi:
    """Stands in for user32/shcore so the fallback chain can be exercised."""

    def __init__(self, context: str = "ok", shcore: str = "ok", legacy: str = "ok") -> None:
        self.calls: list[str] = []
        self._behaviour = {"context": context, "shcore": shcore, "legacy": legacy}

    def _run(self, name: str, result=1):
        self.calls.append(name)
        if self._behaviour[name] == "raise":
            raise OSError(f"{name} unavailable")
        return result

    def SetProcessDpiAwarenessContext(self, _value):
        return self._run("context")

    def SetProcessDPIAware(self):
        return self._run("legacy")


class FakeShcore:
    def __init__(self, owner: FakeDpiApi) -> None:
        self._owner = owner

    def SetProcessDpiAwareness(self, level: int):
        self._owner.calls.append(f"shcore:{level}")
        if self._owner._behaviour["shcore"] == "raise":
            raise OSError("shcore unavailable")
        return 0


class DpiAwarenessTests(unittest.TestCase):
    def _enable(self, api: FakeDpiApi) -> bool:
        windll = types.SimpleNamespace(user32=api, shcore=FakeShcore(api))
        with patch.object(ui, "sys", types.SimpleNamespace(platform="win32")):
            with patch.object(ctypes, "windll", windll, create=True):
                return ui.enable_dpi_awareness()

    def test_noop_off_windows(self) -> None:
        with patch.object(ui, "sys", types.SimpleNamespace(platform="linux")):
            self.assertFalse(ui.enable_dpi_awareness())

    def test_prefers_per_monitor_v2(self) -> None:
        api = FakeDpiApi()
        self.assertTrue(self._enable(api))
        self.assertEqual(api.calls, ["context"])

    def test_falls_back_to_shcore(self) -> None:
        api = FakeDpiApi(context="raise")
        self.assertTrue(self._enable(api))
        self.assertEqual(api.calls, ["context", "shcore:2"])

    def test_falls_back_to_the_legacy_api(self) -> None:
        api = FakeDpiApi(context="raise", shcore="raise")
        self.assertTrue(self._enable(api))
        self.assertEqual(api.calls, ["context", "shcore:2", "legacy"])

    def test_reports_failure_when_every_api_raises(self) -> None:
        api = FakeDpiApi(context="raise", shcore="raise", legacy="raise")
        self.assertFalse(self._enable(api))

    def test_never_raises_when_ctypes_has_no_windll(self) -> None:
        with patch.object(ui, "sys", types.SimpleNamespace(platform="win32")):
            self.assertFalse(ui.enable_dpi_awareness())


if __name__ == "__main__":
    unittest.main(verbosity=2)
