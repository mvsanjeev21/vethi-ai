"""Tests for the user-activity monitor that lets the agent yield to the user.

The monitor reads the cursor through Win32, so these tests replace the cursor
and the clock: no mouse, no Windows, no sleeping.

The regression this guards: VETHI's own pyautogui moves used to look like the
user taking over once the 0.9 s automation cooldown expired, which aborted
multi-step tasks mid-way.

    python -m unittest test_activity -v
"""

from __future__ import annotations

import unittest
from unittest import mock

import test_support  # noqa: F401  (headless stubs before the app imports)

import actions


class FakeClock:
    """Stand-in for time.monotonic so a cooldown expires instantly."""

    def __init__(self, start: float = 1000.0) -> None:
        self.now = float(start)

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += float(seconds)


class ActivityMonitorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.clock = FakeClock()
        patcher = mock.patch.object(actions.time, "monotonic", self.clock)
        patcher.start()
        self.addCleanup(patcher.stop)

        self.monitor = actions.UserActivityMonitor(move_threshold=25, automation_cooldown=0.9)
        self.cursor: tuple[int, int] = (100, 100)
        self.monitor._cursor = lambda: self.cursor
        self.monitor._escape_pressed = lambda: False

    def move_to(self, x: int, y: int) -> None:
        self.cursor = (x, y)

    def test_first_look_only_records_a_baseline(self) -> None:
        self.assertFalse(self.monitor.user_active())

    def test_automation_move_never_looks_like_takeover(self) -> None:
        self.assertFalse(self.monitor.user_active())  # baseline (100, 100)

        self.monitor.mark_automation()
        self.move_to(300, 300)  # VETHI's own pyautogui move
        self.clock.advance(1.0)  # longer than the 0.9 s cooldown

        self.assertFalse(self.monitor.user_active())

        self.move_to(400, 300)  # the real user moves 100 px
        self.assertTrue(self.monitor.user_active())

    def test_automation_is_ignored_while_the_cooldown_runs(self) -> None:
        self.monitor.mark_automation()
        self.move_to(500, 500)
        self.clock.advance(0.5)
        self.assertFalse(self.monitor.user_active())

    def test_move_after_the_cooldown_yields(self) -> None:
        self.assertFalse(self.monitor.user_active())
        self.monitor.mark_automation()
        self.clock.advance(0.95)
        self.assertFalse(self.monitor.user_active())  # first look re-anchors

        self.move_to(160, 100)  # 60 px
        self.assertTrue(self.monitor.user_active())

    def test_small_jitter_does_not_yield(self) -> None:
        self.assertFalse(self.monitor.user_active())
        self.move_to(110, 105)  # 15 px
        self.assertFalse(self.monitor.user_active())

    def test_escape_yields_without_movement(self) -> None:
        self.assertFalse(self.monitor.user_active())
        self.monitor._escape_pressed = lambda: True
        self.assertTrue(self.monitor.user_active())

    def test_escape_is_honoured_on_the_resync_poll(self) -> None:
        self.assertFalse(self.monitor.user_active())
        self.monitor.mark_automation()
        self.clock.advance(0.95)
        self.monitor._escape_pressed = lambda: True
        self.assertTrue(self.monitor.user_active())

    def test_snapshot_resets_the_baseline(self) -> None:
        self.assertFalse(self.monitor.user_active())
        self.move_to(400, 400)
        self.monitor.snapshot()
        self.assertFalse(self.monitor.user_active())

        self.move_to(500, 400)
        self.assertTrue(self.monitor.user_active())

    def test_no_cursor_means_no_activity(self) -> None:
        self.monitor._cursor = lambda: None
        self.assertFalse(self.monitor.user_active())

    def test_explicit_cooldown_still_reanchors(self) -> None:
        self.assertFalse(self.monitor.user_active())
        self.monitor.mark_automation(seconds=2.0)
        self.move_to(700, 700)
        self.clock.advance(1.0)
        self.assertFalse(self.monitor.user_active())  # still inside 2 s

        self.clock.advance(1.5)
        self.assertFalse(self.monitor.user_active())  # re-anchored, not a takeover
        self.move_to(800, 700)
        self.assertTrue(self.monitor.user_active())


if __name__ == "__main__":
    unittest.main(verbosity=2)
