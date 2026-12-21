"""Offline smoke tests for the humanoid view.

No window is opened: the timeline is pure Python and the view is forced into
its stub mode, so this runs on headless Linux and on Windows alike.

    python -m unittest test_humanoid -v
"""

from __future__ import annotations

import test_support  # noqa: F401  (headless stubs before the app imports)

import threading
import unittest
from unittest.mock import patch

import humanoid_view as hv


class TimelineTests(unittest.TestCase):
    def test_morph_lasts_about_eleven_seconds(self) -> None:
        self.assertAlmostEqual(hv.MORPH_SECONDS, 11.0, places=3)

    def test_phases_run_in_order(self) -> None:
        timeline = hv.HumanoidTimeline()
        order: list[str] = []
        for _ in range(700):
            frame = timeline.advance(0.02)
            if not order or order[-1] != frame.phase:
                order.append(frame.phase)
        self.assertEqual(
            order,
            ["orb", "implode", "core", "galaxy", "wireframe", "shockwave", "figure"],
        )

    def test_morph_progress_is_monotonic_and_bounded(self) -> None:
        timeline = hv.HumanoidTimeline()
        previous = -1.0
        for _ in range(700):
            frame = timeline.advance(0.02)
            self.assertGreaterEqual(frame.morph_progress, previous)
            self.assertGreaterEqual(frame.morph_progress, 0.0)
            self.assertLessEqual(frame.morph_progress, 1.0)
            previous = frame.morph_progress

    def test_figure_only_after_the_morph(self) -> None:
        timeline = hv.HumanoidTimeline()
        for _ in range(100):  # 2 s in
            frame = timeline.advance(0.02)
        self.assertFalse(frame.morph_done)
        self.assertEqual(frame.figure_alpha, 0.0)
        self.assertNotEqual(frame.phase, "figure")

        for _ in range(600):  # past 11 s
            frame = timeline.advance(0.02)
        self.assertTrue(frame.morph_done)
        self.assertEqual(frame.figure_alpha, 1.0)
        self.assertEqual(frame.phase, "figure")

    def test_figure_fades_in_during_its_phase(self) -> None:
        timeline = hv.HumanoidTimeline()
        alphas: list[float] = []
        while timeline.now < 10.8:
            frame = timeline.advance(0.02)
            if frame.phase == "figure":
                alphas.append(frame.figure_alpha)
        self.assertTrue(alphas)
        self.assertEqual(alphas, sorted(alphas))
        self.assertLess(alphas[0], 0.4)
        self.assertGreater(alphas[-1], 0.8)

    def test_breathing_oscillates(self) -> None:
        timeline = hv.HumanoidTimeline()
        values = [timeline.advance(0.05).breath for _ in range(120)]
        self.assertLess(min(values), -0.5)
        self.assertGreater(max(values), 0.5)
        for value in values:
            self.assertGreaterEqual(value, -1.0)
            self.assertLessEqual(value, 1.0)

    def test_state_changes_the_pulse(self) -> None:
        def pulse_range(state: str) -> float:
            timeline = hv.HumanoidTimeline()
            timeline.set_state(state)
            values = [timeline.advance(0.05).pulse for _ in range(80)]
            return max(values) - min(values)

        working = pulse_range(hv.WORKING)
        idle = pulse_range(hv.IDLE)
        self.assertGreater(working, idle)
        self.assertGreater(working, 0.4)

        timeline = hv.HumanoidTimeline()
        timeline.set_state(hv.LISTENING)
        for _ in range(60):
            frame = timeline.advance(0.05)
        self.assertGreaterEqual(frame.pulse, 0.0)
        self.assertLessEqual(frame.pulse, hv.STATE_PULSE[hv.LISTENING][0])

    def test_unknown_state_is_ignored(self) -> None:
        timeline = hv.HumanoidTimeline()
        timeline.set_state(hv.WORKING)
        timeline.set_state("DANCING")
        self.assertEqual(timeline.state, hv.WORKING)

    def test_lightning_is_occasional_and_brief(self) -> None:
        timeline = hv.HumanoidTimeline()
        active_frames = 0
        events = 0
        previous = 0.0
        for _ in range(2000):  # 100 s at 20 fps
            frame = timeline.advance(0.05)
            if frame.lightning > 0.0:
                active_frames += 1
                if previous == 0.0:
                    events += 1
            previous = frame.lightning
        self.assertGreaterEqual(events, 5, "lightning should fire every few seconds")
        self.assertLess(active_frames, 2000 * 0.1, "lightning must stay brief")

    def test_dt_is_clamped(self) -> None:
        timeline = hv.HumanoidTimeline()
        timeline.advance(30.0)
        self.assertLessEqual(timeline.now, 0.2)


class MappingTests(unittest.TestCase):
    def test_tray_states_map_to_humanoid_states(self) -> None:
        self.assertEqual(hv.state_for_tray("listening"), hv.LISTENING)
        self.assertEqual(hv.state_for_tray("thinking"), hv.WORKING)
        self.assertEqual(hv.state_for_tray("speaking"), hv.SPEAKING)
        self.assertEqual(hv.state_for_tray("confirm"), hv.LISTENING)
        self.assertEqual(hv.state_for_tray("paused"), hv.IDLE)
        self.assertEqual(hv.state_for_tray(""), hv.IDLE)
        self.assertEqual(hv.state_for_tray("  THINKING "), hv.WORKING)

    def test_every_state_has_a_pulse_profile(self) -> None:
        for state in hv.HUMANOID_STATES:
            self.assertIn(state, hv.STATE_PULSE)


class StubTests(unittest.TestCase):
    """The view must be inert and thread-safe when it cannot draw."""

    def setUp(self) -> None:
        self.patcher = patch.object(hv.HumanoidView, "available", False)
        self.patcher.start()
        self.addCleanup(self.patcher.stop)

    def test_open_is_refused_without_a_toolkit(self) -> None:
        view = hv.HumanoidView()
        self.assertFalse(view.available)
        self.assertFalse(view.open())
        self.assertFalse(view.is_open)
        self.assertFalse(view.toggle())
        view.close()
        view.close()
        self.assertFalse(view.is_open)

    def test_state_is_stored_and_thread_safe(self) -> None:
        view = hv.HumanoidView()
        errors: list[Exception] = []

        def worker(index: int) -> None:
            try:
                for step in range(100):
                    view.set_state(hv.HUMANOID_STATES[(index + step) % len(hv.HUMANOID_STATES)])
                    view.pending_state()
            except Exception as exc:  # pragma: no cover - failure path
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(6)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=5)
        self.assertEqual(errors, [])
        self.assertIn(view.pending_state(), hv.HUMANOID_STATES)

    def test_close_is_idempotent_and_reopen_safe(self) -> None:
        view = hv.HumanoidView()
        view.open()
        view.close()
        view.open()
        view.close()
        self.assertFalse(view.is_open)


class FakeCanvas:
    """Records canvas calls so the renderer can be exercised without a display."""

    def __init__(self) -> None:
        self.items: dict[int, dict] = {}
        self._next = 1

    def _add(self, kind: str, args, kwargs) -> int:
        item = self._next
        self._next += 1
        self.items[item] = {"kind": kind, "args": tuple(args), "kwargs": dict(kwargs)}
        return item

    def create_oval(self, *args, **kwargs) -> int:
        return self._add("oval", args, kwargs)

    def create_line(self, *args, **kwargs) -> int:
        return self._add("line", args, kwargs)

    def create_arc(self, *args, **kwargs) -> int:
        return self._add("arc", args, kwargs)

    def create_text(self, *args, **kwargs) -> int:
        return self._add("text", args, kwargs)

    def create_image(self, *args, **kwargs) -> int:
        return self._add("image", args, kwargs)

    def create_rectangle(self, *args, **kwargs) -> int:
        return self._add("rect", args, kwargs)

    def coords(self, item, *args) -> None:
        if item in self.items:
            self.items[item]["args"] = tuple(args)

    def itemconfigure(self, item, **kwargs) -> None:
        if isinstance(item, str):
            for entry in self.items.values():
                if item in entry["kwargs"].get("tags", ()):
                    entry["kwargs"].update(kwargs)
            return
        if item in self.items:
            self.items[item]["kwargs"].update(kwargs)

    def delete(self, *items) -> None:
        for item in items:
            if isinstance(item, int):
                self.items.pop(item, None)

    def tag_lower(self, *_args) -> None:
        return None

    def configure(self, **_kwargs) -> None:
        return None

    def winfo_width(self) -> int:
        return 800

    def winfo_height(self) -> int:
        return 450


class RendererSmokeTests(unittest.TestCase):
    """Drive every phase through a fake canvas; catches runtime errors."""

    def setUp(self) -> None:
        self.view = hv.HumanoidView()
        self.view._width, self.view._height = 800, 450
        self.canvas = FakeCanvas()
        self.view._build_hud(self.canvas)

    def test_full_morph_and_persistent_frames_render(self) -> None:
        timeline = hv.HumanoidTimeline()
        for _ in range(700):  # 14 s: the whole morph plus live frames
            self.view._render(self.canvas, timeline.advance(0.02))
        self.assertTrue(self.view._figure_shown)
        self.assertGreater(len(self.view._figure_items), 30)
        self.assertEqual(self.view._morph_items, [], "morph items are cleaned up")
        self.assertLess(len(self.canvas.items), 200, "no leaked canvas items")

    def test_every_phase_builds_and_updates(self) -> None:
        timeline = hv.HumanoidTimeline()
        seen: set[str] = set()
        for _ in range(700):
            frame = timeline.advance(0.02)
            self.view._render(self.canvas, frame)
            if frame.phase not in seen:
                seen.add(frame.phase)
                self.assertGreater(len(self.view._morph_items) + len(self.view._figure_items), 0, frame.phase)
        self.assertEqual(
            seen, {"orb", "implode", "core", "galaxy", "wireframe", "shockwave", "figure"}
        )

    def test_lightning_draws_and_clears(self) -> None:
        timeline = hv.HumanoidTimeline()
        drawn = 0
        cleared_after_draw = False
        for _ in range(2000):  # 40 s
            frame = timeline.advance(0.02)
            self.view._render(self.canvas, frame)
            if self.view._lightning_item is not None:
                drawn += 1
            elif drawn:
                cleared_after_draw = True
        self.assertGreater(drawn, 0, "the arc should be drawn at least once")
        self.assertTrue(cleared_after_draw, "the arc must be deleted once it fades")

    def test_figure_survives_state_changes(self) -> None:
        timeline = hv.HumanoidTimeline()
        for _ in range(600):
            self.view._render(self.canvas, timeline.advance(0.02))
        for state in hv.HUMANOID_STATES:
            timeline.set_state(state)
            for _ in range(10):
                self.view._render(self.canvas, timeline.advance(0.02))
        self.assertTrue(self.view._figure_shown)
        self.assertNotEqual(self.view._rim_step, -1)


class BackgroundTests(unittest.TestCase):
    def test_background_is_dark_at_the_edges_and_blue_in_the_middle(self) -> None:
        if hv.Image is None:
            self.skipTest("Pillow unavailable")
        image = hv._background_image(320, 180)
        self.assertIsNotNone(image)
        self.assertEqual(image.size, (320, 180))
        centre = image.getpixel((160, 74))
        corner = image.getpixel((2, 2))
        self.assertGreater(centre[2], corner[2] + 20, "cobalt glow should brighten the centre")
        self.assertLess(corner[0] + corner[1] + corner[2], 60, "corners stay near black")

    def test_tiny_backgrounds_do_not_crash(self) -> None:
        if hv.Image is None:
            self.skipTest("Pillow unavailable")
        self.assertEqual(hv._background_image(1, 1).size, (2, 2))


if __name__ == "__main__":
    unittest.main(verbosity=2)
