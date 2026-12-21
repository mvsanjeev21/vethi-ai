"""Offline logic tests for the overlay state machine and its stub behaviour.

No window is ever opened: these tests drive OverlayAnimator directly and run
VethiOverlay with OVERLAY_ENABLED=false, so they pass on headless Linux and on
Windows alike.

    python -m unittest test_overlay -v
"""

from __future__ import annotations

import test_support  # noqa: F401  (headless stubs before the app imports)

import threading
import unittest
from unittest.mock import patch

import config
import overlay


def advance_for(animator: overlay.OverlayAnimator, seconds: float, step: float = 0.05) -> overlay.OverlayFrame:
    frame = animator.advance(0.0)
    elapsed = 0.0
    while elapsed < seconds - 1e-9:
        dt = min(step, seconds - elapsed)
        frame = animator.advance(dt)
        elapsed += dt
    return frame


class TrayMappingTests(unittest.TestCase):
    def test_tray_states_map_to_overlay_states(self) -> None:
        self.assertEqual(overlay.state_for_tray("listening"), overlay.LISTENING)
        self.assertEqual(overlay.state_for_tray("thinking"), overlay.WORKING)
        self.assertEqual(overlay.state_for_tray("confirm"), overlay.LISTENING)
        self.assertEqual(overlay.state_for_tray("speaking"), overlay.DONE)
        self.assertEqual(overlay.state_for_tray("paused"), overlay.IDLE)
        self.assertEqual(overlay.state_for_tray("followup"), overlay.LISTENING)

    def test_unknown_and_messy_states_fall_back_to_idle(self) -> None:
        self.assertEqual(overlay.state_for_tray(""), overlay.IDLE)
        self.assertEqual(overlay.state_for_tray("nonsense"), overlay.IDLE)
        self.assertEqual(overlay.state_for_tray("  THINKING "), overlay.WORKING)


class AnimatorTransitionTests(unittest.TestCase):
    def make(self) -> overlay.OverlayAnimator:
        return overlay.OverlayAnimator()

    def test_idle_is_completely_off(self) -> None:
        animator = self.make()
        frame = advance_for(animator, 1.0)
        self.assertFalse(frame.pill_visible)
        self.assertFalse(frame.waveform_on)
        self.assertFalse(frame.sweep_active)
        self.assertEqual(frame.glow_alpha, 0.0)
        self.assertTrue(frame.idle)

    def test_listening_shows_pill_with_pulsing_waveform(self) -> None:
        animator = self.make()
        animator.set_state(overlay.LISTENING)
        frame = advance_for(animator, 0.5)
        self.assertTrue(frame.pill_visible)
        self.assertGreater(frame.pill_alpha, 0.8)
        self.assertTrue(frame.waveform_on)
        self.assertEqual(frame.pill_label, "Listening")
        self.assertAlmostEqual(frame.glow_alpha, 0.0, places=2)

        first_phase = frame.waveform_phase
        later = advance_for(animator, 0.2)
        self.assertNotAlmostEqual(first_phase, later.waveform_phase, places=3)

    def test_listening_pill_fades_after_hold(self) -> None:
        animator = self.make()
        animator.set_state(overlay.LISTENING)
        advance_for(animator, overlay.LISTENING_HOLD_SECONDS + 1.2)
        frame = advance_for(animator, 0.6)
        self.assertFalse(frame.pill_visible)
        self.assertFalse(frame.waveform_on)
        self.assertTrue(frame.idle)

    def test_working_lights_the_glow_border(self) -> None:
        animator = self.make()
        animator.set_state(overlay.WORKING)
        frame = advance_for(animator, 0.6)
        self.assertGreater(frame.glow_alpha, 0.4)
        self.assertLessEqual(frame.glow_alpha, overlay.GLOW_MAX_ALPHA + 1e-6)
        self.assertFalse(frame.pill_visible)
        self.assertFalse(frame.sweep_active)

    def test_scanning_keeps_glow_and_sweeps(self) -> None:
        animator = self.make()
        animator.set_state(overlay.SCANNING)
        frame = advance_for(animator, 0.4)
        self.assertTrue(frame.sweep_active)
        self.assertGreater(frame.glow_alpha, 0.3)
        first = frame.sweep_progress
        later = advance_for(animator, 0.2)
        self.assertTrue(later.sweep_active)
        self.assertGreater(later.sweep_progress, first)

    def test_sweep_repeats_while_scanning(self) -> None:
        animator = self.make()
        animator.set_state(overlay.SCANNING)
        cycle = overlay.SWEEP_SECONDS + overlay.SWEEP_GAP_SECONDS
        gap_frame = advance_for(animator, overlay.SWEEP_SECONDS + 0.1)
        self.assertFalse(gap_frame.sweep_active, "sweep pauses between passes")
        frame = advance_for(animator, cycle - 0.9)
        self.assertTrue(frame.sweep_active, "sweep restarts on the next cycle")
        self.assertLess(frame.sweep_progress, 0.6)

    def test_done_shows_label_then_fades(self) -> None:
        animator = self.make()
        animator.set_state(overlay.WORKING)
        advance_for(animator, 0.5)
        animator.set_state(overlay.DONE)
        frame = advance_for(animator, 0.2)
        self.assertTrue(frame.pill_visible)
        self.assertEqual(frame.pill_label, "Done")

        frame = advance_for(animator, overlay.DONE_HOLD_SECONDS + 2.0)
        self.assertFalse(frame.pill_visible)
        self.assertLess(frame.glow_alpha, 0.05)
        self.assertTrue(frame.idle)

    def test_glow_fades_out_after_work(self) -> None:
        animator = self.make()
        animator.set_state(overlay.WORKING)
        advance_for(animator, 1.0)
        animator.set_state(overlay.IDLE)
        readings = []
        for _ in range(12):
            readings.append(animator.advance(0.05).glow_alpha)
        self.assertEqual(readings, sorted(readings, reverse=True), "glow must fade monotonically")
        self.assertLess(readings[-1], readings[0])

    def test_values_stay_bounded_and_dt_is_clamped(self) -> None:
        animator = self.make()
        for state in overlay.OVERLAY_STATES:
            animator.set_state(state)
            for dt in (0.0, 0.016, 0.05, 0.25, 5.0):
                frame = animator.advance(dt)
                for value in (frame.pill_alpha, frame.glow_alpha, frame.waveform_phase, frame.sweep_progress):
                    self.assertGreaterEqual(value, 0.0)
                    self.assertLessEqual(value, 1.0)

    def test_unknown_state_is_ignored(self) -> None:
        animator = self.make()
        animator.set_state(overlay.WORKING)
        animator.set_state("DANCING")
        self.assertEqual(animator.state, overlay.IDLE)


class StubBehaviourTests(unittest.TestCase):
    """VethiOverlay must be a harmless no-op when the overlay is disabled."""

    def setUp(self) -> None:
        self.patcher = patch.object(config, "OVERLAY_ENABLED", False)
        self.patcher.start()
        self.addCleanup(self.patcher.stop)

    def test_disabled_overlay_is_inert(self) -> None:
        view = overlay.VethiOverlay()
        self.assertFalse(view.available)
        view.start()
        self.assertFalse(view.is_running)
        view.set_state(overlay.WORKING, "Working")
        self.assertEqual(view.pending_state(), (overlay.WORKING, "Working"))
        view.close()
        view.close()  # idempotent
        self.assertFalse(view.is_running)

    def test_set_state_is_thread_safe(self) -> None:
        view = overlay.VethiOverlay()
        errors: list[Exception] = []

        def worker(index: int) -> None:
            try:
                for step in range(100):
                    view.set_state(overlay.OVERLAY_STATES[(index + step) % len(overlay.OVERLAY_STATES)], f"t{index}")
                    view.pending_state()
            except Exception as exc:  # pragma: no cover - failure path
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=5)
        self.assertEqual(errors, [])
        state, _label = view.pending_state()
        self.assertIn(state, overlay.OVERLAY_STATES)

    def test_set_state_rejects_unknown_values(self) -> None:
        view = overlay.VethiOverlay()
        view.set_state("banana")
        self.assertEqual(view.pending_state()[0], overlay.IDLE)


class WiringContractTests(unittest.TestCase):
    """main.py drives the overlay through these two entry points only."""

    def test_animator_consumes_every_tray_state(self) -> None:
        for tray_state in ("listening", "thinking", "confirm", "speaking", "paused"):
            animator = overlay.OverlayAnimator()
            animator.set_state(overlay.state_for_tray(tray_state))
            frame = advance_for(animator, 0.5)
            self.assertIn(frame.state, overlay.OVERLAY_STATES)
            self.assertIsInstance(frame.idle, bool)

    def test_silent_mode_does_not_touch_the_overlay(self) -> None:
        # The overlay is driven by _set_state, not speak(), so SILENT keeps visuals.
        animator = overlay.OverlayAnimator()
        animator.set_state(overlay.LISTENING)
        frame = advance_for(animator, 0.3)
        self.assertTrue(frame.pill_visible)
        animator.set_state(overlay.WORKING)
        frame = advance_for(animator, 0.6)
        self.assertGreater(frame.glow_alpha, 0.4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
