"""Tests for STT phrase corrections, punctuation handling and short commands.

Everything here is pure string/array logic: no microphone, no network, no
Windows. The cases come from real Whisper mishears seen in live logs.

    python -m unittest test_phrases -v
"""

from __future__ import annotations

import unittest

import test_support  # noqa: F401  (headless stubs before the app imports)

import brain
import config
import main
import voice_engine


class CorrectionTests(unittest.TestCase):
    def test_replay_mode_becomes_reply_mode(self) -> None:
        self.assertEqual(brain._correct_text("replay mode"), "reply mode")
        self.assertEqual(brain._correct_text("Replay Mode"), "reply mode")

    def test_no_need_reason_becomes_no_need_response(self) -> None:
        self.assertEqual(brain._correct_text("no need reason"), "no need response")

    def test_silence_mode_becomes_silent_mode(self) -> None:
        self.assertEqual(brain._correct_text("silence mode"), "silent mode")

    def test_humanoid_split_is_joined(self) -> None:
        self.assertEqual(brain._correct_text("open human oid"), "open humanoid")

    def test_ambiguous_words_are_not_remapped(self) -> None:
        # "top" must never be rewritten globally, and neither must other words.
        for text in ("top", "stop", "stop the music", "replay the video"):
            self.assertEqual(brain._correct_text(text), text)

    def test_corrections_survive_local_shortcut_matching(self) -> None:
        self.assertEqual(brain.try_local_shortcut("replay mode"), None)
        self.assertEqual(brain.try_local_shortcut("no need reason"), None)


class PunctuationTests(unittest.TestCase):
    def test_strip_punctuation_helper(self) -> None:
        self.assertEqual(brain._strip_punctuation("Close, Humanoid."), "close humanoid")
        self.assertEqual(brain._strip_punctuation("  Open   Humanoid!  "), "open humanoid")
        self.assertEqual(brain._strip_punctuation("Stop?"), "stop")

    def test_local_shortcut_ignores_spoken_punctuation(self) -> None:
        cases = {
            "Close, Humanoid.": "close_humanoid",
            "close humanoid.": "close_humanoid",
            "Open humanoid.": "open_humanoid",
            "Stop.": "stop_exit",
            "stop!": "stop_exit",
        }
        for phrase, intent in cases.items():
            with self.subTest(phrase=phrase):
                result = brain.try_local_shortcut(phrase)
                self.assertIsNotNone(result, phrase)
                self.assertEqual(result["intent"], intent)

    def test_main_normalises_punctuation(self) -> None:
        self.assertEqual(main._normalize_phrase("Close, Humanoid."), "close humanoid")
        self.assertEqual(main._normalize_phrase("Vethi: stop."), "vethi stop")

    def test_clean_remainder(self) -> None:
        self.assertEqual(voice_engine.clean_remainder(" , stop. "), "stop")
        self.assertEqual(voice_engine.clean_remainder("close, humanoid."), "close humanoid")
        self.assertEqual(voice_engine.clean_remainder(""), "")


class WakeWordPunctuationTests(unittest.TestCase):
    def test_remainder_has_no_punctuation(self) -> None:
        self.assertEqual(voice_engine.matches_wake_word("Hey Vethi, stop."), (True, "stop"))
        self.assertEqual(voice_engine.matches_wake_word("Vethi, close humanoid."), (True, "close humanoid"))
        self.assertEqual(voice_engine.matches_wake_word("Hey Vethi, silent mode."), (True, "silent mode"))

    def test_wake_word_alone(self) -> None:
        self.assertEqual(voice_engine.matches_wake_word("Vethi."), (True, ""))
        self.assertEqual(voice_engine.matches_wake_word("Hey Vethi!"), (True, ""))

    def test_no_wake_word(self) -> None:
        self.assertEqual(voice_engine.matches_wake_word("Close, Humanoid."), (False, ""))
        self.assertEqual(voice_engine.matches_wake_word(""), (False, ""))

    def test_fuzzy_wake_word_still_cleans_punctuation(self) -> None:
        matched, remainder = voice_engine.matches_wake_word("Vedy, stop.")
        self.assertTrue(matched)
        self.assertEqual(remainder, "stop")


class ShortCommandAudioTests(unittest.TestCase):
    def test_short_word_is_accepted(self) -> None:
        sample_rate = config.SAMPLE_RATE
        short_word = [0.0] * int(0.15 * sample_rate)  # roughly "stop"
        self.assertTrue(voice_engine.meets_minimum_duration(short_word, sample_rate))

    def test_noise_is_still_rejected(self) -> None:
        sample_rate = config.SAMPLE_RATE
        self.assertFalse(voice_engine.meets_minimum_duration([0.0] * int(0.05 * sample_rate), sample_rate))
        self.assertFalse(voice_engine.meets_minimum_duration([]))

    def test_none_is_rejected(self) -> None:
        self.assertFalse(voice_engine.meets_minimum_duration(None))

    def test_explicit_minimum(self) -> None:
        self.assertTrue(voice_engine.meets_minimum_duration([0.0] * 1600, 16000, minimum=0.05))
        self.assertFalse(voice_engine.meets_minimum_duration([0.0] * 1600, 16000, minimum=0.5))

    def test_floor_is_below_the_trigger_window(self) -> None:
        self.assertLess(config.MIN_AUDIO_SECONDS, config.MIN_SPEECH_SECONDS)
        self.assertGreater(config.PREROLL_SECONDS, 0.0)


class ModeCommandTests(unittest.TestCase):
    def test_bare_silent_mode(self) -> None:
        controller = brain.ResponseModeController()
        mode, _ = controller.parse("silent mode")
        self.assertEqual(mode, brain.ResponseMode.SILENT)
        self.assertTrue(controller.cue_only("silent mode"))

    def test_bare_reply_mode(self) -> None:
        controller = brain.ResponseModeController()
        mode, _ = controller.parse("reply mode")
        self.assertEqual(mode, brain.ResponseMode.REPLY)
        self.assertTrue(controller.cue_only("reply mode"))

    def test_turning_silent_mode_off_is_not_sticky_silent(self) -> None:
        controller = brain.ResponseModeController()
        mode, cleaned = controller.parse("turn silent mode off")
        self.assertEqual(mode, brain.ResponseMode.REPLY)
        self.assertTrue(controller.cue_only("turn silent mode off"))
        self.assertEqual(cleaned, "turn silent mode off")

    def test_corrected_mishears_route_to_the_right_mode(self) -> None:
        controller = brain.ResponseModeController()
        mode, _ = controller.parse(brain._correct_text("no need reason"))
        self.assertEqual(mode, brain.ResponseMode.SILENT)

        controller = brain.ResponseModeController()
        mode, _ = controller.parse(brain._correct_text("replay mode"))
        self.assertEqual(mode, brain.ResponseMode.REPLY)


class SttPromptTests(unittest.TestCase):
    def test_prompt_lists_the_short_commands(self) -> None:
        prompt = config.STT_PROMPT.lower()
        for phrase in (
            "stop",
            "sleep",
            "reply mode",
            "silent mode",
            "no need response",
            "open humanoid",
            "close humanoid",
        ):
            with self.subTest(phrase=phrase):
                self.assertIn(phrase, prompt)

    def test_prompt_still_lists_apps(self) -> None:
        prompt = config.STT_PROMPT.lower()
        for app in ("whatsapp", "youtube", "gmail", "vethi"):
            with self.subTest(app=app):
                self.assertIn(app, prompt)


class SpeechGateTests(unittest.TestCase):
    """A single click must not become a paid Whisper call."""

    def test_one_frame_is_rejected(self) -> None:
        self.assertFalse(voice_engine.has_enough_speech(1, config.SAMPLE_RATE))

    def test_one_long_frame_is_still_rejected(self) -> None:
        self.assertFalse(voice_engine.has_enough_speech(1, int(0.5 * config.SAMPLE_RATE)))

    def test_two_tiny_frames_are_rejected(self) -> None:
        self.assertFalse(voice_engine.has_enough_speech(2, int(0.02 * config.SAMPLE_RATE)))

    def test_a_spoken_word_passes(self) -> None:
        self.assertTrue(voice_engine.has_enough_speech(3, int(0.2 * config.SAMPLE_RATE)))

    def test_stop_still_clears_both_gates(self) -> None:
        stop = [0.0] * int(0.15 * config.SAMPLE_RATE)  # roughly "stop"
        self.assertTrue(voice_engine.meets_minimum_duration(stop, config.SAMPLE_RATE))
        self.assertTrue(voice_engine.has_enough_speech(3, len(stop)))

    def test_thresholds_are_smaller_than_a_short_command(self) -> None:
        self.assertLessEqual(config.MIN_SPEECH_FRAMES, 3)
        self.assertLess(config.MIN_ACTIVE_SPEECH_SECONDS, config.MIN_AUDIO_SECONDS)

    def test_explicit_sample_rate(self) -> None:
        self.assertTrue(voice_engine.has_enough_speech(2, 1600, sr=16000))  # 0.1 s
        self.assertFalse(voice_engine.has_enough_speech(2, 800, sr=16000))  # 0.05 s


if __name__ == "__main__":
    unittest.main(verbosity=2)
