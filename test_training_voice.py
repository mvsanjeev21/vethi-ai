"""Tests for Pillar 2: multi-sample voice training and the speech dictionary.

All pure array/string logic in temp dirs: no microphone, no TTS, no network.

    python -m unittest test_training_voice -v
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import test_support  # noqa: F401  (headless stubs before the app imports)

import brain
import config
import enroll_voice
import main
import voice_engine


class EmbeddingTests(unittest.TestCase):
    def test_average_is_unit_length(self) -> None:
        vectors = [np.array([1.0, 0.0, 0.0]), np.array([1.0, 1.0, 0.0]), np.array([1.0, 0.0, 1.0])]
        centroid = voice_engine.average_embeddings(vectors)
        self.assertAlmostEqual(float(np.linalg.norm(centroid)), 1.0, places=5)

    def test_average_matches_manual_centroid(self) -> None:
        vectors = [np.array([3.0, 0.0]), np.array([0.0, 4.0])]
        centroid = voice_engine.average_embeddings(vectors)
        expected = np.array([1.0, 1.0]) / np.sqrt(2.0)
        np.testing.assert_allclose(centroid, expected, atol=1e-6)

    def test_scale_does_not_change_the_direction(self) -> None:
        small = voice_engine.average_embeddings([np.array([1.0, 2.0])])
        large = voice_engine.average_embeddings([np.array([100.0, 200.0])])
        np.testing.assert_allclose(small, large, atol=1e-6)

    def test_empty_and_mismatched_inputs_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            voice_engine.average_embeddings([])
        with self.assertRaises(ValueError):
            voice_engine.average_embeddings([np.array([1.0, 2.0]), np.array([1.0, 2.0, 3.0])])

    def test_merge_without_existing_profile_returns_the_new_one(self) -> None:
        new = np.array([0.0, 5.0])
        merged = voice_engine.merge_embeddings(None, new)
        np.testing.assert_allclose(merged, np.array([0.0, 1.0]), atol=1e-6)

    def test_merge_blends_towards_the_new_profile(self) -> None:
        old = np.array([1.0, 0.0])
        new = np.array([0.0, 1.0])
        half = voice_engine.merge_embeddings(old, new, weight=0.5)
        np.testing.assert_allclose(half, np.array([1.0, 1.0]) / np.sqrt(2.0), atol=1e-6)
        mostly_new = voice_engine.merge_embeddings(old, new, weight=0.9)
        self.assertGreater(float(mostly_new[1]), float(mostly_new[0]))

    def test_merge_rejects_a_dimension_mismatch(self) -> None:
        with self.assertRaises(ValueError):
            voice_engine.merge_embeddings(np.array([1.0, 0.0]), np.array([1.0, 0.0, 0.0]))


class ProfileFileTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)

    def test_backup_creates_dot_bak(self) -> None:
        profile = self.dir / "owner_voice.npy"
        np.save(profile, np.array([0.1, 0.2, 0.3]))
        backup = voice_engine.backup_voice_profile(profile)
        self.assertIsNotNone(backup)
        self.assertEqual(backup.name, "owner_voice.npy.bak")
        self.assertTrue(backup.exists())
        np.testing.assert_allclose(np.load(backup), np.array([0.1, 0.2, 0.3]))

    def test_backup_is_none_when_no_profile_exists(self) -> None:
        self.assertIsNone(voice_engine.backup_voice_profile(self.dir / "missing.npy"))

    def test_meta_round_trip(self) -> None:
        meta_path = self.dir / "owner_voice_meta.json"
        voice_engine.write_voice_meta(6, 0.81, path=meta_path)
        meta = voice_engine.read_voice_meta(meta_path)
        self.assertEqual(meta["sample_count"], 6)
        self.assertEqual(meta["recommended_threshold"], 0.81)

    def test_missing_meta_is_empty_not_an_error(self) -> None:
        self.assertEqual(voice_engine.read_voice_meta(self.dir / "nope.json"), {})

    def test_loader_still_works_without_meta(self) -> None:
        profile = self.dir / "owner_voice.npy"
        np.save(profile, np.array([1.0, 0.0]))
        loaded = voice_engine.load_voice_profile(profile)
        self.assertIsNotNone(loaded)
        np.testing.assert_allclose(loaded, np.array([1.0, 0.0]))

    def test_recommend_threshold_tracks_the_weakest_sample(self) -> None:
        self.assertAlmostEqual(voice_engine.recommend_threshold([0.95, 0.90, 0.88]), 0.83, places=3)
        self.assertGreaterEqual(voice_engine.recommend_threshold([0.20]), 0.55)
        self.assertLessEqual(voice_engine.recommend_threshold([1.0]), 0.92)
        self.assertEqual(
            voice_engine.recommend_threshold([]), float(config.VOICE_SIMILARITY_THRESHOLD)
        )


class SpeechDictionaryTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dict_path = Path(self._tmp.name) / "speech_corrections.json"
        patcher = unittest.mock.patch.object(config, "SPEECH_CORRECTIONS_FILE", self.dict_path)
        patcher.start()
        self.addCleanup(patcher.stop)
        config._CORRECTIONS_CACHE["mtime"] = None
        config._CORRECTIONS_CACHE["rules"] = []

    def test_missing_dictionary_is_empty(self) -> None:
        self.assertEqual(config.load_speech_corrections(), [])

    def test_save_then_load_is_a_whole_phrase_rule(self) -> None:
        config.save_speech_correction("replay mode", "reply mode")
        rules = config.load_speech_corrections()
        self.assertEqual(len(rules), 1)
        self.assertEqual(rules[0][1], "reply mode")
        self.assertIn("\\b", rules[0][0])

    def test_hot_reload_picks_up_a_new_rule_without_restart(self) -> None:
        config.save_speech_correction("replay mode", "reply mode")
        self.assertEqual(brain._correct_text("replay mode please"), "reply mode please")
        config.save_speech_correction("huminoid", "humanoid")
        self.assertEqual(brain._correct_text("open huminoid"), "open humanoid")

    def test_saving_the_same_phrase_replaces_it(self) -> None:
        config.save_speech_correction("g mail", "gmail")
        config.save_speech_correction("g mail", "google mail")
        payload = json.loads(self.dict_path.read_text(encoding="utf-8"))
        self.assertEqual(len(payload["corrections"]), 1)
        self.assertEqual(payload["corrections"][0]["intended"], "google mail")

    def test_top_is_never_rewritten_implicitly(self) -> None:
        config.save_speech_correction("replay mode", "reply mode")
        self.assertEqual(brain._correct_text("the top of the page"), "the top of the page")
        self.assertEqual(brain._correct_text("stopwatch"), "stopwatch")

    def test_an_explicit_word_rule_still_respects_word_boundaries(self) -> None:
        config.save_speech_correction("top", "stop")
        self.assertEqual(brain._correct_text("top"), "stop")
        self.assertEqual(brain._correct_text("topic"), "topic")
        self.assertEqual(brain._correct_text("laptop"), "laptop")

    def test_broken_json_does_not_crash(self) -> None:
        self.dict_path.write_text("{not json", encoding="utf-8")
        self.assertEqual(config.load_speech_corrections(), [])

    def test_empty_correction_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            config.save_speech_correction("", "x")
        with self.assertRaises(ValueError):
            config.save_speech_correction("x", "  ")

    def test_example_dictionary_is_valid(self) -> None:
        payload = json.loads(config.SPEECH_CORRECTIONS_EXAMPLE.read_text(encoding="utf-8"))
        self.assertIsInstance(payload["corrections"], list)
        self.assertTrue(all("misheard" in item and "intended" in item for item in payload["corrections"]))


class SpeechFixPhraseTests(unittest.TestCase):
    def test_when_i_say_x_i_mean_y(self) -> None:
        result = brain.try_local_shortcut("when I say replay mode I mean reply mode")
        self.assertEqual(result["intent"], "speech_fix")
        self.assertEqual(result["target"], "replay mode")
        self.assertEqual(result["message"], "reply mode")

    def test_speech_fix_to_phrasing(self) -> None:
        result = brain.try_local_shortcut("speech fix g mail to gmail")
        self.assertEqual(result["intent"], "speech_fix")
        self.assertEqual(result["target"], "g mail")
        self.assertEqual(result["message"], "gmail")

    def test_routine_phrasing_still_wins_when_it_has_a_comma(self) -> None:
        result = brain.try_local_shortcut("when I say morning setup, open chrome and excel")
        self.assertEqual(result["intent"], "save_routine")


class SpeechFixHandlerTests(unittest.TestCase):
    """The "when I say X I mean Y" intent must write the dictionary end to end."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dict_path = Path(self._tmp.name) / "speech_corrections.json"
        patcher = unittest.mock.patch.object(config, "SPEECH_CORRECTIONS_FILE", self.dict_path)
        patcher.start()
        self.addCleanup(patcher.stop)
        config._CORRECTIONS_CACHE["mtime"] = None

    def run_intent(self, intent: dict) -> str:
        with unittest.mock.patch.object(main, "_refresh_stt_terms", lambda _memory: None):
            return main.VethiAssistant._handle_learning_intent(None, intent, None)

    def test_handler_saves_and_applies_the_correction(self) -> None:
        intent = brain.try_local_shortcut("when I say g mail I mean gmail")
        reply = self.run_intent(intent)
        self.assertIn("gmail", reply)
        self.assertEqual(brain._correct_text("open g mail"), "open gmail")

    def test_handler_rejects_an_empty_correction(self) -> None:
        reply = self.run_intent({"intent": "speech_fix", "target": "", "message": "gmail"})
        self.assertIn("need", reply.lower())

    def test_teaching_phrase_is_not_rewritten_by_the_dictionary(self) -> None:
        config.save_speech_correction("replay mode", "reply mode")
        intent = brain.try_local_shortcut("when I say replay mode I mean reply mode")
        self.assertEqual(intent["intent"], "speech_fix")
        self.assertEqual(intent["target"], "replay mode")


class SttPromptTests(unittest.TestCase):
    def test_default_prompt_is_inside_the_budget(self) -> None:
        prompt = config.build_stt_prompt()
        self.assertLessEqual(config.estimate_tokens(prompt), config.STT_PROMPT_TOKEN_BUDGET)

    def test_routine_names_are_added(self) -> None:
        prompt = config.build_stt_prompt(["morning setup"])
        self.assertIn("morning setup", prompt)

    def test_duplicates_are_not_repeated(self) -> None:
        prompt = config.build_stt_prompt(["morning setup", "Morning Setup"])
        self.assertEqual(prompt.lower().count("morning setup"), 1)

    def test_a_long_routine_list_stays_under_the_limit(self) -> None:
        prompt = config.build_stt_prompt([f"custom routine number {index}" for index in range(200)])
        self.assertLessEqual(config.estimate_tokens(prompt), config.STT_PROMPT_TOKEN_BUDGET)
        self.assertLess(config.estimate_tokens(prompt), 224)

    def test_explicit_budget_is_respected(self) -> None:
        prompt = config.build_stt_prompt(["alpha", "bravo"], budget=60)
        self.assertLessEqual(config.estimate_tokens(prompt), 60)

    def test_dynamic_terms_include_dictionary_replacements(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "speech_corrections.json"
            config.save_speech_correction("huminoid", "humanoid", path=path)
            with unittest.mock.patch.object(config, "SPEECH_CORRECTIONS_FILE", path):
                config._CORRECTIONS_CACHE["mtime"] = None
                voice_engine.set_dynamic_stt_terms(["morning setup"])
                terms = voice_engine.dynamic_stt_terms()
        self.assertIn("morning setup", terms)
        self.assertIn("humanoid", terms)
        voice_engine.set_dynamic_stt_terms([])


class EnrollmentScriptTests(unittest.TestCase):
    def test_phrases_are_varied_and_short(self) -> None:
        self.assertGreaterEqual(len(enroll_voice.ENROLLMENT_PHRASES), 5)
        for phrase in enroll_voice.ENROLLMENT_PHRASES:
            with self.subTest(phrase=phrase):
                self.assertTrue(phrase.lower().startswith("hey vethi"))
                self.assertLessEqual(len(phrase.split()), 6)

    def test_noise_baseline_window_is_about_two_seconds(self) -> None:
        self.assertGreaterEqual(enroll_voice.NOISE_BASELINE_SECONDS, 2.0)

    def test_append_mode_keeps_the_old_direction(self) -> None:
        old = np.array([1.0, 0.0])
        fresh = np.array([0.9, 0.1])
        merged = voice_engine.merge_embeddings(old, fresh, weight=0.5)
        self.assertGreater(float(merged[0]), 0.9)


import unittest.mock  # noqa: E402  (used by the dictionary fixtures above)


if __name__ == "__main__":
    unittest.main(verbosity=2)
