"""Tests for Pillar 4: the offline "Hey Vethi" wake word engine.

No onnxruntime, no models and no microphone: the three ONNX sessions are faked
with numpy so the real threshold/cooldown pipeline is exercised offline.

    python -m unittest test_wake_word -v
"""

from __future__ import annotations

import tempfile
import threading
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import test_support  # noqa: F401  (headless stubs before the app imports)

import config
import main
import wake_word_engine


class FakeSession:
    """Minimal InferenceSession stand-in: run(feeds) -> [array]."""

    def __init__(self, function, input_name: str = "input") -> None:
        self._function = function
        self._input_name = input_name
        self.calls = 0

    def get_inputs(self):
        return [types.SimpleNamespace(name=self._input_name, shape=[1, "N"])]

    def run(self, _outputs, feeds):
        self.calls += 1
        return [self._function(feeds[self._input_name])]


def make_sessions(score: float):
    """Fake mel -> embedding -> wake pipeline that always scores `score`."""

    def mel(audio):
        # Pretend the buffer already holds a full 0.76 s mel window.
        frames = max(wake_word_engine.MEL_WINDOW, int(np.asarray(audio).shape[-1] // 160))
        return np.zeros((1, 1, frames, wake_word_engine.MEL_BINS), dtype=np.float32)

    def embed(window):
        window = np.asarray(window, dtype=np.float32)
        return np.full((1, 1, 1, wake_word_engine.EMBEDDING_SIZE), float(window.mean()), dtype=np.float32)

    def wake(window):
        return np.array([[score]], dtype=np.float32)

    return (
        FakeSession(mel, "mel_in"),
        FakeSession(embed, "embed_in"),
        FakeSession(wake, "wake_in"),
    )


def feed_chunks(engine: wake_word_engine.WakeWordEngine, count: int, value: float = 0.1) -> list[bool]:
    results = []
    for _ in range(count):
        results.append(engine.process(np.full(wake_word_engine.CHUNK_SAMPLES, value, dtype=np.float32)))
    return results


class FallbackTests(unittest.TestCase):
    def test_disabled_by_default(self) -> None:
        engine = wake_word_engine.create_engine()
        self.assertFalse(engine.available)
        self.assertFalse(engine.process(np.zeros(wake_word_engine.CHUNK_SAMPLES)))
        self.assertEqual(engine.last_score, 0.0)

    def test_missing_models_report_unavailable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(config, "USE_LOCAL_WAKEWORD", True), \
                    patch.object(config, "WAKEWORD_MODEL_DIR", Path(tmp)), \
                    patch.object(config, "WAKEWORD_MODEL_PATH", Path(tmp) / "hey_vethi.onnx"):
                engine = wake_word_engine.create_engine()
        self.assertFalse(engine.available)

    def test_missing_onnxruntime_reports_unavailable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = Path(tmp)
            for name in ("melspectrogram.onnx", "embedding_model.onnx", "hey_vethi.onnx"):
                (model_dir / name).write_bytes(b"not really a model")
            with patch.object(config, "USE_LOCAL_WAKEWORD", True), \
                    patch.object(config, "WAKEWORD_MODEL_DIR", model_dir), \
                    patch.object(config, "WAKEWORD_MODEL_PATH", model_dir / "hey_vethi.onnx"), \
                    patch.object(wake_word_engine, "_ort", None):
                engine = wake_word_engine.create_engine()
        self.assertFalse(engine.available)

    def test_listen_returns_false_without_a_model(self) -> None:
        engine = wake_word_engine.create_engine()
        self.assertFalse(wake_word_engine.listen_for_wake_word(engine))


class ThresholdTests(unittest.TestCase):
    def test_below_threshold_never_fires(self) -> None:
        engine = wake_word_engine.WakeWordEngine(sessions=make_sessions(0.20), threshold=0.5, cooldown=0.0)
        self.assertTrue(engine.available)
        self.assertEqual(set(feed_chunks(engine, 30)), {False})
        self.assertAlmostEqual(engine.last_score, 0.20, places=5)

    def test_above_threshold_fires_once_the_window_is_full(self) -> None:
        engine = wake_word_engine.WakeWordEngine(sessions=make_sessions(0.90), threshold=0.5, cooldown=0.0)
        results = feed_chunks(engine, wake_word_engine.EMBEDDING_WINDOW + 2)
        self.assertIn(True, results)
        first = results.index(True)
        self.assertGreaterEqual(first + 1, wake_word_engine.EMBEDDING_WINDOW - 1)

    def test_threshold_is_inclusive(self) -> None:
        engine = wake_word_engine.WakeWordEngine(sessions=make_sessions(0.50), threshold=0.50, cooldown=0.0)
        self.assertIn(True, feed_chunks(engine, wake_word_engine.EMBEDDING_WINDOW + 2))

    def test_score_is_zero_until_the_window_fills(self) -> None:
        engine = wake_word_engine.WakeWordEngine(sessions=make_sessions(0.99), threshold=0.5, cooldown=0.0)
        self.assertEqual(engine.score(), 0.0)
        feed_chunks(engine, 3)
        self.assertEqual(engine.score(), 0.0)


class CooldownTests(unittest.TestCase):
    def test_one_utterance_triggers_once(self) -> None:
        engine = wake_word_engine.WakeWordEngine(sessions=make_sessions(0.95), threshold=0.5, cooldown=1.5)
        results = feed_chunks(engine, wake_word_engine.EMBEDDING_WINDOW * 3)
        self.assertEqual(results.count(True), 1)

    def test_trigger_resets_the_stream(self) -> None:
        engine = wake_word_engine.WakeWordEngine(sessions=make_sessions(0.95), threshold=0.5, cooldown=1.5)
        results = feed_chunks(engine, wake_word_engine.EMBEDDING_WINDOW)
        self.assertTrue(results[-1])  # the window filled and fired on the last chunk
        self.assertEqual(len(engine._embeddings), 0)
        self.assertEqual(engine._audio.size, 0)

    def test_zero_cooldown_can_fire_repeatedly(self) -> None:
        engine = wake_word_engine.WakeWordEngine(sessions=make_sessions(0.95), threshold=0.5, cooldown=0.0)
        results = feed_chunks(engine, wake_word_engine.EMBEDDING_WINDOW * 3)
        self.assertGreater(results.count(True), 1)

    def test_clock_controls_the_cooldown(self) -> None:
        engine = wake_word_engine.WakeWordEngine(sessions=make_sessions(0.95), threshold=0.5, cooldown=1.5)
        now = {"value": 100.0}
        with patch.object(wake_word_engine.time, "monotonic", lambda: now["value"]):
            feed_chunks(engine, wake_word_engine.EMBEDDING_WINDOW + 2)
            now["value"] += 0.5
            early = feed_chunks(engine, wake_word_engine.EMBEDDING_WINDOW + 2)
            now["value"] += 2.0
            late = feed_chunks(engine, wake_word_engine.EMBEDDING_WINDOW + 2)
        self.assertNotIn(True, early)
        self.assertIn(True, late)


class PipelineTests(unittest.TestCase):
    def test_input_names_are_read_from_the_sessions(self) -> None:
        engine = wake_word_engine.WakeWordEngine(sessions=make_sessions(0.9))
        self.assertEqual(engine._mel_input, "mel_in")
        self.assertEqual(engine._embed_input, "embed_in")
        self.assertEqual(engine._wake_input, "wake_in")

    def test_one_embedding_per_chunk(self) -> None:
        engine = wake_word_engine.WakeWordEngine(sessions=make_sessions(0.1), threshold=0.5)
        engine.process(np.zeros(wake_word_engine.CHUNK_SAMPLES))
        self.assertEqual(len(engine._embeddings), 1)

    def test_audio_buffer_is_capped(self) -> None:
        engine = wake_word_engine.WakeWordEngine(sessions=make_sessions(0.1), threshold=0.5)
        for _ in range(60):
            engine.process(np.zeros(wake_word_engine.CHUNK_SAMPLES))
        self.assertLessEqual(engine._audio.size, wake_word_engine.AUDIO_WINDOW_SAMPLES)

    def test_no_embedding_before_the_mel_window_is_buffered(self) -> None:
        def short_mel(audio):
            frames = max(1, int(np.asarray(audio).shape[-1] // 160))
            return np.zeros((1, 1, frames, wake_word_engine.MEL_BINS), dtype=np.float32)

        sessions = (FakeSession(short_mel, "mel_in"), *make_sessions(0.9)[1:])
        engine = wake_word_engine.WakeWordEngine(sessions=sessions, threshold=0.5, cooldown=0.0)
        engine.process(np.zeros(wake_word_engine.CHUNK_SAMPLES))
        self.assertEqual(len(engine._embeddings), 0)
        self.assertEqual(engine.last_score, 0.0)

    def test_chunk_size_matches_the_openwakeword_frame(self) -> None:
        self.assertEqual(wake_word_engine.CHUNK_SAMPLES, 1280)
        self.assertEqual(wake_word_engine.CHUNK_SAMPLES / config.SAMPLE_RATE, 0.08)


class ConfigTests(unittest.TestCase):
    def test_defaults(self) -> None:
        self.assertEqual(config.WAKEWORD_THRESHOLD, 0.50)
        self.assertEqual(config.WAKEWORD_COOLDOWN_SECONDS, 1.5)
        self.assertFalse(config.USE_LOCAL_WAKEWORD)
        self.assertEqual(config.WAKEWORD_MODEL_PATH.name, "hey_vethi.onnx")

    def test_model_path_is_anchored_to_the_project(self) -> None:
        self.assertTrue(config.WAKEWORD_MODEL_PATH.is_absolute())
        self.assertEqual(config.WAKEWORD_MODEL_PATH.parent, config.BASE_DIR / "models")


class MainRoutingTests(unittest.TestCase):
    """main.py must capture the command directly once the wake word fires."""

    def make_assistant(self):
        assistant = main.VethiAssistant.__new__(main.VethiAssistant)
        assistant._wake_engine = wake_word_engine.WakeWordEngine(sessions=make_sessions(0.9))
        assistant.stop_event = threading.Event()
        return assistant

    def test_engine_is_built_and_reported(self) -> None:
        assistant = main.VethiAssistant.__new__(main.VethiAssistant)
        assistant._wake_engine = None
        with patch.object(wake_word_engine, "create_engine", lambda **_: wake_word_engine.WakeWordEngine(sessions=make_sessions(0.9))):
            engine = assistant._load_wake_engine()
        self.assertTrue(engine.available)
        self.assertIs(assistant._wake_engine, engine)

    def test_broken_engine_does_not_break_startup(self) -> None:
        assistant = main.VethiAssistant.__new__(main.VethiAssistant)
        assistant._wake_engine = None

        def explode(**_kwargs):
            raise RuntimeError("no runtime")

        with patch.object(wake_word_engine, "create_engine", explode):
            self.assertIsNone(assistant._load_wake_engine())

    def test_local_wake_flag_is_false_without_an_engine(self) -> None:
        assistant = main.VethiAssistant.__new__(main.VethiAssistant)
        assistant._wake_engine = None
        self.assertFalse(bool(assistant._wake_engine is not None and assistant._wake_engine.available))

    def test_wake_word_strips_the_spoken_name(self) -> None:
        self.assertEqual(main._strip_wake_words("Hey Vethi open notepad"), "open notepad")
        self.assertEqual(main._strip_wake_words("open notepad"), "open notepad")


if __name__ == "__main__":
    unittest.main(verbosity=2)
