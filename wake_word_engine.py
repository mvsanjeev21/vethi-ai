"""Offline "Hey Vethi" wake word with onnxruntime and the openWakeWord models.

Three ONNX models run in sequence, exactly like openWakeWord:

    melspectrogram.onnx   audio (16 kHz mono float32)  -> mel frames [T, 32]
    embedding_model.onnx  76 mel frames                -> one 96-float embedding
    hey_vethi.onnx        16 embeddings                -> wake word score

The engine is optional: without onnxruntime, without the models, or with
USE_LOCAL_WAKEWORD=false it reports available == False and main.py keeps using
the Groq Whisper text check. Nothing here imports onnxruntime at module load, so
the offline tests run on any machine.

Training the model is free: see training/README_WAKEWORD.md.
"""

from __future__ import annotations

import collections
import time
from pathlib import Path
from typing import Any

import numpy as np

import config

logger = config.setup_logging()

try:  # optional dependency, installed from requirements-wakeword.txt
    import onnxruntime as _ort
except Exception:  # pragma: no cover - depends on the machine
    _ort = None

CHUNK_SAMPLES = 1280          # 80 ms at 16 kHz, the openWakeWord frame size
MEL_WINDOW = 76               # mel frames per embedding
MEL_BINS = 32
EMBEDDING_WINDOW = 16         # embeddings per wake word prediction
EMBEDDING_SIZE = 96
AUDIO_WINDOW_SAMPLES = 16000 * 2  # keep two seconds of audio for the mel model

MEL_MODEL_NAME = "melspectrogram.onnx"
EMBEDDING_MODEL_NAME = "embedding_model.onnx"


def _session_input_name(session: Any, fallback: str) -> str:
    """Read the first input name so the models can be re-exported freely."""
    try:
        inputs = session.get_inputs()
        if inputs:
            return str(inputs[0].name)
    except Exception:  # pragma: no cover - defensive
        pass
    return fallback


class WakeWordEngine:
    """Sliding-window openWakeWord pipeline behind a tiny, mockable interface."""

    def __init__(
        self,
        model_dir: Path | str | None = None,
        model_path: Path | str | None = None,
        threshold: float | None = None,
        cooldown: float | None = None,
        sessions: tuple[Any, Any, Any] | None = None,
    ) -> None:
        self.model_dir = Path(model_dir or getattr(config, "WAKEWORD_MODEL_DIR", Path("models")))
        self.model_path = Path(model_path or getattr(config, "WAKEWORD_MODEL_PATH", self.model_dir / "hey_vethi.onnx"))
        self.threshold = float(
            threshold if threshold is not None else getattr(config, "WAKEWORD_THRESHOLD", 0.50)
        )
        self.cooldown = float(
            cooldown if cooldown is not None else getattr(config, "WAKEWORD_COOLDOWN_SECONDS", 1.5)
        )
        self.available = False
        self.last_score = 0.0
        self._mel = None
        self._embed = None
        self._wake = None
        self._mel_input = "input"
        self._embed_input = "input"
        self._wake_input = "input"
        self._audio = np.zeros(0, dtype=np.float32)
        self._embeddings: collections.deque[np.ndarray] = collections.deque(maxlen=EMBEDDING_WINDOW)
        self._last_trigger = 0.0
        if sessions is not None:
            self._install_sessions(*sessions)
        else:
            self._load()

    # -- loading ------------------------------------------------------------
    def _load(self) -> None:
        if not bool(getattr(config, "USE_LOCAL_WAKEWORD", False)):
            logger.info("Local wake word disabled (USE_LOCAL_WAKEWORD=false); using Whisper text matching.")
            return
        if _ort is None:
            logger.info("Local wake word unavailable (onnxruntime not installed); using Whisper text matching.")
            return
        mel_path = self.model_dir / MEL_MODEL_NAME
        embed_path = self.model_dir / EMBEDDING_MODEL_NAME
        missing = [path.name for path in (mel_path, embed_path, self.model_path) if not path.exists()]
        if missing:
            logger.info(
                "Local wake word unavailable (missing %s); using Whisper text matching.", ", ".join(missing)
            )
            return
        try:
            providers = ["CPUExecutionProvider"]
            mel = _ort.InferenceSession(str(mel_path), providers=providers)
            embed = _ort.InferenceSession(str(embed_path), providers=providers)
            wake = _ort.InferenceSession(str(self.model_path), providers=providers)
        except Exception as exc:
            logger.info("Local wake word unavailable (%s); using Whisper text matching.", exc)
            return
        self._install_sessions(mel, embed, wake)

    def _install_sessions(self, mel: Any, embed: Any, wake: Any) -> None:
        self._mel, self._embed, self._wake = mel, embed, wake
        self._mel_input = _session_input_name(mel, "input")
        self._embed_input = _session_input_name(embed, "input")
        self._wake_input = _session_input_name(wake, "input")
        self.available = True
        logger.info(
            "Local wake word enabled: %s (threshold %.2f, cooldown %.1fs).",
            self.model_path.name,
            self.threshold,
            self.cooldown,
        )

    # -- streaming ----------------------------------------------------------
    def reset_stream(self) -> None:
        """Drop buffered audio so the next utterance starts clean."""
        self._audio = np.zeros(0, dtype=np.float32)
        self._embeddings.clear()

    def _advance_embeddings(self) -> None:
        """Turn the newest mel window into one embedding."""
        if self._mel is None or self._embed is None:
            return
        mel = np.asarray(
            self._mel.run(None, {self._mel_input: self._audio.reshape(1, -1).astype(np.float32)})[0],
            dtype=np.float32,
        )
        mel = mel.reshape(-1, mel.shape[-1])
        if mel.shape[0] < MEL_WINDOW or mel.shape[-1] < MEL_BINS:
            return
        window = mel[-MEL_WINDOW:, :MEL_BINS].reshape(1, MEL_WINDOW, MEL_BINS, 1)
        embedding = np.asarray(
            self._embed.run(None, {self._embed_input: window.astype(np.float32)})[0],
            dtype=np.float32,
        ).ravel()
        if embedding.size >= EMBEDDING_SIZE:
            self._embeddings.append(embedding[:EMBEDDING_SIZE])

    def score(self) -> float:
        """Wake word probability for the current embedding window."""
        if self._wake is None or len(self._embeddings) < EMBEDDING_WINDOW:
            return 0.0
        window = np.stack(list(self._embeddings)).reshape(1, EMBEDDING_WINDOW, EMBEDDING_SIZE)
        output = np.asarray(
            self._wake.run(None, {self._wake_input: window.astype(np.float32)})[0],
            dtype=np.float32,
        )
        return float(output.ravel()[0]) if output.size else 0.0

    def process(self, chunk: Any) -> bool:
        """Feed 1280 samples; True exactly once per spoken wake word."""
        if not self.available:
            return False
        samples = np.asarray(chunk, dtype=np.float32).reshape(-1)
        if samples.size:
            self._audio = np.concatenate([self._audio, samples])[-AUDIO_WINDOW_SAMPLES:]
        self._advance_embeddings()
        self.last_score = self.score()
        if self.last_score < self.threshold:
            return False
        now = time.monotonic()
        if now - self._last_trigger < self.cooldown:
            return False
        self._last_trigger = now
        self.reset_stream()
        return True


def create_engine(**kwargs: Any) -> WakeWordEngine:
    """Build the engine once at startup; logs a single INFO line either way."""
    try:
        return WakeWordEngine(**kwargs)
    except Exception as exc:  # pragma: no cover - defensive
        logger.info("Local wake word unavailable (%s); using Whisper text matching.", exc)
        engine = WakeWordEngine.__new__(WakeWordEngine)
        engine.available = False
        engine.model_dir = Path(getattr(config, "WAKEWORD_MODEL_DIR", Path("models")))
        engine.model_path = Path(getattr(config, "WAKEWORD_MODEL_PATH", engine.model_dir / "hey_vethi.onnx"))
        engine.threshold = float(getattr(config, "WAKEWORD_THRESHOLD", 0.5))
        engine.cooldown = float(getattr(config, "WAKEWORD_COOLDOWN_SECONDS", 1.5))
        engine.last_score = 0.0
        engine._audio = np.zeros(0, dtype=np.float32)
        engine._embeddings = collections.deque(maxlen=EMBEDDING_WINDOW)
        engine._last_trigger = 0.0
        engine._mel = engine._embed = engine._wake = None
        return engine


def listen_for_wake_word(engine: WakeWordEngine, device: int | None = None, stop_event: Any = None) -> bool:
    """Block until the wake word fires. False when the engine cannot run."""
    if not getattr(engine, "available", False):
        return False
    import sounddevice as sd

    if device is None:
        device = getattr(config, "MIC_DEVICE_INDEX", None)
    fired = {"value": False}

    def callback(indata, _frames, _time_info, _status) -> None:
        if fired["value"]:
            return
        if engine.process(indata):
            fired["value"] = True

    engine.reset_stream()
    with sd.InputStream(
        device=device,
        channels=config.CHANNELS,
        samplerate=config.SAMPLE_RATE,
        blocksize=CHUNK_SAMPLES,
        callback=callback,
    ):
        while not fired["value"]:
            if stop_event is not None and stop_event.is_set():
                return False
            sd.sleep(50)
    return True
