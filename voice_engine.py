"""Fast voice capture, speaker auth, Groq Whisper STT, and cached Edge-TTS for Vedhi AI."""

from __future__ import annotations

import asyncio
import collections
import difflib
import hashlib
import io
import json
import os
import re
import shutil
import time
import uuid
import wave
from datetime import datetime, timezone
from pathlib import Path

import comtypes
import edge_tts
import numpy as np
import pygame
import pyttsx3
import sounddevice as sd
from groq import Groq
from scipy.fftpack import dct

import config

logger = config.setup_logging()

_GROQ_CLIENT: Groq | None = None
_DYNAMIC_STT_TERMS: list[str] = []
_MIXER_READY: bool = False


def _get_groq_client() -> Groq:
    global _GROQ_CLIENT
    if _GROQ_CLIENT is None:
        _GROQ_CLIENT = Groq(api_key=config.GROQ_API_KEY)
    return _GROQ_CLIENT


def _ensure_mixer() -> None:
    global _MIXER_READY
    if not _MIXER_READY or not pygame.mixer.get_init():
        pygame.mixer.init()
        _MIXER_READY = True


def list_input_devices() -> list[dict]:
    devices = []
    for i, dev in enumerate(sd.query_devices()):
        if dev["max_input_channels"] > 0:
            devices.append(
                {
                    "index": i,
                    "name": dev["name"],
                    "channels": dev["max_input_channels"],
                    "sample_rate": int(dev["default_samplerate"]),
                }
            )
    return devices


def record_utterance(
    max_seconds: float | None = None,
    device: int | None = None,
) -> np.ndarray | None:
    if device is None:
        device = getattr(config, "MIC_DEVICE_INDEX", None)
    limit_seconds = float(max_seconds if max_seconds is not None else config.MAX_COMMAND_SECONDS)
    audio_buffer: list[np.ndarray] = []
    preroll: collections.deque[np.ndarray] = collections.deque()
    preroll_samples = int(max(0.0, float(getattr(config, "PREROLL_SECONDS", 0.30))) * config.SAMPLE_RATE)
    preroll_total = 0
    triggered = False
    speech_started_at = 0.0
    last_speech_at = 0.0
    speech_frames = 0
    speech_samples = 0
    silence_limit = float(getattr(config, "SILENCE_ENDPOINT_SECONDS", 0.65))

    def callback(indata, frames, cb_time, status):
        nonlocal triggered, speech_started_at, last_speech_at, preroll_total
        nonlocal speech_frames, speech_samples
        now = time.monotonic()
        rms = float(np.sqrt(np.mean(indata ** 2)))
        if rms > config.RMS_SPEECH_THRESHOLD:
            speech_frames += 1
            speech_samples += int(frames)
            if not triggered:
                triggered = True
                speech_started_at = now
                # Keep the audio just before the trigger so a short word like
                # "stop" is not clipped at the start.
                audio_buffer.extend(preroll)
                preroll.clear()
                preroll_total = 0
            last_speech_at = now
        if triggered:
            audio_buffer.append(indata.copy())
        elif preroll_samples > 0:
            chunk = indata.copy()
            preroll.append(chunk)
            preroll_total += len(chunk)
            while preroll and preroll_total > preroll_samples:
                preroll_total -= len(preroll.popleft())

    start_at = time.monotonic()
    with sd.InputStream(
        device=device,
        channels=config.CHANNELS,
        samplerate=config.SAMPLE_RATE,
        callback=callback,
    ):
        while time.monotonic() - start_at < limit_seconds:
            sd.sleep(50)
            if triggered:
                now = time.monotonic()
                if (now - speech_started_at) >= config.MIN_SPEECH_SECONDS and (
                    now - last_speech_at
                ) >= silence_limit:
                    break

    if not triggered or not audio_buffer:
        return None
    if not has_enough_speech(speech_frames, speech_samples):
        logger.info(
            "Dropped a %d-frame, %.0fms blip: too short to be a command.",
            speech_frames,
            1000.0 * speech_samples / max(1, config.SAMPLE_RATE),
        )
        return None
    full_audio = np.concatenate(audio_buffer, axis=0).flatten()
    if not meets_minimum_duration(full_audio):
        logger.info(
            "Dropped %.2fs capture (below the %.2fs floor).",
            len(full_audio) / max(1, config.SAMPLE_RATE),
            float(getattr(config, "MIN_AUDIO_SECONDS", 0.12)),
        )
        return None
    return full_audio


def has_enough_speech(frames: int, samples: int, sr: int | None = None) -> bool:
    """True when a capture holds more than a single click or cough.

    A click crosses the RMS threshold for one block; a spoken word spans several
    blocks and a little voiced audio, so a quick "stop" still passes.
    """
    sample_rate = int(sr if sr is not None else config.SAMPLE_RATE)
    frames_needed = max(1, int(getattr(config, "MIN_SPEECH_FRAMES", 2)))
    samples_needed = max(0.0, float(getattr(config, "MIN_ACTIVE_SPEECH_SECONDS", 0.08))) * sample_rate
    return int(frames) >= frames_needed and int(samples) >= samples_needed


def meets_minimum_duration(
    audio: np.ndarray | None,
    sr: int | None = None,
    minimum: float | None = None,
) -> bool:
    """True when a capture is long enough to transcribe (short words included)."""
    if audio is None:
        return False
    sample_rate = int(sr if sr is not None else config.SAMPLE_RATE)
    floor = float(getattr(config, "MIN_AUDIO_SECONDS", 0.12) if minimum is None else minimum)
    try:
        samples = int(np.asarray(audio).size)
    except Exception:
        return False
    return samples >= floor * sample_rate


def extract_voice_embedding(audio: np.ndarray, sr: int = config.SAMPLE_RATE) -> np.ndarray:
    if len(audio) == 0:
        raise ValueError("Audio is empty")
    rms = np.sqrt(np.mean(audio ** 2))
    if rms < 1e-4:
        raise ValueError("Audio is silent")
    pre_emph = 0.97
    emphasized = np.append(audio[0], audio[1:] - pre_emph * audio[:-1])
    frame_len = int(0.025 * sr)
    frame_step = int(0.010 * sr)
    if len(emphasized) < frame_len:
        emphasized = np.pad(emphasized, (0, frame_len - len(emphasized)))
    num_frames = 1 + int(np.floor((len(emphasized) - frame_len) / frame_step))
    indices = (
        np.tile(np.arange(0, frame_len), (num_frames, 1))
        + np.tile(np.arange(0, num_frames * frame_step, frame_step), (frame_len, 1)).T
    )
    frames = emphasized[indices.astype(np.int32)] * np.hamming(frame_len)
    frame_energies = np.sum(frames ** 2, axis=1) / frame_len
    max_e = np.max(frame_energies)
    if max_e <= 1e-9:
        raise ValueError("Audio has no voiced content")
    voiced = frames[frame_energies >= max_e * 0.02]
    if len(voiced) == 0:
        raise ValueError("No voiced frames")
    nfft = 512
    mag = np.abs(np.fft.rfft(voiced, nfft))
    pow_frames = (mag ** 2) / nfft
    freqs = np.fft.rfftfreq(nfft, 1.0 / sr)
    nfilt = 26
    low_mel = 2595 * np.log10(1 + 80 / 700.0)
    high_mel = 2595 * np.log10(1 + min(sr / 2, 7500.0) / 700.0)
    mel_pts = np.linspace(low_mel, high_mel, nfilt + 2)
    hz_pts = 700.0 * (10 ** (mel_pts / 2595.0) - 1.0)
    bins = np.floor((nfft + 1) * hz_pts / sr).astype(int)
    fbank = np.zeros((nfilt, int(nfft // 2 + 1)))
    for m in range(1, nfilt + 1):
        for k in range(bins[m - 1], bins[m]):
            fbank[m - 1, k] = (k - bins[m - 1]) / (bins[m] - bins[m - 1] + 1e-12)
        for k in range(bins[m], bins[m + 1]):
            fbank[m - 1, k] = (bins[m + 1] - k) / (bins[m + 1] - bins[m] + 1e-12)
    fb_energies = np.dot(pow_frames, fbank.T)
    norm_fb = fb_energies / (np.sum(fb_energies, axis=1, keepdims=True) + 1e-12)
    mfcc = dct(np.log(norm_fb + 1e-5), type=2, axis=1, norm="ortho")[:, :13]
    centroid = np.sum(freqs * pow_frames, axis=1) / (np.sum(pow_frames, axis=1) + 1e-12)
    cumsum = np.cumsum(pow_frames, axis=1)
    rolloff = freqs[np.argmax(cumsum >= 0.85 * (cumsum[:, -1:] + 1e-12), axis=1)]
    flatness = np.exp(np.mean(np.log(pow_frames + 1e-12), axis=1)) / (
        np.mean(pow_frames, axis=1) + 1e-12
    )
    zcr = np.mean(np.abs(np.diff(np.signbit(voiced).astype(int), axis=1)), axis=1)
    vec = np.concatenate(
        [
            np.mean(mfcc, axis=0),
            np.std(mfcc, axis=0),
            [
                np.mean(centroid) / 4000,
                np.std(centroid) / 4000,
                np.mean(rolloff) / 4000,
                np.std(rolloff) / 4000,
                np.mean(flatness),
                np.std(flatness),
                np.mean(zcr),
                np.std(zcr),
            ],
        ]
    )
    return (vec / np.linalg.norm(vec)).astype(np.float32)


def load_voice_profile(path: Path = config.VOICE_PROFILE_PATH) -> np.ndarray | None:
    return np.load(path) if path.exists() else None


def average_embeddings(embeddings: list[np.ndarray] | tuple[np.ndarray, ...]) -> np.ndarray:
    """L2-normalise every sample, average them and re-normalise the centroid."""
    vectors = [np.asarray(item, dtype=np.float32).ravel() for item in embeddings]
    vectors = [vec for vec in vectors if vec.size]
    if not vectors:
        raise ValueError("No embeddings to average.")
    if len({vec.shape[0] for vec in vectors}) != 1:
        raise ValueError("Embeddings have different dimensions.")
    stacked = np.stack([vec / max(float(np.linalg.norm(vec)), 1e-9) for vec in vectors])
    centroid = stacked.mean(axis=0)
    return (centroid / max(float(np.linalg.norm(centroid)), 1e-9)).astype(np.float32)


def merge_embeddings(
    existing: np.ndarray | None,
    new: np.ndarray,
    weight: float = 0.5,
) -> np.ndarray:
    """Blend an existing profile with a new one (weight = share of the new voice)."""
    new_vec = np.asarray(new, dtype=np.float32).ravel()
    new_vec = new_vec / max(float(np.linalg.norm(new_vec)), 1e-9)
    if existing is None:
        return new_vec.astype(np.float32)
    old_vec = np.asarray(existing, dtype=np.float32).ravel()
    if old_vec.shape != new_vec.shape:
        raise ValueError("Existing profile has a different dimension.")
    old_vec = old_vec / max(float(np.linalg.norm(old_vec)), 1e-9)
    share = min(max(float(weight), 0.0), 1.0)
    blended = (1.0 - share) * old_vec + share * new_vec
    return (blended / max(float(np.linalg.norm(blended)), 1e-9)).astype(np.float32)


def backup_voice_profile(path: Path = config.VOICE_PROFILE_PATH) -> Path | None:
    """Copy owner_voice.npy to owner_voice.npy.bak before it is overwritten."""
    source = Path(path)
    if not source.exists():
        return None
    backup = Path(str(source) + ".bak")
    shutil.copy2(source, backup)
    return backup


def recommend_threshold(scores: list[float] | tuple[float, ...]) -> float:
    """Suggest a similarity threshold from the self-scores of the enrolled samples."""
    values = [float(score) for score in scores if score is not None]
    if not values:
        return float(getattr(config, "VOICE_SIMILARITY_THRESHOLD", 0.72))
    return round(max(0.55, min(0.92, min(values) - 0.05)), 3)


def write_voice_meta(
    sample_count: int,
    recommended_threshold: float,
    path: Path | None = None,
) -> Path:
    target = Path(path or config.VOICE_PROFILE_META_PATH)
    payload = {
        "profile": Path(config.VOICE_PROFILE_PATH).name,
        "sample_count": int(sample_count),
        "recommended_threshold": round(float(recommended_threshold), 3),
        "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    target.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return target


def read_voice_meta(path: Path | None = None) -> dict:
    """Metadata for the enrolled profile; empty when only owner_voice.npy exists."""
    target = Path(path or config.VOICE_PROFILE_META_PATH)
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return payload if isinstance(payload, dict) else {}


def set_dynamic_stt_terms(terms: object) -> None:
    """Routine names and learned words to bias Whisper towards."""
    _DYNAMIC_STT_TERMS.clear()
    for term in terms or ():  # type: ignore[union-attr]
        clean = " ".join(str(term or "").split()).strip(",.;:")
        if clean and clean.lower() not in {item.lower() for item in _DYNAMIC_STT_TERMS}:
            _DYNAMIC_STT_TERMS.append(clean)


def dynamic_stt_terms() -> list[str]:
    """Routine names plus the intended side of the personal speech dictionary."""
    terms = list(_DYNAMIC_STT_TERMS)
    try:
        terms.extend(replacement for _pattern, replacement in config.load_speech_corrections())
    except Exception:  # pragma: no cover - defensive
        pass
    return terms


def measure_ambient_noise(seconds: float = 2.0, device: int | None = None) -> float:
    """RMS of the room while nobody speaks, used to sanity-check the mic level."""
    if device is None:
        device = getattr(config, "MIC_DEVICE_INDEX", None)
    levels: list[float] = []

    def callback(indata, _frames, _time, _status):
        levels.append(float(np.sqrt(np.mean(indata ** 2))))

    with sd.InputStream(
        device=device,
        channels=config.CHANNELS,
        samplerate=config.SAMPLE_RATE,
        callback=callback,
    ):
        sd.sleep(int(max(0.5, float(seconds)) * 1000))
    if not levels:
        return 0.0
    return float(sum(levels) / len(levels))


def verify_speaker(
    audio: np.ndarray,
    profile: np.ndarray | None = None,
    threshold: float = config.VOICE_SIMILARITY_THRESHOLD,
) -> tuple[bool, float]:
    if profile is None:
        return True, 1.0
    try:
        embedding = extract_voice_embedding(audio)
        sim = float(np.dot(embedding, profile))
        return sim >= threshold, sim
    except Exception as e:
        logger.error("Verification failed: %s", e)
        return False, 0.0


def audio_to_wav_bytes(audio: np.ndarray) -> bytes:
    """Encode float32 PCM audio directly to WAV bytes in memory (no disk I/O)."""
    clipped = np.clip(audio, -1.0, 1.0)
    audio_int16 = (clipped * 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(config.CHANNELS)
        wf.setsampwidth(2)
        wf.setframerate(config.SAMPLE_RATE)
        wf.writeframes(audio_int16.tobytes())
    return buf.getvalue()


def is_hallucination(text: str) -> bool:
    """Filter common Whisper hallucinations produced on silence or room noise."""
    norm = re.sub(r"[^a-z0-9\s.]", "", (text or "").lower()).strip()
    norm = re.sub(r"\s+", " ", norm).strip(" .")
    if not norm:
        return True
    hallucinations = getattr(config, "WHISPER_HALLUCINATIONS", set())
    if norm in hallucinations:
        return True
    if norm.startswith("subtitles by") or norm.startswith("thank you for watching"):
        return True
    return False


def correct_speech_text(text: str) -> str:
    """Apply fast regex corrections for common Whisper mishearings."""
    result = (text or "").strip()
    if not result:
        return ""
    rules = list(getattr(config, "SPEECH_CORRECTIONS", []))
    try:
        rules.extend(config.load_speech_corrections())
    except Exception:  # pragma: no cover - defensive
        pass
    for pattern, replacement in rules:
        result = re.sub(pattern, replacement, result, flags=re.IGNORECASE)
    return result.strip()


def transcribe_audio(audio: np.ndarray) -> str:
    """Transcribe audio via persistent Groq Whisper client directly from memory."""
    try:
        wav_bytes = audio_to_wav_bytes(audio)
        client = _get_groq_client()
        response = client.audio.transcriptions.create(
            model=config.GROQ_STT_MODEL,
            file=("audio.wav", wav_bytes, "audio/wav"),
            language=config.STT_LANGUAGE,
            prompt=config.build_stt_prompt(dynamic_stt_terms()),
            response_format="text",
        )
        raw = response.strip() if isinstance(response, str) else str(response).strip()
        if is_hallucination(raw):
            logger.debug("Filtered Whisper hallucination: %r", raw)
            return ""
        return correct_speech_text(raw)
    except Exception as e:
        logger.error("Transcription failed: %s", e)
        return ""


def clean_remainder(text: str) -> str:
    """Strip commas/periods and tidy spaces so "Close, Humanoid." matches cleanly."""
    cleaned = re.sub(r"[,;:.!?]+", " ", str(text or ""))
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned.strip(" -")


def _strip_single_wake_prefix(text: str) -> tuple[bool, str]:
    raw = text.strip()
    if not raw:
        return False, ""

    # 1. Exact pattern match against WAKE_WORDS (with optional greeting prefix)
    for word in sorted(config.WAKE_WORDS, key=len, reverse=True):
        tokens = [re.escape(tok) for tok in word.lower().split()]
        if not tokens:
            continue
        pattern = (
            r"^[\W_]*(?:(?:hey|hi|ok|okay|hello|yo|please)[\W_]+)?"
            + r"[\W_]+".join(tokens)
            + r"(?=$|[\W_])[\W_]*"
        )
        match = re.match(pattern, raw, flags=re.IGNORECASE)
        if match:
            return True, clean_remainder(raw[match.end() :])

    # 2. Fuzzy fallback on the first 1-2 words (catches e.g. "Vedy", "Veti", "Wethi")
    words = re.findall(r"[A-Za-z]+", raw)
    if words:
        first = words[0].lower()
        target_idx = 0
        if first in {"hey", "hi", "ok", "okay", "hello", "yo"} and len(words) >= 2:
            target_idx = 1
        candidate = words[target_idx].lower()
        if len(candidate) >= 4:
            targets = ("vethi", "vedhi", "vedi", "vedy", "vaidhi", "vedha")
            best = difflib.get_close_matches(candidate, targets, n=1, cutoff=0.75)
            if best:
                # Find end of matched token in raw string
                m = re.match(
                    rf"^[\W_]*(?:(?:hey|hi|ok|okay|hello|yo)[\W_]+)?{re.escape(words[target_idx])}[\W_]*",
                    raw,
                    flags=re.IGNORECASE,
                )
                if m:
                    return True, clean_remainder(raw[m.end() :])

    return False, ""


def matches_wake_word(text: str) -> tuple[bool, str]:
    """Detect wake word (including repeated wake words like 'Hey Vedi, Hey Vedi')."""
    matched, remainder = _strip_single_wake_prefix(text)
    if not matched:
        return False, ""

    # Strip repeated wake words ("Hey Vedi, Hey Vedi" -> remainder "")
    for _ in range(3):
        again, next_rem = _strip_single_wake_prefix(remainder)
        if again:
            remainder = next_rem
        else:
            break

    # Drop trailing standalone "ai" if user said "Hey Vethi AI"
    if remainder.lower() in {"ai", "a i"}:
        remainder = ""

    return True, remainder.strip()


def _tts_cache_path(text: str) -> Path | None:
    if len(text) > 90:
        return None
    cache_dir = Path(getattr(config, "TTS_CACHE_DIR", config.BASE_DIR / "tts_cache"))
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        return None
    digest = hashlib.sha1(f"{config.TTS_VOICE}|{text.strip().lower()}".encode("utf-8")).hexdigest()[:16]
    return cache_dir / f"{digest}.mp3"


def speak(text: str, use_edge: bool = True) -> bool:
    clean = (text or "").strip()
    if not clean:
        return True

    cache_path = _tts_cache_path(clean)
    is_cached = cache_path is not None and cache_path.exists() and cache_path.stat().st_size > 200
    target_mp3 = cache_path if cache_path is not None else (config.BASE_DIR / f"temp_speech_{uuid.uuid4().hex}.mp3")
    should_delete = cache_path is None

    if use_edge:
        try:
            if not is_cached:
                asyncio.run(edge_tts.Communicate(clean, config.TTS_VOICE).save(target_mp3))
            _ensure_mixer()
            pygame.mixer.music.load(str(target_mp3))
            pygame.mixer.music.play()
            while pygame.mixer.music.get_busy():
                pygame.time.Clock().tick(20)
            return True
        except Exception as e:
            logger.warning("Edge-TTS failed: %s", e)
            # Remove corrupt partial cache file if created
            if cache_path is not None and cache_path.exists():
                should_delete = True
        finally:
            try:
                if pygame.mixer.get_init():
                    pygame.mixer.music.stop()
                    pygame.mixer.music.unload()
            except Exception:
                pass
            if should_delete:
                try:
                    if target_mp3.exists():
                        os.remove(target_mp3)
                except OSError as e:
                    logger.warning("Could not remove temp mp3 %s: %s", target_mp3, e)

    try:
        comtypes.CoInitialize()
        engine = pyttsx3.init()
        engine.say(clean)
        engine.runAndWait()
        return True
    except Exception as e:
        logger.error("TTS fallback failed: %s", e)
        return False
    finally:
        comtypes.CoUninitialize()
