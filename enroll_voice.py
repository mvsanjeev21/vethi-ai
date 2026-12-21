"""Enroll the owner's voice profile.

Multi-phrase enrollment at normal speaking distance, plus two extras:

    python enroll_voice.py            # fresh profile from 6 varied phrases
    python enroll_voice.py --append   # blend a new session into the old profile
    python enroll_voice.py --check    # score one phrase and suggest a threshold

Every run backs up owner_voice.npy to owner_voice.npy.bak before overwriting it
and writes owner_voice_meta.json (both gitignored). Only owner_voice.npy is
required at runtime, so an old profile keeps working with no metadata.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

import config
import voice_engine

# Short, varied commands at normal distance: different vowels, lengths and
# endings, so the centroid covers real usage instead of one rehearsed sentence.
ENROLLMENT_PHRASES: tuple[str, ...] = (
    "Hey Vethi open notepad",
    "Hey Vethi stop",
    "Hey Vethi silent mode",
    "Hey Vethi open humanoid",
    "Hey Vethi morning briefing",
    "Hey Vethi what is the time",
)

NOISE_BASELINE_SECONDS = 2.0
MIN_SAMPLES = 3


def _pick_device() -> int | None:
    devices = voice_engine.list_input_devices()
    if not devices:
        print("No input devices found. Check the microphone and Windows privacy settings.")
        return None
    for device in devices:
        print(f"[{device['index']}] {device['name']}")
    choice = input("Enter device index (or press Enter for the system default): ").strip()
    return int(choice) if choice.isdigit() else None


def _record_phrase(phrase: str, device: int | None) -> np.ndarray | None:
    print(f"\nRecording: '{phrase}'")
    input("Press Enter to start recording...")
    audio = voice_engine.record_utterance(device=device)
    if audio is None:
        print("Too quiet or too short - skipping this phrase.")
        return None
    return audio


def _collect_embeddings(device: int | None, phrases: tuple[str, ...]) -> list[np.ndarray]:
    embeddings: list[np.ndarray] = []
    for phrase in phrases:
        audio = _record_phrase(phrase, device)
        if audio is None:
            continue
        try:
            embeddings.append(voice_engine.extract_voice_embedding(audio))
            print("Captured.")
        except Exception as exc:
            print(f"Could not use that sample: {exc}")
    return embeddings


def _report(profile: np.ndarray, embeddings: list[np.ndarray]) -> list[float]:
    scores = [float(np.dot(emb, profile)) for emb in embeddings]
    for index, score in enumerate(scores, start=1):
        print(f"Sample {index} score: {score:.4f}")
    return scores


def _save(profile: np.ndarray, sample_count: int, scores: list[float]) -> None:
    backup = voice_engine.backup_voice_profile()
    if backup is not None:
        print(f"Backed up the previous profile to {backup.name}.")
    np.save(config.VOICE_PROFILE_PATH, profile)
    threshold = voice_engine.recommend_threshold(scores)
    voice_engine.write_voice_meta(sample_count, threshold)
    print(f"\nEnrollment saved to {config.VOICE_PROFILE_PATH.name}.")
    print(f"Recommended VOICE_SIMILARITY_THRESHOLD: {threshold}")


def run_enroll(device: int | None, append: bool) -> int:
    print("--- VETHI voice enrollment ---")
    print("Say each phrase at your normal distance from the microphone.\n")

    noise = voice_engine.measure_ambient_noise(NOISE_BASELINE_SECONDS, device=device)
    print(f"Ambient noise baseline: {noise:.4f} RMS (speech threshold is {config.RMS_SPEECH_THRESHOLD}).")
    if noise > config.RMS_SPEECH_THRESHOLD:
        print("Warning: the room is noisy - close the window or move closer before enrolling.")

    embeddings = _collect_embeddings(device, ENROLLMENT_PHRASES)
    if len(embeddings) < MIN_SAMPLES:
        print(f"\nEnrollment failed: captured {len(embeddings)} usable samples, need at least {MIN_SAMPLES}.")
        return 1

    fresh = voice_engine.average_embeddings(embeddings)
    profile = fresh
    if append:
        existing = voice_engine.load_voice_profile()
        if existing is None:
            print("No existing profile to append to - creating a fresh one.")
        else:
            profile = voice_engine.merge_embeddings(existing, fresh, weight=0.5)
            print("Blended the new samples into the existing profile.")

    scores = _report(profile, embeddings)
    _save(profile, len(embeddings), scores)
    try:
        voice_engine.speak("Voice enrollment complete. I am ready, boss.")
    except Exception as exc:
        print(f"(TTS unavailable: {exc})")
    return 0


def run_check(device: int | None) -> int:
    profile = voice_engine.load_voice_profile()
    if profile is None:
        print(f"No profile at {config.VOICE_PROFILE_PATH.name}. Run enrollment first.")
        return 1
    meta = voice_engine.read_voice_meta()
    threshold = float(getattr(config, "VOICE_SIMILARITY_THRESHOLD", 0.72))
    print(f"Profile samples: {meta.get('sample_count', 'unknown')}")
    print(f"Configured threshold: {threshold}")

    audio = _record_phrase("Hey Vethi what is the time", device)
    if audio is None:
        print("No usable audio.")
        return 1
    try:
        embedding = voice_engine.extract_voice_embedding(audio)
    except Exception as exc:
        print(f"Could not build an embedding: {exc}")
        return 1
    score = float(np.dot(embedding, profile))
    verdict = "ACCEPT" if score >= threshold else "REJECT"
    print(f"\nLive cosine similarity: {score:.4f} -> {verdict} at {threshold}")
    print(f"Suggested threshold from enrollment: {voice_engine.recommend_threshold([score])}")
    print("Tune VOICE_SIMILARITY_THRESHOLD in .env: lower if you are rejected, raise if others get in.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Enroll the VETHI owner voice profile.")
    parser.add_argument("--append", action="store_true", help="blend a new session into the existing profile")
    parser.add_argument("--check", action="store_true", help="score one live phrase against the profile")
    args = parser.parse_args(argv)

    device = _pick_device()
    if device is None and not voice_engine.list_input_devices():
        return 1
    return run_check(device) if args.check else run_enroll(device, args.append)


if __name__ == "__main__":
    sys.exit(main())
