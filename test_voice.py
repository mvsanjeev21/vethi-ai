import test_support  # noqa: F401
import sys
import numpy as np
import config
import voice_engine
import os

def test_offline():
    print("--- Offline Testing ---")
    
    # 1. Config check
    assert config.BASE_DIR.exists()
    
    # 2. Devices
    devices = voice_engine.list_input_devices()
    print(f"Found {len(devices)} devices.")
    
    # 3. Embedding / Verify math
    t = np.linspace(0, 1.0, config.SAMPLE_RATE)
    sig1 = np.sin(2 * np.pi * 300 * t).astype(np.float32)
    sig2 = (np.sin(2 * np.pi * 300 * t) + np.random.normal(0, 0.1, config.SAMPLE_RATE)).astype(np.float32)
    emb1 = voice_engine.extract_voice_embedding(sig1)
    emb2 = voice_engine.extract_voice_embedding(sig2)
    score = np.dot(emb1, emb2)
    print(f"Verification score (identical vs noisy): {score:.4f}")
    assert score > 0.5
    
    # 4. Wake word
    match, cmd = voice_engine.matches_wake_word("Hey Vedhi AI open YouTube")
    assert match and cmd == "open YouTube"
    match, cmd = voice_engine.matches_wake_word("random talk")
    assert not match
    print("Wake word logic: PASS")
    
    # 5. Speak test
    if voice_engine.speak("Vedhi AI audio test passed."):
        print("TTS: PASS")
    else:
        print("TTS: FAIL")
    
    assert not list(config.BASE_DIR.glob("temp_speech_*.mp3"))
    print("--- Offline Tests Passed ---")

def test_live():
    print("--- Live Testing ---")
    input("Press Enter, then speak...")
    audio = voice_engine.record_utterance()
    if audio is None:
        print("No audio detected.")
        return
        
    profile = voice_engine.load_voice_profile()
    if profile is not None:
        is_owner, score = voice_engine.verify_speaker(audio, profile)
        print(f"Verified: {is_owner} (score: {score:.4f})")
    
    text = voice_engine.transcribe_audio(audio)
    print(f"Transcription: {text}")
    match, cmd = voice_engine.matches_wake_word(text)
    print(f"Wake word: {match}, Command: {cmd}")
    voice_engine.speak(f"I heard: {text}")

if __name__ == "__main__":
    if "--live" in sys.argv: test_live()
    else: test_offline()
