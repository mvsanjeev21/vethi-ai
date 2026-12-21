import config
import voice_engine
import numpy as np
import os
import sys

def main():
    print("--- Voice Enrollment ---")
    devices = voice_engine.list_input_devices()
    for d in devices: print(f"[{d['index']}] {d['name']}")
    
    choice = input("Enter device index (or press Enter for default): ").strip()
    device = int(choice) if choice.isdigit() else None
    
    embeddings = []
    phrases = ["Hey Vedhi AI, wake up", "Vedhi, open Gmail and YouTube", "Hey Vedhi, what is on my calendar"]
    
    for phrase in phrases:
        print(f"\nRecording: '{phrase}'")
        input("Press Enter to start recording...")
        audio = voice_engine.record_utterance(device=device)
        if audio is None:
            print("Too quiet/short, retrying...")
            continue
        try:
            emb = voice_engine.extract_voice_embedding(audio)
            embeddings.append(emb)
            print("Captured.")
        except Exception as e:
            print(f"Error: {e}")
            
    if len(embeddings) > 0:
        avg_emb = np.mean(embeddings, axis=0)
        final_emb = avg_emb / np.linalg.norm(avg_emb)
        np.save(config.VOICE_PROFILE_PATH, final_emb)
        print("\nEnrollment saved.")
        for i, emb in enumerate(embeddings):
            print(f"Sample {i+1} score: {np.dot(emb, final_emb):.4f}")
        voice_engine.speak("Voice enrollment complete. I am ready, boss.")
    else:
        print("Enrollment failed.")

if __name__ == "__main__":
    main()
