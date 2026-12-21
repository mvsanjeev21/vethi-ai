# Train "Hey Vethi" as an offline wake word (free)

This turns a spoken **"Hey Vethi"** into a local trigger that runs before any
Groq call, so the microphone never streams to the cloud just to hear its name.
It is optional: VETHI works without it and falls back to the Whisper text check.

Total cost: **zero**. Training runs on a free Google Colab CPU/GPU runtime.

---

## 1. What you need

| Piece | Where it comes from | Goes to |
|---|---|---|
| `hey_vethi.onnx` | trained in Colab (step 3) | `./models/hey_vethi.onnx` |
| `melspectrogram.onnx` | openWakeWord release (step 4) | `./models/melspectrogram.onnx` |
| `embedding_model.onnx` | openWakeWord release (step 4) | `./models/embedding_model.onnx` |
| `onnxruntime` | `requirements-wakeword.txt` | your venv |

The two base models are the pretrained openWakeWord feature extractors. Only the
small classifier on top is trained, which is why this takes minutes, not days.

---

## 2. Open the openWakeWord Colab trainer

1. Go to the openWakeWord repository on GitHub and open the current
   **`notebooks/automatic_model_training.ipynb`** (the 2026 trainer). It also
   ships a one-click "Open in Colab" badge at the top of the README.
2. `Runtime -> Change runtime type -> Python 3` (a free CPU runtime is enough;
   a T4 GPU makes it faster).
3. `Runtime -> Run all`, then work through the cells in order.

---

## 3. Train the model

In the configuration cell set:

```python
target_word = ["hey vethi", "hey veti", "hey vedhi"]
```

Why three spellings: Whisper and the synthetic TTS voices used for the positive
samples disagree on how to spell the name, and the trainer matches on text. All
three map to the same spoken sound, so the model learns the sound, not the
spelling.

Recommended settings:

```python
n_samples = 10000        # positive clips (synthetic TTS, English-accented)
n_samples_val = 2000
steps = 20000            # 10k-30k is plenty for one phrase
target_accuracy = 0.7
false_positive_rate = 0.2
```

Notes that save time:

- Keep the **English-accented** synthetic voices. Mixing accents that do not
  match how you actually speak makes the model fire on the wrong sounds.
- Add a few recordings of **your own voice** if the trainer offers a custom
  sample upload - even 20 clips noticeably improves your personal recall.
- Let the negative samples stay the default (speech, music, noise). They are
  what keep the model from firing at the TV.

When the last cell finishes it writes a model file. Download it and rename it to
`hey_vethi.onnx`.

---

## 4. Put the files in place

```
vethi-ai/
  models/
    hey_vethi.onnx          <- from Colab
    melspectrogram.onnx     <- openWakeWord release assets
    embedding_model.onnx    <- openWakeWord release assets
```

The openWakeWord release page publishes both base models; download the raw
files, do not unzip anything. `models/*.onnx` is gitignored, so these stay on
your machine.

Then install the optional runtime:

```powershell
.\venv\Scripts\pip install -r requirements-wakeword.txt
```

---

## 5. Switch it on

In `.env`:

```ini
USE_LOCAL_WAKEWORD=true
WAKEWORD_MODEL_PATH=models/hey_vethi.onnx
WAKEWORD_THRESHOLD=0.50
```

Start VETHI. The log shows exactly one line either way:

```
INFO Local wake word enabled: hey_vethi.onnx (threshold 0.50, cooldown 1.5s).
INFO Local wake word unavailable (missing hey_vethi.onnx); using Whisper text matching.
```

When it is enabled, say **"Hey Vethi"**, then your command in the same breath:

> "Hey Vethi, open notepad" - the wake word fires locally and "open notepad" is
> captured straight away, with no second text check.

---

## 6. Tune `WAKEWORD_THRESHOLD`

Start at `0.50` and move in steps of `0.05`:

| Symptom | Change |
|---|---|
| It ignores you | lower to `0.40`, then `0.35` |
| It fires at the TV or on "Vedhi" in a sentence | raise to `0.60`, then `0.70` |

The useful range is roughly **0.3 - 0.8**. Above `0.8` almost nothing fires;
below `0.3` everything does. Keep `WAKEWORD_COOLDOWN_SECONDS` at `1.5` so one
spoken wake word triggers once instead of on every 80 ms frame.

Check the numbers live:

```powershell
.\venv\Scripts\python.exe check_foundation.py
```

It reports `onnxruntime` and `models/hey_vethi.onnx` as PASS when present, or
WARN when missing - a missing wake word model never fails the check.

---

## 7. If you would rather not train anything

Leave `USE_LOCAL_WAKEWORD=false`. VETHI transcribes with Groq Whisper and
matches "hey vethi" in the text, exactly as before. Nothing else changes.
