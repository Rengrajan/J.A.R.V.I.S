"""
test_wakeword.py
----------------
Quick test to verify openWakeWord detects "Hey Jarvis" on your Mac.
Run this, say "Hey Jarvis" clearly, and watch the score printed.
Score > 0.5 = detected. Ctrl+C to quit.
"""

import numpy as np
import sounddevice as sd
from openwakeword.model import Model

SAMPLE_RATE = 16000
CHUNK_SIZE = 1280          # openWakeWord expects 80ms chunks at 16kHz
THRESHOLD = 0.5            # detection confidence threshold

print("⏳ Loading openWakeWord model...")
oww = Model(wakeword_models=["hey_jarvis"], inference_framework="onnx")
print("✅ Model loaded. Say 'Hey Jarvis' clearly.\n")
print("Score is printed every chunk. Detection fires when score > 0.5")
print("Ctrl+C to quit.\n")

def callback(indata, frames, time, status):
    audio = indata[:, 0].astype(np.float32)
    # openWakeWord needs int16
    audio_int16 = (audio * 32767).astype(np.int16)
    prediction = oww.predict(audio_int16)

    for name, score in prediction.items():
        if score > 0.1:   # only print if there's any signal
            bar = "█" * int(score * 20)
            print(f"  {name}: {score:.3f} {bar}")
        if score > THRESHOLD:
            print(f"\n🟢 WAKE WORD DETECTED! ({name} = {score:.3f})\n")

with sd.InputStream(
    samplerate=SAMPLE_RATE,
    channels=1,
    dtype="float32",
    blocksize=CHUNK_SIZE,
    callback=callback,
):
    print("🎤 Listening... (say 'Hey Jarvis')\n")
    try:
        while True:
            sd.sleep(100)
    except KeyboardInterrupt:
        print("\n👋 Done.")
