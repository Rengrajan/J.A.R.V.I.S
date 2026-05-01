"""
jarvis/perception.py
--------------------
- openWakeWord triggers on "hey jarvis"
- Small delay after trigger so first word isn't clipped
- Whisper small model for better accent accuracy
- Full sentence recorded, wake word prefix stripped, sent to brain
"""

import datetime
import threading
import time
import re
import numpy as np
from dataclasses import dataclass, field
from typing import Callable


# ── Data model ────────────────────────────────────────────────────────────────

@dataclass
class InputEvent:
    raw_text: str
    source: str
    timestamp: datetime.datetime = field(default_factory=datetime.datetime.now)
    metadata: dict = field(default_factory=dict)

    def __repr__(self):
        ts = self.timestamp.strftime("%H:%M:%S")
        return f"[{ts}] ({self.source}) {self.raw_text!r}"


# ── Strip wake word prefix ────────────────────────────────────────────────────

JARVIS_PREFIX = re.compile(
    r"^(hey|ok|okay|yo|hi|listen|jarvis)[\s,!.?]*(jarvis)?[\s,!.?]*",
    re.IGNORECASE
)

def strip_wake_word(text: str) -> str:
    cleaned = JARVIS_PREFIX.sub("", text).strip()
    return cleaned if cleaned else text


# ── Voice input listener ──────────────────────────────────────────────────────

class VoiceInputListener:
    SAMPLE_RATE       = 16000
    CHUNK_SIZE        = 1280
    WAKE_THRESHOLD    = 0.5
    COOLDOWN_SEC      = 3.0
    SILENCE_THRESHOLD = 0.018
    SILENCE_DURATION  = 1.8
    MAX_RECORD_SEC    = 15
    POST_WAKE_DELAY   = 0.3    # seconds to wait after wake before recording

    def __init__(self, on_input: Callable[[InputEvent], None], whisper_model: str = "small"):
        self.on_input = on_input
        self.whisper_model_name = whisper_model
        self._whisper = None
        self._oww = None
        self._running = False
        self._handling = False
        self._last_trigger = 0.0

    def _load_models(self):
        print("⏳ Loading openWakeWord...")
        from openwakeword.model import Model
        self._oww = Model(wakeword_models=["hey_jarvis"], inference_framework="onnx")
        print("✅ Wake word ready.")

        print(f"⏳ Loading Whisper ({self.whisper_model_name}) — may take a moment first time...")
        import whisper
        self._whisper = whisper.load_model(self.whisper_model_name)
        print("✅ Whisper ready.\n")

    def _record_until_silence(self) -> np.ndarray:
        import sounddevice as sd

        chunks = []
        silent_chunks = 0
        chunk_samples = int(self.SAMPLE_RATE * 0.4)
        needed_silent = int(self.SILENCE_DURATION / 0.4)
        max_chunks    = int(self.MAX_RECORD_SEC / 0.4)

        print("🎤 Speak now...", end="", flush=True)

        for _ in range(max_chunks):
            chunk = sd.rec(chunk_samples, samplerate=self.SAMPLE_RATE,
                           channels=1, dtype="float32")
            sd.wait()
            chunks.append(chunk)
            rms = float(np.sqrt(np.mean(chunk ** 2)))

            if rms < self.SILENCE_THRESHOLD:
                silent_chunks += 1
                print(".", end="", flush=True)
                if silent_chunks >= needed_silent and len(chunks) > 2:
                    break
            else:
                silent_chunks = 0
                print("▮", end="", flush=True)

        print()
        return np.concatenate(chunks, axis=0).flatten()

    def _transcribe(self, audio: np.ndarray) -> str:
        if len(audio) < self.SAMPLE_RATE * 0.5:
            return ""
        result = self._whisper.transcribe(
            audio,
            language="en",
            fp16=False,
            initial_prompt="Jarvis, hey Jarvis, what is, tell me, open, search,",
        )
        return result["text"].strip()

    def _handle_wake(self):
        try:
            # Small pause so the wake word audio finishes before we record command
            time.sleep(self.POST_WAKE_DELAY)

            audio = self._record_until_silence()
            full_text = self._transcribe(audio)

            if not full_text:
                print("   (nothing heard)\n")
                return

            print(f"   [heard]   {full_text!r}")
            command = strip_wake_word(full_text)
            print(f"   [command] {command!r}")

            if not command or len(command) < 2:
                print("   (no command detected)\n")
                return

            event = InputEvent(raw_text=command, source="voice")
            self.on_input(event)

        finally:
            self._handling = False

    def start(self):
        import sounddevice as sd

        self._load_models()
        self._running = True
        print("🟢 Say 'Jarvis ...' or 'Hey Jarvis ...' to talk.\n")

        def audio_callback(indata, frames, time_info, status):
            if not self._running or self._handling:
                return

            audio_int16 = (indata[:, 0] * 32767).astype(np.int16)
            prediction  = self._oww.predict(audio_int16)

            for name, score in prediction.items():
                if score > self.WAKE_THRESHOLD:
                    now = time.time()
                    if now - self._last_trigger < self.COOLDOWN_SEC:
                        return
                    self._last_trigger = now
                    self._handling = True
                    print(f"\n✨ Jarvis triggered! (score={score:.2f})")
                    threading.Thread(target=self._handle_wake, daemon=True).start()
                    return

        try:
            with sd.InputStream(
                samplerate=self.SAMPLE_RATE,
                channels=1,
                dtype="float32",
                blocksize=self.CHUNK_SIZE,
                callback=audio_callback,
            ):
                while self._running:
                    time.sleep(0.1)

        except KeyboardInterrupt:
            print("\n👋 Shutting down.")

    def stop(self):
        self._running = False


# ── Text input listener ───────────────────────────────────────────────────────

class TextInputListener:
    def __init__(self, on_input: Callable[[InputEvent], None]):
        self.on_input = on_input

    def start(self):
        print("⌨️  Text mode. Ctrl+C to quit.\n")
        try:
            while True:
                raw = input("› ").strip()
                if not raw or raw.lower() in ("quit", "exit"):
                    break
                self.on_input(InputEvent(raw_text=raw, source="text"))
        except (KeyboardInterrupt, EOFError):
            print("\n👋 Shutting down.")

    def stop(self):
        pass


# ── Perception layer ──────────────────────────────────────────────────────────

class PerceptionLayer:
    def __init__(
        self,
        on_input: Callable[[InputEvent], None],
        mode: str = "voice",
        whisper_model: str = "small",
        wake_word: str = "jarvis",
    ):
        if mode == "voice":
            self._listener = VoiceInputListener(on_input=on_input, whisper_model=whisper_model)
        elif mode == "text":
            self._listener = TextInputListener(on_input=on_input)
        else:
            raise ValueError(f"Unknown mode: {mode!r}")

    def start(self):
        self._listener.start()

    def start_async(self):
        t = threading.Thread(target=self._listener.start, daemon=True)
        t.start()
        return t

    def stop(self):
        self._listener.stop()
