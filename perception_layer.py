"""
jarvis/perception.py
--------------------
Perception layer for Jarvis.
- Reads input from stdin (text-first)
- Detects the "Mayday" wake word
- Preprocesses and packages the input event for the core brain
- Voice input stub included — easy to activate later
"""

import sys
import datetime
import threading
from dataclasses import dataclass, field
from typing import Optional, Callable

# ── Data model ───────────────────────────────────────────────────────────────

@dataclass
class InputEvent:
    """A clean, processed input ready for the core brain."""
    raw_text: str                          # original text after stripping wake word
    source: str                            # "text" | "voice" | "scheduled"
    timestamp: datetime.datetime = field(default_factory=datetime.datetime.now)
    metadata: dict = field(default_factory=dict)

    def __repr__(self):
        ts = self.timestamp.strftime("%H:%M:%S")
        return f"[{ts}] ({self.source}) {self.raw_text!r}"


# ── Wake word detector ────────────────────────────────────────────────────────

class WakeWordDetector:
    """
    Watches raw input for a configured wake word.
    Case-insensitive. Strips the wake word from the payload.
    """

    def __init__(self, wake_word: str = "mayday"):
        self.wake_word = wake_word.lower().strip()

    def detect(self, raw_input: str) -> Optional[str]:
        """
        Returns the user's actual command if the wake word is present,
        or None if the input should be ignored.
        """
        stripped = raw_input.strip()
        lower = stripped.lower()

        if lower.startswith(self.wake_word):
            # Remove wake word and any trailing punctuation/space
            payload = stripped[len(self.wake_word):].lstrip(" ,!").strip()
            return payload if payload else None  # ignore bare wake word with no command

        return None  # not addressed to Jarvis


# ── Input preprocessor ────────────────────────────────────────────────────────

class InputPreprocessor:
    """
    Cleans and enriches a raw command string before it hits the brain.
    Add any normalisation, context injection, or filtering here.
    """

    def process(self, command: str, source: str = "text") -> InputEvent:
        cleaned = command.strip()
        return InputEvent(
            raw_text=cleaned,
            source=source,
            metadata={"char_count": len(cleaned)},
        )


# ── Text input listener ───────────────────────────────────────────────────────

class TextInputListener:
    """
    Blocking stdin loop. Reads lines, runs them through wake word detection
    and preprocessing, then fires the on_input callback.

    Usage:
        listener = TextInputListener(on_input=my_handler)
        listener.start()   # blocks — run in a thread if needed
    """

    def __init__(
        self,
        on_input: Callable[[InputEvent], None],
        wake_word: str = "mayday",
        prompt: str = "› ",
    ):
        self.on_input = on_input
        self.detector = WakeWordDetector(wake_word)
        self.preprocessor = InputPreprocessor()
        self.prompt = prompt
        self._running = False

    def start(self):
        self._running = True
        print(f"Jarvis perception layer active. Say '{self.detector.wake_word.capitalize()} <command>'")
        print("Type 'quit' or press Ctrl+C to exit.\n")

        try:
            while self._running:
                try:
                    raw = input(self.prompt)
                except EOFError:
                    break

                if raw.strip().lower() in ("quit", "exit", "bye"):
                    print("Shutting down.")
                    break

                command = self.detector.detect(raw)

                if command is None:
                    # Not addressed to Jarvis — silently ignore or log
                    continue

                event = self.preprocessor.process(command, source="text")
                self.on_input(event)

        except KeyboardInterrupt:
            print("\nInterrupted.")

    def stop(self):
        self._running = False


# ── Voice input stub ──────────────────────────────────────────────────────────
# Activate in Phase 2 by installing:
#   pip install openai-whisper sounddevice soundfile
# Then swap VoiceInputListener into PerceptionLayer below.

class VoiceInputListener:
    """
    Stub for Phase 2 voice input via Whisper.
    Replace the transcribe() method with real Whisper calls.
    """

    def __init__(self, on_input: Callable[[InputEvent], None], wake_word: str = "mayday"):
        self.on_input = on_input
        self.detector = WakeWordDetector(wake_word)
        self.preprocessor = InputPreprocessor()

    def transcribe(self, audio_path: str) -> str:
        """Replace this stub with: import whisper; model.transcribe(audio_path)"""
        raise NotImplementedError("Install whisper and implement transcription here.")

    def start(self):
        raise NotImplementedError("Wire up sounddevice recording here in Phase 2.")


# ── Top-level perception layer ────────────────────────────────────────────────

class PerceptionLayer:
    """
    The public API the rest of Jarvis talks to.
    Currently uses TextInputListener. Swap in VoiceInputListener for Phase 2.
    """

    def __init__(
        self,
        on_input: Callable[[InputEvent], None],
        wake_word: str = "mayday",
        mode: str = "text",           # "text" | "voice" (Phase 2)
    ):
        self.mode = mode
        if mode == "text":
            self._listener = TextInputListener(on_input=on_input, wake_word=wake_word)
        elif mode == "voice":
            self._listener = VoiceInputListener(on_input=on_input, wake_word=wake_word)
        else:
            raise ValueError(f"Unknown mode: {mode!r}")

    def start(self):
        """Start listening. Blocks in text mode — run in a thread if needed."""
        self._listener.start()

    def start_async(self):
        """Non-blocking version — useful when combining with other event loops."""
        t = threading.Thread(target=self._listener.start, daemon=True)
        t.start()
        return t

    def stop(self):
        self._listener.stop()


# ── Quick demo ────────────────────────────────────────────────────────────────

if __name__ == "__main__":

    def handle_event(event: InputEvent):
        """
        This is the slot where your core brain will plug in.
        For now it just echoes the clean event.
        """
        print(f"\n  Jarvis received: {event}\n")

    layer = PerceptionLayer(on_input=handle_event, wake_word="mayday")
    layer.start()
