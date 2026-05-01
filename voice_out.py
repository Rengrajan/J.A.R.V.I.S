"""
jarvis/voice_out.py
-------------------
Text-to-speech output via macOS built-in `say` command.
Zero dependencies — works out of the box on any Mac.

Voice options (run `say -v ?` in Terminal to list all):
  - "Samantha"   — default US female, clear and natural
  - "Alex"       — US male (older but good)
  - "Daniel"     — British English male
  - "Karen"      — Australian English female

To try a voice: say -v Samantha "Hello, I am Jarvis"
"""

import subprocess
import threading

# ── Config ────────────────────────────────────────────────────────────────────

DEFAULT_VOICE = "Samantha"
DEFAULT_RATE = 200          # words per minute (default ~180, max ~300)

# ── TTS ───────────────────────────────────────────────────────────────────────

_current_proc: subprocess.Popen | None = None
_lock = threading.Lock()


def speak(text: str, voice: str = DEFAULT_VOICE, rate: int = DEFAULT_RATE, block: bool = False):
    """
    Speak `text` via macOS `say`.

    Args:
        text:   The string to speak.
        voice:  macOS voice name.
        rate:   Words per minute.
        block:  If True, wait until speech finishes before returning.
                If False (default), speaks in background so Jarvis can keep listening.
    """
    global _current_proc

    # Kill any currently speaking process
    stop()

    cmd = ["say", "-v", voice, "-r", str(rate), text]

    with _lock:
        _current_proc = subprocess.Popen(cmd)

    if block:
        _current_proc.wait()
    else:
        # Non-blocking: fire and forget in a daemon thread
        def _wait():
            global _current_proc
            with _lock:
                proc = _current_proc
            if proc:
                proc.wait()

        t = threading.Thread(target=_wait, daemon=True)
        t.start()


def stop():
    """Interrupt any currently playing speech."""
    global _current_proc
    with _lock:
        if _current_proc and _current_proc.poll() is None:
            _current_proc.terminate()
        _current_proc = None


# ── Quick test ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Testing TTS…")
    speak("Hello, I am Jarvis. Your local voice assistant is online.", block=True)
    print("Done.")
