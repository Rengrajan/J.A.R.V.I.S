"""
jarvis/jarvis.py
----------------
Main entry point. Wires together:
  - Rich terminal chat UI
  - Voice input (Hey Jarvis wake word + Whisper)
  - Text input (type directly)
  - Qwen brain via Ollama
  - macOS TTS output
"""

import threading
from perception import PerceptionLayer, InputEvent
from brain import Brain
from voice_out import speak
from ui import UI

ui = UI()

def handle_event(event: InputEvent):
    source_label = "🎙 Voice" if event.source == "voice" else "⌨️  Text"
    ui.add_message("you", event.raw_text, source_label)
    ui.set_status("Thinking...")

    response = Brain.think(event.raw_text)

    ui.add_message("jarvis", response)
    ui.set_status("Listening for 'Hey Jarvis'...")
    speak(response)

if __name__ == "__main__":
    ui.print_header()
    ui.set_status("Loading models...")

    # Start voice listener in background
    layer = PerceptionLayer(on_input=handle_event, wake_word="jarvis")
    voice_thread = layer.start_async()

    ui.set_status("Listening for 'Hey Jarvis'...")

    # Text input loop on main thread
    try:
        while True:
            text = ui.get_input()
            if not text:
                continue
            if text.lower() in ("quit", "exit", "bye"):
                ui.set_status("Goodbye!")
                break
            if text.lower() in ("clear", "reset"):
                Brain.reset()
                ui.clear_chat()
                ui.set_status("Memory cleared. Listening...")
                continue
            event = InputEvent(raw_text=text, source="text")
            handle_event(event)
    except KeyboardInterrupt:
        pass

    layer.stop()
    ui.print_footer()
