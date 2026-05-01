# Jarvis — Local Voice Assistant
# Requirements & Setup Guide

## What you need installed

### 1. Ollama (already have this)
Make sure Qwen 14b is pulled:
```bash
ollama pull qwen2.5:14b
ollama serve   # if not already running
```

### 2. Python packages
```bash
pip install openai-whisper sounddevice soundfile numpy ollama
```

If you hit issues with sounddevice on Mac:
```bash
brew install portaudio
pip install sounddevice
```

### 3. FFmpeg (Whisper needs it for audio processing)
```bash
brew install ffmpeg
```

---

## Running Jarvis

```bash
cd ~/jarvis
python jarvis.py
```

Say **"Jarvis, what time is it?"** or **"Hey Jarvis, tell me a joke"**

---

## Switching models

In `brain.py`, change:
```python
DEFAULT_MODEL = "qwen2.5:14b"   # → "qwen2.5:7b" for faster responses
```

## Changing the voice

In `voice_out.py`, change:
```python
DEFAULT_VOICE = "Samantha"   # → "Daniel" (British), "Karen" (Australian)
```

List all available voices:
```bash
say -v ?
```

## Text mode (no mic — good for testing the brain)

```bash
python jarvis.py --text
```

Or modify `jarvis.py`:
```python
layer = PerceptionLayer(on_input=handle_event, wake_word="jarvis", mode="text")
```

---

## Troubleshooting

**"No module named whisper"** → `pip install openai-whisper`

**"PortAudio not found"** → `brew install portaudio && pip install sounddevice`

**Jarvis doesn't hear you** → Lower the silence threshold in perception.py:
```python
SILENCE_THRESHOLD = 0.010   # (default 0.015) — more sensitive
```

**Jarvis cuts off too early** → Increase silence duration:
```python
SILENCE_DURATION = 2.5   # (default 1.5 seconds)
```

**Qwen is slow** → Switch to 7b model in brain.py
