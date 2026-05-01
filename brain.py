"""
jarvis/brain.py
---------------
Core brain — routes commands to tools or Qwen.

Tool router is built in — add new tools to TOOLS dict.
If no tool matches, falls back to Qwen for a natural language answer.

Current tools:
  - open <app>        → opens a Mac app
  - search <query>    → opens Google in Chrome
  - timer <n> mins    → sets a countdown timer
  - clear / reset     → clears conversation memory

Adding new tools later: just add a function + register it in TOOLS.
"""

import re
import subprocess
import threading
import time
import ollama

DEFAULT_MODEL   = "qwen2.5:14b"
MAX_HISTORY     = 10   # turns kept in context

SYSTEM_PROMPT = """You are Jarvis, a smart and concise personal voice assistant running locally on a Mac.

Rules:
- Give SHORT answers — you are read aloud via text-to-speech.
- No markdown, no bullet points, no headers. Plain sentences only.
- If asked to do something you can't do (browse web, control apps), say so briefly.
- Be warm but efficient. One or two sentences is usually enough.
- Remember the context of the current conversation.
"""

# ── Tool definitions ──────────────────────────────────────────────────────────

def tool_open_app(command: str) -> str:
    """Open a Mac application. E.g. 'open chrome'"""
    app_map = {
        "chrome":   "Google Chrome",
        "safari":   "Safari",
        "terminal": "Terminal",
        "notes":    "Notes",
        "calendar": "Calendar",
        "spotify":  "Spotify",
        "vscode":   "Visual Studio Code",
        "finder":   "Finder",
        "slack":    "Slack",
        "whatsapp": "WhatsApp",
    }
    # extract app name from command
    words = command.lower().split()
    for word in words:
        if word in app_map:
            app = app_map[word]
            subprocess.Popen(["open", "-a", app])
            return f"Opening {app}."
    # try raw open as fallback
    app_guess = command.replace("open", "").strip().title()
    subprocess.Popen(["open", "-a", app_guess])
    return f"Trying to open {app_guess}."

def tool_search_web(command: str) -> str:
    """Search Google in Chrome."""
    # extract query — remove trigger words
    query = re.sub(r"^(search|google|look up|find)\s*(for)?\s*", "", command, flags=re.IGNORECASE).strip()
    if not query:
        return "What would you like me to search for?"
    url = f"https://www.google.com/search?q={query.replace(' ', '+')}"
    subprocess.Popen(["open", url])
    return f"Searching Google for: {query}"

def tool_timer(command: str) -> str:
    """Set a countdown timer."""
    match = re.search(r"(\d+)\s*(min|minute|sec|second)", command, re.IGNORECASE)
    if not match:
        return "Please say something like: timer 5 minutes."
    amount = int(match.group(1))
    unit   = match.group(2).lower()
    seconds = amount * 60 if "min" in unit else amount

    def _run():
        time.sleep(seconds)
        subprocess.run(["osascript", "-e",
            f'display notification "Timer done!" with title "Jarvis" sound name "Glass"'])
        subprocess.run(["say", "-v", "Samantha", f"Hey, your {amount} {unit} timer is done!"])

    threading.Thread(target=_run, daemon=True).start()
    return f"Timer set for {amount} {unit}{'s' if amount > 1 else ''}. I'll let you know."

# ── Tool router ───────────────────────────────────────────────────────────────

TOOLS = [
    (r"\b(open|launch|start)\b.*(chrome|safari|terminal|notes|calendar|spotify|vscode|finder|slack|whatsapp)", tool_open_app),
    (r"\b(search|google|look up|find)\b", tool_search_web),
    (r"\b(timer|remind me in|set a timer)\b", tool_timer),
]

def route(command: str):
    """Check if command matches a tool. Returns tool response or None."""
    for pattern, fn in TOOLS:
        if re.search(pattern, command, re.IGNORECASE):
            return fn(command)
    return None


# ── Brain ─────────────────────────────────────────────────────────────────────

class Brain:
    _history: list[dict] = []

    @classmethod
    def think(cls, user_input: str, model: str = DEFAULT_MODEL) -> str:
        # Try tool first
        tool_response = route(user_input)
        if tool_response:
            cls._history.append({"role": "user",      "content": user_input})
            cls._history.append({"role": "assistant", "content": tool_response})
            return tool_response

        # Fall back to Qwen
        cls._history.append({"role": "user", "content": user_input})
        if len(cls._history) > MAX_HISTORY * 2:
            cls._history = cls._history[-(MAX_HISTORY * 2):]

        try:
            response = ollama.chat(
                model=model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    *cls._history,
                ],
            )
            reply = response["message"]["content"].strip()
        except Exception as e:
            reply = f"I hit an error: {e}"

        cls._history.append({"role": "assistant", "content": reply})
        return reply

    @classmethod
    def reset(cls):
        cls._history = []
        return "Memory cleared."


# ── Quick test ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    while True:
        try:
            msg = input("You: ").strip()
            if not msg: continue
            print(f"Jarvis: {Brain.think(msg)}\n")
        except KeyboardInterrupt:
            break
