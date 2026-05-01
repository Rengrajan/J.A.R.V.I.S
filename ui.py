"""
jarvis/ui.py
------------
Terminal chat UI using Rich.
Shows chat bubbles, status bar, and input prompt.
Works alongside voice — both feed into the same handler.
"""

from rich.console import Console
from rich.panel import Panel
from rich.text import Text
from rich.align import Align
from rich.rule import Rule
from rich import box
from datetime import datetime

console = Console()

class UI:
    def __init__(self):
        self._status = "Initializing..."
        self._messages = []

    def print_header(self):
        console.clear()
        console.print()
        title = Text("J A R V I S", style="bold cyan", justify="center")
        subtitle = Text("Local AI Assistant  ·  Qwen 14b  ·  Type or say 'Hey Jarvis'", style="dim", justify="center")
        console.print(Align.center(title))
        console.print(Align.center(subtitle))
        console.print(Rule(style="cyan dim"))
        console.print()

    def print_footer(self):
        console.print()
        console.print(Rule(style="cyan dim"))
        console.print(Align.center(Text("Goodbye!", style="dim cyan")))
        console.print()

    def set_status(self, msg: str):
        self._status = msg
        # Print status inline — simple and clean
        console.print(f"  [dim]● {msg}[/dim]")

    def add_message(self, role: str, text: str, label: str = ""):
        ts = datetime.now().strftime("%H:%M")

        if role == "you":
            header = Text(f"  You  {label}  {ts}", style="bold white")
            panel = Panel(
                Text(text, style="white"),
                border_style="blue",
                padding=(0, 2),
            )
            console.print()
            console.print(header)
            console.print(panel)

        else:
            header = Text(f"  Jarvis  {ts}", style="bold cyan")
            panel = Panel(
                Text(text, style="cyan"),
                border_style="cyan",
                padding=(0, 2),
            )
            console.print()
            console.print(header)
            console.print(panel)

        console.print()
        self._messages.append({"role": role, "text": text})

    def clear_chat(self):
        self._messages = []
        self.print_header()

    def get_input(self) -> str:
        try:
            return console.input("  [bold blue]›[/bold blue] ").strip()
        except (EOFError, KeyboardInterrupt):
            return "exit"
