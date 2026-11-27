"""Headless view: prints loop statistics once per period; reads single keys from the terminal."""

import select
import signal
import sys
import termios
import time
import tty
from threading import Event

from bimanual.operator_commands import OperatorCommands
from bimanual.stats import InferenceStats
from bimanual.stats_format import format_snapshot


class TerminalStatsView:
    """Requires stdin to be a terminal: 'r' is read without Enter (cbreak mode)."""

    def __init__(self, stats: InferenceStats, commands: OperatorCommands, period_s: float = 1.0) -> None:
        if not sys.stdin.isatty():
            raise RuntimeError("--headless needs an interactive terminal for the 'r' key")
        self._stats = stats
        self._commands = commands
        self._period_s = period_s

    def run(self, stop_event: Event) -> None:
        signal.signal(signal.SIGINT, lambda *_: stop_event.set())
        # kill (SIGTERM) shuts down like Ctrl+C, so cameras and arms are stopped properly.
        signal.signal(signal.SIGTERM, lambda *_: stop_event.set())
        fd = sys.stdin.fileno()
        saved = termios.tcgetattr(fd)
        tty.setcbreak(fd)
        print("[Keys] r = home + park / resume inference   Ctrl+C = stop", flush=True)
        try:
            next_print = time.monotonic() + self._period_s
            while not stop_event.is_set():
                ready, _, _ = select.select([sys.stdin], [], [], 0.05)
                if ready and sys.stdin.read(1).lower() == "r":
                    self._commands.request_home_toggle()
                if time.monotonic() >= next_print:
                    next_print += self._period_s
                    snap = self._stats.snapshot()
                    if snap is not None:
                        print(format_snapshot(snap) + "\n", flush=True)
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, saved)
