"""Main-thread view interface: blocks until stop_event is set or the user stops the run."""

from threading import Event
from typing import Protocol


class StatusView(Protocol):
    def run(self, stop_event: Event) -> None: ...
