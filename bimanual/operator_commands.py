"""Operator requests from the view (keyboard) to the control loop."""

from threading import Lock


class OperatorCommands:
    """Written by the view thread, consumed by the control loop."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._home_toggle = False

    def request_home_toggle(self) -> None:
        """'r': home and park when running; resume inference when parked."""
        with self._lock:
            self._home_toggle = True

    def take_home_toggle(self) -> bool:
        """Return True once per request and clear it."""
        with self._lock:
            requested = self._home_toggle
            self._home_toggle = False
            return requested
