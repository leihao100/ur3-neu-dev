"""Background polling of both measured gripper openings (0x0202 / 1000)."""

import time
from threading import Event, Lock, Thread
from typing import Optional, Tuple

from bimanual.arm_pair import ArmPair


class GripperOpeningMonitor(Thread):
    """Latest measured opening per arm; a failed read keeps the previous value."""

    def __init__(self, arms: ArmPair, poll_hz: float) -> None:
        super().__init__(daemon=True, name="GripperOpeningMonitor")
        self._arms = arms
        self._period_s = 1.0 / poll_hz
        self._lock = Lock()
        self._stop_event = Event()
        self._openings: Tuple[Optional[float], Optional[float]] = (None, None)

    def latest(self) -> Tuple[Optional[float], Optional[float]]:
        with self._lock:
            return self._openings

    def stop(self) -> None:
        self._stop_event.set()

    def run(self) -> None:
        while not self._stop_event.is_set():
            start = time.perf_counter()
            left = self._arms.left.read_gripper_opening()
            right = self._arms.right.read_gripper_opening()
            with self._lock:
                previous = self._openings
                self._openings = (left if left is not None else previous[0],
                                  right if right is not None else previous[1])
            remaining = self._period_s - (time.perf_counter() - start)
            if remaining > 0:
                self._stop_event.wait(remaining)
