"""Rolling loop statistics written by the control thread and read by the display."""

from collections import deque
from dataclasses import dataclass
from threading import Lock
from typing import Deque, Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class StatsSample:
    loop_ms: float
    infer_ms: Optional[float]  # set only on steps that queried the server
    status: str
    left_step_deg: Tuple[float, ...]
    right_step_deg: Tuple[float, ...]
    left_gripper: float
    right_gripper: float


@dataclass(frozen=True)
class StatsSnapshot:
    step_count: int
    loop_ms: float
    loop_hz: float
    infer_ms: float  # mean over chunk queries in the window, 0 if none yet
    infer_max_ms: float
    last: StatsSample


def to_degrees(step_rad: np.ndarray) -> Tuple[float, ...]:
    return tuple(float(v) for v in np.rad2deg(step_rad))


class InferenceStats:
    def __init__(self, window: int) -> None:
        self._lock = Lock()
        self._loop_ms: Deque[float] = deque(maxlen=window)
        self._infer_ms: Deque[float] = deque(maxlen=window)
        self._step_count = 0
        self._last: Optional[StatsSample] = None

    def record(self, sample: StatsSample) -> None:
        with self._lock:
            self._loop_ms.append(sample.loop_ms)
            if sample.infer_ms is not None:
                self._infer_ms.append(sample.infer_ms)
            self._step_count += 1
            self._last = sample

    def snapshot(self) -> Optional[StatsSnapshot]:
        with self._lock:
            if self._last is None:
                return None
            loop_ms = float(np.mean(self._loop_ms))
            infer = np.asarray(self._infer_ms) if self._infer_ms else np.zeros(1)
            return StatsSnapshot(
                step_count=self._step_count,
                loop_ms=loop_ms,
                loop_hz=1000.0 / loop_ms if loop_ms > 0 else 0.0,
                infer_ms=float(infer.mean()),
                infer_max_ms=float(infer.max()),
                last=self._last,
            )
