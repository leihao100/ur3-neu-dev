"""Per-step joint target limiting for one arm."""

from dataclasses import dataclass

import numpy as np

UR3_JOINT_LIMIT_RAD = 2.0 * np.pi


@dataclass(frozen=True)
class LimitResult:
    ok: bool  # False: target rejected, do not command
    target: np.ndarray  # (6,) limited absolute target
    raw_step: np.ndarray  # (6,) requested target - current, rad
    scaled: bool  # True if the step was scaled down
    reason: str


class JointStepLimiter:
    """Rejects non-finite targets and scales the whole step so no joint moves more than max_step_rad."""

    def __init__(self, max_step_rad: float) -> None:
        self._max_step_rad = max_step_rad

    def limit(self, q_now: np.ndarray, q_target: np.ndarray) -> LimitResult:
        if not np.all(np.isfinite(q_target)):
            return LimitResult(False, q_now, np.zeros(6), False, "non-finite target")

        raw_step = q_target - q_now
        largest = float(np.max(np.abs(raw_step)))
        scaled = largest > self._max_step_rad
        step = raw_step * (self._max_step_rad / largest) if scaled else raw_step
        target = np.clip(q_now + step, -UR3_JOINT_LIMIT_RAD, UR3_JOINT_LIMIT_RAD)
        return LimitResult(True, target, raw_step, scaled, "scaled" if scaled else "ok")
