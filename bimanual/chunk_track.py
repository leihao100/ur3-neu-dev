"""One action chunk with a fractional playback cursor."""

import math

import numpy as np

from bimanual.policy_client import GRIPPER_COLUMNS


class ChunkTrack:
    def __init__(self, actions: np.ndarray, start_row: float) -> None:
        self.actions = actions  # (horizon, 14)
        self.cursor = min(max(start_row, 0.0), float(actions.shape[0] - 1))

    @property
    def last_row(self) -> int:
        return self.actions.shape[0] - 1

    def sample(self) -> np.ndarray:
        """Row at the cursor, linearly interpolated. Past the last row, joints continue at the
        final row-to-row velocity (an old chunk keeps moving during a cross-fade) and
        grippers hold their last value."""
        if self.cursor > self.last_row:
            overshoot = self.cursor - self.last_row
            row = self.actions[-1] + overshoot * (self.actions[-1] - self.actions[-2])
            row[list(GRIPPER_COLUMNS)] = self.actions[-1][list(GRIPPER_COLUMNS)]
            return row
        lower = int(math.floor(self.cursor))
        upper = min(lower + 1, self.last_row)
        fraction = self.cursor - lower
        return (1.0 - fraction) * self.actions[lower] + fraction * self.actions[upper]

    def advance(self, rows: float) -> None:
        self.cursor += rows
