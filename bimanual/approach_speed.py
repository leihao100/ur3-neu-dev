"""Playback speed that slows down as a gripper close approaches.

Two target sources, the slower one wins, then a slew-rate limit:
- model: rows between the playback cursor and the first predicted open -> closed gripper row;
- depth: wrist D405 distance to the nearest surface below the fingertips.
Only arms whose gripper is open count (a held object sits in front of the wrist camera).
"""

from typing import List, Optional, Sequence, Tuple

import numpy as np

from bimanual.chunk_track import ChunkTrack
from bimanual.config import ApproachSlowdownConfig
from bimanual.data_types import DepthReading, WristDepth


class GraspApproachSpeed:
    def __init__(self, config: ApproachSlowdownConfig, fast_speed: float, gripper_threshold: float,
                 gripper_columns: Sequence[int]) -> None:
        self._config = config
        self._fast = fast_speed
        self._threshold = gripper_threshold
        self._columns = tuple(gripper_columns)
        self._speed = fast_speed

    @property
    def speed(self) -> float:
        return self._speed

    def reset(self, speed: Optional[float] = None) -> None:
        self._speed = self._fast if speed is None else speed

    def _ramp(self, value: float, slow_at: float, fast_at: float) -> float:
        if value >= fast_at:
            return self._fast
        if value <= slow_at:
            return self._config.slow_speed
        return self._config.slow_speed + (value - slow_at) / (fast_at - slow_at) * (self._fast - self._config.slow_speed)

    def rows_to_close(self, track: ChunkTrack, grippers_closed: Tuple[bool, ...]) -> Optional[float]:
        """Rows from the cursor to the first row whose gripper channel exceeds the threshold,
        over arms whose gripper is currently open; None if no close is predicted in the chunk."""
        start = int(np.ceil(track.cursor))
        if start > track.last_row:
            return None
        nearest: Optional[float] = None
        for column, closed in zip(self._columns, grippers_closed):
            if closed:
                continue
            ahead = np.nonzero(track.actions[start:, column] > self._threshold)[0]
            if ahead.size:
                rows = start + int(ahead[0]) - track.cursor
                nearest = rows if nearest is None else min(nearest, rows)
        return nearest

    def target_speed(self, rows_to_close: Optional[float]) -> float:
        """Model source."""
        if rows_to_close is None:
            return self._fast
        return self._ramp(rows_to_close, self._config.slow_full_rows, self._config.slow_start_rows)

    def depth_target_speed(self, depth: Optional[WristDepth], grippers_closed: Tuple[bool, ...], now: float) -> float:
        """Depth source. A missing, stale, or invalid reading of an open arm counts as near."""
        cfg = self._config
        readings: Tuple[Optional[DepthReading], ...] = (None, None) if depth is None else (depth.left, depth.right)
        fresh = depth is not None and now - depth.timestamp <= cfg.depth_max_age_s
        speeds: List[float] = []
        for reading, closed in zip(readings, grippers_closed):
            if closed:
                continue
            if not fresh or reading is None or reading.distance_m is None:
                speeds.append(cfg.slow_speed)
            else:
                speeds.append(self._ramp(reading.distance_m, cfg.depth_near_m, cfg.depth_far_m))
        return min(speeds) if speeds else self._fast

    def update(self, track: ChunkTrack, grippers_closed: Tuple[bool, ...], depth: Optional[WristDepth],
               now: float, dt_s: float) -> float:
        targets = [self._fast]
        if self._config.use_model:
            targets.append(self.target_speed(self.rows_to_close(track, grippers_closed)))
        if self._config.use_depth:
            targets.append(self.depth_target_speed(depth, grippers_closed, now))
        step = self._config.speed_slew_per_s * dt_s
        self._speed += float(np.clip(min(targets) - self._speed, -step, step))
        return self._speed
