"""Nearest-surface distance from one wrist D405 depth image."""

from typing import Tuple

import numpy as np

from bimanual.config import WristDepthConfig
from bimanual.data_types import DepthReading


class WristDepthEstimator:
    def __init__(self, config: WristDepthConfig) -> None:
        self._config = config

    def roi_pixels(self, width: int, height: int) -> Tuple[int, int, int, int]:
        x0, x1, y0, y1 = self._config.roi
        return int(x0 * width), int(x1 * width), int(y0 * height), int(y1 * height)

    def measure(self, depth_m: np.ndarray) -> DepthReading:
        """depth_m: (H, W) float32 metres, 0 = invalid."""
        height, width = depth_m.shape
        x0, x1, y0, y1 = self.roi_pixels(width, height)
        roi = depth_m[y0:y1, x0:x1]
        valid = roi[roi > 0]
        fraction = valid.size / roi.size
        if fraction < self._config.min_valid_fraction:
            return DepthReading(distance_m=None, valid_fraction=fraction)
        return DepthReading(distance_m=float(np.percentile(valid, self._config.percentile)), valid_fraction=fraction)
