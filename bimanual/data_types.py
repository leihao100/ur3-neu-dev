"""Value types passed between the bimanual client modules."""

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass(frozen=True)
class ArmState:
    joints: np.ndarray  # (6,) float64, rad
    gripper: float  # 0.0 open, 1.0 closed


@dataclass(frozen=True)
class BimanualState:
    left: ArmState
    right: ArmState


@dataclass(frozen=True)
class CameraFrames:
    # RGB uint8, (H, W, 3) per CameraConfig.frame_size (wrist size may differ from cam_high)
    cam_high: np.ndarray
    cam_left_wrist: np.ndarray
    cam_right_wrist: np.ndarray


@dataclass(frozen=True)
class DepthReading:
    distance_m: Optional[float]  # None: too few valid pixels in the ROI
    valid_fraction: float


@dataclass(frozen=True)
class WristDepth:
    left: DepthReading
    right: DepthReading
    timestamp: float  # time.perf_counter() when measured


@dataclass(frozen=True)
class ArmAction:
    joints: np.ndarray  # (6,) float64, absolute target, rad
    gripper: float  # raw model output, nominally [0, 1]


@dataclass(frozen=True)
class BimanualAction:
    left: ArmAction
    right: ArmAction
    inferred: bool  # True if this step triggered a server round trip
    latency_ms: float
