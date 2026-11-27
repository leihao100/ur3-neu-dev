"""
ur3_wrist_depth_probe.py — 实时打印两个腕部 D405 的测距（只读相机，不连机械臂）

用于校准 ur3_bimanual_inference_approach.py 的 --depth-far-m / --depth-near-m：
用示教器把手臂移到“应开始减速”的高度和“即将夹取”的高度，读下面打印的距离。
距离 = 手指尖下方中间区域（WristDepthConfig.roi）有效深度的第 10 百分位，即最近表面。

    cd ur3-neu-dev
    .venv/bin/python ur3_wrist_depth_probe.py            # Ctrl+C 停止
"""

import dataclasses
import signal
import time
from types import FrameType
from typing import Optional

from bimanual.cameras import CameraRig
from bimanual.config import DEFAULT_RUN_CONFIG

PRINT_PERIOD_S = 0.2


def _raise_keyboard_interrupt(signum: int, frame: Optional[FrameType]) -> None:
    raise KeyboardInterrupt


def main() -> None:
    # kill (SIGTERM) stops like Ctrl+C, so the RealSense pipelines are stopped, not left streaming.
    signal.signal(signal.SIGTERM, _raise_keyboard_interrupt)
    cameras = dataclasses.replace(DEFAULT_RUN_CONFIG.cameras,
                                  wrist_depth=dataclasses.replace(DEFAULT_RUN_CONFIG.cameras.wrist_depth, enabled=True))
    rig = CameraRig(cameras)
    rig.start()
    if not rig.wait_ready(10.0):
        raise SystemExit("cameras not ready")
    print(f"ROI {cameras.wrist_depth.roi} (x0, x1, y0, y1 fractions), percentile {cameras.wrist_depth.percentile:g}")
    try:
        while True:
            depth = rig.latest_wrist_depth()
            if depth is not None:
                parts = []
                for name, reading in (("left", depth.left), ("right", depth.right)):
                    value = f"{reading.distance_m * 100:6.1f} cm" if reading.distance_m is not None else "     ? cm"
                    parts.append(f"{name} {value} ({reading.valid_fraction * 100:3.0f}% valid)")
                print("   ".join(parts), flush=True)
            time.sleep(PRINT_PERIOD_S)
    except KeyboardInterrupt:
        pass
    finally:
        rig.stop()
        rig.join(timeout=3)


if __name__ == "__main__":
    main()
