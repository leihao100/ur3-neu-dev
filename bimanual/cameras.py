"""Background capture of the three RealSense cameras used by the bimanual policy."""

import time
from threading import Event, Lock, Thread
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pyrealsense2 as rs

from bimanual.config import CameraConfig
from bimanual.data_types import CameraFrames, DepthReading, WristDepth
from bimanual.wrist_depth import WristDepthEstimator

CAMERA_NAMES = ("cam_high", "cam_left_wrist", "cam_right_wrist")
WRIST_INDICES = (1, 2)  # cam_left_wrist, cam_right_wrist
FRAME_TIMEOUT_MS = 2000
REENUMERATE_TIMEOUT_S = 15.0


class CameraRig(Thread):
    """One pyrealsense2 pipeline per camera, selected by serial number. Color always; with
    wrist_depth.enabled the two wrist D405s also stream depth for WristDepthEstimator."""

    def __init__(self, config: CameraConfig) -> None:
        super().__init__(daemon=True, name="CameraRig")
        self._config = config
        self._lock = Lock()
        self._stop_event = Event()
        self._frames: Optional[CameraFrames] = None
        self._display: Optional[np.ndarray] = None
        self._wrist_depth: Optional[WristDepth] = None
        self._first_frames = Event()
        self._depth_estimator = WristDepthEstimator(config.wrist_depth)

    def wait_ready(self, timeout_s: float) -> bool:
        """True once all cameras delivered a frame; False if the thread died or timed out."""
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if self._first_frames.wait(timeout=0.1):
                return True
            if not self.is_alive():
                return False
        return False

    def latest(self) -> Optional[CameraFrames]:
        with self._lock:
            return self._frames

    def latest_wrist_depth(self) -> Optional[WristDepth]:
        with self._lock:
            return self._wrist_depth

    def latest_display(self) -> Optional[np.ndarray]:
        with self._lock:
            return self._display

    def stop(self) -> None:
        self._stop_event.set()

    def _hardware_reset(self, serial: str) -> None:
        """Re-enumerate one camera (like a replug) and wait until it is back."""
        for device in rs.context().query_devices():
            if device.get_info(rs.camera_info.serial_number) == serial:
                device.hardware_reset()
        time.sleep(2.0)
        deadline = time.monotonic() + REENUMERATE_TIMEOUT_S
        while time.monotonic() < deadline:
            if serial in [d.get_info(rs.camera_info.serial_number) for d in rs.context().query_devices()]:
                time.sleep(1.0)
                return
            time.sleep(0.5)
        raise RuntimeError(f"[Camera] RealSense {serial} did not come back after a hardware reset")

    def _start(self, serial: str, with_depth: bool) -> Tuple[rs.pipeline, float]:
        """Returns the pipeline and its depth scale (metres per unit; 0 without depth).

        A camera left streaming by a killed process answers VIDIOC_S_FMT with EIO until it is
        reset; that case gets one hardware reset and one retry."""
        try:
            return self._start_once(serial, with_depth)
        except RuntimeError as exc:
            if "Input/output error" not in str(exc):
                raise
            print(f"[Camera] {serial}: {exc}; hardware reset and retry")
            self._hardware_reset(serial)
            return self._start_once(serial, with_depth)

    def _start_once(self, serial: str, with_depth: bool) -> Tuple[rs.pipeline, float]:
        pipeline = rs.pipeline()
        config = rs.config()
        config.enable_device(serial)
        width, height = self._config.capture_size(wrist=serial != self._config.cam_high)
        fps = self._config.capture_fps
        config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
        if with_depth:
            config.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
        try:
            profile = pipeline.start(config)
        except RuntimeError as exc:
            connected = [d.get_info(rs.camera_info.serial_number) for d in rs.context().query_devices()]
            raise RuntimeError(f"[Camera] cannot start RealSense {serial}: {exc} (connected: {connected})") from exc
        scale = profile.get_device().first_depth_sensor().get_depth_scale() if with_depth else 0.0
        return pipeline, scale

    def _draw_depth(self, tile: np.ndarray, reading: DepthReading) -> None:
        x0, x1, y0, y1 = self._depth_estimator.roi_pixels(tile.shape[1], tile.shape[0])
        cv2.rectangle(tile, (x0, y0), (x1, y1), (255, 255, 0), 2)
        text = (f"d={reading.distance_m * 100:.1f}cm" if reading.distance_m is not None
                else f"d=? ({reading.valid_fraction * 100:.0f}% valid)")
        cv2.putText(tile, text, (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

    def run(self) -> None:
        serials = (self._config.cam_high, self._config.cam_left_wrist, self._config.cam_right_wrist)
        depth_on = self._config.wrist_depth.enabled
        pipelines: List[rs.pipeline] = []
        scales: List[float] = []
        try:
            for index, serial in enumerate(serials):
                pipeline, scale = self._start(serial, depth_on and index in WRIST_INDICES)
                pipelines.append(pipeline)
                scales.append(scale)
            print(f"[Camera] opened {dict(zip(CAMERA_NAMES, serials))}, wrist depth {'on' if depth_on else 'off'}")
            frame_sizes = [self._config.frame_size(wrist=index in WRIST_INDICES) for index in range(len(serials))]
            display_size = (self._config.display_width, self._config.display_height)

            while not self._stop_event.is_set():
                rgb_frames: List[np.ndarray] = []
                readings: Dict[int, DepthReading] = {}
                for index, (pipeline, scale) in enumerate(zip(pipelines, scales)):
                    frameset = pipeline.wait_for_frames(FRAME_TIMEOUT_MS)
                    bgr = np.asanyarray(frameset.get_color_frame().get_data())
                    rgb_frames.append(cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), frame_sizes[index]))
                    if scale > 0:
                        depth_m = np.asanyarray(frameset.get_depth_frame().get_data()).astype(np.float32) * scale
                        readings[index] = self._depth_estimator.measure(depth_m)
                measured_at = time.perf_counter()

                tiles = []
                for index, (name, rgb) in enumerate(zip(CAMERA_NAMES, rgb_frames)):
                    tile = cv2.resize(rgb, display_size)
                    cv2.putText(tile, name, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    if index in readings:
                        self._draw_depth(tile, readings[index])
                    tiles.append(tile)

                wrist_depth = (WristDepth(left=readings[1], right=readings[2], timestamp=measured_at)
                               if depth_on else None)
                with self._lock:
                    self._frames = CameraFrames(*rgb_frames)
                    self._display = np.hstack(tiles)
                    self._wrist_depth = wrist_depth
                self._first_frames.set()
        finally:
            for pipeline in pipelines:
                pipeline.stop()
            print("[Camera] released")
