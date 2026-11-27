"""ChArUco detection and rigid-transform helpers shared by the calibration scripts."""

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np
import pyrealsense2 as rs

from pick3d import rs_util

MIN_CORNERS = 12  # of 24 on the 7x5 board
MAX_REPROJ_PX = 1.0


def make_board(square: float, marker: Optional[float] = None, squares: Tuple[int, int] = (7, 5),
               dictionary: str = "DICT_5X5_100"):
    """The printed board (board.png / charuco_7x5_30mm_A4.pdf): marker = square * 22/30 by default."""
    return cv2.aruco.CharucoBoard(tuple(squares), square, marker or square * 22 / 30,
                                  cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary)))


def pose_to_T(pose: Sequence[float]) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = cv2.Rodrigues(np.asarray(pose[3:], dtype=np.float64))[0]
    T[:3, 3] = pose[:3]
    return T


def mean_T(Ts) -> np.ndarray:
    """Average of rigid transforms: mean translation, SVD-projected mean rotation."""
    U, _, Vt = np.linalg.svd(np.sum([T[:3, :3] for T in Ts], axis=0))
    T = np.eye(4)
    T[:3, :3] = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
    T[:3, 3] = np.mean([T[:3, 3] for T in Ts], axis=0)
    return T


def rot_deg(R: np.ndarray) -> float:
    return float(np.degrees(np.linalg.norm(cv2.Rodrigues(R)[0])))


@dataclass
class Detection:
    T: np.ndarray  # camera -> board, 4x4
    reproj: float  # RMS px
    corners: int

    @property
    def dist(self) -> float:
        return float(np.linalg.norm(self.T[:3, 3]))


class BoardCam:
    """One RealSense color stream + ChArUco pose. SDK coeffs follow OpenCV's model (checked on D405/D435i)."""

    def __init__(self, serial: str, board, width: int = 1280, height: int = 720, fps: int = 15):
        self.pipe = rs.pipeline()
        cfg = rs.config()
        cfg.enable_device(serial)
        cfg.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
        profile = rs_util.start(self.pipe, cfg, serial)
        i = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        self.K = np.array([[i.fx, 0, i.ppx], [0, i.fy, i.ppy], [0, 0, 1]])
        self.dist = np.array(i.coeffs)
        self.board = board
        self.detector = cv2.aruco.CharucoDetector(board)

    def read(self) -> np.ndarray:
        return np.asanyarray(rs_util.wait_frames(self.pipe, 10000).get_color_frame().get_data())

    def detect(self, img: np.ndarray):
        """(image with overlay, Detection or None if below MIN_CORNERS / above MAX_REPROJ_PX, info string)."""
        vis = img.copy()
        corners, ids, _, _ = self.detector.detectBoard(img)
        n = 0 if ids is None else len(ids)
        if n < MIN_CORNERS:
            return vis, None, f"corners {n} < {MIN_CORNERS}"
        obj, imgp = self.board.matchImagePoints(corners, ids)
        ok, rvec, tvec = cv2.solvePnP(obj, imgp, self.K, self.dist)
        if not ok:
            return vis, None, "solvePnP failed"
        proj, _ = cv2.projectPoints(obj, rvec, tvec, self.K, self.dist)
        reproj = float(np.sqrt(np.mean(np.sum((proj - imgp) ** 2, axis=-1))))
        cv2.drawFrameAxes(vis, self.K, self.dist, rvec, tvec, 0.05, 3)
        T = np.eye(4)
        T[:3, :3] = cv2.Rodrigues(rvec)[0]
        T[:3, 3] = tvec.ravel()
        det = Detection(T, reproj, n)
        info = f"corners {n} reproj {reproj:.2f}px dist {det.dist * 100:.0f}cm"
        if reproj > MAX_REPROJ_PX:
            return vis, None, info + " (reproj too high)"
        return vis, det, info

    def stop(self):
        self.pipe.stop()
