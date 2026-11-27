"""Record a calibration session while you hand-guide the arm; samples are picked afterwards.

Teach mode is on. Move the gripper through varied poses with the board in the wrist
view (and in the D435i view), PAUSE ~1 s at each pose, keep going; Q stops. Every
frame's board detections, flange pose and TCP speed are saved (+ an mp4 to review).

    .venv/bin/python pick3d/calib_record.py --arm right          # record
    .venv/bin/python pick3d/calib_handeye.py --arm right --recording <rec.npz>
    .venv/bin/python pick3d/calib_high.py --arm right --recording <rec.npz>

Only frames where the arm is at rest are used: images and RTDE poses are read tens of
ms apart, which is mm-level error while moving and none while still.
"""

import argparse
import os
import sys
import time
from dataclasses import dataclass
from typing import List, Optional

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bimanual.config import DEFAULT_RUN_CONFIG  # noqa: E402
from pick3d.calib_common import BoardCam, make_board, mean_T, pose_to_T, rot_deg  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
STILL_LIN = 0.002  # m/s
STILL_ANG = 0.01  # rad/s
MIN_STILL_FRAMES = 5  # ~0.33 s at 15 fps
EDGE_FRAMES = 1  # dropped at both ends of a still segment (settling)


# ---------------------------------------------------------------- selection (pure)

@dataclass
class Sample:
    T_base_flange: np.ndarray
    T_wrist_board: np.ndarray
    T_high_board: Optional[np.ndarray]
    frames: int
    reproj: float


def still_segments(rec, need_high: bool, max_wrist_dist: float) -> List[Sample]:
    """One averaged sample per run of consecutive at-rest frames with good detections."""
    spd = rec["speed"]
    good = ((np.linalg.norm(spd[:, :3], axis=1) < STILL_LIN) & (np.linalg.norm(spd[:, 3:], axis=1) < STILL_ANG)
            & np.isfinite(rec["wrist_reproj"]) & (rec["wrist_dist"] < max_wrist_dist))
    if need_high:
        good &= np.isfinite(rec["high_reproj"])
    samples, i, n = [], 0, len(good)
    while i < n:
        if not good[i]:
            i += 1
            continue
        j = i
        while j < n and good[j]:
            j += 1
        idx = np.arange(i + EDGE_FRAMES, j - EDGE_FRAMES)
        if len(idx) >= MIN_STILL_FRAMES:
            samples.append(Sample(
                mean_T([pose_to_T(p) for p in rec["flange"][idx]]),
                mean_T(rec["wrist_T"][idx]),
                mean_T(rec["high_T"][idx]) if need_high else None,
                len(idx), float(np.mean(rec["wrist_reproj"][idx]))))
        i = j
    return samples


def pose_distance(a: np.ndarray, b: np.ndarray) -> float:
    """10 deg of rotation ~ 5 cm of translation ~ 1 unit."""
    return rot_deg(a[:3, :3].T @ b[:3, :3]) / 10.0 + np.linalg.norm(a[:3, 3] - b[:3, 3]) / 0.05


def diverse(samples: List[Sample], max_n: int = 40, min_sep: float = 0.5) -> List[Sample]:
    """Farthest-point selection on flange pose; drops near-duplicate poses."""
    if not samples:
        return []
    pool = sorted(samples, key=lambda s: s.reproj)
    chosen = [pool.pop(0)]
    while pool and len(chosen) < max_n:
        d = [min(pose_distance(s.T_base_flange, c.T_base_flange) for c in chosen) for s in pool]
        k = int(np.argmax(d))
        if d[k] < min_sep:
            break
        chosen.append(pool.pop(k))
    return chosen


def rotation_coverage(Ts) -> np.ndarray:
    R0 = Ts[0][:3, :3]
    rv = np.array([cv2.Rodrigues(R0.T @ T[:3, :3])[0].ravel() for T in Ts])
    return np.degrees(np.linalg.svd(rv - rv.mean(0), compute_uv=False)) / np.sqrt(len(rv))


def load_samples(path: str, square: float, need_high: bool, max_wrist_dist: float = 0.30) -> List[Sample]:
    """Recording -> diverse at-rest samples, board translations rescaled to `square`."""
    rec = dict(np.load(path))
    scale = square / float(rec["square"])
    for k in ("wrist_T", "high_T"):
        rec[k] = rec[k].copy()
        rec[k][:, :3, 3] *= scale
    rec["wrist_dist"] = np.linalg.norm(rec["wrist_T"][:, :3, 3], axis=1)
    segs = still_segments(rec, need_high, max_wrist_dist)
    chosen = diverse(segs)
    cov = rotation_coverage([s.T_base_flange for s in chosen]) if len(chosen) > 1 else np.zeros(3)
    print(f"recording {os.path.basename(path)}: {len(rec['t'])} frames, {len(segs)} still segments, "
          f"{len(chosen)} diverse samples; rotation coverage {np.round(cov, 1).tolist()} deg")
    return chosen


# ---------------------------------------------------------------- recording

def main():
    from rtde_control import RTDEControlInterface
    from rtde_receive import RTDEReceiveInterface

    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=("left", "right"), default="right")
    ap.add_argument("--square", type=float, default=0.030)
    ap.add_argument("--no-high", action="store_true", help="wrist camera only (hand-eye only)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    board = make_board(args.square)
    arm_cfg = getattr(DEFAULT_RUN_CONFIG, args.arm)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out = args.out or os.path.join(HERE, "recordings", f"calib_{args.arm}_{stamp}.npz")
    os.makedirs(os.path.dirname(out), exist_ok=True)

    wrist = BoardCam(getattr(DEFAULT_RUN_CONFIG.cameras, f"cam_{args.arm}_wrist"), board)
    high = None if args.no_high else BoardCam(DEFAULT_RUN_CONFIG.cameras.cam_high, board)
    rtde_r = RTDEReceiveInterface(arm_cfg.robot_host)
    rtde_c = RTDEControlInterface(arm_cfg.robot_host)
    rtde_c.setTcp([0.0] * 6)  # poses are flange poses
    rtde_c.teachMode()
    video = cv2.VideoWriter(out.replace(".npz", ".mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 15,
                            (1280 if high else 640, 360))

    nan_T = np.full((4, 4), np.nan)
    log = {k: [] for k in ("t", "flange", "speed", "wrist_T", "wrist_reproj", "high_T", "high_reproj")}
    still_run, segments = 0, 0
    try:
        while True:
            w_img = wrist.read()
            h_img = high.read() if high else None
            flange = rtde_r.getActualTCPPose()
            speed = rtde_r.getActualTCPSpeed()
            wv, wd, winfo = wrist.detect(w_img)
            hv, hd, hinfo = high.detect(h_img) if high else (None, None, "")
            log["t"].append(time.monotonic())
            log["flange"].append(flange)
            log["speed"].append(speed)
            log["wrist_T"].append(wd.T if wd else nan_T)
            log["wrist_reproj"].append(wd.reproj if wd else np.nan)
            log["high_T"].append(hd.T if hd else nan_T)
            log["high_reproj"].append(hd.reproj if hd else np.nan)

            still = np.linalg.norm(speed[:3]) < STILL_LIN and np.linalg.norm(speed[3:]) < STILL_ANG
            usable = still and wd is not None and wd.dist < 0.30 and (high is None or hd is not None)
            still_run = still_run + 1 if usable else 0
            if still_run == MIN_STILL_FRAMES + 2 * EDGE_FRAMES:
                segments += 1  # live estimate; selection redoes this offline

            color = (0, 255, 0) if usable else ((0, 200, 255) if still else (0, 0, 255))
            cv2.putText(wv, "wrist " + winfo, (15, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
            cv2.putText(wv, f"poses {segments}  {'HOLD' if usable else ('still' if still else 'moving')}  "
                            "Q=stop", (15, 85), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
            views = [cv2.resize(wv, (640, 360))]
            if high:
                cv2.putText(hv, "D435i " + hinfo, (15, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                            (0, 255, 0) if hd else (0, 0, 255), 2)
                views.insert(0, cv2.resize(hv, (640, 360)))
            frame = np.hstack(views)
            video.write(frame)
            cv2.imshow("calib recording (pause ~1 s at each pose)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        rtde_c.endTeachMode()
        rtde_c.stopScript()
        wrist.stop()
        if high:
            high.stop()
        video.release()
        cv2.destroyAllWindows()
        np.savez(out, **{k: np.array(v) for k, v in log.items()}, square=args.square, arm=args.arm)
        print(f"saved {out} ({len(log['t'])} frames, ~{segments} held poses) and the .mp4")


if __name__ == "__main__":
    main()
