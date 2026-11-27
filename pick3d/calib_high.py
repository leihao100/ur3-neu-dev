"""Locate the top D435i (cam_high) in an arm's base frame through the ChArUco board.

Leave the board where both cameras see it. The wrist D405 (hand-eye calibrated by
calib_handeye.py) gives board-in-base; the D435i gives board-in-camera; together
they give camera-in-base.

    .venv/bin/python pick3d/calib_high.py --arm right                          # interactive
    .venv/bin/python pick3d/calib_high.py --arm right --recording <rec.npz>    # from calib_record.py

Interactive: teach mode is on; hand-guide the arm to 4-8 poses where the wrist camera
sees the board (15-30 cm), let go, SPACE at each, Q to solve.
"""

import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bimanual.config import DEFAULT_RUN_CONFIG  # noqa: E402
from pick3d.calib_common import BoardCam, make_board, mean_T, pose_to_T, rot_deg  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
MAX_WRIST_DIST = 0.30
HIGH_AVG_FRAMES = 30


def capture(args, board, T_flange_wrist):
    """Interactive SPACE-per-pose capture -> (board-in-base list, board-in-D435i list)."""
    from rtde_control import RTDEControlInterface
    from rtde_receive import RTDEReceiveInterface

    arm_cfg = getattr(DEFAULT_RUN_CONFIG, args.arm)
    high = BoardCam(DEFAULT_RUN_CONFIG.cameras.cam_high, board)
    wrist = BoardCam(getattr(DEFAULT_RUN_CONFIG.cameras, f"cam_{args.arm}_wrist"), board)
    rtde_r = RTDEReceiveInterface(arm_cfg.robot_host)
    rtde_c = RTDEControlInterface(arm_cfg.robot_host)
    rtde_c.setTcp([0.0] * 6)  # getActualTCPPose() = flange pose
    rtde_c.teachMode()

    high_hist, base_board, high_board = [], [], []
    try:
        while True:
            hv, hd, hinfo = high.detect(high.read())
            wv, wd, winfo = wrist.detect(wrist.read())
            high_hist = (high_hist + [hd.T])[-HIGH_AVG_FRAMES:] if hd else []
            wrist_ok = wd is not None and wd.dist < MAX_WRIST_DIST
            for v, txt, ok in ((hv, "D435i " + hinfo, hd is not None), (wv, "wrist " + winfo, wrist_ok)):
                cv2.putText(v, txt, (15, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0) if ok else (0, 0, 255), 2)
            cv2.putText(wv, f"{len(base_board)} samples  SPACE=capture  Q=solve", (15, 85),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
            cv2.imshow("cam_high calib (left: D435i, right: wrist)",
                       np.hstack([cv2.resize(hv, (640, 360)), cv2.resize(wv, (640, 360))]))
            key = cv2.waitKey(1) & 0xFF
            if key == ord(" "):
                moving = np.linalg.norm(rtde_r.getActualTCPSpeed()[:3]) > 0.001
                if not wrist_ok or len(high_hist) < 5 or moving:
                    print(f"not captured: wrist_ok={wrist_ok} D435i_frames={len(high_hist)} moving={moving}")
                    continue
                base_board.append(pose_to_T(rtde_r.getActualTCPPose()) @ T_flange_wrist @ wd.T)
                high_board.append(mean_T(high_hist))
                print(f"captured {len(base_board)}")
            elif key == ord("q"):
                break
    finally:
        rtde_c.endTeachMode()
        rtde_c.stopScript()
        high.stop()
        wrist.stop()
        cv2.destroyAllWindows()
    return base_board, high_board


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=("left", "right"), default="right")
    ap.add_argument("--square", type=float, default=0.030)
    ap.add_argument("--marker", type=float, default=None, help="default square * 22/30")
    ap.add_argument("--dict", default="DICT_5X5_100")
    ap.add_argument("--recording", default=None, help="calib_record.py .npz instead of interactive capture")
    args = ap.parse_args()
    board = make_board(args.square, args.marker, dictionary=args.dict)
    with open(os.path.join(HERE, f"handeye_{args.arm}.json")) as f:
        T_flange_wrist = np.array(json.load(f)["T_flange_cam"])
    out = os.path.join(HERE, f"cam_high_{args.arm}.json")

    if args.recording:
        from pick3d.calib_record import load_samples
        samples = load_samples(args.recording, args.square, need_high=True, max_wrist_dist=MAX_WRIST_DIST)
        base_board = [s.T_base_flange @ T_flange_wrist @ s.T_wrist_board for s in samples]
        high_board = [s.T_high_board for s in samples]
    else:
        base_board, high_board = capture(args, board, T_flange_wrist)

    if len(base_board) < 3:
        raise SystemExit(f"need at least 3 samples, got {len(base_board)}")
    T_base_board = mean_T(base_board)
    T_high_board = mean_T(high_board)
    T_base_high = T_base_board @ np.linalg.inv(T_high_board)

    pos_mm = 1000 * np.linalg.norm([T[:3, 3] - T_base_board[:3, 3] for T in base_board], axis=1)
    rot = [rot_deg(T_base_board[:3, :3].T @ T[:3, :3]) for T in base_board]
    print(f"board in base from wrist views: position spread mean {pos_mm.mean():.1f} mm, "
          f"max {pos_mm.max():.1f} mm; rotation spread max {max(rot):.2f} deg")
    print(f"D435i in base (m): {np.round(T_base_high[:3, 3], 3).tolist()}, "
          f"distance to board {np.linalg.norm(T_high_board[:3, 3]):.2f} m")
    with open(out, "w") as f:
        json.dump({"arm": args.arm, "T_base_camhigh": T_base_high.tolist(),
                   "board_spread_mm_mean": float(pos_mm.mean())}, f, indent=2)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
