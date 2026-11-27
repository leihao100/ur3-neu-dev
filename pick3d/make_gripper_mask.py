"""Build a pixel mask of the gripper fingers in the wrist D405 view.

The jaw is opened to --open-position (must match OPEN_POSITION, the state pick.py scans in). Point the camera at
something farther than --near-thresh (lift the arm so the table is > 30 cm away, nothing else near the
gripper), then: +/- adjust the threshold, SPACE saves, Q quits.

    .venv/bin/python pick3d/make_gripper_mask.py --arm right
"""

import argparse
import dataclasses
import os
import sys

import cv2
import numpy as np
import pyrealsense2 as rs

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bimanual.config import DEFAULT_RUN_CONFIG  # noqa: E402
from bimanual.gripper import DHGripper  # noqa: E402
from pick3d import rs_util  # noqa: E402

N_FRAMES = 30  # rolling window; a pixel is gripper if near in >= 30% of it


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=("left", "right"), default="right")
    ap.add_argument("--near-thresh", type=float, default=0.18, help="m; closer than this = gripper (fingers are ~0.09-0.15 m)")
    ap.add_argument("--dilate", type=int, default=12, help="px margin around the fingers")
    ap.add_argument("--no-gripper", action="store_true", help="do not initialize/open the jaw")
    ap.add_argument("--open-position", type=int, default=1000, help="permille; must match OPEN_POSITION in pick.py")
    args = ap.parse_args()
    arm_cfg = getattr(DEFAULT_RUN_CONFIG, args.arm)
    serial = getattr(DEFAULT_RUN_CONFIG.cameras, f"cam_{args.arm}_wrist")
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"gripper_mask_{args.arm}.png")

    if not args.no_gripper:
        gripper = DHGripper(dataclasses.replace(arm_cfg.gripper, open_position=args.open_position))
        gripper.initialize()
        gripper.open_jaw()
        gripper.shutdown()

    pipe = rs.pipeline()
    cfg = rs.config()
    cfg.enable_device(serial)
    cfg.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
    cfg.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    profile = rs_util.start(pipe, cfg, serial)
    scale = profile.get_device().first_depth_sensor().get_depth_scale()
    align = rs.align(rs.stream.color)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * args.dilate + 1, 2 * args.dilate + 1))

    history = []
    thresh = args.near_thresh
    try:
        while True:
            frames = align.process(rs_util.wait_frames(pipe))
            color = np.asanyarray(frames.get_color_frame().get_data())
            z = np.asanyarray(frames.get_depth_frame().get_data()) * scale
            history.append((z > 0) & (z < thresh))
            history = history[-N_FRAMES:]
            mask = (np.mean(history, axis=0) >= 0.3).astype(np.uint8) * 255
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))  # drop speckle
            mask = cv2.dilate(mask, kernel)

            vis = color.copy()
            vis[mask > 0] = (0.5 * vis[mask > 0] + [0, 0, 127]).astype(np.uint8)
            cv2.putText(vis, f"thresh {thresh:.2f} m  masked {100 * np.mean(mask > 0):.1f}%  "
                             "+/- thresh  SPACE save  Q quit", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            cv2.imshow("gripper mask (red = removed)", vis)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("+"), ord("=")):
                thresh += 0.01
                history.clear()
            elif key == ord("-"):
                thresh = max(0.08, thresh - 0.01)
                history.clear()
            elif key == ord(" ") and len(history) == N_FRAMES:
                cv2.imwrite(out, mask)
                cv2.imwrite(out.replace(".png", "_preview.png"), vis)
                print(f"saved {out} ({100 * np.mean(mask > 0):.1f}% of pixels masked, thresh {thresh:.2f} m)")
            elif key == ord("q"):
                break
    finally:
        pipe.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
