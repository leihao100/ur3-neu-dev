"""Eye-in-hand calibration of a wrist D405 against the UR3 flange (TCP set to zero here).

Fix a ChArUco board on the table. The script puts the arm in teach mode: hand-guide it
to 15-20 varied poses (tilt the wrist +-30 deg, change height), let go, press SPACE at
each, Q to solve.

    .venv/bin/python pick3d/calib_handeye.py --arm right
    .venv/bin/python pick3d/calib_handeye.py --arm right --recording <rec.npz>   # from calib_record.py
"""

import argparse
import json
import os
import sys

import cv2
import numpy as np
import pyrealsense2 as rs
from rtde_control import RTDEControlInterface
from rtde_receive import RTDEReceiveInterface

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pick3d import rs_util  # noqa: E402

# arm -> (robot host, wrist D405 serial), as in bimanual/config.py
ARMS = {"right": ("192.168.0.112", "261122275392"), "left": ("192.168.0.113", "261122276163")}
MIN_CORNERS = 12  # of 24
MAX_REPROJ_PX = 1.0
MAX_BOARD_DIST = 0.30  # m; farther boards give degree-level PnP error
# 1280x720 for sharper corners; the D405 color stream is the left imager, so the
# extrinsic is the same at 640x480 (what pick.py uses).
CAPTURE_W, CAPTURE_H = 1280, 720


def pose_to_T(pose):
    T = np.eye(4)
    T[:3, :3] = cv2.Rodrigues(np.asarray(pose[3:], dtype=np.float64))[0]
    T[:3, 3] = pose[:3]
    return T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=ARMS, default="right")
    ap.add_argument("--squares", type=int, nargs=2, default=(7, 5), help="squares X Y")
    ap.add_argument("--square", type=float, default=0.030, help="square side, m (measure the print!)")
    ap.add_argument("--marker", type=float, default=None,
                    help="marker side, m (default: square * 22/30, the ratio board.png was generated with)")
    ap.add_argument("--dict", default="DICT_5X5_100")
    ap.add_argument("--out", default=None)
    ap.add_argument("--recording", default=None,
                    help="calib_record.py .npz: use its at-rest, diverse samples instead of capturing")
    ap.add_argument("--samples", default=None,
                    help="re-solve from a saved handeye_<arm>_samples.npz instead of capturing "
                         "(board translations are rescaled to --square)")
    args = ap.parse_args()
    if args.marker is None:
        args.marker = args.square * 22 / 30
    out = args.out or os.path.join(os.path.dirname(__file__), f"handeye_{args.arm}.json")
    _, serial = ARMS[args.arm]

    if args.recording:
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        from pick3d.calib_record import load_samples
        samples = load_samples(args.recording, args.square, need_high=False, max_wrist_dist=MAX_BOARD_DIST)
        T_base_tcp_list = [s.T_base_flange for s in samples]
        T_cam_board_list = [s.T_wrist_board for s in samples]
    elif args.samples:
        data = np.load(args.samples)
        T_base_tcp_list = list(data["T_base_flange"])
        T_cam_board_list = list(data["T_cam_board"])
        scale = args.square / float(data["square"])
        for T in T_cam_board_list:
            T[:3, 3] *= scale
        print(f"loaded {len(T_base_tcp_list)} samples, board translations x{scale:.3f}")
    else:
        T_base_tcp_list, T_cam_board_list = capture(args, serial)
        samples = os.path.join(os.path.dirname(out), f"handeye_{args.arm}_samples.npz")
        np.savez(samples, T_base_flange=np.array(T_base_tcp_list), T_cam_board=np.array(T_cam_board_list),
                 square=args.square)
        print(f"saved raw samples {samples}")
    solve(args, serial, out, T_base_tcp_list, T_cam_board_list)


def capture(args, serial):
    host, _ = ARMS[args.arm]
    rtde_r = RTDEReceiveInterface(host)
    rtde_c = RTDEControlInterface(host)
    rtde_c.setTcp([0.0] * 6)  # getActualTCPPose() = flange pose
    rtde_c.teachMode()

    pipe = rs.pipeline()
    cfg = rs.config()
    cfg.enable_device(serial)
    cfg.enable_stream(rs.stream.color, CAPTURE_W, CAPTURE_H, rs.format.bgr8, 15)
    profile = rs_util.start(pipe, cfg, serial)
    intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
    K = np.array([[intr.fx, 0, intr.ppx], [0, intr.fy, intr.ppy], [0, 0, 1]])
    dist = np.array(intr.coeffs)

    board = cv2.aruco.CharucoBoard(tuple(args.squares), args.square, args.marker,
                                   cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, args.dict)))
    detector = cv2.aruco.CharucoDetector(board)

    T_base_tcp_list, T_cam_board_list = [], []
    try:
        while True:
            img = np.asanyarray(rs_util.wait_frames(pipe).get_color_frame().get_data())
            vis = img.copy()
            found = False
            corners, ids, marker_corners, marker_ids = detector.detectBoard(img)
            if marker_ids is not None:
                cv2.aruco.drawDetectedMarkers(vis, marker_corners, marker_ids)
            n_markers = 0 if marker_ids is None else len(marker_ids)
            n_corners = 0 if ids is None else len(ids)
            cv2.putText(vis, f"markers {n_markers}/17  corners {n_corners}/24", (10, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            reproj = float("nan")
            if ids is not None and len(ids) >= MIN_CORNERS:
                obj_pts, img_pts = board.matchImagePoints(corners, ids)
                found, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, K, dist)
                if found:
                    proj, _ = cv2.projectPoints(obj_pts, rvec, tvec, K, dist)
                    reproj = float(np.sqrt(np.mean(np.sum((proj - img_pts) ** 2, axis=-1))))
                    found = reproj < MAX_REPROJ_PX and np.linalg.norm(tvec) < MAX_BOARD_DIST
                    cv2.drawFrameAxes(vis, K, dist, rvec, tvec, 0.05)
                    cv2.putText(vis, f"reproj {reproj:.2f}px  dist {np.linalg.norm(tvec) * 100:.0f}cm", (10, 75),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            cv2.putText(vis, f"{len(T_base_tcp_list)} samples  SPACE=capture  Q=solve",
                        (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0) if found else (0, 0, 255), 2)
            cv2.imshow("handeye", cv2.resize(vis, (960, 540)))
            key = cv2.waitKey(1) & 0xFF
            moving = np.linalg.norm(rtde_r.getActualTCPSpeed()[:3]) > 0.001
            if key == ord(" ") and found and moving:
                print("not captured: arm still moving - let go and wait 1 s")
            elif key == ord(" ") and found:
                T_base_tcp_list.append(pose_to_T(rtde_r.getActualTCPPose()))
                T_cb = np.eye(4)
                T_cb[:3, :3] = cv2.Rodrigues(rvec)[0]
                T_cb[:3, 3] = tvec.ravel()
                T_cam_board_list.append(T_cb)
                print(f"captured {len(T_base_tcp_list)}")
            elif key == ord(" "):
                print(f"not captured: markers {n_markers}, corners {n_corners} (need >= {MIN_CORNERS}), "
                      f"reproj {reproj:.2f}px (need < {MAX_REPROJ_PX}), board must be < {MAX_BOARD_DIST * 100:.0f} cm")
            elif key == ord("q"):
                break
    finally:
        rtde_c.endTeachMode()
        rtde_c.stopScript()
        pipe.stop()
        cv2.destroyAllWindows()
    return T_base_tcp_list, T_cam_board_list


def solve(args, serial, out, T_base_tcp_list, T_cam_board_list):
    if len(T_base_tcp_list) < 8:
        raise SystemExit(f"need at least 8 samples, got {len(T_base_tcp_list)}")

    # Try every OpenCV method; the board is static, so its origin in base must agree
    # across samples - keep the method with the smallest spread.
    best = None
    for name in ("TSAI", "PARK", "HORAUD", "ANDREFF", "DANIILIDIS"):
        R, t = cv2.calibrateHandEye([T[:3, :3] for T in T_base_tcp_list], [T[:3, 3] for T in T_base_tcp_list],
                                    [T[:3, :3] for T in T_cam_board_list], [T[:3, 3] for T in T_cam_board_list],
                                    method=getattr(cv2, f"CALIB_HAND_EYE_{name}"))
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = t.ravel()
        origins = np.array([(Tb @ T @ Tc)[:3, 3] for Tb, Tc in zip(T_base_tcp_list, T_cam_board_list)])
        spread = 1000 * np.linalg.norm(origins - origins.mean(0), axis=1)
        print(f"{name:10s} spread mean {spread.mean():6.2f} mm  max {spread.max():6.2f} mm")
        if best is None or spread.mean() < best[1].mean():
            best = (name, spread, T)
    name, spread_mm, T_flange_cam = best
    # Rotation coverage: spread of the flange orientations along 3 principal axes.
    R0 = T_base_tcp_list[0][:3, :3]
    rotvecs = np.array([cv2.Rodrigues(R0.T @ T[:3, :3])[0].ravel() for T in T_base_tcp_list])
    cover = np.degrees(np.linalg.svd(rotvecs - rotvecs.mean(0), compute_uv=False)) / np.sqrt(len(rotvecs))
    print(f"rotation coverage (deg, 3 axes): {np.round(cover, 1).tolist()}"
          + ("  <- too little: tilt about the other axes" if cover.min() < 10 else ""))
    print(f"per-sample spread (mm): {np.round(spread_mm, 1).tolist()}")
    print(f"best {name}: T_flange_cam =\n{np.round(T_flange_cam, 4)}")
    print(f"board origin spread: mean {spread_mm.mean():.2f} mm, max {spread_mm.max():.2f} mm (want < 3 mm)")

    with open(out, "w") as f:
        json.dump({"arm": args.arm, "serial": serial, "T_flange_cam": T_flange_cam.tolist(),
                   "spread_mm_mean": float(spread_mm.mean())}, f, indent=2)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
