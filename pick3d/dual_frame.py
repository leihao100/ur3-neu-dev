"""The two arms in one frame: the left arm's base in the right arm's base frame.

Both top-camera calibrations (cam_high_right.json, cam_high_left.json: the D435i in each arm's base
frame, made by calib_high_auto.py from that arm's wrist camera) see the same camera, so

    T_right_left = T_right_camhigh @ inv(T_left_camhigh)

Each calibration is ~2 cm off, so the arms agree on a table point to ~2-3 cm; the wrist re-scan of
every pick absorbs that. A dual_frame.json next to this file overrides the computation (sim tests,
a frame measured some other way, or one the agent corrected from handovers - "learned", used only
while it is newer than both top-camera calibrations).

    .venv/bin/python pick3d/dual_frame.py        # print the frame and its sanity checks
    .venv/bin/python pick3d/dual_frame.py --measured 0.72 [--y 0 --yaw 0] [--derive-left-camera]
        # a measured frame: base centres this far apart along the right base's x axis, bases parallel;
        # the height difference from the wrist-measured table heights; --derive-left-camera also writes
        # cam_high_left.json = inv(T_right_left) @ cam_high_right.json (old one kept)

A "measured" dual_frame.json is always used (the bases do not move when a camera does).
"""

import argparse
import json
import os
import shutil
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OVERRIDE = os.path.join(HERE, "dual_frame.json")


def _cam(arm):
    path = os.path.join(HERE, f"cam_high_{arm}.json")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} is missing: calibrate the top camera from the {arm} wrist first "
                                f"(ARM={arm} scripts/ur3_real.sh calib)")
    with open(path) as f:
        return np.array(json.load(f)["T_base_camhigh"])


def load(path=None):
    """-> (T_right_left 4x4, source). Raises FileNotFoundError with what to do."""
    if path is None and os.path.exists(OVERRIDE):
        with open(OVERRIDE) as f:
            d = json.load(f)
        cams = [os.path.join(HERE, f"cam_high_{a}.json") for a in ("right", "left")]
        if d.get("source", "").startswith("learned") and any(os.path.exists(c) and os.path.getmtime(c) > os.path.getmtime(OVERRIDE)
                                                    for c in cams):
            print(f"note: {OVERRIDE} is older than a top-camera calibration: not used")
        else:
            path = OVERRIDE
    if path:
        with open(path) as f:
            d = json.load(f)
        if os.path.abspath(path) == os.path.abspath(OVERRIDE):  # refined from the runs (pick3d/rsi.py)
            import sys
            if os.path.dirname(HERE) not in sys.path:  # run as a script: pick3d is not a package yet
                sys.path.insert(0, os.path.dirname(HERE))
            from pick3d import rsi
            fc = rsi.frame_correction()
            if fc is not None:
                return fc[0], f"{os.path.basename(path)} ({fc[1]}; file: {d.get('source', '')[:60]})"
        return np.array(d["T_right_left"]), os.path.basename(path) + (f" ({d['source']})" if d.get("source") else "")
    return _cam("right") @ np.linalg.inv(_cam("left")), "cam_high_right.json + cam_high_left.json"


def to_arm(T_right_left, arm, p):
    """A pick.py target point [x, y, h, z] (right-base frame) in `arm`'s base frame."""
    if arm == "right":
        return list(map(float, p))
    q = np.linalg.inv(T_right_left) @ np.array([p[0], p[1], p[3], 1.0])
    return [float(q[0]), float(q[1]), float(p[2]), float(q[2])]


def measured(distance, y=0.0, yaw_deg=0.0):
    tables = {}
    for a in ("right", "left"):
        with open(os.path.join(HERE, f"table_{a}.json")) as f:
            tables[a] = float(json.load(f)["table_z"])
    T = np.eye(4)
    c, s = np.cos(np.radians(yaw_deg)), np.sin(np.radians(yaw_deg))
    T[:2, :2] = [[c, -s], [s, c]]
    T[:3, 3] = [distance, y, tables["right"] - tables["left"]]  # the same table under both
    return T, tables


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--measured", type=float, metavar="M", help="base centre distance (m) along the right base x")
    ap.add_argument("--y", type=float, default=0.0, help="--measured: left base offset along the right base y (m)")
    ap.add_argument("--yaw", type=float, default=0.0, help="--measured: left base turned about z (deg)")
    ap.add_argument("--derive-left-camera", action="store_true")
    args = ap.parse_args()
    if args.measured:
        old, old_src = load()
        T, tables = measured(args.measured, args.y, args.yaw)
        with open(OVERRIDE, "w") as f:
            json.dump({"T_right_left": T.tolist(), "source": f"measured: base centres {args.measured} m apart along the "
                       f"right base x, y {args.y} m, yaw {args.yaw} deg; height from the wrist-measured tables {tables}",
                       "before": old.tolist(), "before_source": old_src, "time": time.strftime("%Y-%m-%d %H:%M:%S")},
                      f, indent=1)
        print(f"wrote {OVERRIDE}; it moves the left base by {np.linalg.norm(T[:3, 3] - old[:3, 3]) * 1000:.0f} mm "
              f"from the previous frame ({old_src})")
        if args.derive_left_camera:
            path = os.path.join(HERE, "cam_high_left.json")
            if os.path.exists(path):
                backup = path.replace(".json", time.strftime(".%Y%m%d_%H%M%S.json"))
                shutil.copy(path, backup)
                print(f"old {os.path.basename(path)} kept as {os.path.basename(backup)}")
            T_cam = np.linalg.inv(T) @ _cam("right")
            with open(path, "w") as f:
                json.dump({"arm": "left", "T_base_camhigh": T_cam.tolist(),
                           "method": "dual_frame.py: inv(measured T_right_left) @ cam_high_right",
                           "time": time.strftime("%Y-%m-%d %H:%M:%S")}, f, indent=1)
            print(f"wrote {path}")
    T, source = load()
    yaw = np.degrees(np.arctan2(T[1, 0], T[0, 0]))
    tilt = np.degrees(np.arccos(np.clip(T[2, 2], -1, 1)))
    print(f"left arm base in the right arm's base frame (from {source}):")
    print(f"  position ({T[0, 3]:+.3f}, {T[1, 3]:+.3f}, {T[2, 3]:+.3f}) m, {np.hypot(T[0, 3], T[1, 3]):.3f} m apart")
    print(f"  turned {yaw:+.1f} deg about z; base z axes {tilt:.1f} deg apart (both on one table: ~0)")
    if tilt > 3 or abs(T[2, 3]) > 0.05:
        print("  WARNING: the arms do not look like they stand on one level table: check the calibrations")


if __name__ == "__main__":
    main()
