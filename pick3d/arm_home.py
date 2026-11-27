"""Home pose of each arm for the pick3d / agent scripts (parked arm, preflight, ur3_real.sh home).

pick3d/home_<arm>.json, when present, overrides bimanual/config.py's home_joints; that one stays the
start pose of the teleoperation / policy episodes and is not changed here.

    .venv/bin/python pick3d/arm_home.py --arm both           # show the homes and how far each arm is from it
    .venv/bin/python pick3d/arm_home.py --arm right --set    # the arm's current joints become its home
"""

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HERE = os.path.dirname(os.path.abspath(__file__))


def path(arm):
    return os.path.join(HERE, f"home_{arm}.json")


def get(arm) -> np.ndarray:
    if os.path.exists(path(arm)):
        with open(path(arm)) as f:
            return np.array(json.load(f)["joints"], float)
    from bimanual.config import DEFAULT_RUN_CONFIG
    return np.array(getattr(DEFAULT_RUN_CONFIG, arm).home_joints, float)


def current(arm) -> np.ndarray:
    from bimanual.config import DEFAULT_RUN_CONFIG
    from rtde_receive import RTDEReceiveInterface
    r = RTDEReceiveInterface(getattr(DEFAULT_RUN_CONFIG, arm).robot_host)
    q = np.array(r.getActualQ())
    r.disconnect()
    return q


def set_current(arm) -> np.ndarray:
    from pick3d import ur3_ik
    q = current(arm)
    why = ur3_ik.config_ok(q)
    if why:
        raise SystemExit(f"{arm} arm: not set - the current pose is {why} (the motion code only accepts elbow-up poses)")
    old = get(arm)
    with open(path(arm), "w") as f:
        json.dump({"arm": arm, "joints": q.tolist(), "previous": old.tolist(),
                   "time": time.strftime("%Y-%m-%d %H:%M:%S")}, f, indent=1)
    print(f"{arm} arm: home set to its current joints {np.round(np.degrees(q), 1).tolist()} deg "
          f"(was {np.round(np.degrees(old), 1).tolist()}; largest change {np.degrees(np.max(np.abs(q - old))):.1f} deg) "
          f"-> {os.path.basename(path(arm))}")
    return q


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", choices=("left", "right", "both"), default="both")
    ap.add_argument("--set", action="store_true", help="make the current joints the home pose")
    args = ap.parse_args()
    for arm in (("left", "right") if args.arm == "both" else (args.arm,)):
        if args.set:
            set_current(arm)
        else:
            q, h = current(arm), get(arm)
            src = os.path.basename(path(arm)) if os.path.exists(path(arm)) else "bimanual/config.py"
            print(f"{arm} arm: home {np.round(np.degrees(h), 1).tolist()} deg ({src}); now "
                  f"{np.degrees(np.max(np.abs(q - h))):.1f} deg from it")


if __name__ == "__main__":
    main()
