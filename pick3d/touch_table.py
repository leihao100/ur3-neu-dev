"""Measure the height correction z_offset by touching the table with the fingertips.

Run pick.py once first (any scan writes the scanned table height to table_<arm>.json). Then:

    .venv/bin/python pick3d/touch_table.py --arm right

The jaw goes to the opening it grasps with, teach mode is on: hand-guide the arm down until
both fingertips just touch the table (gripper vertical), let go, press ENTER. The TCP height
(pick.py's TCP_OFFSET) there vs the scanned table height gives z_offset, saved to
z_offset_<arm>.json and used by pick.py from then on (e.g. -0.010: the scans read 1 cm high,
or the real fingertip is 1 cm shorter than TCP_OFFSET - the correction is the same).
"""

import argparse
import dataclasses
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bimanual.config import DEFAULT_RUN_CONFIG  # noqa: E402
from bimanual.gripper import DHGripper  # noqa: E402
from pick3d.pick import OPEN_POSITION, TCP_OFFSET, jaw_for, table_file, z_offset_file  # noqa: E402

from rtde_control import RTDEControlInterface  # noqa: E402
from rtde_receive import RTDEReceiveInterface  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=("left", "right"), default="right")
    ap.add_argument("--width", type=float, default=0.06,
                    help="object width the jaw is pre-set for, m (the fingertip height depends on the opening)")
    args = ap.parse_args()
    with open(table_file(args.arm)) as f:
        t = json.load(f)
    table_raw = t.get("table_z_raw", t["table_z"] - t.get("z_offset", 0.0))
    print(f"scanned table height (raw, {t['time']}): {table_raw * 1000:+.1f} mm in the base frame")

    arm_cfg = getattr(DEFAULT_RUN_CONFIG, args.arm)
    rtde_r = RTDEReceiveInterface(arm_cfg.robot_host)
    rtde_c = RTDEControlInterface(arm_cfg.robot_host)
    rtde_c.setTcp(TCP_OFFSET)
    time.sleep(0.1)
    gripper = DHGripper(dataclasses.replace(arm_cfg.gripper, open_position=OPEN_POSITION))
    gripper.ensure_initialized()
    gripper.move_to(jaw_for(args.width))
    rtde_c.teachMode()
    try:
        samples = []
        while True:
            cmd = input("fingertips touching the table, arm released? ENTER = measure, q = finish: ").strip()
            if cmd == "q":
                break
            time.sleep(0.5)
            tcp = rtde_r.getActualTCPPose()
            samples.append(tcp[2])
            print(f"  TCP z {tcp[2] * 1000:+.1f} mm  (offset {(tcp[2] - table_raw) * 1000:+.1f} mm); "
                  "touch another spot or q")
    finally:
        rtde_c.endTeachMode()
        rtde_c.stopScript()
        gripper.shutdown()
    if not samples:
        raise SystemExit("no measurement")
    z_offset = float(np.median(samples) - table_raw)
    with open(z_offset_file(args.arm), "w") as f:
        json.dump({"z_offset": z_offset, "samples_tcp_z": samples, "table_z_raw": table_raw,
                   "jaw": jaw_for(args.width), "time": time.strftime("%Y-%m-%d %H:%M:%S")}, f, indent=2)
    print(f"z_offset {z_offset * 1000:+.1f} mm from {len(samples)} touch(es) -> {z_offset_file(args.arm)}")


if __name__ == "__main__":
    main()
