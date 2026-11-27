"""Motion guard of the pick / survey scripts: the arms work on the table in FRONT of their bases and
never swing round to the back.

Three limits, each checked before a move starts (a move that breaks one is refused, nothing moves):
  - the fingertips stay in front of the base line: y <= BACK_Y in the arm's own base frame (the table is
    at y < 0; both arms are mounted with the same orientation, x along the line through the two bases);
  - the base joint stays inside BASE_RANGE: the range the front workspace needs (+ ~10 deg). Beyond it
    the arm points backwards;
  - the last wrist joint stays within WRIST3_TURN of its home value and WRIST3_ABS of zero: the wrist
    cable winds up otherwise, and the joint's own limit is +-360 deg.
The scene parsing uses the same BACK_Y, so nothing behind the base line is offered as reachable.

    .venv/bin/python pick3d/guard.py --arm both     # where each arm is now against the limits (read only)
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

BACK_Y = 0.08  # m; fingertips / targets farther back than this (base frame y) are behind the base line
# deg, absolute base joint. Poses of the front workspace (reach 0.18-0.46 m, y <= BACK_Y, tool down, any of
# the grasp yaws) need right -32..176 and left -175..34 (pick3d/guard.py --sweep).
BASE_RANGE = {"right": (-45.0, 190.0), "left": (-190.0, 45.0)}
WRIST3_TURN = 270.0  # deg from its home value
WRIST3_ABS = 345.0  # deg from zero (the controller stops at 360)
CHECK_EVERY = 5  # joint-path samples between two fingertip checks (8 ms apart: every 4 cm at 1 m/s)


def in_front(xy, base_xy=(0.0, 0.0)) -> bool:
    """A table point (in a frame parallel to the arm's base frame) is not behind that arm's base line."""
    return float(xy[1]) - float(base_xy[1]) <= BACK_Y


def point_problem(p, what="the target") -> str:
    """'' if the point (arm base frame) is in front of the base line, else why not."""
    if float(p[1]) > BACK_Y:
        return (f"{what} at ({p[0]:+.2f}, {p[1]:+.2f}) is behind the arm's base line (y > {BACK_Y:+.2f} m): "
                "the arm would have to swing round to the back")
    return ""


def joints_problem(arm, q, home=None) -> str:
    """'' if the joints (rad) are inside the guard's ranges, else why not."""
    lo, hi = BASE_RANGE[arm]
    b, w = float(np.degrees(q[0])), float(np.degrees(q[5]))
    if not lo <= b <= hi:
        return (f"base joint {b:+.0f} deg outside {lo:+.0f}..{hi:+.0f} deg: the {arm} arm would point "
                "backwards")
    if abs(w) > WRIST3_ABS:
        return f"last wrist joint {w:+.0f} deg, beyond +-{WRIST3_ABS:.0f} deg (its limit is 360)"
    if home is not None and abs(w - float(np.degrees(home[5]))) > WRIST3_TURN:
        return (f"last wrist joint {w:+.0f} deg, more than {WRIST3_TURN:.0f} deg from its home "
                f"{np.degrees(home[5]):+.0f} deg: the wrist cable would wind up")
    return ""


def path_problem(arm, Q, tcp_T=None, home=None) -> str:
    """'' if a joint path (n x 6, rad) stays inside the guard, else the first violation. tcp_T: flange ->
    fingertip, to check the fingertip's y as well."""
    Q = np.asarray(Q, float).reshape(-1, 6)
    if home is None:
        from pick3d import arm_home
        home = arm_home.get(arm)
    lo, hi = np.radians(BASE_RANGE[arm])
    bad = np.where((Q[:, 0] < lo) | (Q[:, 0] > hi) | (np.abs(Q[:, 5]) > np.radians(WRIST3_ABS))
                   | (np.abs(Q[:, 5] - home[5]) > np.radians(WRIST3_TURN)))[0]
    if len(bad):
        return f"sample {bad[0] + 1} of {len(Q)}: " + joints_problem(arm, Q[bad[0]], home)
    if tcp_T is not None:
        from pick3d import ur3_ik
        for k in sorted(set(range(0, len(Q), CHECK_EVERY)) | {len(Q) - 1}):
            p = ur3_ik.fk(Q[k], tcp_T)[:3, 3]
            if p[1] > BACK_Y:
                return f"sample {k + 1} of {len(Q)}: " + point_problem(p, "the fingertips")
    return ""


def sweep(arm):
    """The joint ranges the front workspace needs (for setting BASE_RANGE after a change of mounting)."""
    import cv2
    from pick3d import arm_home, pick, ur3_ik, ur3_reach
    tcp = ur3_ik.pose_T(pick.TCP_OFFSET)
    q0 = arm_home.get(arm)
    T0 = ur3_ik.fk(q0, tcp)
    lo, hi = np.full(6, np.inf), np.full(6, -np.inf)
    for x in np.arange(-0.46, 0.47, 0.06):
        for y in np.arange(-0.46, BACK_Y + 1e-6, 0.06):
            for z in (0.03, 0.10, 0.20):
                if not 0.18 < np.hypot(x, y) < min(0.46, ur3_reach.table_limit(z)):
                    continue
                for yaw in (0.0, np.pi / 2, -np.pi / 2):
                    T = T0.copy()
                    T[:3, 3] = [x, y, z]
                    T[:3, :3] = cv2.Rodrigues(np.array([0.0, 0.0, yaw]))[0] @ T0[:3, :3]
                    try:
                        q = np.degrees(ur3_ik.ik_reach(T, q0, tcp))
                    except ur3_ik.IKError:
                        continue
                    lo, hi = np.minimum(lo, q), np.maximum(hi, q)
    return lo, hi


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", choices=["left", "right", "both"], default="both")
    ap.add_argument("--sweep", action="store_true", help="print the joint ranges the front workspace needs")
    args = ap.parse_args()
    from pick3d import arm_home, pick, ur3_ik
    for arm in ("left", "right") if args.arm == "both" else (args.arm,):
        if args.sweep:
            lo, hi = sweep(arm)
            print(f"{arm} arm, front workspace: base joint {lo[0]:+.0f}..{hi[0]:+.0f} deg (guard "
                  f"{BASE_RANGE[arm][0]:+.0f}..{BASE_RANGE[arm][1]:+.0f}), last wrist joint {lo[5]:+.0f}..{hi[5]:+.0f} deg")
            continue
        q = arm_home.current(arm)
        p = ur3_ik.fk(q, ur3_ik.pose_T(pick.TCP_OFFSET))[:3, 3]
        why = joints_problem(arm, q, arm_home.get(arm)) or point_problem(p, "the fingertips")
        print(f"{arm} arm: base joint {np.degrees(q[0]):+.0f} deg (guard {BASE_RANGE[arm][0]:+.0f}.."
              f"{BASE_RANGE[arm][1]:+.0f}), last wrist joint {np.degrees(q[5]):+.0f} deg, fingertips y {p[1]:+.2f} m "
              f"(guard <= {BACK_Y:+.2f}) -> " + (f"OUTSIDE: {why}" if why else "inside the guard"))


if __name__ == "__main__":
    main()
