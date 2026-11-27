"""UR3 reach for a vertical (straight-down) tool: how far from the base axis the TCP can go at a height.

The limit depends strongly on height (the arm folds over to reach low), so a single radius
is both too strict at grasp height and too loose at look height. REACH_TABLE was computed by
numeric IK on the UR3 (CB3) DH model with the TCP 0.215 m out along flange z, tool z pointing
down, any yaw; regenerate it (after changing the TCP) with:

    .venv/bin/python -m pick3d.ur3_reach
"""

from typing import Sequence

import numpy as np

TCP_Z = 0.215
INNER = 0.15  # m; keep out of the base column
MAX_REACH = 0.50  # m; flat horizontal limit used when HEIGHT_AWARE is False
HEIGHT_AWARE = False  # True: use REACH_TABLE (the real tool-down limit shrinks with height)
MARGIN = 0.02  # m; stay off the fully stretched (singular) boundary
# (TCP z in the base frame [m], max horizontal TCP distance from the base axis [m])
REACH_TABLE = np.array([
    (-0.04, 0.542),
    (-0.02, 0.537),
    (0.00, 0.531),
    (0.02, 0.524),
    (0.04, 0.516),
    (0.06, 0.506),
    (0.08, 0.496),
    (0.10, 0.484),
    (0.12, 0.471),
    (0.14, 0.457),
    (0.16, 0.440),
    (0.18, 0.422),
    (0.20, 0.401),
    (0.22, 0.377),
    (0.24, 0.350),
    (0.26, 0.317),
    (0.28, 0.277),
    (0.30, 0.220),
    (0.32, 0.000),
    (0.34, 0.000),
    (0.36, 0.000),
])


def limit(z: float) -> float:
    """Max horizontal TCP distance: MAX_REACH, or (HEIGHT_AWARE) the table value at TCP height z minus MARGIN."""
    if not HEIGHT_AWARE:
        return MAX_REACH
    zs, rs = REACH_TABLE[:, 0], REACH_TABLE[:, 1]
    if z > zs[-1]:
        return 0.0
    return float(np.interp(z, zs, rs)) - MARGIN


def table_limit(z: float) -> float:
    """The real tool-down limit at TCP height z (REACH_TABLE minus MARGIN), regardless of HEIGHT_AWARE.
    For choosing among candidate poses; the pass/fail check is check()."""
    zs, rs = REACH_TABLE[:, 0], REACH_TABLE[:, 1]
    return 0.0 if z > zs[-1] else float(np.interp(z, zs, rs)) - MARGIN


def check(pose: Sequence[float]) -> str:
    """'' if the vertical-tool TCP pose is inside the reach model, else the reason."""
    r = float(np.hypot(pose[0], pose[1]))
    lim = limit(pose[2])
    if r < INNER:
        return f"{r:.2f} m from the base axis, inside the {INNER} m base column"
    if r > lim:
        if HEIGHT_AWARE:
            return f"{r:.2f} m from the base at height {pose[2]:.2f} m; max there is {lim:.2f} m"
        return f"{r:.2f} m from the base (horizontal); max {lim:.2f} m"
    return ""


# ---------------------------------------------------------------- table generation (numeric IK)

_D = [0.1519, 0, 0, 0.11235, 0.08535, 0.0819]
_A = [0, -0.24365, -0.21325, 0, 0, 0]
_AL = [np.pi / 2, 0, 0, np.pi / 2, -np.pi / 2, 0]


def _fk(q, tcp_z=TCP_Z):
    T = np.eye(4)
    for i in range(6):
        ct, st, ca, sa = np.cos(q[i]), np.sin(q[i]), np.cos(_AL[i]), np.sin(_AL[i])
        T = T @ np.array([[ct, -st * ca, st * sa, _A[i] * ct], [st, ct * ca, -ct * sa, _A[i] * st],
                          [0, sa, ca, _D[i]], [0, 0, 0, 1]])
    tcp = np.eye(4)
    tcp[2, 3] = tcp_z
    return T @ tcp


def _reachable(p, seeds, tcp_z):
    import cv2
    Rt = np.diag([1.0, -1.0, -1.0])  # tool z down; yaw is free (TCP xy of a vertical tool does not depend on it)

    def err(q):
        T = _fk(q, tcp_z)
        return np.r_[T[:3, 3] - p, cv2.Rodrigues(Rt.T @ T[:3, :3])[0].ravel()]
    for q in seeds:
        q = np.array(q, float)
        for _ in range(150):
            e = err(q)
            if np.linalg.norm(e) < 1e-7:
                break
            J = np.column_stack([(err(q + dq) - e) / 1e-6 for dq in np.eye(6) * 1e-6])
            q = q - np.linalg.solve(J.T @ J + 1e-5 * np.eye(6), J.T @ e)
        T = _fk(q, tcp_z)
        if np.linalg.norm(T[:3, 3] - p) < 1e-5 and np.allclose(T[:3, :3], Rt, atol=1e-5):
            return True
    return False


def compute_table(zs, tcp_z=TCP_Z):
    rng = np.random.default_rng(0)
    seeds = [np.r_[rng.uniform(-np.pi, np.pi), rng.uniform(-np.pi, 0), rng.uniform(-2.8, 2.8),
                   rng.uniform(-np.pi, np.pi, 3)] for _ in range(40)]
    rows = []
    for z in zs:
        lo, hi = 0.15, 0.75
        if not _reachable(np.array([0.0, -lo, z]), seeds, tcp_z):
            rows.append((z, 0.0))
            continue
        for _ in range(14):
            m = (lo + hi) / 2
            lo, hi = (m, hi) if _reachable(np.array([0.0, -m, z]), seeds, tcp_z) else (lo, m)
        rows.append((z, lo))
    return np.array(rows)


if __name__ == "__main__":
    table = compute_table(np.round(np.arange(-0.04, 0.361, 0.02), 3))
    print("REACH_TABLE = np.array([")
    for z, r in table:
        print(f"    ({z:.2f}, {r:.3f}),")
    print("])")
