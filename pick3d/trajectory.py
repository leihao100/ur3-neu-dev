"""Smooth, continuous, human-like Cartesian trajectories for streaming with servoL (pure numpy).

Waypoints -> one C1 path (corners rounded with quadratic Bezier arcs, no stops except where a
waypoint demands rest) -> a time-optimal speed profile under the speed / acceleration limits of
each segment, the centripetal limit on arcs and a tool rotation-speed limit -> smoothed twice
with a moving average, which bounds jerk and gives the bell-shaped speed of a human reach
(cf. minimum-jerk, Flash & Hogan 1985). Averaging never raises the peak speed or
acceleration, so the limits still hold; slow zones are entered early enough that the
smoothing cannot carry travel speed into them.

Output: TCP poses [x, y, z, rx, ry, rz] at a fixed period, rotvecs kept continuous.
"""

from dataclasses import dataclass
from typing import List, Sequence

import numpy as np

DT = 0.008  # s; UR RTDE servo period (125 Hz on CB3)
SMOOTH_S = 0.15  # s; moving-average window (applied twice)
MAX_ROT_SPEED = 2.0  # rad/s; tool orientation change rate
PATH_DS = 0.001  # m; path sampling step
DUP_POS = 0.0005  # m
DUP_ROT = 0.0035  # rad
A_T, A_N = 0.8, 0.6  # shares of the acceleration limit: tangential, centripetal (0.8^2 + 0.6^2 = 1)


@dataclass(frozen=True)
class Point:
    pose: Sequence[float]  # [x, y, z, rx, ry, rz]
    v: float  # speed limit of the motion into this point, m/s
    a: float  # acceleration limit, m/s^2
    stop: bool = False  # reached at rest


# ---------------------------------------------------------------- rotations

def exp_so3(r) -> np.ndarray:
    r = np.asarray(r, dtype=np.float64)
    th = np.linalg.norm(r)
    if th < 1e-12:
        return np.eye(3)
    k = r / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def log_so3(R) -> np.ndarray:
    c = np.clip((np.trace(R) - 1) / 2, -1.0, 1.0)
    th = np.arccos(c)
    if th < 1e-9:
        return np.zeros(3)
    if np.pi - th < 1e-6:  # near pi: axis from the symmetric part
        k = np.sqrt(np.maximum((np.diag(R) + 1) / 2, 0.0))
        i = int(np.argmax(k))
        k[(i + 1) % 3] *= np.sign(R[i, (i + 1) % 3] + 1e-12)
        k[(i + 2) % 3] *= np.sign(R[i, (i + 2) % 3] + 1e-12)
        return th * k / np.linalg.norm(k)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return th * w / (2 * np.sin(th))


def rotvec_near(r, ref) -> np.ndarray:
    """The rotvec equivalent to r (same rotation) closest to ref, so streamed rotvecs never jump."""
    r = np.asarray(r, dtype=np.float64)
    th = np.linalg.norm(r)
    if th < 1e-9:
        return r
    k = r / th
    cands = [k * (th + 2 * np.pi * n) for n in (-2, -1, 0, 1, 2)]
    return min(cands, key=lambda c: np.linalg.norm(c - ref))


def slerp(R0, R1, s) -> np.ndarray:
    return R0 @ exp_so3(log_so3(R0.T @ R1) * s)


def rot_angle(R0, R1) -> float:
    return float(np.linalg.norm(log_so3(R0.T @ R1)))


# ---------------------------------------------------------------- path geometry

def _dedupe(points: Sequence[Point], start_pose) -> List[Point]:
    out, prev = [], list(start_pose)
    for p in points:
        same = (np.linalg.norm(np.subtract(p.pose[:3], prev[:3])) < DUP_POS
                and rot_angle(exp_so3(p.pose[3:]), exp_so3(prev[3:])) < DUP_ROT)
        if same:
            if out and p.stop:
                out[-1] = Point(out[-1].pose, out[-1].v, out[-1].a, True)
            continue
        out.append(p)
        prev = list(p.pose)
    return out


def _sample_line(a, b, ds):
    n = max(1, int(np.ceil(np.linalg.norm(b - a) / ds)))
    return [a + (b - a) * (k / n) for k in range(1, n + 1)]


def _sample_bezier(a, c, b, ds):
    n = max(2, int(np.ceil((np.linalg.norm(c - a) + np.linalg.norm(b - c)) / ds)))
    return [(1 - t) ** 2 * a + 2 * (1 - t) * t * c + t ** 2 * b for t in (k / n for k in range(1, n + 1))]


def build_path(points: Sequence[Point], start_pose, max_blend=0.03, blend_fraction=0.4, ds=PATH_DS):
    """Dense path samples. Returns (xyz (N,3), segment index (N,) into points, vertex sample indices
    (len(points)+1: start, then one per point), the deduped points)."""
    pts = _dedupe(points, start_pose)
    P = [np.asarray(start_pose[:3], float)] + [np.asarray(p.pose[:3], float) for p in pts]
    n = len(P) - 1
    L = [np.linalg.norm(P[i + 1] - P[i]) for i in range(n)]
    xyz, seg, vtx = [P[0]], [0], [0]
    cur = P[0]
    for v in range(1, n):  # rounded corner at vertex v (= pts[v-1]) unless it must be at rest
        u_in = (P[v] - P[v - 1]) / max(L[v - 1], 1e-12)
        u_out = (P[v + 1] - P[v]) / max(L[v], 1e-12)
        r = 0.0 if pts[v - 1].stop else min(max_blend, blend_fraction * min(L[v - 1], L[v]))
        if r < 0.001 or L[v - 1] < 1e-9 or L[v] < 1e-9:
            r = 0.0
        A, B = P[v] - r * u_in, P[v] + r * u_out
        for q in _sample_line(cur, A, ds) if np.linalg.norm(A - cur) > 1e-9 else []:
            xyz.append(q)
            seg.append(v - 1)
        if r > 0:
            arc = _sample_bezier(A, P[v], B, ds)
            half = len(arc) // 2
            for k, q in enumerate(arc):
                xyz.append(q)
                seg.append(v - 1 if k < half else v)
                if k == half - 1:
                    vtx.append(len(xyz) - 1)
            cur = B
        else:
            vtx.append(len(xyz) - 1)
            cur = A
    for q in _sample_line(cur, P[n], ds) if np.linalg.norm(P[n] - cur) > 1e-9 else []:
        xyz.append(q)
        seg.append(n - 1)
    vtx.append(len(xyz) - 1)
    return np.array(xyz), np.array(seg), vtx, pts


# ---------------------------------------------------------------- time parametrisation

def _moving_average(x, w):
    """Moving average over w samples, padded with the end values (so it starts exactly at x[0]
    and ends exactly at x[-1]); the output is longer than x by the ramp-in/out it adds."""
    k = np.ones(w) / w
    xp = np.r_[np.full(w, x[0]), x, np.full(w, x[-1])]
    return np.convolve(xp, k, mode="valid")


def build(points: Sequence[Point], start_pose, max_blend=0.03, blend_fraction=0.4,
          dt=DT, smooth_s=SMOOTH_S, max_rot_speed=MAX_ROT_SPEED):
    """Streamable trajectory: (poses (M,6) every dt, info dict). Empty poses if nothing to do."""
    xyz, seg, vtx, pts = build_path(points, start_pose, max_blend, blend_fraction)
    if not pts:
        return np.zeros((0, 6)), {}
    N = len(xyz)
    ds = np.r_[0.0, np.linalg.norm(np.diff(xyz, axis=0), axis=1)]
    s = np.cumsum(ds)
    if s[-1] < 0.001:  # (almost) pure rotation: no path to stream along; the caller uses moveL
        return np.zeros((0, 6)), {"rotation_only": True}
    # Short hops get a shorter window (the bell shape scales with the move; a fixed window would
    # dominate a 4 cm scan step).
    smooth_s = float(np.clip(0.5 * s[-1] / max(p.v for p in pts), 0.04, smooth_s))

    # Orientation along the path: slerp between consecutive vertices by arc length.
    Rv = [exp_so3(start_pose[3:])] + [exp_so3(p.pose[3:]) for p in pts]
    Rs = []
    for i in range(N):
        j = max(1, int(np.searchsorted(vtx, i, side="left")))
        j = min(j, len(vtx) - 1)
        s0, s1 = s[vtx[j - 1]], s[vtx[j]]
        f = 0.0 if s1 - s0 < 1e-12 else np.clip((s[i] - s0) / (s1 - s0), 0, 1)
        Rs.append(slerp(Rv[j - 1], Rv[j], f))

    # Per-sample limits: the segment's own (v, a), centripetal limit on arcs, rotation rate.
    # Acceleration budget split so tangential (A_T) and centripetal (A_N) combine to <= a.
    vmax = np.array([pts[k].v for k in seg])
    amax = np.array([pts[k].a for k in seg])
    if N > 2:
        d1 = np.gradient(xyz, s + 1e-12 * np.arange(N), axis=0)
        d2 = np.gradient(d1, s + 1e-12 * np.arange(N), axis=0)
        kappa = np.linalg.norm(np.cross(d1, d2), axis=1) / np.maximum(np.linalg.norm(d1, axis=1) ** 3, 1e-9)
        vmax = np.minimum(vmax, np.sqrt(A_N * amax / np.maximum(kappa, 1e-9)))
    dth = np.r_[0.0, [rot_angle(Rs[i - 1], Rs[i]) for i in range(1, N)]]
    with np.errstate(divide="ignore", invalid="ignore"):
        v_rot = np.where(dth > 1e-9, max_rot_speed * ds / np.maximum(dth, 1e-12), np.inf)
    vmax = np.minimum(vmax, np.minimum(v_rot, np.r_[v_rot[1:], np.inf]))
    # The smoothing averages over +-smooth_s (twice): a limit v_j must also hold on the stretch the
    # arm covers at v_j in that time on both sides, or averaging carries faster speed into it.
    spread = np.ceil(np.minimum(vmax, 10.0) * 2 * smooth_s / PATH_DS).astype(int) + 1
    lim = vmax.copy()
    for j in np.argsort(vmax)[: N]:  # every sample; cheap at N ~ 1e3
        lo, hi = max(0, j - spread[j]), min(N, j + spread[j] + 1)
        np.minimum(lim[lo:hi], vmax[j], out=lim[lo:hi])
    vmax = lim
    for k, p in enumerate(pts[:-1]):  # intermediate rests
        if p.stop:
            vmax[vtx[k + 1]] = 0.0
    vmax[0] = vmax[-1] = 0.0
    amax = A_T * amax

    # Forward / backward passes: fastest profile with |dv/dt| <= a.
    v = vmax.copy()
    for i in range(1, N):
        v[i] = min(v[i], np.sqrt(v[i - 1] ** 2 + 2 * amax[i] * ds[i]))
    for i in range(N - 2, -1, -1):
        v[i] = min(v[i], np.sqrt(v[i + 1] ** 2 + 2 * amax[i + 1] * ds[i + 1]))
    vm = 0.5 * (v[1:] + v[:-1])
    dt_seg = np.where(vm > 1e-9, ds[1:] / np.maximum(vm, 1e-9), 0.0)
    t = np.r_[0.0, np.cumsum(dt_seg)]

    # Arc length on the servo clock, then the jerk-limiting smoothing.
    tg = np.arange(0.0, t[-1] + dt, dt)
    sg = np.interp(tg, t, s)
    w = max(1, int(round(smooth_s / dt))) | 1  # odd window
    sg = _moving_average(_moving_average(sg, w), w)
    first = np.argmax(sg > sg[0] + 1e-9) - 1
    last = len(sg) - np.argmax(sg[::-1] < sg[-1] - 1e-9)
    sg = sg[max(first, 0):min(last + 1, len(sg))]

    # Poses at the smoothed arc lengths.
    out, ref = [], np.asarray(start_pose[3:], float)
    for sv in sg:
        i = int(np.clip(np.searchsorted(s, sv), 1, N - 1))
        f = 0.0 if s[i] - s[i - 1] < 1e-12 else (sv - s[i - 1]) / (s[i] - s[i - 1])
        p = xyz[i - 1] + f * (xyz[i] - xyz[i - 1])
        R = slerp(Rs[i - 1], Rs[i], np.clip(f, 0, 1))
        ref = rotvec_near(log_so3(R), ref)
        out.append(np.r_[p, ref])
    poses = np.array(out)
    poses[-1, :3] = xyz[-1]
    poses[-1, 3:] = rotvec_near(np.asarray(pts[-1].pose[3:], float), ref)
    info = {"length": float(s[-1]), "duration": len(poses) * dt, "unsmoothed": float(t[-1])}
    return poses, info
