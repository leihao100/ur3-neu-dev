"""UR3 joint space for the Cartesian trajectories: inverse kinematics restricted to elbow-up
solutions, and re-timing under joint speed / acceleration limits (pure numpy, testable offline).

Elbow up = the elbow (the middle joint) lies above the straight line from the shoulder to the wrist,
the configuration the arm works in over the table; the other branch swings the elbow down towards
the table. A Cartesian move is followed in joint space by continuation from the current joints
(as the controller's own IK would), every sample must stay elbow up and away from the stretched-
arm (elbow) singularity, and the joint path is slowed down uniformly until no joint exceeds the
speed / acceleration limits. The result can be streamed with servoJ, so the robot runs exactly the
joint path that was checked.
"""

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from pick3d import trajectory
from pick3d.ur3_reach import _A, _AL, _D

JOINT_V_MAX = 2.0  # rad/s; UR3 hardware: 180 deg/s (base, shoulder, elbow), 360 deg/s (wrists)
JOINT_A_MAX = 6.0  # rad/s^2
ELBOW_UP_MIN = 0.0  # m; elbow at least this far above the shoulder-wrist line
ELBOW_MIN_DEG = 4.0  # |elbow joint| at least this far from 0 (stretched arm: the branches meet)
JUMP_MAX = 0.15  # rad; larger joint change between two 8 ms samples = a branch switch, not motion
IK_TOL = (1e-6, 1e-6)  # m, rad
IK_ITERS = 30


class IKError(ValueError):
    pass


def _dh(q):
    """Frame transforms base -> joint i (i = 1..6)."""
    T, out = np.eye(4), []
    for i in range(6):
        ct, st, ca, sa = np.cos(q[i]), np.sin(q[i]), np.cos(_AL[i]), np.sin(_AL[i])
        T = T @ np.array([[ct, -st * ca, st * sa, _A[i] * ct], [st, ct * ca, -ct * sa, _A[i] * st],
                          [0, sa, ca, _D[i]], [0, 0, 0, 1]])
        out.append(T)
    return out


def pose_T(pose) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = trajectory.exp_so3(pose[3:])
    T[:3, 3] = pose[:3]
    return T


def fk(q, tcp=np.eye(4)) -> np.ndarray:
    """TCP pose (4x4) for joints q; `tcp` = flange -> TCP (pose_T of the setTcp offset)."""
    return _dh(q)[-1] @ tcp


def elbow_height(q) -> float:
    """Signed height (m) of the elbow above the shoulder-wrist line (> 0: elbow up)."""
    F = _dh(q)
    S, E, W = F[0][:3, 3], F[1][:3, 3], F[2][:3, 3]
    t = (E - S) @ (W - S) / max((W - S) @ (W - S), 1e-12)
    return float(E[2] - (S[2] + t * (W[2] - S[2])))


def config_ok(q) -> str:
    """'' if q is an allowed configuration, else why not."""
    if elbow_height(q) <= ELBOW_UP_MIN:
        return f"elbow down ({elbow_height(q) * 100:+.1f} cm relative to the shoulder-wrist line)"
    if abs(np.sin(q[2])) < np.sin(np.radians(ELBOW_MIN_DEG)):
        return f"arm stretched (elbow joint {np.degrees(q[2]):+.1f} deg)"
    return ""


def _err(q, T_goal, tcp):
    T = fk(q, tcp)
    return np.r_[T[:3, 3] - T_goal[:3, 3], trajectory.log_so3(T[:3, :3].T @ T_goal[:3, :3]) * -1.0]


def ik_near(T_goal, q_ref, tcp=np.eye(4)) -> np.ndarray:
    """Joints reaching T_goal by continuation from q_ref (damped Newton, finite-difference
    Jacobian). Raises IKError if it does not converge."""
    q = np.array(q_ref, dtype=np.float64)
    for _ in range(IK_ITERS):
        e = _err(q, T_goal, tcp)
        if np.linalg.norm(e[:3]) < IK_TOL[0] and np.linalg.norm(e[3:]) < IK_TOL[1]:
            return q
        J = np.column_stack([(_err(q + d, T_goal, tcp) - e) / 1e-7 for d in np.eye(6) * 1e-7])
        q = q - np.linalg.solve(J.T @ J + 1e-8 * np.eye(6), J.T @ e)
    raise IKError("inverse kinematics did not converge")


def _peaks(Q, dt):
    v = np.diff(Q, axis=0) / dt
    a = np.diff(v, axis=0) / dt
    return (float(np.max(np.abs(v))) if len(v) else 0.0), (float(np.max(np.abs(a))) if len(a) else 0.0)


def _resample(Q, scale):
    """The joint path played `scale` times slower, resampled at the same period with cubic Hermite
    interpolation (C1: no velocity kinks, so no acceleration spikes at the old samples)."""
    n = len(Q)
    m = np.gradient(Q, axis=0)  # slopes per old sample
    m[0] = m[-1] = 0.0  # rest at both ends
    t = np.arange(0.0, (n - 1) * scale + 1e-9, 1.0) / scale  # new samples in old-sample units
    i = np.minimum(np.floor(t).astype(int), n - 2)
    u = (t - i)[:, None]
    h00, h10, h01, h11 = 2 * u**3 - 3 * u**2 + 1, u**3 - 2 * u**2 + u, -2 * u**3 + 3 * u**2, u**3 - u**2
    out = h00 * Q[i] + h10 * m[i] + h01 * Q[i + 1] + h11 * m[i + 1]
    if np.any(out[-1] != Q[-1]):
        out = np.vstack([out, Q[-1]])
    return out


RETIME_WINDOW = 0.12  # s; a local slow-down is blended in and out over this long
RETIME_ITERS = 25


def _warp(X, t, dt):
    """Samples X at the (increasing) times t -> the same curve sampled every dt (cubic Hermite, at rest at
    both ends; t[0] = 0 is the first sample)."""
    t = np.asarray(t, dtype=np.float64)
    m = np.gradient(X, t, axis=0)
    m[0] = m[-1] = 0.0
    T = np.arange(0.0, t[-1] + 1e-9, dt)
    i = np.clip(np.searchsorted(t, T, side="right") - 1, 0, len(t) - 2)
    h = (t[i + 1] - t[i])[:, None]
    u = ((T - t[i])[:, None]) / h
    h00, h10, h01, h11 = 2 * u**3 - 3 * u**2 + 1, u**3 - 2 * u**2 + u, -2 * u**3 + 3 * u**2, u**3 - u**2
    out = h00 * X[i] + h10 * h * m[i] + h01 * X[i + 1] + h11 * h * m[i + 1]
    if np.any(out[-1] != X[-1]):
        out = np.vstack([out, X[-1]])
    return out


def _retime(Q0, dt, v_max, a_max):
    """Times for the samples of Q0 (planned at period dt) such that no joint exceeds v_max / a_max: only the
    stretches that would exceed them are played slower (blended over RETIME_WINDOW), the rest keeps the
    planned speed. -> (t, Q at period dt) or None if that did not converge."""
    n = len(Q0)
    c = np.ones(n - 1)  # time stretch of each planned interval
    w = max(1, int(round(RETIME_WINDOW / dt)))
    kernel = np.ones(w) / w
    for _ in range(RETIME_ITERS):
        t = np.r_[0.0, np.cumsum(c * dt)]
        Q = _warp(Q0, t, dt)
        v = np.diff(Q, axis=0) / dt
        a = np.diff(v, axis=0) / dt
        need = np.ones(len(Q))  # per output sample
        if len(v):
            need[1:] = np.maximum(need[1:], np.max(np.abs(v), axis=1) / v_max)
        if len(a):
            na = np.sqrt(np.max(np.abs(a), axis=1) / a_max)
            need[1:-1] = np.maximum(need[1:-1], na)
        if need.max() <= 1.0 + 1e-6:
            return t, Q
        k = np.clip(np.searchsorted(t, np.arange(len(Q)) * dt, side="right") - 1, 0, n - 2)
        local = np.ones(n - 1)
        np.maximum.at(local, k, np.minimum(need, 3.0))  # (no more than x3 per round: the peak moves as it stretches)
        pad = np.pad(local, w, mode="edge")
        wide = np.array([pad[j:j + 2 * w + 1].max() for j in range(n - 1)])  # the stretch reaches w to both sides
        smooth = np.convolve(np.pad(wide, w, mode="edge"), kernel, mode="same")[w:-w]
        c *= np.where(smooth > 1.0, 1.0 + (smooth - 1.0) * 1.03, 1.0)
    return None


@dataclass
class JointPath:
    q: np.ndarray  # (n, 6) joint targets at trajectory.DT
    scale: float  # time stretch applied for the joint limits (1 = as planned): total time / planned time
    peak_v: float  # rad/s, after the stretch
    peak_a: float  # rad/s^2, after the stretch
    t: Optional[np.ndarray] = None  # local re-timing: when each planned sample (the start first) is passed, s
    slowest: float = 1.0  # the largest local stretch


def joint_path(poses: Sequence[Sequence[float]], q0, tcp=np.eye(4), v_max: float = JOINT_V_MAX,
               a_max: float = JOINT_A_MAX, dt: float = trajectory.DT, local: bool = True) -> JointPath:
    """TCP poses at period dt -> elbow-up joint path from q0, re-timed under the joint limits (local: only
    where they would be exceeded; else, or if that fails, the whole move is slowed down).
    Raises IKError naming the first sample that leaves the allowed configurations."""
    why = config_ok(q0)
    if why:
        raise IKError(f"the arm starts {why}; move it to an elbow-up pose (e.g. home) first")
    qs, q = [], np.array(q0, dtype=np.float64)
    for k, p in enumerate(poses):
        q_new = ik_near(pose_T(p), q, tcp)
        if np.max(np.abs(q_new - q)) > JUMP_MAX:
            raise IKError(f"sample {k}: joint jump {np.max(np.abs(q_new - q)):.2f} rad (branch switch)")
        why = config_ok(q_new)
        if why:
            raise IKError(f"sample {k} of {len(poses)} ({np.round(p[:3], 3).tolist()}): {why}")
        qs.append(q_new)
        q = q_new
    Q0 = np.array([q0] + qs)
    pv, pa = _peaks(Q0, dt)
    if max(pv / v_max, np.sqrt(pa / a_max) if pa > 0 else 0.0) > 1.0 + 1e-6 and local and len(Q0) > 2:
        timed = _retime(Q0, dt, v_max, a_max)
        if timed is not None:  # only the stretches over the limits are slower
            t, Q = timed
            pv, pa = _peaks(Q, dt)
            return JointPath(Q[1:], float(t[-1] / ((len(Q0) - 1) * dt)), pv, pa, t,
                             float(np.max(np.diff(t)) / dt))
    Q, scale = Q0, 1.0
    for _ in range(8):  # slow the whole move down until no joint exceeds the limits
        pv, pa = _peaks(Q, dt)
        need = max(pv / v_max, np.sqrt(pa / a_max) if pa > 0 else 0.0)
        if need <= 1.0 + 1e-6:
            break
        scale *= need * 1.01
        Q = _resample(Q0, scale)
    else:
        raise IKError(f"could not meet the joint limits (peak {pv:.2f} rad/s, {pa:.1f} rad/s^2)")
    return JointPath(Q[1:], scale, pv, pa)


def ik_reach(T_goal, q_start, tcp=np.eye(4), step=0.01, step_rot=np.radians(3)) -> np.ndarray:
    """Joints for T_goal by continuation along the straight move from q_start's pose (1 cm / 3 deg
    steps), so the solution stays on q_start's branch as the robot would. Raises IKError if a step
    fails or leaves the allowed configurations."""
    q = np.array(q_start, dtype=np.float64)
    T0 = fk(q, tcp)
    dp = T_goal[:3, 3] - T0[:3, 3]
    ang = float(np.linalg.norm(trajectory.log_so3(T0[:3, :3].T @ T_goal[:3, :3])))
    n = max(1, int(np.ceil(max(np.linalg.norm(dp) / step, ang / step_rot))))
    for s in np.linspace(1.0 / n, 1.0, n):
        T = np.eye(4)
        T[:3, :3] = trajectory.slerp(T0[:3, :3], T_goal[:3, :3], s)
        T[:3, 3] = T0[:3, 3] + s * dp
        q = ik_near(T, q, tcp)
        why = config_ok(q)
        if why:
            raise IKError(why)
    return q


def check_poses(poses: Sequence[Sequence[float]], q0, tcp=np.eye(4)) -> Optional[str]:
    """For controller-planned moves (moveL): follow the waypoints by continuation in coarse steps
    and report the first that would leave elbow up, or None."""
    q = np.array(q0, dtype=np.float64)
    why = config_ok(q)
    if why:
        return f"the arm starts {why}"
    start = fk(q, tcp)
    prev = np.r_[start[:3, 3], trajectory.log_so3(start[:3, :3])]
    for k, p in enumerate(poses):
        n = max(1, int(np.ceil(np.linalg.norm(np.subtract(p[:3], prev[:3])) / 0.01)))
        for s in np.linspace(1.0 / n, 1.0, n):  # 1 cm steps, orientation interpolated
            R = trajectory.slerp(trajectory.exp_so3(prev[3:]), trajectory.exp_so3(p[3:]), s)
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = R, np.asarray(prev[:3]) + s * (np.asarray(p[:3]) - np.asarray(prev[:3]))
            try:
                q = ik_near(T, q, tcp)
            except IKError:
                return f"waypoint {k + 1}: not reachable by continuation"
            why = config_ok(q)
            if why:
                return f"waypoint {k + 1} ({np.round(p[:3], 3).tolist()}): {why}"
        prev = p
    return None
