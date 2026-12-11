"""Look before the jaw closes: the object against the fingers, in one wrist-camera shot at the grasp pose.

The grasp pose comes from a scan made earlier (the survey, a look pose 24 cm up, or a pose remembered from
an earlier run); the jaw then closes wherever the object really is. Here, with the gripper at rest at the
grasp pose and the jaw open, the wrist camera (rigid to the fingers) sees the object's top face between
them: its centre in the TCP frame is how far the object is from the pinch point. The arm, the scan and
anything that moved the object since drop out; what is left is the wrist camera's own mounting error,
which is the same at every grasp. Along the closing axis it is learned from the grasps themselves: once the
jaw has closed, the object sits at the pinch point along that axis, and a second shot reads the error there
(add_sample; used from SELF_MIN grasps on). Across the closing axis it needs the optional calibration below;
without it that axis is not corrected.

Optional calibration (pick.py --calib-pinch): the gripper, jaw fully open, stands at the grasp pose of a cube that
does not move and looks at it with the wrist turned to CALIB_TURNS. The cube's centre measured at turn k is
    m_k = t + R_k e,
t its real position, R_k the TCP orientation, e the camera's error in the TCP frame: a least-squares fit
gives e (the turns separate it from t). pinch_<arm>.json keeps it. A cube is the best calibration object
(any upright cube or cylinder works; it must not move while the wrist turns).

Shot on the way down (DescentLook, the default with --fine-grasp): while the arm comes down the tool axis onto
the grasp pose, single wrist-camera frames are taken, each placed with the arm's pose at its exposure (interpolated from the
poses the servo loop records, at the frame's host timestamp), and the top face's centre is carried into the
grasp frame. Frames count only near the line down (LOOK_*: sideways, the face is seen more from its side). Once LOOK_N frames agree, the correction
is folded into the rest of the same descent (the remaining servoJ samples re-solved with the grasp pose
moved, ramped smoothly in), so the arm does not stop to look; too little descent left, and it is done at rest
without another photo.
"""

from __future__ import annotations

import collections
import json
import os
import threading
import time
from typing import Optional

import numpy as np

GRASP_TOL = 0.0015  # m; an object this close to the pinch point is left alone
GRASP_MAX = 0.015  # m; a measured offset beyond this is not believed (no correction)
COARSE = 0.006  # m; an axis whose camera error is not known yet: only what a reading is beyond this is
#               corrected (the error itself is ~5 mm), so a scan 1-2 cm off is still caught, nothing over-corrected
GRASP_ROUNDS = 2
TOP_BAND = 0.005  # m; the top face: points this close to the highest dense layer
BOX_MARGIN = 0.006  # m beyond the object's half sizes still looked at (the fingers stand >= 12 mm off)
MIN_POINTS = 60
CALIB_TURNS = (-90.0, 0.0, 90.0, 180.0)  # deg of wrist turn at the calibration pose: quarter turns keep a cube's
# faces along the tool axes as at a grasp (turned 30 deg its centre reads ~2 mm off: the far corner is sampled thinner)
CALIB_MAX = 0.03  # m; a fitted camera error beyond this is not saved


def pinch_file(arm):
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), f"pinch_{arm}.json")


SELF_MIN = 3  # grasps measured after closing before the closing-axis error is used
SELF_KEEP = 15  # the latest this many of them (median)
SELF_SPREAD_MAX = 0.002  # m; their robust spread (1.48 x median absolute deviation) at most, or they are not used
SELF_SIZE_TOL = 0.003  # m; a reading after closing counts only if the face reads this close to the scanned width
# along the closing axis (wider / narrower: a closed finger is in the shot, outside the open-jaw pixel mask)


def _load(arm) -> dict:
    try:
        with open(pinch_file(arm)) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def camera_error(arm, closing_index):
    """The wrist camera's error in the TCP frame -> (e (x, y; m), known (bool per axis)).

    From the turning calibration (e_tcp) both axes are known. Otherwise the closing axis is learned from
    the grasps themselves (add_sample): once the jaw has closed, it has pushed the object to the pinch point
    along that axis, so the object's centre read there along it is the camera's error. Across the closing
    axis the jaw does not centre the object, so that axis stays unknown (and is not corrected)."""
    d = _load(arm)
    if "e_tcp" in d:
        return np.array(d["e_tcp"], float), np.array([True, True])
    e, known = np.zeros(2), np.array([False, False])
    samples = d.get("closing_samples", {}).get(str(closing_index), [])[-SELF_KEEP:]
    if len(samples) >= SELF_MIN and spread(samples) <= SELF_SPREAD_MAX:
        e[closing_index], known[closing_index] = float(np.median(samples)), True
    return e, known


def spread(samples) -> float:
    """Robust spread of the closing-axis readings (m): 1.48 x their median absolute deviation."""
    s = np.asarray(samples, float)
    return float(1.4826 * np.median(np.abs(s - np.median(s)))) if len(s) else 0.0


def samples_of(arm, closing_index) -> list:
    return _load(arm).get("closing_samples", {}).get(str(closing_index), [])[-SELF_KEEP:]


def add_sample(arm, closing_index, value) -> int:
    """Record one closing-axis reading after a grasp (see camera_error) -> how many there are."""
    d = _load(arm)
    samples = d.setdefault("closing_samples", {}).setdefault(str(closing_index), [])
    samples.append(round(float(value), 5))
    del samples[:-SELF_KEEP]
    d.update(arm=arm, time=time.strftime("%Y-%m-%d %H:%M:%S"))
    with open(pinch_file(arm), "w") as f:
        json.dump(d, f, indent=2)
    return len(samples)


def top_centre(P_tcp, half, depth_hint: Optional[float] = None) -> Optional[dict]:
    """Centre (x, y in the TCP frame) of the object's top face from wrist-camera points in the TCP frame
    (z along the tool, down). half: (half size along TCP x, along TCP y), as planned."""
    m = (np.abs(P_tcp[:, 0]) < half[0] + BOX_MARGIN + GRASP_MAX) & (np.abs(P_tcp[:, 1]) < half[1] + BOX_MARGIN + GRASP_MAX)
    Q = P_tcp[m]
    if len(Q) < MIN_POINTS:
        return None
    # the top face: the highest dense layer (smallest z along the tool); a speck or a finger edge is sparse
    z = Q[:, 2]
    if depth_hint is not None:
        Q = Q[np.abs(z + depth_hint) < 0.02]
        z = Q[:, 2]
        if len(Q) < MIN_POINTS:
            return None
    hist, edges = np.histogram(z, bins=np.arange(z.min(), z.min() + 0.03 + 1e-9, 0.002))
    dense = np.nonzero(hist >= max(MIN_POINTS // 4, 0.15 * hist.max()))[0]
    top_z = 0.5 * (edges[dense[0]] + edges[dense[0] + 1])
    T = Q[np.abs(z - top_z) < TOP_BAND]
    for _ in range(2):  # recentre the window on the face, so a neighbour at the window's edge drops out
        if len(T) < MIN_POINTS:
            return None
        c = 0.5 * (np.percentile(T[:, :2], 2, axis=0) + np.percentile(T[:, :2], 98, axis=0))
        T = T[(np.abs(T[:, 0] - c[0]) < half[0] + BOX_MARGIN) & (np.abs(T[:, 1] - c[1]) < half[1] + BOX_MARGIN)]
    if len(T) < MIN_POINTS:
        return None
    lo, hi = np.percentile(T[:, :2], 2, axis=0), np.percentile(T[:, :2], 98, axis=0)
    return {"xy": 0.5 * (lo + hi), "size": hi - lo, "top": float(np.median(T[:, 2])), "n": int(len(T))}


def tcp_points(cam, T_tcp_cam) -> np.ndarray:
    """One wrist-camera shot in the TCP frame."""
    pts, _ = cam.points_cam()
    return pts @ T_tcp_cam[:3, :3].T + T_tcp_cam[:3, 3]


def measure(cam, T_tcp_cam, half, depth, e_tcp, known=(True, True)) -> dict:
    """The object's offset from the pinch point in the TCP frame: {"ok", "offset" (x, y; m), "raw", ...};
    an axis whose camera error is not known is not corrected (offset 0 there)."""
    f = top_centre(tcp_points(cam, T_tcp_cam), half, depth)
    if f is None:
        return {"ok": False, "why": "too few points on the object's top face"}
    d = np.where(known, f["xy"] - e_tcp, 0.0)
    return {"ok": True, "offset": [float(d[0]), float(d[1])], "raw": [float(f["xy"][0]), float(f["xy"][1])],
            "known": [bool(k) for k in known], "points": f["n"],
            "size_mm": [round(float(s) * 1000, 1) for s in f["size"]]}


def solve(measured, rotations):
    """m_k = t + R_k e  ->  (t, e, rms). measured: (k, 2) base-frame centres; rotations: (k, 2, 2) the TCP's
    x-y axes in the base frame."""
    A = np.zeros((2 * len(measured), 4))
    b = np.zeros(2 * len(measured))
    for k, (m, R) in enumerate(zip(measured, rotations)):
        A[2 * k:2 * k + 2, :2] = np.eye(2)
        A[2 * k:2 * k + 2, 2:] = R
        b[2 * k:2 * k + 2] = m
    x, *_ = np.linalg.lstsq(A, b, rcond=None)
    rms = float(np.sqrt(np.mean((A @ x - b) ** 2)))
    return x[:2], x[2:], rms


def save(arm, e_tcp, rms, n, extra=None) -> None:
    with open(pinch_file(arm), "w") as f:
        json.dump({"arm": arm, "e_tcp": [float(e_tcp[0]), float(e_tcp[1])], "rms_mm": round(rms * 1000, 2),
                   "views": n, "time": time.strftime("%Y-%m-%d %H:%M:%S"), **(extra or {})}, f, indent=2)


# ---- the shot on the way down ----
LOOK_FAR = 0.15  # m above the grasp pose along the tool axis: frames from here down (the pre-grasp pose is
# PRE_CLEAR 8 cm + the grasp depth above it)
LOOK_ABOVE_TOP = 0.015  # m; frames only with the fingertips at least this far above the object's top face
LOOK_LATERAL = 0.02  # m; the TCP this far at most off the line down onto the grasp pose
LOOK_SIZE_TOL = 0.0025  # m; a frame counts only if the top face is seen this close to its full size (on the axes
# corrected): off the line part of it is out of view or behind a finger, and its centre reads off (consistently,
# so such frames agree). Full size: the largest seen in this descent, at most the scanned size, and only once
# that largest is within LOOK_SCAN_TOL of the scan (a scan can read a few mm wide)
LOOK_SCAN_TOL = 0.004
LOOK_TURN = np.radians(1.0)  # the tool's orientation this close to the grasp pose's
LOOK_SIDE_V = 0.02  # m/s; sideways TCP speed at most when a frame has no host timestamp (x ~30 ms lag)
LOOK_N = 3  # frames that agree
LOOK_AGREE = 0.0015  # m; their spread per axis at most
SHIFT_MIN_S = 0.2  # s of descent left above the object to fold a correction in (less: corrected at rest)
SHIFT_TOP_CLEAR = 0.005  # m; the shift is done with the fingertips this far above the object's top face (a
# sideways move with the fingers already beside it can catch its top edge)
SYNC_EVERY = 4  # servo periods between frames when shooting inside the loop (the twin: ~30 fps)


def _smootherstep(s):
    return s * s * s * (s * (6 * s - 15) + 10)


class DescentLook:
    """Watches one servoJ descent onto T_grasp (Mover.watch): frames on the way down, the offset decided
    from LOOK_N that agree, the rest of the descent shifted onto it.

    Afterwards (close()): status - "folded" (the shift ran in the descent; shift_base = how far, in the
    base frame), "at rest" (decided, but too little descent left: move by shift_base now), "within tol",
    "too far" (> GRASP_MAX, not believed), "rejected: ..." (the shifted path failed a check; move at rest),
    or "no reading" (fall back to the photo at rest). offset: the decided offset in the grasp frame (x, y).
    The camera's error e is taken off only on the axes in `known`."""

    def __init__(self, cam, T_tcp_cam, rtde_r, mover, T_grasp, half, depth, e, known, dt=0.008, size=(None, None)):
        from pick3d import ur3_ik  # (light; kept local so this module imports without the IK)
        self._ik = ur3_ik
        self.cam, self.T_tcp_cam, self.rtde_r, self.mover = cam, T_tcp_cam, rtde_r, mover
        self.T_g = np.array(T_grasp, float)
        self.half, self.depth, self.dt = half, float(depth), float(dt)
        self.e, self.known = np.asarray(e, float), np.asarray(known, bool)
        self.threaded = not getattr(cam, "sync", False)
        self.size = np.array([np.nan if v is None else float(v) for v in size])  # scanned face size (x, y)
        self.readings, self.offset, self.shift_base, self.cut, self.seen = [], None, None, 0, None
        self.status, self.why = "no reading", ""
        self._i, self._rows, self._pending, self._folded_rows = -1, None, None, None
        self._ticks, self._stop, self._thread = 0, threading.Event(), None
        self._hist = collections.deque(maxlen=250)  # (host time, TCP pose) per servo period, ~2 s

    # -- where the arm is
    def _where(self, pose, speed=None):
        """(TCP pose as a 4x4, height above the grasp pose along the tool axis) if this pose is on the way
        down (see LOOK_*), else None."""
        T = self._ik.pose_T(pose)
        R = self.T_g[:3, :3]
        d = R.T @ (T[:3, 3] - self.T_g[:3, 3])
        up = -float(d[2])
        if not (self.depth + LOOK_ABOVE_TOP < up < LOOK_FAR) or np.hypot(d[0], d[1]) > LOOK_LATERAL:
            return None
        if np.linalg.norm(cv_log(R.T @ T[:3, :3])) > LOOK_TURN:
            return None
        if speed is not None and np.hypot(*(R.T @ np.asarray(speed[:3], float))[:2]) > LOOK_SIDE_V:
            return None
        return T, up

    def _pose_at(self, t):
        """The TCP pose at host time t, interpolated from what the servo loop recorded (None: not covered)."""
        h = list(self._hist)
        for (t0, p0), (t1, p1) in zip(h[:-1], h[1:]):
            if t0 <= t <= t1:
                u = (t - t0) / max(t1 - t0, 1e-9)
                return [a + u * (b - a) for a, b in zip(p0[:3], p1[:3])] + list(p1[3:])
        return None

    def _shot(self):
        stamp = {}

        def at_frame(t_host=None):
            """t_host: the frame's exposure in host time (librealsense global time), if known."""
            stamp["pose"] = list(self.rtde_r.getActualTCPPose())
            stamp["speed"] = list(self.rtde_r.getActualTCPSpeed())
            stamp["t"] = t_host

        pts, _ = self.cam.points_cam(frames=1, on_frame=at_frame)
        if "pose" not in stamp:
            return
        w = None
        if stamp["t"] is not None:  # the pose when the frame was taken, not when it arrived
            p = self._pose_at(stamp["t"])
            w = self._where(p) if p is not None else None
        elif not self.threaded:  # simulated: the pose is read at the frame
            w = self._where(stamp["pose"])
        else:
            w = self._where(stamp["pose"], stamp["speed"])
        if w is None:
            return
        T, up = w
        P = pts @ self.T_tcp_cam[:3, :3].T + self.T_tcp_cam[:3, 3]
        f = top_centre(P, self.half, self.depth - up)
        if f is None:
            return
        seen = np.asarray(f["size"], float)
        self.seen = seen if self.seen is None else np.maximum(self.seen, seen)
        full = np.fmin(self.size, self.seen)  # (nan scan: the largest seen)
        partly = (seen < full - LOOK_SIZE_TOL) | (self.seen < self.size - LOOK_SCAN_TOL)
        if np.any(partly & self.known):
            self.cut += 1  # the face only partly seen
            return
        c = T[:3, :3] @ np.r_[f["xy"], f["top"]] + T[:3, 3]  # the face's centre in the base frame
        raw = (self.T_g[:3, :3].T @ (c - self.T_g[:3, 3]))[:2]  # ... in the grasp frame
        self.readings.append({"raw": [float(v) for v in raw], "up_mm": round(up * 1000, 1), "points": f["n"]})
        self._decide()

    def _decide(self):
        if len(self.readings) < LOOK_N:
            return
        R = np.array([r["raw"] for r in self.readings[-LOOK_N:]])
        if np.max(R.max(0) - R.min(0)) > LOOK_AGREE:
            return
        raw = np.median(R, 0)
        self.offset = np.where(self.known, raw - self.e, raw - np.clip(raw, -COARSE, COARSE))
        n = float(np.linalg.norm(self.offset))
        self.shift_base = self.T_g[:3, :3] @ np.r_[self.offset, 0.0]
        self.status = "too far" if n > GRASP_MAX else "within tol" if n < GRASP_TOL else "decided"

    # -- the rest of the descent, shifted
    def _shifted(self, i, rows, lead):
        a = i + lead
        m = len(rows) - a
        tcp = self.mover._tcp_T
        R = self.T_g[:3, :3]
        Ts = [self._ik.fk(rows[a + j], tcp) for j in range(max(m, 0))]
        # the fingertips reach the top face `depth` above the grasp pose: the ramp ends before that
        above = [j for j, T in enumerate(Ts) if -(R.T @ (T[:3, 3] - self.T_g[:3, 3]))[2] >= self.depth + SHIFT_TOP_CLEAR]
        n = (above[-1] + 1) if above else 0
        if n * self.dt < SHIFT_MIN_S:
            self.status, self.why = "at rest", f"{n * self.dt:.2f} s of descent left above the object"
            return None
        out, q = [], np.asarray(rows[a], float)
        try:
            for j, T in enumerate(Ts):
                T = T.copy()
                T[:3, 3] += _smootherstep(min(1.0, (j + 1) / n)) * self.shift_base
                q = self._ik.ik_near(T, q, tcp)
                out.append(q)
        except self._ik.IKError as ex:
            self.status, self.why = "rejected", str(ex)
            return None
        Q = np.vstack([rows[a - 2] if a >= 2 else rows[a - 1], rows[a - 1], out])
        v = np.max(np.abs(np.diff(Q, axis=0))) / self.dt
        acc = np.max(np.abs(np.diff(Q, 2, axis=0))) / self.dt ** 2
        Q0 = np.vstack([rows[a - 2] if a >= 2 else rows[a - 1], rows[a - 1], rows[a:]])
        acc0 = np.max(np.abs(np.diff(np.asarray(Q0, float), 2, axis=0))) / self.dt ** 2
        if v > self.mover.joint_v or acc > max(self.mover.joint_a, acc0):
            self.status, self.why = "rejected", f"joint speed {v:.2f} rad/s, acceleration {acc:.1f} rad/s^2"
            return None
        if self.mover.arm is not None:
            from pick3d import guard
            why = guard.path_problem(self.mover.arm, Q, tcp, self.mover._home_q)
            if why:
                self.status, self.why = "rejected", f"motion guard: {why}"
                return None
        return a, [list(map(float, r)) for r in out]

    def _work(self, i, rows, lead):
        """One step: a frame while undecided; once decided, the shifted rest of the descent (once)."""
        if self.status == "no reading":
            if self._where(self.rtde_r.getActualTCPPose()) is not None:
                self._shot()
            return None
        if self.status == "decided" and self._folded_rows is None and rows is not None:
            swap = self._shifted(i, rows, lead)
            self._folded_rows = rows  # tried once for this stream
            if swap is not None:
                self.status = "folding"
                return rows, swap
        return None

    def _loop(self):
        """The worker (real camera): frames while undecided, then the shifted descent once; then it ends."""
        while not self._stop.is_set():
            if self.status == "no reading":
                if self._where(self.rtde_r.getActualTCPPose()) is None:
                    time.sleep(0.005)
                else:
                    self._shot()
            elif self.status == "decided":
                if self._rows is None:
                    time.sleep(0.002)
                    continue
                i, rows = self._i, self._rows
                # far enough ahead for the re-solve (~0.5 ms a sample, more beside the servo loop) + a margin
                got = self._work(i, rows, lead=4 + (len(rows) - i) // 6)
                if got is not None:
                    self._pending = got
            else:
                return

    # -- Mover.watch
    def tick(self, i, rows):
        if self._folded_rows is not None and rows is not self._folded_rows and self.status == "folded":
            self.status, self.why = "at rest", "the descent was cut off and resumed without the shift"
        self._i, self._rows = i, rows
        if self.threaded:
            self._hist.append((time.time(), list(self.rtde_r.getActualTCPPose())))
        if not self.threaded:
            self._ticks += 1
            if self.status == "no reading" and self._ticks % SYNC_EVERY:
                return None
            got = self._work(i, rows, lead=1)
        else:
            got, self._pending = self._pending, None
        if got is not None:
            r, swap = got
            if r is rows and i < swap[0]:
                self.status = "folded"
                return swap
            self.status, self.why = "at rest", "the shifted descent came too late"
        return None

    def start(self):
        if self.threaded:
            self._thread = threading.Thread(target=self._loop, name="descent-look", daemon=True)
            self._thread.start()
        return self

    def close(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        if self.status in ("decided", "folding"):
            self.status, self.why = "at rest", self.why or "decided after the descent's last samples"
        elif self.status == "rejected":
            self.status = "at rest"
            self.why = "the shifted descent was rejected: " + self.why
        return self

    def summary(self) -> dict:
        ok = self.offset is not None and self.status != "too far"
        out = {"ok": ok, "how": "descent", "status": self.status, "why": self.why, "frames": len(self.readings), "partly_seen": self.cut,
               "readings": self.readings[-6:], "known": [bool(k) for k in self.known]}
        if self.offset is not None:
            out["offset"] = [float(v) for v in self.offset]
        return out


def cv_log(R):
    """Rotation vector of a rotation matrix (no OpenCV needed)."""
    c = np.clip((np.trace(R) - 1) / 2, -1.0, 1.0)
    th = float(np.arccos(c))
    if th < 1e-9:
        return np.zeros(3)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * np.sin(th))
    return th * w
