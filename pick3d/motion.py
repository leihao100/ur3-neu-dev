"""Cartesian motion for the UR3 under speed/acceleration limits.

Default executor "servoj": each waypoint group becomes one continuous, smoothed, human-like
trajectory (trajectory.py), followed in joint space by ur3_ik (elbow-up solutions only, away from
the stretched-arm singularity, slowed down until no joint exceeds JOINT_V_MAX / JOINT_A_MAX) and
streamed with servoJ at 125 Hz - the robot runs exactly the joint path that was checked.
"servo" streams the same Cartesian trajectory with servoL (same checks and slow-down, the
controller does the IK). "movel" (fallback) uses the controller's moveL, either as a blended
path or point by point, after checking the elbow-up constraint along it.

Resume: when a move is cut off (RTDE connection or control script lost, protective stop) the
Mover waits until the robot is RUNNING with safety NORMAL again - the operator clears the stop on
the pendant, or with resume="unlock" a protective stop is unlocked through the dashboard after
the mandatory 5 s - reconnects / re-uploads the control script, restores the TCP and continues
with the waypoints not yet reached, from where the arm is (RESUME_ATTEMPTS per move).

Callers say where to go and which points must be reached at rest; this module owns
speeds, accelerations and blending. Planning is pure numpy (testable offline); Mover
is a thin executor over ur_rtde.

A ur_rtde moveL *path* runs through intermediate waypoints on blend arcs instead of
stopping at each: every segment still follows the controller's trapezoidal profile
inside its own (v, a), so the limits hold while the decelerate-to-zero /
re-accelerate phases at intermediate points disappear. Blend radii are a fraction
of the shorter adjacent segment, so neighbouring blends never overlap.
"""

import gc
import itertools
import time
from dataclasses import dataclass, replace
from typing import List, Optional, Sequence

import numpy as np

from pick3d import guard, trajectory, ur3_ik

# servoL tracking. Lower look-ahead / higher gain = tighter tracking and quicker arrival; the
# soft 0.10-0.15 s / 180-300 used for 15-30 Hz policy targets (jingwu UR3 deploy) masks a coarse
# target staircase, which these dense, pre-smoothed 125 Hz streams do not have.
SERVO_LOOKAHEAD = 0.05  # s; ur_rtde range 0.03-0.2
SERVO_GAIN = 500  # ur_rtde range 100-2000
SETTLE_POS = 0.0007  # m; end of a streamed move: actual within this of the target...
SETTLE_SPEED = 0.002  # m/s; ...and this slow
SETTLE_TIMEOUT = 1.0  # s

SETTLE_Q = 0.0005  # rad; servoJ end of move: every joint within this of the target...
SETTLE_QD = 0.005  # rad/s; ...and this slow

RESUME_ATTEMPTS = 3  # resumes per Mover.go call
RESUME_WAIT_S = 180.0  # s; how long to wait for the robot to be RUNNING / NORMAL again
UNLOCK_DELAY_S = 5.5  # s; UR: a protective stop can be unlocked 5 s after it happened
SAFETY_NORMAL, SAFETY_REDUCED, SAFETY_PROTECTIVE = 1, 2, 3  # ur_rtde getSafetyMode()
ROBOT_RUNNING = 7  # ur_rtde getRobotMode()
SAFETY_NAMES = {1: "NORMAL", 2: "REDUCED", 3: "PROTECTIVE_STOP", 4: "RECOVERY", 5: "SAFEGUARD_STOP",
                6: "SYSTEM_EMERGENCY_STOP", 7: "ROBOT_EMERGENCY_STOP", 8: "VIOLATION", 9: "FAULT"}

PATH_OVERHEAD_S = 1.5  # measured 1.3-1.6 s: a ur_rtde moveL(path) call costs this on top of the motion (CB3)
DUP_POS = 0.0005  # m; a waypoint this close to the previous one (and same orientation) is dropped
DUP_ROT = 0.0035  # rad (~0.2 deg)


@dataclass(frozen=True)
class Limits:
    v: float  # TCP speed, m/s
    a: float  # TCP acceleration, m/s^2


@dataclass(frozen=True)
class Profile:
    travel: Limits = Limits(0.25, 0.8)  # free space
    approach: Limits = Limits(0.05, 0.5)  # last centimetres before contact / release
    max_blend: float = 0.03  # m
    blend_fraction: float = 0.4  # of the shorter adjacent segment; <= 0.5 keeps blends disjoint
    smooth_s: float = 0.15  # servo trajectories: jerk-limiting moving-average window (shorter = snappier)

    def scaled(self, k: float, v_cap: float = 0.5, a_cap: float = 2.0) -> "Profile":
        """Scale the travel limits (not the approach), capped."""
        t = Limits(min(v_cap, self.travel.v * k), min(a_cap, self.travel.a * k))
        return replace(self, travel=t)


@dataclass(frozen=True)
class Waypoint:
    pose: Sequence[float]  # [x, y, z, rx, ry, rz], base frame, rotvec
    limits: Limits  # applies to the motion into this waypoint
    stop: bool = False  # reach at rest (contact, release, camera shot)


def _rot_angle(a: Sequence[float], b: Sequence[float]) -> float:
    """Angle between two rotvecs' rotations."""
    def R(r):
        r = np.asarray(r, dtype=np.float64)
        th = np.linalg.norm(r)
        if th < 1e-12:
            return np.eye(3)
        k = r / th
        K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K
    c = (np.trace(R(a).T @ R(b)) - 1) / 2
    return float(np.arccos(np.clip(c, -1.0, 1.0)))


def plan(waypoints: Sequence[Waypoint], start_pose: Optional[Sequence[float]], profile: Profile) -> List[List[float]]:
    """ur_rtde moveL path rows [x, y, z, rx, ry, rz, v, a, blend]."""
    pts: List[Waypoint] = []
    prev = list(start_pose) if start_pose is not None else None
    for w in waypoints:
        if prev is not None and (np.linalg.norm(np.subtract(w.pose[:3], prev[:3])) < DUP_POS
                                 and _rot_angle(w.pose[3:], prev[3:]) < DUP_ROT):
            if pts and w.stop:  # a duplicate that must be at rest makes the previous one a stop
                pts[-1] = replace(pts[-1], stop=True)
            continue
        pts.append(w)
        prev = list(w.pose)
    if not pts:
        return []

    origin = start_pose if start_pose is not None else pts[0].pose
    seg = [float(np.linalg.norm(np.subtract(pts[0].pose[:3], origin[:3])))]
    seg += [float(np.linalg.norm(np.subtract(b.pose[:3], a.pose[:3]))) for a, b in zip(pts, pts[1:])]

    rows = []
    for i, w in enumerate(pts):
        last = i == len(pts) - 1
        if w.stop or last:
            r = 0.0
        else:
            # Blend at waypoint i joins segment i (into it) and i+1 (out of it).
            r = min(profile.max_blend, profile.blend_fraction * min(seg[i], seg[i + 1]))
            if r < 0.001:
                r = 0.0
        rows.append([float(x) for x in w.pose] + [w.limits.v, w.limits.a, r])
    return rows


def trapezoid_time(length: float, lim: Limits) -> float:
    """Rest-to-rest time for a straight move under (v, a)."""
    if length <= 0:
        return 0.0
    if length >= lim.v ** 2 / lim.a:
        return length / lim.v + lim.v / lim.a
    return 2.0 * np.sqrt(length / lim.a)


def stop_and_go_time(rows: Sequence[Sequence[float]], start_pose: Sequence[float]) -> float:
    """What the same path would take stopping at every waypoint (for comparison logs)."""
    t, prev = 0.0, start_pose
    for r in rows:
        t += trapezoid_time(float(np.linalg.norm(np.subtract(r[:3], prev[:3]))), Limits(r[6], r[7]))
        prev = r
    return t


def blended_time(rows: Sequence[Sequence[float]], start_pose: Sequence[float]) -> float:
    """Rough time of the same path blended (no intermediate stops): cruise every segment at its v,
    plus one speed-up and one slow-down at the ends."""
    t, prev = 0.0, start_pose
    for r in rows:
        t += float(np.linalg.norm(np.subtract(r[:3], prev[:3]))) / r[6]
        prev = r
    return t + rows[0][6] / rows[0][7]


def path_length(rows: Sequence[Sequence[float]], start_pose: Sequence[float]) -> float:
    pts = [start_pose[:3]] + [r[:3] for r in rows]
    return float(sum(np.linalg.norm(np.subtract(b, a)) for a, b in zip(pts, pts[1:])))


def shortest_tour(points: Sequence[Sequence[float]], start: int = 0) -> List[int]:
    """Visit order over `points` beginning at `start` minimising total travel (brute force, <= 8 points)."""
    if len(points) > 8:
        raise ValueError("shortest_tour is brute force; keep it to <= 8 points")
    rest = [i for i in range(len(points)) if i != start]
    P = np.asarray(points, dtype=np.float64)

    def cost(order):
        return sum(np.linalg.norm(P[b] - P[a]) for a, b in zip(order, order[1:]))
    return min(([start] + list(p) for p in itertools.permutations(rest)), key=cost)


def remaining(waypoints: Sequence[Waypoint], start_pose: Sequence[float], at: Sequence[float]) -> List[Waypoint]:
    """The waypoints still ahead when a move from start_pose was cut off with the TCP at `at`:
    those after the closest point of the start -> waypoint polyline."""
    pts = [np.asarray(start_pose[:3], float)] + [np.asarray(w.pose[:3], float) for w in waypoints]
    p = np.asarray(at[:3], float)
    best, best_d = 0, np.inf
    for i, (a, b) in enumerate(zip(pts[:-1], pts[1:])):
        ab = b - a
        u = np.clip((p - a) @ ab / max(ab @ ab, 1e-12), 0.0, 1.0)
        d = np.linalg.norm(a + u * ab - p)
        if d < best_d - 1e-9:
            best, best_d = i, d
    return list(waypoints[best:])


class Mover:
    """Executes waypoint groups on a UR arm through ur_rtde, logging achieved average speed."""

    def __init__(self, rtde_c, rtde_r, profile: Profile, verbose: bool = True, executor: str = "servoj",
                 servo_lookahead: float = SERVO_LOOKAHEAD, servo_gain: float = SERVO_GAIN,
                 joint_v: float = ur3_ik.JOINT_V_MAX, joint_a: float = ur3_ik.JOINT_A_MAX,
                 resume: str = "wait", host: Optional[str] = None, tcp: Optional[Sequence[float]] = None,
                 arm: Optional[str] = None):
        """arm ("left" / "right"): every move is first checked against the motion guard (pick3d/guard.py:
        fingertips in front of the base line, base joint and last wrist joint inside their ranges) and
        refused if it would leave it. None: no guard (calibration scripts with their own limits)."""
        if executor not in ("servoj", "servo", "movel"):
            raise ValueError(f"executor {executor!r}")
        if resume not in ("wait", "unlock", "off"):
            raise ValueError(f"resume {resume!r}")
        self._c = rtde_c
        self._r = rtde_r
        self.arm = arm
        self._home_q = None
        if arm is not None:
            from pick3d import arm_home
            self._home_q = arm_home.get(arm)
        self.profile = profile
        self.verbose = verbose
        self.executor = executor
        self.servo_lookahead = float(min(0.2, max(0.03, servo_lookahead)))
        self.servo_gain = float(min(2000.0, max(100.0, servo_gain)))
        self.joint_v, self.joint_a = float(joint_v), float(joint_a)
        self.resume, self.host = resume, host
        # `tcp`: the setTcp() offset to restore after a reconnect (default: read back). The IK does not
        # use it: before every move it infers the tool offset the controller applies from what it
        # reports (actual TCP pose vs the joints' nominal FK, _tool) - getTCPOffset() right after a
        # setTcp() can still return the old one, and the inferred one absorbs the ~1 mm gap between
        # the nominal and the controller's kinematics.
        self.tcp = list(tcp) if tcp is not None else list(rtde_c.getTCPOffset())
        # watch: an object with tick(i, rows) -> None | (a, new_rows), called every period of a servoJ stream
        # (cheap: it must not hold up the 8 ms loop); new_rows replace rows[a:] (a > i, same length), e.g. a
        # correction folded into the rest of a descent (fine_grasp.DescentLook). None: nothing watches.
        self.watch = None

    def travel(self, pose: Sequence[float], stop: bool = False) -> Waypoint:
        return Waypoint(list(pose), self.profile.travel, stop)

    def approach(self, pose: Sequence[float]) -> Waypoint:
        return Waypoint(list(pose), self.profile.approach, True)

    def turn_wrist(self, angle: float, speed: float = 2.0, acc: float = 4.0, label: str = "turn wrist") -> bool:
        """Rotate only the last joint by `angle` rad (moveJ): turns the tool about its own z axis in
        place. With a vertical tool that is a pure yaw change - and far quicker than a rotation-only
        moveL, whose rotation is timed with the linear speed limit (rad/s = m/s)."""
        if abs(angle) < 1e-3:
            return True
        q = list(self._r.getActualQ())
        q[5] += angle
        if self.arm is not None:
            why = guard.joints_problem(self.arm, q, self._home_q)
            if why:
                print(f"[motion] {label}: REFUSED by the motion guard: {why}")
                return False
        t0 = time.monotonic()
        ok = self._c.moveJ(q, speed, acc)
        if self.verbose:
            print(f"[motion] {label}: wrist {np.degrees(angle):+.1f} deg in {time.monotonic() - t0:.2f} s"
                  f"{'' if ok else '  FAILED'}")
        return bool(ok)

    def unwind(self, label: str = "unwind wrist") -> bool:
        """Guarded arms: a last wrist joint a full turn or more from its home value (the cable wound round)
        is turned back by whole turns where it stands; the tool does not move. True if nothing was needed
        or it was done."""
        if self.arm is None:
            return True
        turns = int(np.round((self._r.getActualQ()[5] - self._home_q[5]) / (2 * np.pi)))
        if turns == 0:
            return True
        print(f"[motion] last wrist joint {np.degrees(self._r.getActualQ()[5]):+.0f} deg, home "
              f"{np.degrees(self._home_q[5]):+.0f} deg: {abs(turns)} turn(s) wound up; turning it back in place")
        return self.turn_wrist(-turns * 2 * np.pi, label=label)

    def go(self, waypoints: Sequence[Waypoint], label: str = "") -> bool:
        """Run the group ending at rest; resume it after a stop (see the module doc). False if the
        controller refused/failed, the joint-space check rejected it, or it could not be resumed."""
        waypoints = list(waypoints)
        start = self._r.getActualTCPPose()
        for attempt in range(RESUME_ATTEMPTS + 1):
            result = self._go_once(waypoints, label)
            if result is not None:  # done, or refused before moving (nothing to resume)
                return result
            if self.resume == "off" or attempt == RESUME_ATTEMPTS or not self._recover(label):
                return False
            at = self._r.getActualTCPPose()
            waypoints = remaining(waypoints, start, at)
            start = at
            if self.verbose:
                print(f"[motion] {label or 'move'}: resuming ({attempt + 1}/{RESUME_ATTEMPTS}) with "
                      f"{len(waypoints)} waypoint(s) left")
        return False

    def _tool(self):
        """(flange -> TCP transform, as a pose) from the current joints and the reported TCP pose."""
        T = np.linalg.inv(ur3_ik.fk(self._r.getActualQ())) @ ur3_ik.pose_T(self._r.getActualTCPPose())
        return T, list(np.r_[T[:3, 3], trajectory.log_so3(T[:3, :3])])

    def _go_once(self, waypoints, label) -> Optional[bool]:
        """True: done; False: refused before moving; None: cut off while moving (resumable)."""
        self._tcp_T = self._tool()[0]
        if self.executor in ("servoj", "servo"):
            start = self._r.getActualTCPPose()
            pts = [trajectory.Point(w.pose, w.limits.v, w.limits.a, w.stop) for w in waypoints]
            poses, info = trajectory.build(pts, start, self.profile.max_blend, self.profile.blend_fraction,
                                           smooth_s=self.profile.smooth_s)
            if len(poses):
                try:
                    jp = ur3_ik.joint_path(poses, self._r.getActualQ(), self._tcp_T, self.joint_v, self.joint_a)
                except ur3_ik.IKError as e:
                    print(f"[motion] {label or 'move'}: REFUSED by the joint-space check: {e}")
                    return False
                if self.arm is not None:  # nothing moves if the path would leave the guarded workspace
                    why = guard.path_problem(self.arm, np.vstack([self._r.getActualQ(), jp.q]), self._tcp_T,
                                             self._home_q)
                    if why:
                        print(f"[motion] {label or 'move'}: REFUSED by the motion guard: {why}")
                        return False
                if jp.scale > 1.0 + 1e-3 and self.verbose:
                    print(f"[motion] {label or 'move'}: slowed x{jp.scale:.2f} for the joint limits "
                          + (f"(locally up to x{jp.slowest:.2f}; " if jp.t is not None else "(the whole move; ")
                          + f"{self.joint_v:.1f} rad/s, {self.joint_a:.1f} rad/s^2)")
                if self.executor == "servoj":
                    return self._stream(jp.q, info, label, joint=True, scale=jp.scale)
                if jp.t is not None:
                    poses = ur3_ik._warp(np.vstack([start, poses]), jp.t, trajectory.DT)[1:]
                elif jp.scale > 1.0 + 1e-3:
                    poses = ur3_ik._resample(np.vstack([start, poses]), jp.scale)[1:]
                return self._stream(poses, info, label, scale=jp.scale)
            if not info.get("rotation_only"):
                return True  # nothing to do
        why = ur3_ik.check_poses([w.pose for w in waypoints], self._r.getActualQ(), self._tcp_T)
        if not why and self.arm is not None:  # controller-planned move: its waypoints and where it starts
            why = guard.joints_problem(self.arm, self._r.getActualQ(), self._home_q) or next(
                (g for g in (guard.point_problem(w.pose, "a waypoint") for w in waypoints) if g), "")
        if why:
            print(f"[motion] {label or 'move'}: REFUSED by the joint-space check: {why}")
            return False
        return True if self._go_movel(waypoints, label) else None

    def _recover(self, label) -> bool:
        """Wait until the robot can move again, then reconnect / re-upload the control script and
        restore the TCP. True when ready."""
        t0, said, stop_seen, unlocks = time.monotonic(), None, None, 0
        while time.monotonic() - t0 < RESUME_WAIT_S:
            try:
                if not self._r.isConnected():
                    self._r.reconnect()
                safety, mode = self._r.getSafetyMode(), self._r.getRobotMode()
            except RuntimeError as e:
                safety, mode = None, None
                state = f"receive interface: {e}"
            else:
                state = f"safety {SAFETY_NAMES.get(safety, safety)}, robot mode {mode}"
            if safety == SAFETY_PROTECTIVE:
                stop_seen = stop_seen or time.monotonic()
                if (self.resume == "unlock" and self.host and unlocks < RESUME_ATTEMPTS
                        and time.monotonic() - stop_seen > UNLOCK_DELAY_S):
                    unlocks += 1
                    print(f"[motion] {label or 'move'}: unlocking the protective stop (dashboard)")
                    self._unlock()
            if safety in (SAFETY_NORMAL, SAFETY_REDUCED) and mode == ROBOT_RUNNING:
                try:
                    if not self._c.isConnected():
                        self._c.reconnect()
                    if not self._c.isProgramRunning():
                        self._c.reuploadScript()
                    self._c.setTcp(self.tcp)
                    time.sleep(0.1)
                    if self._c.isProgramRunning():
                        print(f"[motion] {label or 'move'}: control script running again")
                        return True
                except RuntimeError as e:
                    state = f"reconnecting: {e}"
            if state != said:
                print(f"[motion] {label or 'move'}: stopped ({state}); waiting for the robot "
                      f"(clear the stop on the pendant) up to {RESUME_WAIT_S:.0f} s")
                said = state
            time.sleep(0.5)
        print(f"[motion] {label or 'move'}: robot not ready after {RESUME_WAIT_S:.0f} s; giving up")
        return False

    def _unlock(self):
        try:
            from dashboard_client import DashboardClient
            d = DashboardClient(self.host)
            d.connect()
            d.closeSafetyPopup()
            d.unlockProtectiveStop()
            d.disconnect()
        except Exception as e:  # noqa: BLE001 - the wait loop keeps reporting the state
            print(f"[motion] dashboard unlock failed: {e}")

    def _stream(self, rows_in, info, label, joint=False, scale=1.0) -> Optional[bool]:
        """servoJ (joint=True) / servoL the samples at their period, then hold the last setpoint
        until the arm settles. True: done; None: cut off (stream refused or the script stopped)."""
        dt = trajectory.DT
        rows = [list(map(float, p)) for p in rows_in]  # no allocation inside the timed loop
        servo = self._c.servoJ if joint else self._c.servoL
        gc_was = gc.isenabled()
        gc.disable()  # a GC pass in the 8 ms loop would show as a servo hiccup
        late, worst, t_last = 0, 0.0, None
        try:
            t0 = time.monotonic()
            ok = True
            watch = self.watch if joint else None
            for i, row in enumerate(rows):
                tick = self._c.initPeriod()
                now = time.perf_counter()
                if t_last is not None:
                    gap = now - t_last
                    worst = max(worst, gap)
                    late += gap > 1.5 * dt
                t_last = now
                try:
                    ok = servo(row, 0.0, 0.0, dt, self.servo_lookahead, self.servo_gain)
                except RuntimeError:
                    ok = False
                if not ok:
                    break
                if watch is not None:
                    swap = watch.tick(i, rows)
                    if swap is not None and i < swap[0] and swap[0] + len(swap[1]) == len(rows):
                        rows[swap[0]:] = swap[1]  # (one list operation: the loop never sees half of it)
                self._c.waitPeriod(tick)
            t_stream = time.monotonic() - t0
            settled = False
            goal = rows[-1]
            while ok and time.monotonic() - t0 - t_stream < SETTLE_TIMEOUT:
                tick = self._c.initPeriod()
                try:
                    servo(goal, 0.0, 0.0, dt, self.servo_lookahead, self.servo_gain)
                except RuntimeError:
                    ok = False
                    break
                self._c.waitPeriod(tick)
                if joint:
                    act, spd = self._r.getActualQ(), self._r.getActualQd()
                    if np.max(np.abs(np.subtract(act, goal))) < SETTLE_Q and np.max(np.abs(spd)) < SETTLE_QD:
                        settled = True
                        break
                else:
                    act, spd = self._r.getActualTCPPose(), self._r.getActualTCPSpeed()
                    if (np.linalg.norm(np.subtract(act[:3], goal[:3])) < SETTLE_POS
                            and np.linalg.norm(spd[:3]) < SETTLE_SPEED):
                        settled = True
                        break
            try:
                self._c.servoStop()
            except RuntimeError:
                ok = False
        finally:
            if gc_was:
                gc.enable()
        dt_all = time.monotonic() - t0
        if self.verbose:
            print(f"[motion] {label or 'move'}: {'servoJ' if joint else 'servoL'} {info['length'] * 100:.1f} cm in "
                  f"{dt_all:.2f} s (plan {info['duration'] * scale:.2f} s + settle {dt_all - t_stream:.2f} s, avg "
                  f"{info['length'] / max(dt_all, 1e-6):.3f} m/s; late ticks {late}, worst period "
                  f"{worst * 1000:.1f} ms){'' if settled else '  NOT SETTLED' if ok else '  CUT OFF'}")
        return True if ok else None

    def _go_movel(self, waypoints: Sequence[Waypoint], label: str = "") -> bool:
        """moveL: one blended path or plain moveLs one after another, whichever is estimated faster
        (the path call has PATH_OVERHEAD_S of fixed cost)."""
        start = self._r.getActualTCPPose()
        rows = plan(waypoints, start, self.profile)
        if not rows:
            return True
        t_seq, t_path = stop_and_go_time(rows, start), blended_time(rows, start) + PATH_OVERHEAD_S
        blended = len(rows) > 1 and t_path < t_seq
        t0 = time.monotonic()
        if blended:
            ok = self._c.moveL(rows)
        else:  # plain moveL per waypoint: stops at each, but no path overhead
            ok = all(self._c.moveL(r[:6], r[6], r[7]) for r in rows)
        dt = time.monotonic() - t0
        if self.verbose:
            length = path_length(rows, start)
            mode = f"blended path ({sum(1 for r in rows if r[8] > 0)} blends)" if blended else "sequential"
            print(f"[motion] {label or 'move'}: {len(rows)} pts {mode}, {length * 100:.1f} cm in {dt:.2f} s "
                  f"(avg {length / max(dt, 1e-6):.3f} m/s; est sequential {t_seq:.2f} s, "
                  f"path {t_path:.2f} s){'' if ok else '  FAILED'}")
        return bool(ok)
