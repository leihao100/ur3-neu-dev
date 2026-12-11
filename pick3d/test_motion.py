"""Mover: servoJ execution with the elbow-up / joint-limit check, and resume after a cut-off move;
a fake ur_rtde arm, no robot needed.

    .venv/bin/python -m unittest pick3d.test_motion -v
"""

import os
import sys
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pick3d import motion, trajectory, ur3_ik  # noqa: E402

TCP = [0, 0, 0.215, 0, 0, 0]
HOME = np.array([1.6462, -1.5214, 1.6093, -1.8072, -1.4313, 0.0029])  # right arm home, elbow up


class FakeArm:
    """Both RTDE interfaces: servoJ moves the joints instantly; failures are scripted."""

    def __init__(self, q, cut_at=None, stop_polls=0):
        self.q = np.array(q, float)
        self.cut_at = cut_at  # servo call that fails (protective stop)
        self.stop_polls = stop_polls  # getSafetyMode() polls that still report the stop
        self.calls = 0
        self.running = True
        self.reuploads = 0
        self.tcp_set = []

    # control interface
    def getTCPOffset(self): return TCP
    def setTcp(self, tcp): self.tcp_set.append(list(tcp))
    def initPeriod(self): return 0
    def waitPeriod(self, t): pass
    def servoStop(self): pass
    def isConnected(self): return True
    def reconnect(self): pass
    def isProgramRunning(self): return self.running
    def reuploadScript(self): self.reuploads += 1; self.running = True

    def servoJ(self, q, *_):
        self.calls += 1
        if not self.running:
            return False
        if self.cut_at is not None and self.calls == self.cut_at:
            self.running, self.cut_at = False, None
            return False
        self.q = np.array(q, float)
        return True

    def servoL(self, pose, *_):
        raise AssertionError("servoJ executor must not call servoL")

    # receive interface
    def getActualQ(self): return list(self.q)
    def getActualQd(self): return [0.0] * 6
    def getActualTCPPose(self):
        T = ur3_ik.fk(self.q, ur3_ik.pose_T(TCP))
        return list(np.r_[T[:3, 3], trajectory.log_so3(T[:3, :3])])
    def getActualTCPSpeed(self): return [0.0] * 6
    def getRobotMode(self): return motion.ROBOT_RUNNING

    def getSafetyMode(self):
        if not self.running and self.stop_polls > 0:
            self.stop_polls -= 1
            return motion.SAFETY_PROTECTIVE
        return motion.SAFETY_NORMAL


def offset(pose, dx, dy, dz):
    return [pose[0] + dx, pose[1] + dy, pose[2] + dz] + list(pose[3:])


class MoverTest(unittest.TestCase):
    def mover(self, arm, **kw):
        return motion.Mover(arm, arm, motion.Profile(), verbose=False, **kw)

    def test_servoj_reaches_the_goal(self):
        arm = FakeArm(HOME)
        m = self.mover(arm)
        goal = offset(arm.getActualTCPPose(), 0.10, 0.05, -0.04)
        self.assertTrue(m.go([m.travel(goal, stop=True)], "test"))
        self.assertLess(np.linalg.norm(np.subtract(arm.getActualTCPPose()[:3], goal[:3])), 1e-4)
        self.assertEqual(ur3_ik.config_ok(arm.q), "")

    def test_elbow_down_start_is_refused_without_moving(self):
        T = ur3_ik.fk(HOME, ur3_ik.pose_T(TCP))
        down = ur3_ik.ik_near(T, [HOME[0], -0.05, -HOME[2], -0.06, HOME[4], HOME[5]], ur3_ik.pose_T(TCP))
        self.assertTrue(ur3_ik.config_ok(down).startswith("elbow down"))
        arm = FakeArm(down)
        m = self.mover(arm)
        self.assertFalse(m.go([m.travel(offset(arm.getActualTCPPose(), 0.05, 0, 0), stop=True)], "test"))
        self.assertEqual(arm.calls, 0)

    def test_joint_limits_hold_on_the_streamed_path(self):
        arm = FakeArm(HOME)
        sent = []
        orig = arm.servoJ
        arm.servoJ = lambda q, *a: (sent.append(list(q)), orig(q, *a))[1]
        m = motion.Mover(arm, arm, motion.Profile(travel=motion.Limits(0.8, 3.0), smooth_s=0.08), verbose=False)
        self.assertTrue(m.go([m.travel(offset(arm.getActualTCPPose(), -0.38, 0.06, -0.05), stop=True)], "fast"))
        Q = np.array([HOME] + sent)
        v = np.diff(Q, axis=0) / trajectory.DT
        a = np.diff(v, axis=0) / trajectory.DT
        self.assertLessEqual(np.max(np.abs(v)), ur3_ik.JOINT_V_MAX + 1e-6)
        self.assertLessEqual(np.max(np.abs(a)), ur3_ik.JOINT_A_MAX * 1.02)

    def test_only_the_stretch_over_the_joint_limits_is_slowed(self):
        """A move with a 90 deg wrist turn: the joint limits hold, the path is the planned one, and it takes
        less time than slowing the whole move down by the peak."""
        import cv2
        tcp = ur3_ik.pose_T(TCP)
        T0 = ur3_ik.fk(HOME, tcp)
        T1 = T0.copy()
        T1[:3, 3] += [-0.03, 0.01, 0.06]
        T1[:3, :3] = T0[:3, :3] @ cv2.Rodrigues(np.array([0.0, 0.0, np.pi / 2]))[0]
        pose = lambda T: list(np.r_[T[:3, 3], trajectory.log_so3(T[:3, :3])])
        poses, info = trajectory.build([trajectory.Point(pose(T1), 0.375, 2.0, True)], pose(T0), 0.03, 0.4)
        whole = ur3_ik.joint_path(poses, HOME, tcp, local=False)
        part = ur3_ik.joint_path(poses, HOME, tcp)
        self.assertGreater(whole.scale, 1.5)  # the case needs slowing down at all
        self.assertIsNotNone(part.t)
        self.assertLess(len(part.q), 0.9 * len(whole.q))
        Q = np.vstack([HOME, part.q])
        v = np.diff(Q, axis=0) / trajectory.DT
        a = np.diff(v, axis=0) / trajectory.DT
        self.assertLessEqual(np.max(np.abs(v)), ur3_ik.JOINT_V_MAX + 1e-6)
        self.assertLessEqual(np.max(np.abs(a)), ur3_ik.JOINT_A_MAX * 1.001)
        np.testing.assert_allclose(part.q[-1], whole.q[-1], atol=1e-9)
        planned = np.array([p[:3] for p in poses])
        tips = np.array([ur3_ik.fk(q, tcp)[:3, 3] for q in part.q[::5]])
        off = np.linalg.norm(tips[:, None] - planned[None], axis=2).min(axis=1)
        self.assertLess(off.max(), 0.002)  # on the planned TCP path (samples are up to 3 mm apart)
        self.assertTrue(np.all(np.diff(part.t) >= trajectory.DT - 1e-12))  # never faster than planned

    def test_resume_after_protective_stop_finishes_the_remaining_waypoints(self):
        arm = FakeArm(HOME, cut_at=40, stop_polls=2)
        m = self.mover(arm)
        p0 = arm.getActualTCPPose()
        a, b = offset(p0, 0.08, 0.0, 0.0), offset(p0, 0.08, -0.08, -0.03)
        with mock.patch.object(motion.time, "sleep"):
            self.assertTrue(m.go([m.travel(a), m.travel(b, stop=True)], "test"))
        self.assertLess(np.linalg.norm(np.subtract(arm.getActualTCPPose()[:3], b[:3])), 1e-4)
        self.assertEqual(arm.reuploads, 1)
        self.assertEqual(arm.tcp_set, [TCP])  # the TCP is restored after the re-upload

    def test_stale_tcp_offset_reading_does_not_matter(self):
        arm = FakeArm(HOME)
        arm.getTCPOffset = lambda: [0.0] * 6  # e.g. read before a setTcp() took effect
        m = self.mover(arm)  # no tcp given: reads the stale offset, which the IK must not use
        goal = offset(arm.getActualTCPPose(), 0.06, -0.04, 0.02)
        self.assertTrue(m.go([m.travel(goal, stop=True)], "test"))
        self.assertLess(np.linalg.norm(np.subtract(arm.getActualTCPPose()[:3], goal[:3])), 1e-4)
        self.assertLess(np.linalg.norm(np.subtract(m._tool()[1], TCP)), 1e-9)  # what the IK used

    def test_resume_off_fails(self):
        arm = FakeArm(HOME, cut_at=10)
        m = self.mover(arm, resume="off")
        self.assertFalse(m.go([m.travel(offset(arm.getActualTCPPose(), 0.08, 0, 0), stop=True)], "test"))

    def test_remaining_skips_passed_waypoints(self):
        W = [motion.Waypoint([x, 0, 0, 0, 0, 0], motion.Limits(0.1, 1)) for x in (0.1, 0.2, 0.3)]
        self.assertEqual([w.pose[0] for w in motion.remaining(W, [0, 0, 0], [0.15, 0.001, 0])], [0.2, 0.3])
        self.assertEqual([w.pose[0] for w in motion.remaining(W, [0, 0, 0], [0.02, 0, 0])], [0.1, 0.2, 0.3])



class FaceCam:
    """A wrist camera at the TCP (T_tcp_cam = I) that sees one square top face; it reads `e` off (TCP x, y)."""
    sync = True

    def __init__(self, arm, centre, side, e):
        self.arm, self.centre, self.side, self.e = arm, np.asarray(centre, float), side, np.r_[e, 0.0]
        u = np.linspace(-side / 2, side / 2, 40)
        self.grid = np.stack(np.meshgrid(u, u), -1).reshape(-1, 2)

    def points_cam(self, near=0.07, far=0.5, frames=5, on_frame=None):
        if on_frame is not None:
            on_frame(None)
        T = ur3_ik.pose_T(self.arm.getActualTCPPose())
        P = self.centre + np.c_[self.grid, np.zeros(len(self.grid))] @ T[:3, :3].T  # (face square in the tool axes)
        return (P - T[:3, 3]) @ T[:3, :3] + self.e, None


class DescentLookTest(unittest.TestCase):
    def test_the_correction_is_folded_into_the_descent(self):
        """Coming down 12 cm onto a grasp pose with the object 4 mm off along x (closing axis, camera error
        known: +1 mm) and 2 mm along y (not known: left): the arm ends 4 mm over, without stopping to look."""
        from pick3d import fine_grasp
        arm = FakeArm(HOME)
        m = motion.Mover(arm, arm, motion.Profile(), verbose=False)
        tcp = ur3_ik.pose_T(TCP)
        T0 = ur3_ik.fk(HOME, tcp)
        T_g = T0.copy()
        T_g[:3, 3] += 0.12 * T0[:3, 2]  # down the tool axis
        depth, off = 0.03, np.array([0.004, -0.002])
        centre = T_g[:3, 3] + T_g[:3, :3] @ np.r_[off, -depth]
        cam = FaceCam(arm, centre, 0.04, [0.001, 0.0])
        look = fine_grasp.DescentLook(cam, np.eye(4), arm, m, T_g, (0.02, 0.02), depth, [0.001, 0.0],
                                      [True, False], size=(0.04, None))
        m.watch = look.start()
        self.assertTrue(m.go([m.approach(list(np.r_[T_g[:3, 3], trajectory.log_so3(T_g[:3, :3])]))], "descend"))
        m.watch = None
        look.close()
        self.assertEqual(look.status, "folded", look.why)
        end = T_g[:3, :3].T @ (ur3_ik.fk(arm.q, tcp)[:3, 3] - T_g[:3, 3])
        np.testing.assert_allclose(end, [0.004, 0.0, 0.0], atol=3e-4)
        self.assertGreater(min(r["up_mm"] for r in look.readings), (depth + fine_grasp.LOOK_ABOVE_TOP) * 1000)


    def test_threaded_with_frame_timestamps(self):
        """The real camera's way: a worker thread, 30 fps frames stamped with host time ~30 ms before they
        arrive, the servo loop at its real 8 ms period."""
        import threading
        import time as rtime
        from pick3d import fine_grasp

        class RealTimeArm(FakeArm):
            def waitPeriod(self, t):
                rtime.sleep(trajectory.DT)

        class LaggedCam(FaceCam):
            sync = False
            lock = threading.Lock()

            def points_cam(self, near=0.07, far=0.5, frames=5, on_frame=None):
                rtime.sleep(1 / 30)
                t = rtime.time() - 0.03  # exposed 30 ms ago; the arm has moved on since
                pts = FaceCam.points_cam(self, near, far, frames, None)  # (seen as of now: close enough
                if on_frame is not None:                                 # along the tool axis)
                    on_frame(t)
                return pts

        arm = RealTimeArm(HOME)
        m = motion.Mover(arm, arm, motion.Profile(), verbose=False)
        tcp = ur3_ik.pose_T(TCP)
        T0 = ur3_ik.fk(HOME, tcp)
        T_g = T0.copy()
        T_g[:3, 3] += 0.12 * T0[:3, 2]
        depth = 0.03
        centre = T_g[:3, 3] + T_g[:3, :3] @ np.r_[-0.005, 0.0, -depth]
        cam = LaggedCam(arm, centre, 0.04, [0.0, 0.0])
        look = fine_grasp.DescentLook(cam, np.eye(4), arm, m, T_g, (0.02, 0.02), depth, [0.0, 0.0],
                                      [True, True], size=(0.04, 0.04))
        m.watch = look.start()
        self.assertTrue(m.go([m.approach(list(np.r_[T_g[:3, 3], trajectory.log_so3(T_g[:3, :3])]))], "descend"))
        m.watch = None
        look.close()
        self.assertEqual(look.status, "folded", look.why)
        end = T_g[:3, :3].T @ (ur3_ik.fk(arm.q, tcp)[:3, 3] - T_g[:3, 3])
        np.testing.assert_allclose(end, [-0.005, 0.0, 0.0], atol=5e-4)


if __name__ == "__main__":
    unittest.main()
