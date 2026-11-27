"""The motion guard (pick3d/guard.py) on a fake arm: moves that would swing the arm behind its base line,
turn the base joint out of its range or wind the wrist up are refused before anything moves; the
symmetric-jaw grasp choice keeps the wrist near its home; a wound wrist is turned back in place.

    .venv/bin/python -m unittest pick3d.test_guard -v
"""

import unittest

import cv2
import numpy as np

from pick3d import arm_home, guard, motion, pick, trajectory, ur3_ik
from pick3d.test_motion import TCP, FakeArm, offset


class Arm(FakeArm):
    def moveJ(self, q, *_):
        self.q = np.array(q, float)
        return True


def to_pose(T):
    return list(np.r_[T[:3, 3], trajectory.log_so3(T[:3, :3])])


class GuardTest(unittest.TestCase):
    def setUp(self):
        self.home = {a: arm_home.get(a) for a in ("left", "right")}
        self.tcp = ur3_ik.pose_T(TCP)

    def mover(self, arm, q=None):
        fake = Arm(self.home[arm] if q is None else q)
        return motion.Mover(fake, fake, motion.Profile(), verbose=False, arm=arm), fake

    def test_front_moves_pass_and_homes_are_inside(self):
        for arm in ("left", "right"):
            self.assertEqual(guard.joints_problem(arm, self.home[arm], self.home[arm]), "")
            m, fake = self.mover(arm)
            start = fake.getActualTCPPose()
            self.assertTrue(m.go([m.travel(offset(start, 0.10 if arm == "right" else -0.10, 0.05, 0.03), stop=True)]))
            self.assertGreater(np.linalg.norm(fake.q - self.home[arm]), 0.05)

    def test_move_behind_the_base_line_is_refused_before_moving(self):
        # the move of run robot_20261112_161954: the left arm from above an object in front to (0.375, +0.238)
        m, fake = self.mover("left")
        start = fake.getActualTCPPose()
        behind = [0.375, 0.238, 0.10] + list(start[3:])
        self.assertFalse(m.go([m.travel(behind, stop=True)]))
        np.testing.assert_allclose(fake.q, self.home["left"])  # nothing moved
        self.assertIn("behind", guard.point_problem(behind))
        # a point just behind the line, easy to reach, is refused all the same
        m, fake = self.mover("right")
        start = fake.getActualTCPPose()
        self.assertFalse(m.go([m.travel([0.30, 0.12, start[2]] + list(start[3:]), stop=True)]))
        np.testing.assert_allclose(fake.q, self.home["right"])

    def test_base_joint_and_wrist_ranges(self):
        q = self.home["right"].copy()
        q[0] = np.radians(-100)  # pointing backwards
        self.assertIn("point backwards", guard.joints_problem("right", q, self.home["right"]))
        q = self.home["left"].copy()
        q[5] -= np.radians(342)  # where the left arm stood after that run: wound almost a full turn
        self.assertIn("wind up", guard.joints_problem("left", q, self.home["left"]))
        self.assertIn("sample 1", guard.path_problem("left", [q, q], self.tcp, self.home["left"]))
        m, fake = self.mover("right")
        self.assertFalse(m.turn_wrist(np.radians(300)))  # a wrist turn out of the range: refused
        np.testing.assert_allclose(fake.q, self.home["right"])

    def test_wound_wrist_is_turned_back_in_place(self):
        q = self.home["left"].copy()
        q[5] -= np.radians(342)
        m, fake = self.mover("left", q)
        before = ur3_ik.fk(fake.q, self.tcp)
        self.assertTrue(m.unwind())
        self.assertAlmostEqual(np.degrees(fake.q[5] - self.home["left"][5]), 18.0, places=3)
        np.testing.assert_allclose(ur3_ik.fk(fake.q, self.tcp), before, atol=1e-9)  # the tool did not move
        self.assertTrue(m.unwind())  # nothing left to do
        self.assertEqual(guard.joints_problem("left", fake.q, self.home["left"]), "")

    def test_scene_offers_nothing_behind_the_base_line(self):
        from pick3d import scene_high as sh
        bases = [(0.0, 0.0), (0.72, 0.0)]
        self.assertTrue(sh._in_reach((0.30, -0.20), sh.REACH, bases))
        self.assertTrue(sh._in_reach((-0.42, 0.07), sh.REACH, bases))  # beside the base: still the front
        self.assertFalse(sh._in_reach((1.10, 0.25), sh.REACH, bases))  # the corner object of that run
        self.assertFalse(sh._in_reach((0.20, 0.25), sh.REACH, bases))


class UnwoundGraspTest(unittest.TestCase):
    def setUp(self):
        self.home = arm_home.get("right")
        self.tcp = ur3_ik.pose_T(pick.TCP_OFFSET)
        self.T_home = ur3_ik.fk(self.home, self.tcp)

    def grasp(self, x, y, yaw_deg=0.0):
        T = self.T_home.copy()
        T[:3, 3] = [x, y, 0.03]
        T[:3, :3] = cv2.Rodrigues(np.array([0.0, 0.0, np.radians(yaw_deg)]))[0] @ self.T_home[:3, :3]
        return T

    def end(self, T, q_ref, pre):
        q = np.array(q_ref, float)
        q[5] += pre
        return np.degrees(ur3_ik.ik_reach(T, q, self.tcp)[5] - self.home[5])

    def test_near_home_nothing_changes(self):
        T = self.grasp(0.30, -0.25, 20)
        Tn, w, pre, note = pick.unwound_grasp(T, 0.05, self.T_home[:3, :3], None, self.home, self.home)
        np.testing.assert_allclose(Tn, T, atol=1e-9)
        self.assertEqual((w, pre, note), (0.05, 0.0, ""))

    def test_wrist_far_from_home_takes_the_twin_with_a_signed_turn(self):
        q = self.home.copy()
        q[5] += np.radians(170)  # 170 deg from home at the start (the tool turned with it)
        R_now = ur3_ik.fk(q, self.tcp)[:3, :3]
        T = self.grasp(0.30, -0.25, 170 + 10)  # 10 deg from the current yaw: no turn needed for the grasp
        Tn, w, pre, note = pick.unwound_grasp(T, 0.05, R_now, None, q, self.home)
        self.assertAlmostEqual(abs(np.degrees(pre)), 180.0)
        self.assertLess(abs(self.end(Tn, q, pre)), 60)  # was ~180 from home, now near it
        self.assertGreater(abs(self.end(T, q, 0.0)), 135)
        self.assertIn("in place first", note)
        np.testing.assert_allclose(Tn[:3, 3], T[:3, 3])

    def test_carry_across_the_base_counts(self):
        """The base swings ~150 deg between a pick on the far left and a place on the far right: the wrist
        turns with it, so the grasp is chosen for the whole carry."""
        q0 = ur3_ik.ik_reach(self.grasp(-0.36, -0.25), self.home, self.tcp)
        q0[5] += np.radians(150)  # arrived there with the wrist 75 deg from home; the carry adds ~110
        R_now = ur3_ik.fk(q0, self.tcp)[:3, :3]
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R_now, [-0.36, -0.27, 0.03]
        place = np.array([0.36, -0.27])  # (the straight line between them clears the base column)
        plain = pick.unwound_grasp(T, 0.05, R_now, None, q0, self.home)
        carry = pick.unwound_grasp(T, 0.05, R_now, None, q0, self.home, place)

        def worst(Tg, pre):
            q = q0.copy()
            q[5] += pre
            qg = ur3_ik.ik_reach(Tg, q, self.tcp)
            Tp = Tg.copy()
            Tp[:2, 3] = place
            return max(abs(np.degrees(x[5] - self.home[5])) for x in (qg, ur3_ik.ik_reach(Tp, qg, self.tcp)))
        self.assertGreater(worst(plain[0], plain[2]), 135)  # judged by the grasp alone it winds up on the way
        self.assertLess(worst(carry[0], carry[2]), worst(plain[0], plain[2]) - 60)


if __name__ == "__main__":
    unittest.main()
