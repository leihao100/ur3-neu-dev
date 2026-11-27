"""Offline tests of the survey's path planning (pick3d/survey.py) and the symmetric grasp choice
(pick.symmetric_grasp); no robot or camera.

    .venv/bin/python -m unittest pick3d.test_survey -v
"""

import json
import os
import unittest

import cv2
import numpy as np

from pick3d import guard, pick, survey, ur3_reach

HERE = os.path.dirname(os.path.abspath(__file__))
DOWN = np.diag([1.0, -1.0, -1.0])  # tool z straight down


def pose(x, y, z):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = DOWN, [x, y, z]
    return pick.T_to_pose(T)


class TransitTest(unittest.TestCase):
    def test_straight_when_nothing_is_near(self):
        way, z = survey.transit(pose(0.2, -0.3, 0.13), pose(0.3, -0.2, 0.09), [[0.0, -0.4, 0.05]])
        self.assertEqual(len(way), 1)

    def test_flies_over_what_stands_near_the_line(self):
        way, z = survey.transit(pose(0.2, -0.3, 0.09), pose(0.4, -0.3, 0.09), [[0.3, -0.25, 0.156]])
        self.assertAlmostEqual(z, 0.156 + survey.TRANSIT_CLEAR)
        self.assertEqual([round(p[2], 3) for p in way], [0.196, 0.196, 0.09])
        self.assertEqual([round(p[0], 2) for p in way], [0.2, 0.4, 0.4])

    def test_goes_round_the_base_column_in_front(self):
        for a, b in ((pose(0.3, -0.1, 0.1), pose(-0.3, 0.05, 0.1)), (pose(0.3, 0.05, 0.1), pose(-0.3, 0.05, 0.1)),
                     (pose(-0.25, 0.0, 0.1), pose(0.25, 0.02, 0.1))):
            way, _ = survey.transit(a, b, [])
            self.assertGreater(len(way), 1)
            self.assertEqual(survey.reach_problem(way, a), "")  # no leg through the base column
            for p in way:
                self.assertLessEqual(p[1], guard.BACK_Y + 1e-9)  # and never behind the base line
            self.assertLess(min(p[1] for p in way), -0.15)  # it goes round the front

    def test_nothing_behind_the_base_line(self):
        self.assertIn("behind", survey.reach_problem([pose(0.3, 0.24, 0.1)]))
        with open(os.path.join(HERE, "handeye_left.json")) as f:
            T = np.linalg.inv(pick.pose_to_T(pick.TCP_OFFSET)) @ np.array(json.load(f)["T_flange_cam"])
        pick.VIEW_OFFSETS = pick.VIEW_OFFSETS_1
        # the move of run robot_20261112_161954 that swung the left arm round: object 8 behind the base line
        objs = [{"id": 5, "point": [-0.287, -0.202, 0.047, 0.038]}, {"id": 8, "point": [0.375, 0.238, 0.04, 0.032]}]
        views, back = survey.plan(objs, [], pose(-0.139, -0.297, 0.127), T, pick)
        by = {v["id"]: v for v in views}
        self.assertIn("behind the arm's base line", by[8]["skip"])
        self.assertNotIn("skip", by[5])

    def test_reach_limit_shrinks_with_height(self):
        self.assertEqual(survey.reach_problem([pose(0.42, 0.0, 0.09)]), "")
        self.assertIn("limit", survey.reach_problem([pose(0.42, 0.0, 0.25)]))


@unittest.skipUnless(os.path.exists(os.path.join(HERE, "handeye_right.json")), "no hand-eye calibration")
class PlanTest(unittest.TestCase):
    def setUp(self):
        with open(os.path.join(HERE, "handeye_right.json")) as f:
            self.T_tcp_cam = np.linalg.inv(pick.pose_to_T(pick.TCP_OFFSET)) @ np.array(json.load(f)["T_flange_cam"])
        pick.VIEW_OFFSETS = pick.VIEW_OFFSETS_1

    def test_order_looks_and_a_look_next_to_a_stack(self):
        objs = [{"id": 3, "point": [0.25, -0.22, 0.153, 0.150], "rest_h": 0.105},
                {"id": 7, "point": [0.40, -0.05, 0.045, 0.042]},
                {"id": 10, "point": [0.28, -0.29, 0.05, 0.047]}]
        obst = [[o["point"][0], o["point"][1], o["point"][3]] for o in objs]
        views, back = survey.plan(objs, obst, pose(0.139, -0.297, 0.127), self.T_tcp_cam, pick)
        by = {v["id"]: v for v in views}
        self.assertEqual([v["id"] for v in views][0], 3)  # nearest to the start first
        for v in views:
            self.assertNotIn("skip", v)
            self.assertGreaterEqual(v["look"][2], v["point"][3] + pick.LOOK_TIP_CLEAR - 1e-6)
        # 10 stands 7.6 cm from the 15 cm stack: looked at from above the stack's top
        self.assertGreaterEqual(by[10]["look"][2], 0.150 + survey.LOOK_CLEAR - 2e-3)
        self.assertLess(by[7]["look"][2], 0.12)  # 7 is clear of it: the normal low look
        self.assertEqual(by[3]["rest_h"], 0.105)


class SymmetricGraspTest(unittest.TestCase):
    @staticmethod
    def grasp(yaw_deg):
        T = np.eye(4)
        T[:3, :3] = cv2.Rodrigues(np.array([0.0, 0.0, np.radians(yaw_deg)]))[0] @ DOWN
        T[:3, 3] = [0.3, -0.1, 0.03]
        return T

    @staticmethod
    def turn(T):
        return float(np.degrees(np.linalg.norm(cv2.Rodrigues(DOWN.T @ T[:3, :3])[0])))

    def test_half_turn_is_the_same_grasp(self):
        T, w, saved = pick.symmetric_grasp(self.grasp(179.6), 0.054, DOWN)
        self.assertAlmostEqual(self.turn(T), 0.4, places=1)
        self.assertAlmostEqual(saved, 179.2, places=1)
        np.testing.assert_allclose(T[:3, 3], [0.3, -0.1, 0.03])
        np.testing.assert_allclose(T[:3, 2], [0, 0, -1], atol=1e-9)

    def test_quarter_turn_only_on_a_square_graspable_object(self):
        T, w, _ = pick.symmetric_grasp(self.grasp(80), 0.052, DOWN, 0.055)
        self.assertEqual((round(self.turn(T)), w), (10, 0.055))
        for alt in (None, 0.09, 0.20):  # unknown, not square, wider than the jaw
            T, w, _ = pick.symmetric_grasp(self.grasp(80), 0.052, DOWN, alt)
            self.assertEqual((round(self.turn(T)), w), (80, 0.052))


if __name__ == "__main__":
    unittest.main()
