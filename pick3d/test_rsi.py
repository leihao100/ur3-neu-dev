"""Offline tests of the self-correction fits (pick3d/rsi.py) on synthetic records with known errors.

    .venv/bin/python -m unittest pick3d.test_rsi -v
"""

import unittest

import numpy as np

from pick3d import rsi


def rz(deg, t=(0.0, 0.0)):
    a = np.radians(deg)
    T = np.eye(4)
    T[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
    T[:2, 3] = t
    return T


class World:
    """Truth: the right top-camera calibration is off by CAM, the frame in use by FRAME, the right wrist
    scans read E_R off where the fingers meet the object; noise NOISE per coordinate."""
    CAM = rz(0.8, (0.012, -0.007))  # true = CAM @ (what the calibration says)
    FRAME = rz(-1.0, (0.010, -0.015))  # true T_right_left = FRAME @ T_RL
    E_R = np.array([0.004, -0.003])
    T_RL = rz(0.0, (0.72, 0.0))
    H = np.eye(4)  # cam_high_right as calibrated (the "camera frame" is then the calibrated base frame)

    def __init__(self, noise=0.0015, seed=0):
        self.rng = np.random.default_rng(seed)
        self.noise = noise
        self.recs = []
        self.sig = rsi.sig()

    def n(self):
        return self.rng.normal(0, self.noise, 2)

    def add(self, kind, run, **f):
        self.recs.append({"kind": kind, "run": run, "sig": self.sig, **f})

    def run(self, name, n_right=4, n_left=3, n_shared=1, n_place=4, offset=(0.0, 0.0)):
        off = np.asarray(offset, float)
        true_rl = self.FRAME @ self.T_RL
        for _ in range(n_right):  # an object the right arm reaches: photo vs right wrist
            p = self.rng.uniform([-0.4, -0.45], [0.4, -0.15])  # true, right frame
            cam = np.linalg.inv(self.CAM) @ np.r_[p, 0.05, 1.0]  # where the calibration puts it
            self.add("top", name, arm="right", cam_file="right", cam=cam[:3].tolist(),
                     wrist=[*(p + self.E_R + off + self.n()), 0.05], offset=off.tolist())
        for k in range(n_left + n_shared):  # the left arm's: photo (right calibration) vs left wrist
            p = self.rng.uniform([0.35, -0.4], [0.45, -0.1]) if k < n_shared else self.rng.uniform([0.5, -0.45], [1.1, -0.15])
            cam = np.linalg.inv(self.CAM) @ np.r_[p, 0.05, 1.0]
            pl = (np.linalg.inv(true_rl) @ np.r_[p, 0.05, 1.0])[:2]
            self.add("top", name, arm="left", cam_file="right", cam=cam[:3].tolist(), wrist=[*(pl + self.n()), 0.05],
                     offset=[0.0, 0.0])
            if k < n_shared:  # both wrists on it
                self.add("pair", name, left=(pl + self.n()).tolist(), right=(p + self.E_R + off + self.n()).tolist(),
                         offset_left=[0.0, 0.0], offset_right=off.tolist())
        for _ in range(n_place):  # right arm: grasp by its scan, release, measure
            c = np.array([np.cos(a := self.rng.uniform(0, np.pi)), np.sin(a)])
            e = self.E_R + off  # error of the positions in use
            self.add("place", name, arm="right", own_scan=True, ok=True, closing=c.tolist(), turn_deg=0.0,
                     error=(np.outer(c, c) @ e + self.n()).tolist(), offset=off.tolist())


class FitTest(unittest.TestCase):
    def fit(self, w):
        return rsi.fit_all(w.recs, cams={"right": w.H, "left": w.H}, T_rl=w.T_RL,
                           offsets={"right": np.zeros(2), "left": np.zeros(2)})

    def test_recovers_all_three_errors(self):
        w = World()
        for k in range(4):
            w.run(f"run{k}")
        c = self.fit(w)
        g = c["grasp"]["right"]
        self.assertTrue(g["applied"], g["why"])
        np.testing.assert_allclose(g["offset"], -w.E_R, atol=0.0015)  # scans shifted back by the error
        t = c["top"]["right"]
        self.assertTrue(t["applied"], t["why"])
        # the corrected photo agrees with the right wrist as it reads after its own correction (= the truth)
        P = np.array([[0.3, -0.2], [-0.3, -0.4], [0.0, -0.3]])
        np.testing.assert_allclose(rsi._apply(np.array(t["C"]), P), rsi._apply(w.CAM, P), atol=0.002)
        self.assertLess(t["rms_cv"], 0.004)
        self.assertGreater(t["rms_before"], 0.008)
        f = c["frame"]
        self.assertTrue(f["applied"], f["why"])
        L = np.array([[-0.3, -0.2], [0.3, -0.4]])
        np.testing.assert_allclose(rsi._apply(np.array(f["T_right_left"]), L), rsi._apply(w.FRAME @ w.T_RL, L),
                                   atol=0.003)
        self.assertLessEqual(f["jaw_margin"], 0.015)

    def test_absolute_not_cumulative(self):
        """Runs made while a correction is in use give the same answer (records are raw)."""
        w = World()
        for k in range(2):
            w.run(f"run{k}")
        off = np.array(self.fit(w)["grasp"]["right"]["offset"])
        for k in range(2, 6):
            w.run(f"run{k}", offset=off)  # the correction applied during these runs
        np.testing.assert_allclose(self.fit(w)["grasp"]["right"]["offset"], -w.E_R, atol=0.0015)

    def test_not_applied_without_support(self):
        w = World()
        w.run("only", n_right=8, n_place=10)
        c = self.fit(w)
        self.assertIn("from 1 run", c["top"]["right"]["why"])
        self.assertFalse(c["grasp"]["right"]["applied"])
        w = World(noise=0.004)  # no systematic error to find: noise only
        w.CAM, w.E_R = np.eye(4), np.zeros(2)
        for k in range(4):
            w.run(f"run{k}")
        c = self.fit(w)
        self.assertIn("not clearly below", c["top"]["right"]["why"])
        self.assertFalse(c["grasp"]["right"]["applied"])

    def test_one_closing_direction_does_not_give_both_components(self):
        w = World()
        for k in range(4):
            w.run(f"run{k}", n_place=0)
            for _ in range(4):
                c = np.array([1.0, 0.0])
                w.add("place", f"run{k}", arm="right", own_scan=True, ok=True, closing=c.tolist(), turn_deg=0.0,
                      error=(np.outer(c, c) @ w.E_R + w.n()).tolist(), offset=[0.0, 0.0])
        g = self.fit(w)["grasp"]["right"]
        self.assertIn("one direction", g["why"])

    def test_bumped_object_is_left_out_and_too_large_is_refused(self):
        w = World()
        for k in range(4):
            w.run(f"run{k}")
        bad = next(r for r in w.recs if r["kind"] == "top" and r["arm"] == "right")
        bad["wrist"][0] += 0.06  # someone moved it between the photo and the look
        t = self.fit(w)["top"]["right"]
        self.assertEqual(t["dropped"], 1)
        self.assertTrue(t["applied"], t["why"])
        w = World()
        w.CAM = rz(0.0, (0.08, 0.0))  # 8 cm: a calibration problem, not a small error
        for k in range(4):
            w.run(f"run{k}")
        self.assertIn("recalibrate", self.fit(w)["top"]["right"]["why"])

    def test_records_of_an_older_calibration_are_ignored(self):
        w = World()
        for k in range(4):
            w.run(f"run{k}")
        for r in w.recs:
            r["sig"] = {**r["sig"], "handeye_right": 1}
        c = self.fit(w)
        self.assertEqual(c["top"]["right"]["n"], 0)
        self.assertEqual(c["grasp"]["right"]["n"], 0)


if __name__ == "__main__":
    unittest.main()
