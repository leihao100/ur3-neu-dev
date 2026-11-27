"""Wrist-camera hand-eye calibration without a board: the static scene is the target.

The arm looks at a spot of the table (a few cubes / a box there - shape, not markers) from 10-15
tilted poses. A static scene seen from flange poses F_i must land at the same place in the base
frame, F_i X C_i, so the camera-in-flange transform X is the one that makes all views agree:
  1. relative camera motions between views by point-cloud registration (FPFH global registration,
     then ICP), no initial guess of X needed;
  2. AX = XB (OpenCV calibrateHandEye, several methods, the most consistent kept);
  3. refinement of X over all overlapping view pairs (point-to-plane, robust, re-matched each step);
  4. checks: per-view residual, the spread of each cube's top centre across views (the same gate as
     calib_high_auto), the rotation diversity of the poses (AX = XB needs turns about >= 2 axes).

    .venv/bin/python pick3d/calib_handeye_auto.py --arm left --plan-only   # poses only, no motion
    .venv/bin/python pick3d/calib_handeye_auto.py --arm left               # asks, moves, solves, saves
    .venv/bin/python pick3d/calib_handeye_auto.py --offline calib_runs/<run>   # re-solve a saved run
    .venv/bin/python pick3d/calib_handeye_auto.py --offline <run1> <run2> --save   # joint solve of runs
    .venv/bin/python pick3d/calib_handeye_auto.py --synthetic               # self-test on a simulated scene

Needs the gripper mask (make_gripper_mask.py --arm <arm>; vision only) so the fingers, which move
with the camera, are not taken for scene. Poses are planned with an approximate X (default: the
other arm's calibration) and checked by the motion module (elbow up, joint limits); the fingertips
stay --tip-height above the table.
"""

import argparse
import glob
import json
import os
import shutil
import sys
import time

import cv2
import numpy as np
import open3d as o3d

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pick3d import trajectory, ur3_ik  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
VOXEL = 0.003  # m
CAM_DISTS = np.arange(0.26, 0.401, 0.02)  # m; camera to the look-at point, the nearest that keeps the
                                          # fingertips high enough (D405 best 7-50 cm)
TILTS_DEG = (0.0, 20.0, 30.0, 38.0)  # camera axis from vertical: straight down, then rings...
AZIMUTHS = 8  # ...of this many directions around the look-at point
ROLLS_DEG = (-40.0, 0.0, 40.0)  # camera roll about its axis, cycled over the poses
WRIST3_MAX_DEG = 90.0  # wrist 3 (the flange) at most this far from its start angle: the camera / gripper
# cables wind up otherwise (a world-fixed camera roll turned it by up to 264 deg on the left arm)
JOINT_TURN_MAX_DEG = 120.0  # every other joint at most this far from its start angle
MAX_JACKKNIFE = (0.002, 0.2)  # m, deg; leave-one-view-out spread of X allowed to save (the residual
                              # alone misses flange pose errors: they are absorbed into X; synthetic:
                              # X error ~1.5-2x this, 5 mm / 0.5 deg pose errors exceed it)
TIP_H = 0.12  # m; minimum fingertip height above the table (objects <= 7 cm)
MIN_FITNESS = 0.25  # pairwise registration accepted above this overlap...
MAX_RMSE = 0.004  # ...and below this inlier RMSE (m)
MAX_RUN_SPREAD = (0.015, 2.0)  # m, deg; runs of a joint solve must agree this well with each other. The
# leave-one-view-out spread of one run underestimates the error: two left-arm runs (2026-11-11) each had
# a jackknife of ~1.2 mm, yet differed by 10.5 mm / 1 deg, and each X fitted the other run's views as
# well as its own (residual +0.05 mm). Biases that change with the scene / poses dominate, so the
# run-to-run spread is the honest error and the mean over runs the estimate.
PRED_TOL = (0.04, 10.0)  # m, deg; with an X guess, a pairwise registration this far from the motion the
# FK predicts is a mismatch (similar cubes swapped) and rejected; one such slip moved a run by 57 mm / 13 deg
MIN_ROT_SPREAD_DEG = 15.0  # relative rotations about each of 2 axes must reach this
MAX_RESIDUAL = (0.0015, 0.004)  # m; median / p90 view-to-view residual to save, or relative to the
RESIDUAL_FLOOR_X = (1.25, 2.5)  # registration floor (pairwise ICP RMSE, the sensor's own noise: ~2.4 mm
                                # on the real D405 at 30-40 cm), times these, whichever is larger
# The cube-centre spread is reported only: partly cut-off cubes at the image edges move their centres
# by 1-2 cm even with a perfect X (synthetic test), so it is no gate.
METHODS = {"TSAI": cv2.CALIB_HAND_EYE_TSAI, "PARK": cv2.CALIB_HAND_EYE_PARK, "HORAUD": cv2.CALIB_HAND_EYE_HORAUD,
           "ANDREFF": cv2.CALIB_HAND_EYE_ANDREFF, "DANIILIDIS": cv2.CALIB_HAND_EYE_DANIILIDIS}


# ---------------------------------------------------------------- geometry helpers

def T_inv(T):
    R, t = T[:3, :3], T[:3, 3]
    out = np.eye(4)
    out[:3, :3], out[:3, 3] = R.T, -R.T @ t
    return out


def rot_deg(R):
    return float(np.degrees(np.linalg.norm(cv2.Rodrigues(R)[0])))


def prep(points, voxel=VOXEL):
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.asarray(points, float)))
    pc = pc.voxel_down_sample(voxel)
    pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=4 * voxel, max_nn=30))
    return pc


def fpfh(pc, voxel=VOXEL * 2):
    d = pc.voxel_down_sample(voxel)
    d.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=2.5 * voxel, max_nn=30))
    f = o3d.pipelines.registration.compute_fpfh_feature(d, o3d.geometry.KDTreeSearchParamHybrid(radius=6 * voxel, max_nn=100))
    return d, f


# ---------------------------------------------------------------- 1. relative camera motions

def register(src, dst, init=None):
    """Transform taking src's camera frame into dst's (src -> dst), with its overlap fitness.
    Global FPFH-RANSAC when no init is given, then robust point-to-plane ICP coarse to fine."""
    reg = o3d.pipelines.registration
    if init is None:
        (s, fs), (d, fd) = fpfh(src), fpfh(dst)
        g = reg.registration_ransac_based_on_feature_matching(
            s, d, fs, fd, True, VOXEL * 4, reg.TransformationEstimationPointToPoint(False), 3,
            [reg.CorrespondenceCheckerBasedOnEdgeLength(0.9), reg.CorrespondenceCheckerBasedOnDistance(VOXEL * 4)],
            reg.RANSACConvergenceCriteria(200000, 0.999))
        init = g.transformation
    T = init
    for thr in (0.02, 0.008, 0.004):
        r = reg.registration_icp(src, dst, thr, T, reg.TransformationEstimationPointToPlane(reg.TukeyLoss(k=thr)),
                                 reg.ICPConvergenceCriteria(max_iteration=60))
        T = r.transformation
    return T, r.fitness, r.inlier_rmse


# ---------------------------------------------------------------- 2. AX = XB

def handeye(F, cam_to_ref):
    """X (camera in flange) from flange poses F_i (base frame) and each camera's pose in the reference
    camera's frame (cam_i -> cam_ref). The reference camera frame is the static 'target'."""
    R_g2b = [f[:3, :3] for f in F]
    t_g2b = [f[:3, 3] for f in F]
    t2c = [T_inv(c) for c in cam_to_ref]  # target (= reference camera frame) -> camera i
    out = {}
    for name, m in METHODS.items():
        try:
            R, t = cv2.calibrateHandEye(R_g2b, t_g2b, [x[:3, :3] for x in t2c], [x[:3, 3] for x in t2c], method=m)
        except cv2.error:
            continue
        X = np.eye(4)
        X[:3, :3], X[:3, 3] = R, t.ravel()
        out[name] = X
    return out


# ---------------------------------------------------------------- 3. joint refinement

def _residuals(x6, X0, F, views, pairs, matches):
    X = X0 @ _delta(x6)
    res = []
    for (i, j), (pj, ai, ni) in zip(pairs, matches):
        Bi, Bj = F[i] @ X, F[j] @ X
        q = (Bj[:3, :3] @ pj.T).T + Bj[:3, 3]
        a = (Bi[:3, :3] @ ai.T).T + Bi[:3, 3]
        n = (Bi[:3, :3] @ ni.T).T
        res.append(np.sum((q - a) * n, axis=1))
    return np.concatenate(res)


def _delta(x6):
    D = np.eye(4)
    D[:3, :3] = cv2.Rodrigues(np.asarray(x6[3:], float))[0]
    D[:3, 3] = x6[:3]
    return D


def refine(X, F, views, pairs, iters=12, thr=0.006, samples=1500):
    """Minimise point-to-plane distances between overlapping views in the base frame over X
    (Gauss-Newton with Huber weights, correspondences re-matched each iteration)."""
    rng = np.random.default_rng(0)
    trees = [o3d.geometry.KDTreeFlann(v) for v in views]
    for it in range(iters + 1):  # the last pass only measures the residual of the final X
        matches = []
        for i, j in pairs:
            P = np.asarray(views[j].points)
            P = P[rng.choice(len(P), min(samples, len(P)), replace=False)]
            M = T_inv(F[i] @ X) @ F[j] @ X  # view j camera -> view i camera
            Q = (M[:3, :3] @ P.T).T + M[:3, 3]
            A, N, keep = [], [], []
            Pi, Ni = np.asarray(views[i].points), np.asarray(views[i].normals)
            for k, q in enumerate(Q):
                _, idx, d2 = trees[i].search_knn_vector_3d(q, 1)
                if d2[0] < thr ** 2:
                    A.append(Pi[idx[0]]); N.append(Ni[idx[0]]); keep.append(k)
            matches.append((P[keep], np.array(A).reshape(-1, 3), np.array(N).reshape(-1, 3)))
        x = np.zeros(6)
        r0 = _residuals(x, X, F, views, pairs, matches)
        if it == iters:
            break
        J = np.column_stack([(_residuals(x + d, X, F, views, pairs, matches) - r0) / 1e-6 for d in np.eye(6) * 1e-6])
        w = np.minimum(1.0, 0.002 / np.maximum(np.abs(r0), 1e-9))  # Huber at 2 mm
        dx = -np.linalg.solve((J * w[:, None]).T @ J + 1e-6 * np.eye(6), (J * w[:, None]).T @ r0)
        X = X @ _delta(dx)
    r = np.abs(r0)
    return X, float(np.median(r)), float(np.percentile(r, 90))


# ---------------------------------------------------------------- 4. checks

def rotation_spread(F):
    """Rotation spread of the flange orientations (deg) about the two strongest axes: AX = XB is
    determined only with relative rotations about two non-parallel axes."""
    R0 = F[0][:3, :3]
    w = np.array([cv2.Rodrigues(R0.T @ f[:3, :3])[0].ravel() for f in F[1:]])
    s = np.linalg.svd(w - w.mean(0), compute_uv=False) / np.sqrt(len(w))
    return np.degrees(s[:2]).round(1).tolist()


def cube_spread(F, X, views, table_z):
    """Each cube-sized top seen in >= 2 views: max distance of its centre from the mean over views."""
    from pick3d import calib_high_auto
    base = []
    for f, v in zip(F, views):
        pc = o3d.geometry.PointCloud(v)
        pc.transform(f @ X)
        base.append(pc)
    return calib_high_auto.view_spread(base, table_z)


def evaluate(F, X, views, table_z):
    pcs = []
    for f, v in zip(F, views):
        pc = o3d.geometry.PointCloud(v)
        pc.transform(f @ X)
        pcs.append(pc)
    allp = o3d.geometry.PointCloud()
    for p in pcs:
        allp += p
    return cube_spread(F, X, views, table_z), allp


def solve(F, clouds, X_init=None, log=print):
    """F: flange poses (4x4, base frame); clouds: (N,3) camera-frame points per view.
    -> (X, report)."""
    views = [prep(c) for c in clouds]
    n = len(views)
    ref = 0
    # Each view's camera pose in the reference view's frame: registered to the reference directly or,
    # failing that, to an already placed view (composed). With an X guess the FK gives the ICP start,
    # otherwise (or when that fails) global registration.
    o3d.utility.random.seed(0)  # the global registration is randomised: the same data, the same result

    def try_pair(j, k):
        best = None
        pred = T_inv(F[k] @ X_init) @ F[j] @ X_init if X_init is not None else None
        inits = ([pred] if pred is not None else []) + [None]
        for init in inits:
            T, fit, rmse = register(views[j], views[k], init)
            if pred is not None:
                D = T_inv(pred) @ T
                if np.linalg.norm(D[:3, 3]) > PRED_TOL[0] or rot_deg(D[:3, :3]) > PRED_TOL[1]:
                    continue  # not the motion the arm made
            if best is None or fit > best[1]:
                best = (T, fit, rmse)
            if fit >= MIN_FITNESS and rmse <= MAX_RMSE:
                break
        return best

    placed, rmses = {ref: np.eye(4)}, []
    pending = [j for j in range(n) if j != ref]
    for _ in range(3):  # passes: views placed in one pass can anchor the remaining ones in the next
        for j in list(pending):
            for k in sorted(placed, key=lambda k: np.linalg.norm(F[k][:3, 3] - F[j][:3, 3])):  # nearest first
                T, fit, rmse = try_pair(j, k)
                if fit >= MIN_FITNESS and rmse <= MAX_RMSE:
                    placed[j] = placed[k] @ T
                    rmses.append(rmse)
                    pending.remove(j)
                    log(f"  view {j + 1} -> view {k + 1}: overlap {fit:.2f}, rmse {rmse * 1000:.1f} mm")
                    break
            else:
                continue
        if not pending:
            break
    for j in pending:
        log(f"  view {j + 1}: not registered to any other view")
    good = sorted(placed)
    cam_to_ref = [placed[k] for k in good]
    if len(good) < 4:
        raise SystemExit(f"only {len(good)} views registered to the reference: not enough overlap / structure")
    Fg = [F[k] for k in good]
    cands = handeye(Fg, cam_to_ref)
    if X_init is not None:
        cands["GUESS"] = X_init  # the refinement may also start from the guess itself
    table_z = None
    Vg = [views[k] for k in good]
    allpairs = [(a, b) for a in range(len(good)) for b in range(a + 1, len(good))]
    scores = {name: refine(X, Fg, Vg, allpairs, iters=0)[1] for name, X in cands.items()}
    log("  AX=XB: " + ", ".join(f"{k} {v * 1000:.2f} mm" for k, v in scores.items()))

    def overlapping(X):
        return [(a, b) for a, b in allpairs if np.linalg.norm((T_inv(Fg[a] @ X) @ Fg[b] @ X)[:3, 3]) < 0.25]

    # Refine the distinct starts (AX=XB methods often agree) and keep the lowest residual: the
    # residual has local minima, and the best start before refining is not always the best after.
    starts = []
    for name in sorted(scores, key=scores.get):
        if all(np.linalg.norm(cands[name][:3, 3] - cands[o][:3, 3]) > 0.002 or
               rot_deg(cands[name][:3, :3].T @ cands[o][:3, :3]) > 0.3 for o in starts):
            starts.append(name)
    best = None
    for name in starts[:3]:
        pairs = overlapping(cands[name])
        Xr, med, p90 = refine(cands[name], Fg, Vg, pairs)
        log(f"  refined from {name}: residual median {med * 1000:.2f} mm")
        if best is None or med < best[2]:
            best = (name, Xr, med, p90, pairs)
    name0, X, med, p90, pairs = best
    # leave one view out: how much X depends on single views (flange pose errors show up here)
    jk_t, jk_r = [], []
    for drop in range(len(good)):
        keep = [k for k in range(len(good)) if k != drop]
        idx = {k: i for i, k in enumerate(keep)}
        sub = [(idx[a], idx[b]) for a, b in pairs if a != drop and b != drop]
        Xk, _, _ = refine(X, [Fg[k] for k in keep], [views[good[k]] for k in keep], sub, iters=4)
        jk_t.append(np.linalg.norm(Xk[:3, 3] - X[:3, 3]))
        jk_r.append(rot_deg(X[:3, :3].T @ Xk[:3, :3]))
    allp = o3d.geometry.PointCloud()
    for f, v in zip(Fg, [views[k] for k in good]):
        pc = o3d.geometry.PointCloud(v)
        pc.transform(f @ X)
        allp += pc
    plane, _ = allp.voxel_down_sample(0.005).segment_plane(0.004, 3, 300)
    table_z = float(-plane[3] / plane[2])
    spread = cube_spread(Fg, X, [views[k] for k in good], table_z)
    rep = {"views": n, "registered": len(good), "pairs": len(pairs), "method": name0,
           "registration_rmse_mm": round(float(np.median(rmses)) * 1000, 2),
           "jackknife_mm": round(float(np.max(jk_t)) * 1000, 2), "jackknife_deg": round(float(np.max(jk_r)), 3),
           "residual_median_mm": round(med * 1000, 2), "residual_p90_mm": round(p90 * 1000, 2),
           "rotation_spread_deg": rotation_spread(Fg), "cube_spread_mm": [round(s * 1000, 1) for s in spread],
           "table_z": table_z}
    if X_init is not None:
        rep["change_from_init_mm"] = round(float(np.linalg.norm(X[:3, 3] - X_init[:3, 3]) * 1000), 1)
        rep["change_from_init_deg"] = round(rot_deg(X_init[:3, :3].T @ X[:3, :3]), 2)
    return X, rep


def verdict(rep):
    problems = []
    if min(rep["rotation_spread_deg"]) < MIN_ROT_SPREAD_DEG:
        problems.append(f"poses turn too little about 2 axes ({rep['rotation_spread_deg']} deg)")
    floor = rep.get("registration_rmse_mm", 0.0)
    lim = (max(MAX_RESIDUAL[0] * 1000, RESIDUAL_FLOOR_X[0] * floor), max(MAX_RESIDUAL[1] * 1000, RESIDUAL_FLOOR_X[1] * floor))
    if rep["residual_median_mm"] > lim[0] or rep["residual_p90_mm"] > lim[1]:
        problems.append(f"views still disagree: residual median {rep['residual_median_mm']} mm, p90 "
                        f"{rep['residual_p90_mm']} mm (limits {lim[0]:.1f} / {lim[1]:.1f} mm for a "
                        f"{floor} mm registration floor)")
    if rep["jackknife_mm"] > MAX_JACKKNIFE[0] * 1000 or rep["jackknife_deg"] > MAX_JACKKNIFE[1]:
        problems.append(f"X changes by up to {rep['jackknife_mm']} mm / {rep['jackknife_deg']} deg when one view is "
                        "left out: the arm's poses or the views are not consistent enough")
    if rep["registered"] < 6:
        problems.append(f"only {rep['registered']} views registered")
    return problems


# ---------------------------------------------------------------- poses

def look_poses(center, X, tcp, start_q, table_z=0.0, tip_h=TIP_H):
    """TCP poses whose camera (camera-in-flange X) looks at `center` from tilted directions, keeping
    the fingertips tip_h above the table; each checked for an elbow-up IK solution by continuation
    from the previous one. -> list of (TCP pose 6-vector, joints)."""
    q_start = np.array(start_q, float)
    out, q = [], q_start.copy()
    k = 0
    # Camera orientations are the start camera's, tilted by the smallest rotation onto each viewing
    # direction, then rolled: the flange keeps its start angle up to the roll, whatever the camera mount
    # (a camera frame fixed to the world instead put wrist 3 up to 264 deg off and wound the cables).
    R_start = (ur3_ik.fk(q_start) @ X)[:3, :3]
    z0 = R_start[:, 2]
    dirs = [(0.0, 0.0)] + [(t, a) for t in TILTS_DEG[1:] for a in np.linspace(0, 360, AZIMUTHS, endpoint=False)]
    for tilt, az in dirs:
        roll = ROLLS_DEG[k % len(ROLLS_DEG)]
        k += 1
        t, a = np.radians(tilt), np.radians(az)
        z = -np.array([np.sin(t) * np.cos(a), np.sin(t) * np.sin(a), np.cos(t)])  # camera axis, looking down
        w = np.cross(z0, z)
        ang = np.arctan2(np.linalg.norm(w), z0 @ z)
        R_tilt = cv2.Rodrigues(w / max(np.linalg.norm(w), 1e-12) * ang)[0] if np.linalg.norm(w) > 1e-9 else np.eye(3)
        Rc = R_tilt @ R_start @ cv2.Rodrigues(np.array([0, 0, np.radians(roll)]))[0]
        for cam_dist in CAM_DISTS:
            Tc = np.eye(4)
            Tc[:3, :3], Tc[:3, 3] = Rc, np.asarray(center, float) - cam_dist * z
            T_tcp = Tc @ T_inv(X) @ tcp
            if T_tcp[2, 3] - table_z >= tip_h:
                break
        else:
            continue
        try:
            q_new = ur3_ik.ik_reach(T_tcp, q, tcp)  # by continuation from the previous pose
        except ur3_ik.IKError:
            continue
        turn = np.degrees(np.abs(q_new - q_start))
        if turn[5] > WRIST3_MAX_DEG or np.max(turn[:5]) > JOINT_TURN_MAX_DEG:
            continue  # would wind the cables
        out.append((np.r_[T_tcp[:3, 3], trajectory.log_so3(T_tcp[:3, :3])], q_new))
        q = q_new
    return out


# ---------------------------------------------------------------- run modes

MIRROR = np.diag([-1.0, -1.0, 1.0, 1.0])  # 180 deg about the flange z axis


def initial_guess(args):
    """X to plan the poses with: --init (a handeye file or a run's report.json), else this arm's own
    calibration, else the other arm's turned 180 deg about the flange axis - the left D405 is mounted
    as the right one's mirror image (first left run: within ~1.5 cm / 1 deg of that)."""
    if args.init:
        d = json.load(open(args.init))
        return np.array(d.get("T_flange_cam", d.get("X"))), os.path.basename(args.init)
    own = os.path.join(HERE, f"handeye_{args.arm}.json")
    if os.path.exists(own):
        return np.array(json.load(open(own))["T_flange_cam"]), os.path.basename(own)
    other = "right" if args.arm == "left" else "left"
    X = np.array(json.load(open(os.path.join(HERE, f"handeye_{other}.json")))["T_flange_cam"])
    return MIRROR @ X, f"handeye_{other}.json turned 180 deg (mirrored mount)"


def save(arm, serial, X, rep):
    path = os.path.join(HERE, f"handeye_{arm}.json")
    if os.path.exists(path):
        backup = path.replace(".json", time.strftime(".%Y%m%d_%H%M%S.json"))
        shutil.copy(path, backup)
        print(f"old calibration kept as {backup}")
    with open(path, "w") as f:
        json.dump({"arm": arm, "serial": serial, "T_flange_cam": X.tolist(), "method": "calib_handeye_auto (scene)",
                   "report": rep, "time": time.strftime("%Y-%m-%d %H:%M:%S")}, f, indent=1)
    print(f"saved {path}")


def print_report(rep):  # one run
    print(f"  {rep['registered']}/{rep['views']} views registered, {rep['pairs']} overlapping pairs, AX=XB {rep['method']}")
    print(f"  pose rotation spread about the 2 main axes: {rep['rotation_spread_deg']} deg")
    print(f"  view-to-view residual after refinement: median {rep['residual_median_mm']} mm, p90 {rep['residual_p90_mm']} mm "
          f"(registration floor {rep.get('registration_rmse_mm')} mm)")
    print(f"  leave-one-view-out: X moves up to {rep['jackknife_mm']} mm / {rep['jackknife_deg']} deg")
    print(f"  cube centres across views: {rep['cube_spread_mm']} mm")
    if "change_from_init_mm" in rep:
        print(f"  vs the initial guess: {rep['change_from_init_mm']} mm, {rep['change_from_init_deg']} deg")


def load_run(run_dir):
    d = json.load(open(os.path.join(run_dir, "poses.json")))
    F = [np.array(f) for f in d["flange"]]
    clouds = [np.asarray(o3d.io.read_point_cloud(os.path.join(run_dir, f"view_{k + 1:02d}.ply")).points)
              for k in range(len(F))]
    return d, F, clouds


def combine(runs, log=print):
    """Joint refinement of X over several runs (view pairs only within a run: the scene may have
    changed in between). runs: [(name, F, clouds, X_run)]. -> (X, report)."""
    F, views, pairs = [], [], []
    for _, Fr, clouds, Xr in runs:
        n0 = len(F)
        F += Fr
        views += [prep(c) for c in clouds]
        pairs += [(n0 + a, n0 + b) for a in range(len(Fr)) for b in range(a + 1, len(Fr))
                  if np.linalg.norm((T_inv(Fr[a] @ Xr) @ Fr[b] @ Xr)[:3, 3]) < 0.25]
    start = min((r[3] for r in runs), key=lambda X: refine(X, F, views, pairs, iters=0)[1])
    X, med, p90 = refine(start, F, views, pairs)
    dev = [(name, float(np.linalg.norm(Xr[:3, 3] - X[:3, 3])), rot_deg(X[:3, :3].T @ Xr[:3, :3]))
           for name, _, _, Xr in runs]
    spread = [(float(np.linalg.norm(a[3][:3, 3] - b[3][:3, 3])), rot_deg(a[3][:3, :3].T @ b[3][:3, :3]),
               cv2.Rodrigues(a[3][:3, :3].T @ b[3][:3, :3])[0].ravel())
              for i, a in enumerate(runs) for b in runs[i + 1:]]
    w = max(spread, key=lambda s: s[1])[2]  # the largest disagreement: about the optical axis = the camera
    roll = bool(np.degrees(np.linalg.norm(w)) > MAX_RUN_SPREAD[1] and abs(w[2]) > 0.9 * np.linalg.norm(w))
    for name, t, r in dev:
        log(f"  {name}: {t * 1000:.1f} mm / {r:.2f} deg from the joint X")
    rep = {"runs": [name for name, *_ in runs], "views": len(F), "pairs": len(pairs),
           "residual_median_mm": round(med * 1000, 2), "residual_p90_mm": round(p90 * 1000, 2),
           "run_spread_mm": round(max(s[0] for s in spread) * 1000, 1),
           "run_spread_deg": round(max(s[1] for s in spread), 2),
           "run_to_joint_mm": [round(t * 1000, 1) for _, t, _ in dev],
           "run_to_joint_deg": [round(r, 2) for _, _, r in dev], "roll_about_optical_axis": roll}
    return X, rep


def offline(run_dirs, args):
    runs, problems, arm = [], [], None
    for run_dir in run_dirs:
        d, F, clouds = load_run(run_dir)
        arm = (d["arm"], d["serial"])
        X_init = initial_guess(args)[0] if args.init else (np.array(d["X_init"]) if d.get("X_init") else None)
        if len(run_dirs) > 1:
            print(os.path.basename(run_dir.rstrip("/")) + ":")
        X, rep = solve(F, clouds, X_init)
        print_report(rep)
        pr = verdict(rep)
        if len(run_dirs) > 1:  # the jackknife is replaced by the agreement between the runs
            pr = [p for p in pr if "left out" not in p]
            problems += [f"{os.path.basename(run_dir.rstrip('/'))}: {p}" for p in pr]
            print("  run: " + ("; ".join(pr) if pr else "ok (jackknife not used for a joint solve)"))
        else:
            problems = pr
            rep["runs"] = [os.path.basename(run_dir.rstrip("/"))]  # a later robot run is solved together with it
        runs.append((os.path.basename(run_dir.rstrip("/")), F, clouds, X))
    if len(runs) > 1:
        print("joint solve:")
        X, rep = combine(runs)
        print(f"  {rep['views']} views, {rep['pairs']} pairs; residual median {rep['residual_median_mm']} mm, "
              f"p90 {rep['residual_p90_mm']} mm")
        print(f"  runs differ by up to {rep['run_spread_mm']} mm / {rep['run_spread_deg']} deg: expect the joint X "
              f"to be off by about {max(rep['run_to_joint_mm'])} mm / {max(rep['run_to_joint_deg'])} deg")
        if rep["run_spread_mm"] > MAX_RUN_SPREAD[0] * 1000 or rep["run_spread_deg"] > MAX_RUN_SPREAD[1]:
            problems.append(f"the runs disagree by {rep['run_spread_mm']} mm / {rep['run_spread_deg']} deg (limit "
                            f"{MAX_RUN_SPREAD[0] * 1000:.0f} mm / {MAX_RUN_SPREAD[1]} deg)")
            if rep["roll_about_optical_axis"]:
                problems.append("they differ by a turn about the camera's optical axis: the camera has probably turned "
                                "on its mount between the runs (e.g. pulled by its cable). Check / tighten the mount, "
                                "redo the gripper mask, then start a new series with --fresh")
    print("result: " + ("; ".join(problems) if problems else "ok"))
    if args.save or (getattr(args, "save_if_ok", False) and not problems):
        if problems:
            print("saving anyway (--save)")
        save(*arm, X, rep)
    return problems


def synthetic(args):
    """Self-test: a real fused scan as the static scene, a known X, simulated views from tilted
    poses (visible points within the camera's cone and range, 1 mm noise, FK noise), then solve
    from a wrong initial guess."""
    scene = o3d.geometry.PointCloud()
    for p in sorted(glob.glob(os.path.join(HERE, "calib_runs", "*", "wrist_*.ply")))[-6:] or [os.path.join(HERE, "last_scan.ply")]:
        scene += o3d.io.read_point_cloud(p)
    scene = scene.voxel_down_sample(0.002)
    S = np.asarray(scene.points)
    tz = float(np.median(S[:, 2]))
    r = np.hypot(S[:, 0], S[:, 1])
    hi = S[(S[:, 2] > tz + 0.03) & (r > 0.2) & (r < 0.4)]  # objects in the reach annulus
    center = np.r_[np.median(hi[:, :2], 0), tz]
    X_true = np.array(json.load(open(os.path.join(HERE, "handeye_right.json")))["T_flange_cam"])
    tcp = ur3_ik.pose_T([0, 0, 0.215, 0, 0, 0])
    home = np.array([1.6462, -1.5214, 1.6093, -1.8072, -1.4313, 0.0029])
    poses = look_poses(center, X_true, tcp, home, tz)
    rng = np.random.default_rng(1)
    F, clouds = [], []
    for pose, q in poses:
        Fl = ur3_ik.fk(q)
        C = T_inv(Fl @ X_true)
        P = (C[:3, :3] @ S.T).T + C[:3, 3]
        keep = (P[:, 2] > 0.07) & (P[:, 2] < 0.5) & (np.abs(P[:, 0] / P[:, 2]) < 0.8) & (np.abs(P[:, 1] / P[:, 2]) < 0.5)
        clouds.append(P[keep] + rng.normal(0, 0.001, (keep.sum(), 3)))
        noise = np.eye(4)
        noise[:3, :3] = cv2.Rodrigues(rng.normal(0, np.radians(args.fk_noise[1]), 3))[0]
        noise[:3, 3] = rng.normal(0, args.fk_noise[0] / 1000, 3)
        F.append(Fl @ noise)  # FK / encoder error
    D = np.eye(4)
    D[:3, :3] = cv2.Rodrigues(np.radians([4.0, -3.0, 6.0]))[0]
    D[:3, 3] = [0.02, -0.015, 0.01]
    X_init = X_true @ D
    print(f"synthetic: FK noise {args.fk_noise[0]} mm / {args.fk_noise[1]} deg per pose; {len(F)} views of {len(S)} scene points; initial guess off by "
          f"{np.linalg.norm(D[:3, 3]) * 1000:.0f} mm / {rot_deg(D[:3, :3]):.1f} deg")
    for name, init in (("with the wrong guess", X_init),):
        X, rep = solve(F, clouds, init, log=lambda *a: None)
        err_t = np.linalg.norm(X[:3, 3] - X_true[:3, 3]) * 1000
        err_r = rot_deg(X_true[:3, :3].T @ X[:3, :3])
        print(f"  {name}: error {err_t:.2f} mm / {err_r:.3f} deg; residual {rep['residual_median_mm']} mm; "
              f"jackknife {rep['jackknife_mm']} mm / {rep['jackknife_deg']} deg; "
              f"cube spread {rep['cube_spread_mm']} mm; rotation spread {rep['rotation_spread_deg']} deg; "
              f"problems {verdict(rep)}")


def robot(args):
    from rtde_control import RTDEControlInterface
    from rtde_receive import RTDEReceiveInterface
    from bimanual.config import DEFAULT_RUN_CONFIG
    from bimanual.gripper import DHGripper
    from pick3d import motion, pick
    import dataclasses
    arm_cfg = getattr(DEFAULT_RUN_CONFIG, args.arm)
    serial = getattr(DEFAULT_RUN_CONFIG.cameras, f"cam_{args.arm}_wrist")
    mask = os.path.join(HERE, f"gripper_mask_{args.arm}.png")
    X_init, init_path = initial_guess(args)
    tcp = ur3_ik.pose_T(pick.TCP_OFFSET)

    r = RTDEReceiveInterface(arm_cfg.robot_host)
    q0 = np.array(r.getActualQ())
    if ur3_ik.config_ok(q0):
        raise SystemExit(f"the arm is {ur3_ik.config_ok(q0)}: move it home first")
    tip = ur3_ik.fk(q0, tcp)[:3, 3]
    center = np.array([tip[0], tip[1], args.table_z]) if args.center is None else np.array(args.center + [args.table_z])
    poses = look_poses(center, X_init, tcp, q0, args.table_z, args.tip_height)
    print(f"look-at point {np.round(center, 3).tolist()} (default: below the fingertips now; put 3-5 cubes / a box "
          f"within ~10 cm of it). {len(poses)} poses, camera {CAM_DISTS[0] * 100:.0f}-{CAM_DISTS[-1] * 100:.0f} cm from it, fingertips >= "
          f"{args.tip_height * 100:.0f} cm above the table (planned with {os.path.basename(init_path)}):")
    for k, (p, q) in enumerate(poses):
        print(f"  pose {k + 1:2d}: fingertips ({p[0]:+.2f}, {p[1]:+.2f}, {p[2] - args.table_z:.2f} up)")
    print(f"  rotation spread {rotation_spread([ur3_ik.fk(q) for _, q in poses])} deg (>= {MIN_ROT_SPREAD_DEG} needed)")
    turn = np.degrees(np.array([q for _, q in poses]) - q0)
    print(f"  joint turns from the start pose (deg): wrist 3 {turn[:, 5].min():+.0f}..{turn[:, 5].max():+.0f} (limit "
          f"+-{WRIST3_MAX_DEG:.0f}), others up to {np.abs(turn[:, :5]).max():.0f} (limit {JOINT_TURN_MAX_DEG:.0f})")
    if len(poses) < 8:
        raise SystemExit("fewer than 8 feasible poses: move the look-at point (--center) closer to the arm")
    if not os.path.exists(mask):
        print(f"NOTE: no gripper mask {mask} yet: run make_gripper_mask.py --arm {args.arm} before the real run")
    if args.plan_only:
        return
    if not os.path.exists(mask):
        raise SystemExit("the fingers move with the camera and would be taken for scene: make the mask first")
    if not args.yes and input("move the arm through these poses? [y/N] ").strip().lower() != "y":
        return
    out = os.path.join(HERE, "calib_runs", "handeye_" + args.arm + time.strftime("_%Y%m%d_%H%M%S"))
    os.makedirs(out)
    gripper = DHGripper(dataclasses.replace(arm_cfg.gripper, open_position=pick.OPEN_POSITION))
    gripper.ensure_initialized()
    gripper.open_jaw()  # the mask was made with the jaw open
    c = RTDEControlInterface(arm_cfg.robot_host)
    c.setTcp(pick.TCP_OFFSET)
    time.sleep(0.1)
    home = r.getActualTCPPose()
    mover = motion.Mover(c, r, motion.Profile().scaled(args.speed), host=arm_cfg.robot_host, tcp=pick.TCP_OFFSET)
    cam = pick.WristDepth(serial, mask)
    F = []
    try:
        mover.go([mover.travel([home[0], home[1], max(home[2], args.table_z + args.tip_height), *home[3:]], stop=True)],
                 "up to the survey height")
        for k, (p, _) in enumerate(poses):
            if not mover.go([mover.travel(list(p), stop=True)], f"pose {k + 1}"):
                print(f"pose {k + 1}: skipped")
                continue
            time.sleep(pick.SCAN_SETTLE_S)
            pts, _ = cam.points_cam()
            F.append(ur3_ik.fk(r.getActualQ()))  # flange from the joints (the TCP setting does not matter)
            o3d.io.write_point_cloud(os.path.join(out, f"view_{len(F):02d}.ply"),
                                     o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts)))
            print(f"pose {k + 1}: {len(pts)} points")
        mover.go([mover.travel(home, stop=True)], "back to the start pose")
    finally:
        cam.stop()
        c.stopScript()
        gripper.shutdown()
    with open(os.path.join(out, "poses.json"), "w") as f:
        json.dump({"arm": args.arm, "serial": serial, "flange": [x.tolist() for x in F], "X_init": X_init.tolist()}, f)
    X, rep = solve(F, [np.asarray(o3d.io.read_point_cloud(os.path.join(out, f"view_{k + 1:02d}.ply")).points)
                       for k in range(len(F))], X_init)
    print_report(rep)
    problems = verdict(rep)
    with open(os.path.join(out, "report.json"), "w") as f:
        json.dump({"report": rep, "problems": problems, "X": X.tolist()}, f, indent=1)
    rep["runs"] = [os.path.basename(out)]  # a later run is solved together with this one
    own = os.path.join(HERE, f"handeye_{args.arm}.json")
    earlier = json.load(open(own)).get("report", {}).get("runs", []) if os.path.exists(own) and not args.fresh else []
    earlier = [os.path.join(HERE, "calib_runs", r) for r in earlier if os.path.isdir(os.path.join(HERE, "calib_runs", r))]
    if earlier:  # the current calibration is a joint solve: add this run to it instead of replacing it
        print(f"\njoint solve with the runs of the current calibration ({len(earlier)}):")
        args.init, args.save, args.save_if_ok = own, False, True
        problems = offline(earlier + [out], args)
        if problems:
            raise SystemExit(f"not saved: the joint solve with {out} failed (see above)")
        return
    if problems:
        hint = ""
        if all("left out" in p for p in problems):
            hint = ("\nOne run's leave-one-out spread is not a reliable error estimate anyway; solve it together "
                    f"with an earlier run of this arm (the runs must agree within {MAX_RUN_SPREAD[0] * 1000:.0f} mm / "
                    f"{MAX_RUN_SPREAD[1]} deg):\n  .venv/bin/python pick3d/calib_handeye_auto.py --offline "
                    f"<earlier run> {out} --save")
        raise SystemExit(f"not saved ({out}): " + "; ".join(problems) + hint)
    save(args.arm, serial, X, rep)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", choices=("left", "right"), default="left")
    ap.add_argument("--plan-only", action="store_true", help="plan and print the poses; the arm does not move")
    ap.add_argument("--yes", action="store_true")
    ap.add_argument("--fresh", action="store_true", help="start a new series: do not solve together with the runs of "
                    "the current calibration (after the camera was remounted / moved)")
    ap.add_argument("--speed", type=float, default=0.5)
    ap.add_argument("--tip-height", type=float, default=TIP_H)
    ap.add_argument("--table-z", type=float, default=0.0, help="m; table height in the arm's base frame")
    ap.add_argument("--center", type=float, nargs=2, default=None, metavar=("X", "Y"),
                    help="look-at point on the table (base frame); default below the fingertips now")
    ap.add_argument("--init", default=None, help="hand-eye file used to plan the poses (default: the other arm's)")
    ap.add_argument("--offline", nargs="+", default=None, metavar="RUN_DIR",
                    help="re-solve saved runs; several: joint solve, gated by the agreement between them")
    ap.add_argument("--save", action="store_true", help="--offline: save (even if a check failed)")
    ap.add_argument("--synthetic", action="store_true", help="self-test on a simulated scene")
    ap.add_argument("--fk-noise", type=float, nargs=2, default=(0.5, 0.05), metavar=("MM", "DEG"),
                    help="--synthetic: random flange pose error per view")
    args = ap.parse_args()
    if args.synthetic:
        synthetic(args)
    elif args.offline:
        offline(args.offline, args)
    else:
        robot(args)


if __name__ == "__main__":
    main()
