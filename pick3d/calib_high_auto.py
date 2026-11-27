"""Calibrate the top D435i from the wrist camera: no board, no hand-guiding.

The arm looks straight down at a few spots of the table with the wrist D405 (its hand-eye calibration
travels with the arm, so these points are in the base frame), and the top camera's point cloud is
aligned to them (robust point-to-plane ICP, starting from the old cam_high_<arm>.json). Run it once
after the top camera has moved; afterwards the top camera is used alone as before.

    .venv/bin/python pick3d/calib_high_auto.py --arm right                 # robot: shows the spots, asks, moves
    .venv/bin/python pick3d/calib_high_auto.py --offline SNAP.npz A.ply ...  # saved D435i snapshot + wrist clouds
    .venv/bin/python pick3d/calib_high_auto.py --offline calib_runs/<run>/snapshot.npz calib_runs/<run>/wrist_*.ply --save

First calibration of an arm (no cam_high_<arm>.json yet, or --bootstrap): the survey spots are
planned from the arm alone (no obstacle check from the top camera: clear the rings first), and the
start is found from the data: the top camera's table plane fixes tilt and height, then the table
x, y and yaw by matching the objects' footprints (top camera vs wrist views) over every yaw; the
best few matches are refined with the same ICP and the one whose objects agree best is kept.

Survey: the fingertips 12 cm above the table (wrist camera ~31 cm up, near the distance of its
hand-eye calibration), one wrist yaw for every spot, a serpentine path kept 18 cm from the base;
it refuses to move if anything standing on the path is within 5 cm of the fingertips. Before
aligning, the wrist views are checked against each other (one cube seen from two spots must be at
the same place); cubes in the views fix x, y and yaw and verify the result (>= 2 needed).
"""

import argparse
import dataclasses
import json
import os
import shutil
import sys
import time

import cv2
import numpy as np
import open3d as o3d

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pick3d import scene_high  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SURVEY_R = (0.25, 0.34)  # m; survey spots: two rings inside the reach annulus...
SURVEY_DEG = (195, 230, 265, 300, 335)  # ...at these angles about the base (the table side, -y)
ICP_SCALES = ((0.05, 0.006), (0.02, 0.004), (0.008, 0.003))  # (max correspondence, voxel), coarse to fine
MIN_FITNESS = 0.3  # share of the top camera's (cropped) points matched at the finest scale
MIN_CONSTRAINT = 0.05  # weakest / strongest direction (sqrt of the ICP Hessian's eigenvalue ratio)
MAX_CHANGE = (0.15, 10.0)  # m (median shift of the table points), deg: a larger jump is not trusted
REACH_MARGIN = 0.02  # m; survey poses stay this far inside the reach model
SURVEY_TIP_H = 0.12  # m; fingertips this high above the table during the survey: the wrist camera
                     # (19 cm above them) then looks from ~31 cm, close to the 15-30 cm of its hand-eye
                     # calibration - measured: from 41 cm the same cube moved 1.5-3 cm between views
CLEARANCE = 0.05  # m; refuse to survey if anything standing on the table along the path is taller
                  # than the fingertip height minus this
MAX_YAW_DEG = 10.0  # survey spots needing a wrist turn are skipped: a turned view (hand-eye rotation
                    # error) put the table 1.3 cm lower than the others
MAX_VIEW_SPREAD = (0.010, 0.020)  # m; median / max spread of one object between wrist views to trust them
STARTS_XY = 0.03  # m; ICP also starts from the old calibration shifted by this in x / y...
STARTS_YAW = 3.0  # ...and turned by this (deg) about the vertical: one start converges only ~4 cm
MAX_OBJECT_OFF = 0.02  # m; median top-centre distance, wrist objects vs top-camera objects, to save


def camera_points(s: scene_high.Snapshot, step=2):
    """Top-camera points in its own frame (raw depth, no table correction)."""
    v, u = np.indices(s.z.shape)
    m = (s.z > 0.3) & (s.z < 1.8) & (u % step == 0) & (v % step == 0)
    z = s.z[m]
    return np.c_[(u[m] - s.K[0, 2]) / s.K[0, 0] * z, (v[m] - s.K[1, 2]) / s.K[1, 1] * z, z]


def constraint(src_base, target, thr):
    """How well point-to-plane ICP pins each of the 6 directions: sqrt(eig/eig_max) of J^T J, J rows
    [p x n, n] over the matched pairs. -> (ratios in increasing order, weakest direction)."""
    tree = o3d.geometry.KDTreeFlann(target)
    N = np.asarray(target.normals)
    centre = np.asarray(target.points).mean(0)
    rows = []
    for p in src_base[:: max(1, len(src_base) // 20000)]:
        _, idx, d2 = tree.search_knn_vector_3d(p, 1)
        if d2[0] < thr ** 2:
            n = N[idx[0]]
            rows.append(np.r_[np.cross(p - centre, n), n])
    J = np.array(rows)
    w, V = np.linalg.eigh(J.T @ J)
    return np.sqrt(np.maximum(w, 0) / w[-1]), V[:, 0]


def align(cam_pts, target, T_init):
    """Top-camera points -> base frame. -> (T_base_cam, report dict)."""
    target = target.voxel_down_sample(0.003)
    target.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.012, max_nn=30))
    lo, hi = np.asarray(target.points).min(0) - 0.03, np.asarray(target.points).max(0) + 0.03
    P = (T_init[:3, :3] @ cam_pts.T).T + T_init[:3, 3]
    keep = np.all((P >= lo) & (P <= hi), axis=1)  # only where the wrist camera looked
    src = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(cam_pts[keep]))
    T, steps = T_init.copy(), []
    reg = o3d.pipelines.registration
    for thr, voxel in ICP_SCALES:
        s = src.voxel_down_sample(voxel)
        r = reg.registration_icp(s, target, thr, T, reg.TransformationEstimationPointToPlane(reg.TukeyLoss(k=thr)),
                                 reg.ICPConvergenceCriteria(max_iteration=60))
        T = r.transformation
        steps.append({"max_corr_mm": thr * 1000, "fitness": r.fitness, "rmse_mm": r.inlier_rmse * 1000})
    src_base = (T[:3, :3] @ np.asarray(src.points).T).T + T[:3, 3]
    ratios, weak = constraint(src_base, target, ICP_SCALES[-1][0])
    dT = np.linalg.inv(T_init) @ T
    c = cam_pts[keep]  # how far the surveyed table points move (the camera's own position swings with
    shift = np.linalg.norm((T[:3, :3] - T_init[:3, :3]) @ c.T + (T[:3, 3] - T_init[:3, 3])[:, None], axis=0)
    return T, {"steps": steps, "points": int(keep.sum()), "constraint": ratios.round(3).tolist(),  # any tilt)
               "weakest_direction": weak.round(2).tolist(),
               "change_mm": float(np.median(shift) * 1000),
               "change_deg": float(np.degrees(np.linalg.norm(cv2.Rodrigues(dT[:3, :3])[0])))}


MATCH_R = 0.08  # m; a wrist object without a top-camera object this close is not compared


def wrist_objects(cloud, table_z):
    """Top-face centres (x, y) of the objects in the wrist cloud that the top camera also lists
    (resting on the table, below OBJ_MAX_H; scene_high drops bigger things such as a scale)."""
    pts = np.asarray(cloud.voxel_down_sample(0.003).points)
    above = pts[pts[:, 2] - table_z > 0.015]
    if not len(above):
        return []
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(above))
    lab = np.array(pc.cluster_dbscan(0.008, 30))
    out = []
    for k in set(lab) - {-1}:
        c = above[lab == k]
        hh = c[:, 2] - table_z
        (_, _), (w_, l_), _ = cv2.minAreaRect(c[:, :2].astype(np.float32))
        if (len(c) >= 300 and np.percentile(hh, 95) < scene_high.OBJ_MAX_H
                and max(w_, l_) < scene_high.OBJ_MAX_SIZE):
            out.append(c[hh >= np.percentile(hh, 80), :2].mean(0))
    return out


def object_offsets(s, T, table_z, wobjs):
    """For each wrist object, the distance (m) to the nearest top-camera object parsed with T; None
    when there is none within MATCH_R (not comparable)."""
    objs, _, _ = scene_high.parse(dataclasses.replace(s, T_base_high=T, table_true=table_z), only_reachable=False)
    out = []
    for w in wobjs:
        d = min((float(np.hypot(*(o.xy - w))) for o in objs), default=1.0)
        out.append(d if d < MATCH_R else None)
    return out


def _mm(ds):
    return [None if d is None else round(d * 1000, 1) for d in ds]


def view_spread(views, table_z):
    """The same object seen from several survey spots must be at the same place: groups wrist-object
    centres of different views lying within 4 cm of each other; -> (spreads in m, one per object seen
    at least twice: max distance of a view's centre from the group mean)."""
    centres = [(k, c) for k, v in enumerate(views) for c in wrist_objects(v, table_z)]
    groups = []
    for k, c in centres:
        g = next((g for g in groups if np.linalg.norm(np.mean([x for _, x in g], 0) - c) < 0.04
                  and all(kk != k for kk, _ in g)), None)
        (g.append((k, c)) if g is not None else groups.append([(k, c)]))
    return [max(float(np.linalg.norm(x - np.mean([y for _, y in g], 0))) for _, x in g) for g in groups if len(g) > 1]


def table_height(cloud):
    """Deterministic (seeded RANSAC): Open3D's segment_plane differs run to run, and with it the
    first calibration's footprint match."""
    P = np.asarray(cloud.voxel_down_sample(0.005).points)
    n, d = scene_high._fit_plane(P[:: max(1, len(P) // 60000)], 0.004)
    return float(-d / n[2])


def calibrate(s, target):
    """ICP from several starts around the old calibration; the result whose objects agree best with
    the wrist camera's (or, without objects, the best ICP fitness) wins. -> (T, report)."""
    o3d.utility.random.seed(0)
    cam_pts = camera_points(s)
    table_z = table_height(target)
    wobjs = wrist_objects(target, table_z)
    starts = []
    for dx in (-STARTS_XY, 0.0, STARTS_XY):
        for dy in (-STARTS_XY, 0.0, STARTS_XY):
            for yaw in (-STARTS_YAW, 0.0, STARTS_YAW):
                D = np.eye(4)
                D[:3, :3] = cv2.Rodrigues(np.array([0.0, 0.0, np.radians(yaw)]))[0]
                D[:3, 3] = [dx, dy, 0.0]
                starts.append(D @ s.T_base_high)
    best = None
    for T0 in starts:
        T, rep = align(cam_pts, target, T0)
        rep["object_off_mm"] = _mm(object_offsets(s, T, table_z, wobjs))
        matched = [d for d in rep["object_off_mm"] if d is not None]
        # most objects matched first, then the closest; without objects the best ICP fitness
        score = (-len(matched), np.median(matched)) if matched else (0, -rep["steps"][-1]["fitness"])
        if best is None or score < best[0]:
            best = (score, T, rep)
    _, T, rep = best
    rep.update(wrist_objects=len(wobjs), table_z=table_z, starts=len(starts),
               old_object_off_mm=_mm(object_offsets(s, s.T_base_high, table_z, wobjs)))
    return T, rep


BOOT_GRID = 0.005  # m; footprint raster for the bootstrap match
BOOT_BAND = (0.015, 0.12)  # m above the table: object footprints (not the arm hanging higher)
BOOT_YAW_STEP = 1.0  # deg
BOOT_CANDIDATES = 3  # distinct yaw peaks refined by ICP
BOOT_WRIST_MIN = 15  # wrist points per raster cell to count as object (the views have speckle noise)
BOOT_MIN_SCORE = 0.5  # share of the wrist footprint pixels the best match must cover


def _raster(xy, origin, shape, dilate=0, min_count=1):
    """Occupancy raster; min_count > 1 keeps only dense cells, then drops specks (wrist-view noise)."""
    img = np.zeros(shape, np.float32)
    ij = np.floor((xy - origin) / BOOT_GRID).astype(int)
    ok = (ij[:, 0] >= 0) & (ij[:, 1] >= 0) & (ij[:, 0] < shape[0]) & (ij[:, 1] < shape[1])
    np.add.at(img, (ij[ok, 0], ij[ok, 1]), 1.0)
    img = (img >= min_count).astype(np.float32)
    if min_count > 1:
        img = cv2.morphologyEx(img, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    if dilate:
        img = cv2.dilate(img, np.ones((2 * dilate + 1, 2 * dilate + 1), np.uint8))
    return img


def bootstrap_starts(s, target, log=print):
    """Starting calibrations without an old one. The top camera's table plane gives the tilt and the
    height (the wrist table height); x, y, yaw on the table come from matching object footprints:
    for each yaw, the FFT cross-correlation of the top camera's footprint raster with the wrist one.
    -> [(score, T_base_cam)], best first, distinct yaws."""
    cam = camera_points(s, step=3)
    n, d = scene_high._fit_plane(cam[:: max(1, len(cam) // 40000)], 0.008)
    if d < 0:  # the normal points to the camera side (up)
        n, d = -n, -d
    z = np.array([0.0, 0.0, 1.0])
    w = np.cross(n, z)
    R_tilt = cv2.Rodrigues(w / np.linalg.norm(w) * np.arccos(np.clip(n @ z, -1, 1)))[0] if np.linalg.norm(w) > 1e-9 else np.eye(3)
    table_z = table_height(target)
    h_top = cam @ n + d
    L = (R_tilt @ cam[(h_top > BOOT_BAND[0]) & (h_top < BOOT_BAND[1])].T).T[:, :2]
    W = np.asarray(target.points)
    W = W[(W[:, 2] - table_z > BOOT_BAND[0]) & (W[:, 2] - table_z < BOOT_BAND[1]), :2]
    if len(W) < 200 or len(L) < 200:
        raise SystemExit("too few object points for the first calibration: put 4-6 cubes / boxes near the survey spots")
    oB = W.min(0)
    B = _raster(W, oB, tuple(np.ceil((W.max(0) - oB) / BOOT_GRID).astype(int) + 1), min_count=BOOT_WRIST_MIN)
    nB = B.sum()
    scores = []
    for yaw in np.arange(0.0, 360.0, BOOT_YAW_STEP):
        c, s_ = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
        Lr = L @ np.array([[c, s_], [-s_, c]])  # rows: R(yaw) @ p
        oA = Lr.min(0)
        A = _raster(Lr, oA, tuple(np.ceil((Lr.max(0) - oA) / BOOT_GRID).astype(int) + 1), dilate=2)
        shp = (A.shape[0] + B.shape[0] - 1, A.shape[1] + B.shape[1] - 1)
        C = np.fft.irfft2(np.fft.rfft2(A, shp) * np.fft.rfft2(B[::-1, ::-1], shp), shp)
        k = np.unravel_index(np.argmax(C), C.shape)
        sh = np.array(k) - (np.array(B.shape) - 1)
        t = oB - oA - BOOT_GRID * sh  # base xy = R(yaw) xy_levelled + t
        scores.append((float(C[k] / nB), yaw, t))
    scores.sort(key=lambda x: -x[0])
    out = []
    for sc, yaw, t in scores:
        if all(abs((yaw - y + 180) % 360 - 180) > 15 for _, y, _ in [(o[0], o[2], None) for o in out]):
            T = np.eye(4)
            T[:3, :3] = cv2.Rodrigues(np.array([0, 0, np.radians(yaw)]))[0] @ R_tilt
            T[:3, 3] = [t[0], t[1], table_z + d]
            out.append((sc, T, yaw))
        if len(out) == BOOT_CANDIDATES:
            break
    log("  footprint match (share of the wrist objects covered) by yaw: "
        + ", ".join(f"{yaw:.0f} deg {sc:.2f}" for sc, _, yaw in out))
    return [(sc, T) for sc, T, _ in out]


def calibrate_bootstrap(s, target, log=print):
    """calibrate() from each bootstrap start; the one whose objects agree best with the wrist camera."""
    starts = bootstrap_starts(s, target, log)
    if starts[0][0] < BOOT_MIN_SCORE:
        raise SystemExit(f"the object footprints do not match (best {starts[0][0]:.2f} of the wrist objects): "
                         "put 4-6 cubes / boxes near the survey spots, where the top camera sees them too")
    best = None
    for sc, T0 in starts:
        T, rep = calibrate(dataclasses.replace(s, T_base_high=T0), target)
        matched = [d_ for d_ in rep["object_off_mm"] if d_ is not None]
        score = (-len(matched), np.median(matched) if matched else 1e9)
        log(f"  start with footprint match {sc:.2f}: {len(matched)} objects matched, median "
            f"{np.median(matched) if matched else float('nan'):.0f} mm")
        if best is None or score < best[0]:
            best = (score, T, rep, T0)
    _, T, rep, T0 = best
    rep["bootstrap"] = True
    rep["camera_height"] = float(T[2, 3] - rep["table_z"])
    return T, rep, T0


def verdict(rep):
    problems = []
    if rep["steps"][-1]["fitness"] < MIN_FITNESS:
        problems.append(f"only {rep['steps'][-1]['fitness']:.0%} of the top camera's points matched")
    if rep["constraint"][0] < MIN_CONSTRAINT:
        problems.append(f"direction {rep['weakest_direction']} hardly constrained ({rep['constraint'][0]:.3f}): "
                        "put a box or two in the survey spots")
    if rep.get("bootstrap"):  # no old calibration to compare with: the camera must at least sit above the table
        if not 0.3 < rep.get("camera_height", 1.0) < 2.0:
            problems.append(f"the camera would be {rep['camera_height']:.2f} m above the table: a wrong match")
    elif rep["change_mm"] > MAX_CHANGE[0] * 1000 or rep["change_deg"] > MAX_CHANGE[1]:
        problems.append(f"moved {rep['change_mm']:.0f} mm / {rep['change_deg']:.1f} deg from the old calibration")
    matched = [d for d in rep.get("object_off_mm", []) if d is not None]
    if len(matched) < 2:
        problems.append(f"only {len(matched)} object(s) seen by both cameras: x, y and yaw cannot be checked - "
                        "put 3-4 cubes (5-6 cm) near the survey spots and run again")
    elif np.median(matched) > MAX_OBJECT_OFF * 1000:
        problems.append(f"objects still {np.median(matched):.0f} mm apart (median)")
    return problems


def save(arm, T, rep, table_z=None):
    path = os.path.join(HERE, f"cam_high_{arm}.json")
    if os.path.exists(path):
        backup = path.replace(".json", time.strftime(".%Y%m%d_%H%M%S.json"))
        shutil.copy(path, backup)
        print(f"old calibration kept as {backup}")
    with open(path, "w") as f:
        json.dump({"arm": arm, "T_base_camhigh": T.tolist(), "method": "calib_high_auto (wrist-camera ICP)",
                   "icp": rep, "time": time.strftime("%Y-%m-%d %H:%M:%S")}, f, indent=1)
    print(f"saved {path}")
    if table_z is not None:  # scene_high pulls the top camera's table to this wrist-measured height
        with open(os.path.join(HERE, f"table_{arm}.json"), "w") as f:
            json.dump({"table_z": table_z, "table_z_raw": table_z, "z_offset": 0.0,
                       "time": time.strftime("%Y-%m-%d %H:%M:%S"), "source": "calib_high_auto"}, f)


def print_report(rep):
    for st in rep["steps"]:
        print(f"  ICP max corr {st['max_corr_mm']:4.0f} mm: fitness {st['fitness']:.2f}, inlier RMSE {st['rmse_mm']:.1f} mm")
    print(f"  {rep['points']} top-camera points in the surveyed area; constraint per direction "
          f"(weakest first) {rep['constraint']}")
    print(f"  change from the old calibration: table points moved {rep['change_mm']:.1f} mm (median), "
          f"camera turned {rep['change_deg']:.2f} deg")
    if rep.get("wrist_objects"):
        print(f"  object top centres, wrist vs top camera (mm): old calibration {rep['old_object_off_mm']} "
              f"-> new {rep['object_off_mm']}")


def offline(args):
    s = scene_high.Snapshot.load(args.offline[0])
    target = o3d.geometry.PointCloud()
    for p in sorted(args.offline[1:]):
        target += o3d.io.read_point_cloud(p)
    if args.bootstrap:
        T, rep, _ = calibrate_bootstrap(s, target)
    else:
        T, rep = calibrate(s, target)
    print_report(rep)
    problems = verdict(rep)
    print("result: " + ("; ".join(problems) if problems else "ok"))
    if args.save:  # e.g. a robot run that failed a gate, accepted after looking at its check image
        if problems:
            print("saving anyway (--save): " + "; ".join(problems))
        save(args.arm, T, rep, rep["table_z"])
    return T, rep


ARM_LINK_R = 0.10  # m; points this close to the arm's link chain (FK) are the arm itself


def arm_chain(q):
    """Base-frame points along the UR3 link chain (DH frame origins and the fingertip) for joints q."""
    from pick3d import ur3_reach as R
    T, pts = np.eye(4), [np.zeros(3)]
    for i in range(6):
        ct, st, ca, sa = np.cos(q[i]), np.sin(q[i]), np.cos(R._AL[i]), np.sin(R._AL[i])
        T = T @ np.array([[ct, -st * ca, st * sa, R._A[i] * ct], [st, ct * ca, -ct * sa, R._A[i] * st],
                          [0, sa, ca, R._D[i]], [0, 0, 0, 1]])
        pts.append(T[:3, 3].copy())
    pts.append((T @ np.array([0, 0, R.TCP_Z, 1.0]))[:3])
    return np.array(pts)


def near_segments(P, chain, r):
    out = np.zeros(len(P), bool)
    for a, b in zip(chain[:-1], chain[1:]):
        ab = b - a
        u = np.clip(((P - a) @ ab) / max(ab @ ab, 1e-9), 0, 1)
        out |= np.linalg.norm(P - (a + u[:, None] * ab), axis=1) < r
    return out


def tallest_under(s, T_init, path_xy, q, radius=0.15):
    """Top height above the table of the tallest thing STANDING ON the table within `radius` of the
    survey path (spots and the straight moves between them). Obstacles rest on the table; the arm
    hangs above it, so clusters not reaching down to the table are ignored, and the arm's FK link
    chain (joints q) is masked too. Old calibration: a few cm off - for the operator's check.
    -> (height, number of clusters looked at)."""
    t = dataclasses.replace(s, T_base_high=T_init)
    P, h, _, _ = scene_high._base_points(t)
    sel = (h > 0.005) & (h < 0.6) & ~near_segments(P, arm_chain(q), ARM_LINK_R)
    near = np.zeros(len(P), bool)
    for a, b in zip(path_xy[:-1], path_xy[1:]):  # distance to each straight move
        ab = b - a
        u = np.clip(((P[:, :2] - a) @ ab) / max(ab @ ab, 1e-9), 0, 1)
        near |= np.linalg.norm(P[:, :2] - (a + u[:, None] * ab), axis=1) < radius
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P[sel & near])).voxel_down_sample(0.01)
    if len(pc.points) < 20:
        return 0.0, 0
    pts = np.asarray(pc.points)
    hh = pts[:, 2] - (t.table_true if t.table_true is not None else np.median(P[np.abs(h) < 0.005, 2]))
    lab = np.array(pc.cluster_dbscan(0.02, 5))
    tops = [float(np.percentile(hh[lab == k], 99)) for k in set(lab) - {-1}
            if (lab == k).sum() >= 10 and np.percentile(hh[lab == k], 3) < scene_high.REST_H]
    return (max(tops) if tops else 0.0), len(tops)


BASE_CLEAR = 0.18  # m; every straight survey move stays this far (horizontally) from the arm's base axis


def segment_base_distance(a, b):
    """Closest horizontal distance of the straight move a -> b (x, y) to the base axis."""
    a, b = np.asarray(a[:2], float), np.asarray(b[:2], float)
    ab = b - a
    u = np.clip(-(a @ ab) / max(ab @ ab, 1e-9), 0, 1)
    return float(np.linalg.norm(a + u * ab))


def survey_spots(s, T_init, table_z, all_spots=False):
    """Survey spots on the two rings that are inside the top camera's image, in serpentine order
    starting at the ring end nearest the arm's start pose (inner ring one way, outer ring back), so
    neither the first / last move nor the ring change cuts across past the base."""
    spots = []
    Tinv = np.linalg.inv(T_init)
    start = np.degrees(np.arctan2(s.T_base_tip[1, 3], s.T_base_tip[0, 3])) % 360
    degs = SURVEY_DEG if abs(start - SURVEY_DEG[0]) <= abs(start - SURVEY_DEG[-1]) else SURVEY_DEG[::-1]
    for i, r in enumerate(SURVEY_R):
        for a in (degs if i % 2 == 0 else degs[::-1]):
            p = np.array([r * np.cos(np.radians(a)), r * np.sin(np.radians(a)), table_z])
            if all_spots:  # no calibration yet: the image position is unknown
                spots.append((p, (0, 0)))
                continue
            q = Tinv @ np.r_[p, 1]
            if q[2] <= 0:
                continue
            u, v = int(s.K[0, 0] * q[0] / q[2] + s.K[0, 2]), int(s.K[1, 1] * q[1] / q[2] + s.K[1, 2])
            if all_spots or (q[2] > 0 and 0 <= u < s.z.shape[1] and 0 <= v < s.z.shape[0]):
                spots.append((p, (0, 0) if all_spots else (u, v)))
    return spots


def robot(args):
    from rtde_control import RTDEControlInterface
    from rtde_receive import RTDEReceiveInterface
    from bimanual.config import DEFAULT_RUN_CONFIG
    from pick3d import motion, pick, ur3_reach
    arm_cfg = getattr(DEFAULT_RUN_CONFIG, args.arm)
    with open(os.path.join(HERE, f"handeye_{args.arm}.json")) as f:
        T_tcp_cam = np.linalg.inv(pick.pose_to_T(pick.TCP_OFFSET)) @ np.array(json.load(f)["T_flange_cam"])
    z_offset, xy_offset = 0.0, (0.0, 0.0)  # the same corrections pick.py applies to its scans
    if os.path.exists(pick.z_offset_file(args.arm)):
        with open(pick.z_offset_file(args.arm)) as f:
            z_offset = float(json.load(f)["z_offset"])
    if os.path.exists(pick.xy_offset_file(args.arm)):
        with open(pick.xy_offset_file(args.arm)) as f:
            d = json.load(f)
            xy_offset = (float(d["dx"]), float(d["dy"]))

    boot = args.bootstrap or not os.path.exists(os.path.join(HERE, f"cam_high_{args.arm}.json"))
    print("top camera snapshot (arm at its current pose)..." + (
        "\nno top-camera calibration for this arm yet: FIRST CALIBRATION (the start is found from the data)" if boot else ""))
    s = scene_high.capture(args.arm, T_base_high=np.eye(4) if boot else None)
    T_init = s.T_base_high
    if s.T_base_tip is None:
        raise SystemExit("could not read the arm pose (RTDE)")
    table_z = 0.0 if s.table_true is None else s.table_true
    # Plan every look pose first (read-only: from the arm pose at capture), so nothing moves before
    # the operator has seen all of them.
    plan, current = [], pick.T_to_pose(s.T_base_tip)
    for k, (p, uv) in enumerate(survey_spots(s, T_init, table_z, all_spots=boot)):
        # look_pose_for keeps the fingertips LOOK_TIP_CLEAR above the point it looks at: aim at a point
        # raised so that the fingertips are tip_height above the table
        try:
            look = pick.look_pose_for(p + [0, 0, args.tip_height - pick.LOOK_TIP_CLEAR], T_tcp_cam, current)
        except RuntimeError as e:
            print(f"spot {k + 1}: skipped ({e})")
            continue
        if (look[2] - table_z < args.tip_height - 0.005
                or np.hypot(look[0], look[1]) > ur3_reach.table_limit(look[2]) - REACH_MARGIN):
            print(f"spot {k + 1}: skipped (not reachable with the fingertips {args.tip_height * 100:.0f} cm up)")
            continue
        R_rel = pick.pose_to_T(pick.level_pose(pick.T_to_pose(s.T_base_tip)))[:3, :3].T @ pick.pose_to_T(look)[:3, :3]
        if abs(np.degrees(np.arctan2(R_rel[1, 0], R_rel[0, 0]))) > MAX_YAW_DEG:
            print(f"spot {k + 1}: skipped (needs a wrist turn)")
            continue
        plan.append((k + 1, p, uv, look))
        current = look
    img = s.color.copy()
    for k, p, uv, look in ([] if boot else plan):  # no calibration yet: positions in the image unknown
        cv2.circle(img, uv, 10, (0, 0, 255), 2)
        cv2.putText(img, str(k), (uv[0] + 12, uv[1] + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    out = os.path.join(HERE, "calib_runs", time.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(out, exist_ok=True)
    cv2.imwrite(os.path.join(out, "survey_spots.jpg"), img)
    s.save(os.path.join(out, "snapshot.npz"))
    path = [np.array(current_xy) for current_xy in
            [s.T_base_tip[:2, 3]] + [np.array(look[:2]) for _, _, _, look in plan] + [s.T_base_tip[:2, 3]]]
    r_ = RTDEReceiveInterface(arm_cfg.robot_host)  # read-only: the joints, to mask the arm
    q = r_.getActualQ()
    r_.disconnect()
    tall, n_clusters = (0.0, 0) if boot else tallest_under(s, T_init, path, q)
    for k, p, uv, look in plan:
        print(f"  spot {k}: table point ({p[0]:+.2f}, {p[1]:+.2f}), fingertips at ({look[0]:+.2f}, {look[1]:+.2f}, "
              f"{look[2] - table_z:.2f} above the table)")
    if boot:
        print(f"{len(plan)} survey spots on two rings {SURVEY_R[0] * 100:.0f} and {SURVEY_R[1] * 100:.0f} cm from this arm's "
              f"base. NOT checked for obstacles (no top-camera calibration yet): nothing on the rings may be taller "
              f"than {(args.tip_height - CLEARANCE) * 100:.0f} cm (the fingertips stay {args.tip_height * 100:.0f} cm "
              "above the table); put 4-6 cubes / boxes on or near the rings, where the top camera sees them too; "
              "keep the other arm out of the way and a hand on the e-stop.")
    else:
        print(f"{len(plan)} survey spots (red in {out}/survey_spots.jpg). The fingertips stay {args.tip_height * 100:.0f} cm "
              f"above the table; the tallest of the {n_clusters} things standing on the table along the survey path "
              f"is ~{tall * 100:.0f} cm. Keep the area clear and a hand on the e-stop.")
    if tall > args.tip_height - CLEARANCE:
        raise SystemExit(f"something ~{tall * 100:.0f} cm tall stands on the survey path, less than "
                         f"{CLEARANCE * 100:.0f} cm below the fingertips: move it away or raise --tip-height")
    if len(plan) < 3:
        raise SystemExit("fewer than 3 reachable survey spots")
    stops = [s.T_base_tip[:3, 3]] + [np.array(look[:3]) for _, _, _, look in plan] + [s.T_base_tip[:3, 3]]
    for (ka, a), (kb, b) in zip(enumerate(stops[:-1]), enumerate(stops[1:], 1)):
        d = segment_base_distance(a, b)
        if d < BASE_CLEAR:
            raise SystemExit(f"the move {'start' if ka == 0 else plan[ka - 1][0]} -> "
                             f"{'start' if kb == len(stops) - 1 else plan[kb - 1][0]} passes {d * 100:.0f} cm "
                             f"from the arm base (min {BASE_CLEAR * 100:.0f} cm)")
    if args.plan_only or (not args.yes and input("move the arm? [y/N] ").strip().lower() != "y"):
        return

    rtde_r = RTDEReceiveInterface(arm_cfg.robot_host)
    rtde_c = RTDEControlInterface(arm_cfg.robot_host)
    rtde_c.setTcp(pick.TCP_OFFSET)
    time.sleep(0.1)
    home = rtde_r.getActualTCPPose()
    mover = motion.Mover(rtde_c, rtde_r, motion.Profile().scaled(args.speed), host=arm_cfg.robot_host,
                         tcp=pick.TCP_OFFSET)
    serial = getattr(DEFAULT_RUN_CONFIG.cameras, f"cam_{args.arm}_wrist")
    cam = pick.WristDepth(serial, os.path.join(HERE, f"gripper_mask_{args.arm}.png"))
    target = o3d.geometry.PointCloud()
    views = []
    try:
        # first straight up from the start pose, so the first move cannot sweep low over the table
        up = list(home)
        up[2] = max(up[2], table_z + args.tip_height)
        mover.go([mover.travel(up, stop=True)], "up to the survey height")
        for k, p, uv, look in plan:
            if not mover.go([mover.travel(look, stop=True)], f"survey spot {k}"):
                print(f"spot {k}: move failed, skipped")
                continue
            time.sleep(pick.SCAN_SETTLE_S)
            pts, cols = cam.points_cam()
            tcp = rtde_r.getActualTCPPose()
            view = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts))
            view.transform(pick.pose_to_T(tcp) @ T_tcp_cam)
            view = view.select_by_index(np.where(np.asarray(view.points)[:, 2] < tcp[2] - pick.TIP_FILTER_MARGIN)[0])
            view.translate([xy_offset[0], xy_offset[1], z_offset])
            o3d.io.write_point_cloud(os.path.join(out, f"wrist_{k}.ply"), view)
            target += view
            views.append(view)
            print(f"spot {k}: {len(view.points)} points")
        mover.go([mover.travel(up, stop=True), mover.travel(home, stop=True)], "back to the start pose")
    finally:
        cam.stop()
        rtde_c.stopScript()
    if not len(target.points):
        raise SystemExit("no wrist views captured")
    spread = view_spread(views, table_height(target))
    print(f"wrist views agree: an object seen from several spots moves {np.round(np.array(spread) * 1000, 1).tolist()} "
          "mm between views")
    if not spread:
        raise SystemExit("no object was seen from two spots: cannot check the wrist views - put cubes between the spots")
    if np.median(spread) > MAX_VIEW_SPREAD[0] or max(spread) > MAX_VIEW_SPREAD[1]:
        raise SystemExit(f"the wrist views disagree (median {np.median(spread) * 1000:.0f} mm, max "
                         f"{max(spread) * 1000:.0f} mm): they are no reference for the top camera - check the "
                         "wrist hand-eye calibration (calib_handeye.py)")
    if boot:
        T, rep, T_init = calibrate_bootstrap(s, target)
    else:
        T, rep = calibrate(s, target)
    rep["view_spread_mm"] = [round(x * 1000, 1) for x in spread]
    print_report(rep)
    table_z = rep["table_z"]
    problems = verdict(rep)
    with open(os.path.join(out, "report.json"), "w") as f:
        json.dump({"report": rep, "problems": problems, "table_z": table_z, "T": T.tolist()}, f, indent=1)
    check = s.color.copy()  # ground truth: the FK fingertip must sit between the visible finger tips
    for TT, col, name in (((T_init, (0, 0, 255), "old"),) if not boot else ()) + ((T, (0, 255, 0), "new"),):
        q_ = np.linalg.inv(TT) @ np.r_[s.T_base_tip[:3, 3], 1]
        uv = (int(s.K[0, 0] * q_[0] / q_[2] + s.K[0, 2]), int(s.K[1, 1] * q_[1] / q_[2] + s.K[1, 2]))
        cv2.drawMarker(check, uv, col, cv2.MARKER_CROSS, 30, 3)
        cv2.putText(check, f"{name} calibration: FK fingertip", (uv[0] + 18, uv[1] + (20 if name == "new" else -10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
    cv2.imwrite(os.path.join(out, "check_fingertip.jpg"), check)
    print(f"check {out}/check_fingertip.jpg: the green cross (new) must sit between the finger tips")
    if problems:
        raise SystemExit("not saved: " + "; ".join(problems))
    save(args.arm, T, rep, table_z)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", choices=("left", "right"), default="right")
    ap.add_argument("--speed", type=float, default=0.5, help="motion profile scale")
    ap.add_argument("--tip-height", type=float, default=SURVEY_TIP_H,
                    help="m; fingertips above the table during the survey (clear of everything on it)")
    ap.add_argument("--yes", action="store_true", help="no confirmation before moving")
    ap.add_argument("--plan-only", action="store_true", help="snapshot + survey plan only; the arm does not move")
    ap.add_argument("--save", action="store_true",
                    help="--offline: save the result as cam_high_<arm>.json even if a check failed (old one backed up)")
    ap.add_argument("--bootstrap", action="store_true",
                    help="first calibration: find the start from the data instead of the old cam_high_<arm>.json "
                         "(automatic when there is none)")
    ap.add_argument("--offline", nargs="+", metavar=("SNAPSHOT", "CLOUD"),
                    help="no robot: a saved snapshot.npz and wrist clouds (.ply, base frame) of the same scene")
    args = ap.parse_args()
    if args.offline:
        offline(args)
    else:
        robot(args)


if __name__ == "__main__":
    main()
