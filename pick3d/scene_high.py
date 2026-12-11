"""Top D435i scene parsing: tabletop objects and free place cells in an arm's base frame.

capture() reads one depth-corrected snapshot; everything else is pure numpy / Open3D / OpenCV so
it can run on a saved snapshot (Snapshot.save / Snapshot.load).

Heights are measured against the table plane fitted in the same D435i frame, so the D435i's ~2 %
depth bias cancels; points are then pulled along the camera rays so the table lands at the
wrist-scanned table height (pick3d/table_<arm>.json), as in pick.click_points.
"""

import json
import os
from dataclasses import dataclass, field
from typing import List

import cv2
import numpy as np
import open3d as o3d

HERE = os.path.dirname(os.path.abspath(__file__))
REACH = (0.18, 0.46)  # m; horizontal distance from the arm base a pick / place is offered in
OBJ_MIN_H = 0.012  # m above the table
OBJ_MAX_H = 0.12  # m; a cluster reaching STACK_MAX_H (arms, grippers, shelves) is cut back to this
STACK_MAX_H = 0.27  # m; clusters ending below this are kept whole: a stack of up to 4 cubes (6 cm each)
STACK_TOP_MARGIN = 0.01  # m; a cluster whose top is within this of STACK_MAX_H continues above it
SCAN_MAX_H = 0.40  # m; points up to here are clustered, so tall things are seen whole and dropped
GRIPPER_RADIUS = 0.085  # m; open jaw 145 mm + margin
GRIPPER_BELOW = 0.008  # m; masked from this far below the fingertips upwards
FRAG_SIZE = 0.04  # m; clusters with a long side below this...
FRAG_GAP = 0.02  # m; ...this close to a bigger object are dropped as fragments of it
TOP_FACE = 0.008  # m; points this close below an object's top are its top face (the D435i's depth noise)
REST_H = 0.025  # m; an object's lowest points (3rd percentile) are at most this far above the table
GAP_H = 0.012  # m; an empty height band this tall splits an object from what hangs above it
MIN_PTS, MIN_SIDE = 80, 0.02  # cluster size floor (points at 2 px step), short side (m)
OBJ_MAX_SIZE = 0.16  # m; larger clusters (arms, clutter) are not offered as objects
CELL = 0.07  # m; place-cell grid spacing
CELL_BELOW = 0.05  # m; a camera ray that runs this far past table level, where the table should be: no table there
CELL_QUADRANT = 5  # table points needed in each quarter of a cell's disc (2 px step: a full quarter has ~15-25)
CELL_CLEAR = 0.06  # m; a cell's centre keeps this far from any object point (the jaw is pre-closed to
#                    object width + 25 mm before a set-down, ~40 mm each side of a 6 cm cube)


@dataclass
class Snapshot:
    color: np.ndarray  # HxWx3 BGR
    z: np.ndarray  # HxW depth, m (0 = none)
    K: np.ndarray  # 3x3 colour intrinsics (pinhole; D435i colour distortion is zero)
    T_base_high: np.ndarray  # 4x4
    table_true: float = None  # wrist-scanned table z, base frame (None: uncorrected)
    T_base_tip: np.ndarray = None  # 4x4 fingertip pose of the arm at capture (None: unknown)

    def save(self, path):
        np.savez_compressed(path, color=self.color, z=self.z, K=self.K, T_base_high=self.T_base_high,
                            table_true=np.nan if self.table_true is None else self.table_true,
                            T_base_tip=np.full((4, 4), np.nan) if self.T_base_tip is None else self.T_base_tip)

    @staticmethod
    def load(path):
        d = np.load(path)
        t = float(d["table_true"])
        tip = d["T_base_tip"] if "T_base_tip" in d and np.isfinite(d["T_base_tip"]).all() else None
        return Snapshot(d["color"], d["z"], d["K"], d["T_base_high"], None if np.isnan(t) else t, tip)


@dataclass
class SceneObject:
    id: int
    xy: np.ndarray  # top-centre x, y in the base frame
    height: float  # top above the table
    z_top: float  # top z in the base frame (corrected)
    size: tuple  # footprint (long, short), m
    yaw_deg: float
    color: str
    reach: float  # horizontal distance from the arm base
    reachable: bool
    uv: tuple  # label pixel
    hull: np.ndarray = field(repr=False)  # pixel outline (for drawing)
    flat: bool = False  # a plate / mat lying on the table: too low to grasp, things can be put on it
    rect: tuple = field(default=None, repr=False)  # its top face's rectangle (base frame), when cut out by it
    bottom: float = 0.0  # its bottom above the table (> 0: a layer of a stack, resting on `on`)
    on: "SceneObject" = field(default=None, repr=False)  # the layer it rests on (None: the table)
    layers: int = 1  # number of layers of the stack it is part of
    group_uv: tuple = None  # the stack's label pixel (ids of a stack's layers follow each other)
    small: bool = False  # a small part (~1-4 cm, lower than OBJ_MIN_H + a bit): found by _small_parts

    @property
    def own_height(self):
        return self.height - self.bottom


@dataclass
class PlaceCell:
    id: str
    xy: np.ndarray
    z: float
    uv: tuple


def arm_tip_pose(arm="right"):
    """Fingertip pose from the arm's joint angles (read-only RTDE + UR3 FK with the pick TCP), or None."""
    try:
        from rtde_receive import RTDEReceiveInterface
        from bimanual.config import DEFAULT_RUN_CONFIG
        from pick3d import ur3_reach
        r = RTDEReceiveInterface(getattr(DEFAULT_RUN_CONFIG, arm).robot_host)
        q = r.getActualQ()
        r.disconnect()
        return ur3_reach._fk(np.asarray(q, dtype=np.float64))
    except Exception as e:  # robot off / unreachable: no gripper masking
        print(f"note: no arm pose ({e}); the gripper is not masked out of the scene")
        return None


def capture(arm="right", frames=20, T_base_high=None) -> Snapshot:
    """T_base_high: use this instead of cam_high_<arm>.json (e.g. identity before the first calibration)."""
    import pyrealsense2 as rs
    from bimanual.config import DEFAULT_RUN_CONFIG
    from pick3d import rs_util
    if T_base_high is not None:
        T = np.asarray(T_base_high, float)
    else:
        with open(os.path.join(HERE, f"cam_high_{arm}.json")) as f:
            T = np.array(json.load(f)["T_base_camhigh"])
        import sys
        if os.path.dirname(HERE) not in sys.path:  # run as a script: pick3d is not a package yet
            sys.path.insert(0, os.path.dirname(HERE))
        from pick3d import rsi
        C = rsi.top_correction(arm)  # learned from the runs: the photo against this arm's wrist camera
        if C is not None:
            T = C @ T
    table_true = None
    tf = os.path.join(HERE, f"table_{arm}.json")
    if os.path.exists(tf):
        with open(tf) as f:
            table_true = json.load(f)["table_z"]
    serial = DEFAULT_RUN_CONFIG.cameras.cam_high
    pipe, cfg = rs.pipeline(), rs.config()
    cfg.enable_device(serial)
    cfg.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, 15)
    cfg.enable_stream(rs.stream.depth, 1280, 720, rs.format.z16, 15)
    profile = rs_util.start(pipe, cfg, serial)
    scale = profile.get_device().first_depth_sensor().get_depth_scale()
    i = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
    align, temporal = rs.align(rs.stream.color), rs.temporal_filter()
    try:
        for _ in range(frames):
            fr = align.process(rs_util.wait_frames(pipe, 10000))
            depth = temporal.process(fr.get_depth_frame())
        color = np.asanyarray(fr.get_color_frame().get_data()).copy()
        z = np.asanyarray(depth.get_data()).astype(np.float64) * scale
    finally:
        pipe.stop()
    K = np.array([[i.fx, 0, i.ppx], [0, i.fy, i.ppy], [0, 0, 1]])
    return Snapshot(color, z, K, T, table_true, arm_tip_pose(arm))


def _base_points(s: Snapshot, step=2):
    """Base-frame points (corrected), their height above the D435i table plane, and pixels."""
    v, u = np.indices(s.z.shape)
    m = (s.z > 0.3) & (s.z < 1.8) & (u % step == 0) & (v % step == 0)
    zz = s.z[m]
    xc = (u[m] - s.K[0, 2]) / s.K[0, 0] * zz
    yc = (v[m] - s.K[1, 2]) / s.K[1, 1] * zz
    P = (s.T_base_high @ np.vstack([xc, yc, zz, np.ones(zz.size)]))[:3].T
    n, d = _fit_plane(P[:: max(1, len(P) // 60000)], 0.008)
    if n[2] < 0:
        n, d = -n, -d
    norm = np.linalg.norm(n)
    h = (P @ n + d) / norm
    table_z = P[:, 2] - h  # table height under each point (raw)
    if s.table_true is not None:  # pull along the rays so the table sits at the wrist-scanned height
        c = s.T_base_high[:3, 3]
        k = (c[2] - s.table_true) / (c[2] - table_z)
        P = c + k[:, None] * (P - c)
        table = s.table_true
    else:
        table = float(np.median(table_z[np.abs(h) < 0.005]))
    return P, h, np.c_[u[m], v[m]], table


def _fit_plane(P, thresh, iters=400, seed=0):
    """Dominant plane, deterministic: seeded single-thread RANSAC + least-squares refit on the inliers
    (Open3D's parallel segment_plane differs run to run, and so would the object ids)."""
    rng = np.random.default_rng(seed)
    best, best_n = None, -1
    for _ in range(iters):
        a, b, c = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-9:
            continue
        n /= np.linalg.norm(n)
        cnt = int(np.sum(np.abs((P - a) @ n) < thresh))
        if cnt > best_n:
            best, best_n = (n, -float(n @ a)), cnt
    n, d = best
    inl = P[np.abs(P @ n + d) < thresh]
    c = inl.mean(0)
    n = np.linalg.svd(inl - c, full_matrices=False)[2][2]
    return n, -float(n @ c)


def _color_name(bgr):
    hsv = cv2.cvtColor(np.uint8([[bgr]]), cv2.COLOR_BGR2HSV)[0, 0].astype(float)
    hue, sat, val = hsv[0] * 2, hsv[1] / 255, hsv[2] / 255
    if val < 0.2:
        return "black"
    if sat < 0.18:
        return "white" if val > 0.75 else "gray"
    if (hue < 30 or hue >= 320) and sat < 0.5 and val > 0.4:  # light, unsaturated red/orange = pink
        return "pink"
    if 30 <= hue < 70 and sat < 0.5:  # unsaturated yellow-orange: natural wood (a yellow cube is ~1.0)
        return "wood"
    for lim, name in ((15, "red"), (40, "orange"), (70, "yellow"), (165, "green"), (185, "cyan"),
                      (260, "blue"), (290, "purple"), (340, "pink"), (361, "red")):
        if hue < lim:
            return name
    return "red"


def _below_first_gap(hh, gap=GAP_H, bin_=0.002):
    """Height up to which a cluster is continuous from its bottom (the rest is something above it)."""
    edges = np.arange(hh.min(), hh.max() + 2 * bin_, bin_)
    cnt, _ = np.histogram(hh, edges)
    filled = cnt >= max(2, 0.002 * len(hh))
    run = 0
    for i, f in enumerate(filled):
        run = 0 if f else run + 1
        if run * bin_ >= gap:
            return edges[i - run + 1]
    return hh.max()


def _footprint(pts):
    (_, _), (w_, l_), ang = cv2.minAreaRect(pts[:, :2].astype(np.float32))
    return (max(w_, l_), min(w_, l_)), float(ang)


SPLIT_MIN_APART = 0.04  # m; two colour groups of a merged top are two objects only this far apart
SPLIT_MAX_SIZE = 0.26  # m; only clusters up to this long (2-3 objects side by side) are split...
SPLIT_PART_SIZE = (0.03, 0.12)  # ...into parts with footprint sides in this range (m)...
SPLIT_PART_MIN_H = 0.03  # ...each at least this tall; plates, bowls, a scale, the arm stay dropped


def _two_colours(ab):
    """2-means on chroma (Lab a*, b*: brightness left out, so shadow vs lit is no split) -> labels."""
    ab = ab.astype(float)
    c = ab[[np.argmin(ab[:, 1]), np.argmax(ab[:, 1])]]
    for _ in range(10):
        lbl = np.argmin(np.linalg.norm(ab[:, None] - c[None], axis=2), axis=1)
        c = np.array([ab[lbl == i].mean(0) if np.any(lbl == i) else c[i] for i in range(2)])
    return lbl, float(np.linalg.norm(c[0] - c[1]))


def _split_by_tops(pts, hh, colors=None, top_frac=0.6, eps=0.008):
    """Masks of the objects in a merged cluster: its upper points (above top_frac of its height) form
    separate top faces - apart in space, or else (touching tops) in two clearly different colours
    whose groups lie SPLIT_MIN_APART apart; every point goes with the nearest top. [] if one top."""
    upper = hh > top_frac * np.percentile(hh, 95)
    if upper.sum() < 2 * MIN_PTS // 4:
        return []
    up = pts[upper]
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(up))
    lab = np.array(pc.cluster_dbscan(eps=eps, min_points=8))
    groups = [lab == k for k in np.unique(lab) if k >= 0 and (lab == k).sum() >= MIN_PTS // 4]
    if len(groups) < 2 and colors is not None:  # tops touching: try the colour of the lit top pixels
        lab_px = cv2.cvtColor(colors[upper].reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_BGR2LAB).reshape(-1, 3)
        lit = lab_px[:, 0] > 0.6 * np.median(lab_px[:, 0])
        up = up[lit]
        lbl, contrast = _two_colours(lab_px[lit, 1:])
        g = [lbl == 0, lbl == 1]
        if (contrast > 20 and min(x.sum() for x in g) >= MIN_PTS // 4
                and np.linalg.norm(np.median(up[g[0], :2], 0) - np.median(up[g[1], :2], 0)) > SPLIT_MIN_APART):
            groups = g
    if not 2 <= len(groups) <= 3:
        return []
    d = np.stack([np.min(np.linalg.norm(pts[:, None, :2] - up[g][None, ::4, :2], axis=2), axis=1) for g in groups],
                 axis=1)
    owner = np.argmin(d, axis=1)
    parts = [owner == i for i in range(len(groups))]
    for p in parts:  # only a few compact, cube-like things standing together; anything else stays dropped
        (long_, short), _ = _footprint(pts[p])
        if not (SPLIT_PART_SIZE[0] <= short and long_ <= SPLIT_PART_SIZE[1]
                and np.percentile(hh[p], 95) >= SPLIT_PART_MIN_H):
            return []
    return parts


LAYER_BIN = 0.005  # m; height bins of a stack's side-face colour profile
LAYER_MIN_PTS = 20  # points per bin to use it
LAYER_MIN_H = 0.03  # m; shortest run of one colour that counts as a layer
LAYER_CONTRAST = 15.0  # Lab a*b* distance between the medians of two runs: different objects
CUBE_H = 0.055  # m; a run of one colour this tall per cube (cubes 5-6 cm)
CUBE_TOP = (0.035, 0.08)  # m; top face sides of a cube (as the D435i reads it): one-colour runs are split
#                           into cubes by height only under a cube-like top (a tall bottle stays whole)


def _side_colour_name(lab):
    """Colour name of a side face from its median Lab (OpenCV 8-bit): the hue angle and chroma in Lab
    hold up in the shade and warm cast of a side face, where the HSV rules of _color_name read pink as red."""
    L, A, B = float(lab[0]) * 100 / 255, float(lab[1]) - 128, float(lab[2]) - 128
    C, h = np.hypot(A, B), np.degrees(np.arctan2(B, A)) % 360
    if C < 12 or (L > 65 and C < 20):  # light and nearly neutral: white under the D435i's green-yellow cast
        return "black" if L < 20 else "white" if L > 65 else "gray"
    for lim, name in ((60, "pink" if C < 45 else "red"), (80, "orange"), (105, "wood" if C < 45 else "yellow"),
                      (200, "green"), (290, "blue"), (330, "purple"), (361, "pink" if C < 45 else "red")):
        if h < lim:
            return name


def _colour_runs(hb, ab, lo, hi):
    """Recursive binary segmentation of the bin chroma profile ab[lo:hi] -> [(lo, hi), ...] runs."""
    n_min = int(round(LAYER_MIN_H / LAYER_BIN))
    sse = lambda x: float(((x - x.mean(0)) ** 2).sum())
    best, cut = None, None
    for k in range(lo + n_min, hi - n_min + 1):  # the cut leaving the least spread within the two runs
        e = sse(ab[lo:k]) + sse(ab[k:hi])
        if best is None or e < best:
            best, cut = e, k
    if cut is None or np.linalg.norm(np.median(ab[lo:cut], 0) - np.median(ab[cut:hi], 0)) < LAYER_CONTRAST:
        return [(lo, hi)]
    return _colour_runs(hb, ab, lo, cut) + _colour_runs(hb, ab, cut, hi)


def stack_layers(s, pts, hh, px):
    """Layers of a tall cluster, bottom first: [((bottom, top) heights above the table, mask, colour run
    index)], from the colour of its side faces up the height (the oblique D435i sees them) and, within one
    colour, the height of a cube. [] for one layer."""
    top_h = float(np.percentile(hh, 95))
    if top_h <= NOTE_TALL:
        return []
    lab = cv2.cvtColor(s.color[px[:, 1], px[:, 0]].reshape(-1, 1, 3), cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(float)
    edges = np.arange(0.0, top_h + LAYER_BIN, LAYER_BIN)
    hb, ab = [], []
    for b in edges[:-1]:
        m = (hh >= b) & (hh < b + LAYER_BIN)
        if m.sum() >= LAYER_MIN_PTS:
            hb.append(b)
            ab.append(np.median(lab[m, 1:], 0))
    if len(hb) < 2:
        return []
    hb, ab = np.array(hb), np.array(ab)
    runs = _colour_runs(hb, ab, 0, len(hb))
    bounds = [0.0] + [float(hb[k]) for k, _ in runs[1:]] + [top_h]
    top_pts = pts[hh >= top_h - 0.01]
    (long_, short), _ = _footprint(top_pts) if len(top_pts) >= 5 else ((0.0, 0.0), 0.0)
    cube = CUBE_TOP[0] <= short and long_ <= CUBE_TOP[1]
    cuts, run_of = [], []
    for r, (lo, hi) in enumerate(zip(bounds[:-1], bounds[1:])):
        n = max(1, int(round((hi - lo) / CUBE_H))) if cube else 1
        cuts += [lo + (hi - lo) * j / n for j in range(n)]
        run_of += [r] * n
    cuts.append(top_h)
    if len(cuts) <= 2:
        return []
    out = []
    for j, (lo, hi) in enumerate(zip(cuts[:-1], cuts[1:])):
        last = j == len(cuts) - 2
        m = (hh >= lo) & ((hh < hi) if not last else np.ones(len(hh), bool))
        out.append(((lo, hi), m, run_of[j]))
    return out


def _join_columns(columns):
    """Columns of one cluster (each a list of layer objects, bottom first) -> objects. A column's lower layer
    that is really the neighbour standing under it (a cube on a box: the box is a column of its own, found by
    its top face) is replaced by that neighbour, so nothing is listed twice."""
    tops = [c[-1] for c in columns]
    out = []
    for c in columns:
        keep = list(c)
        for k in range(len(c) - 2, -1, -1):  # from the layer under the top downwards
            L = c[k]
            base = next((b for b in tops if b is not c[-1] and abs(b.height - L.height) < FACE_SAME_H
                         and b.rect is not None and _rect_mask(np.array([L.xy]), b.rect, 0.01)[0]), None)
            if base is not None:
                c[k + 1].on = base
                keep = c[k + 1:]
                break
        for o in keep:
            o.layers = len(keep) + (1 if keep[0].on is not None and keep[0].on not in keep else 0)
        out += keep
    return out


def _layer_objects(s, pts, hh, px, size, ang, table, arm_reach, bases, rect=None):
    """One SceneObject per layer of a stack (the top one as _make_object), bottom first; or [the object].
    rect: the top face's rectangle when the column was cut out of a cluster by it (its centre is the top's x, y)."""
    top = _make_object(s, pts, hh, px, size, ang, table, arm_reach, bases)
    top.rect = rect
    if rect is not None:
        top.xy = np.array(rect[0], float)
        top.reach = float(np.hypot(*top.xy))
        top.reachable = _in_reach(top.xy, arm_reach, bases)
    layers = stack_layers(s, pts, hh, px)
    if not layers:
        return [top]
    tp = pts[hh >= top.height - 0.01]  # the top face: a cube's footprint and yaw, for every layer
    tsize, tang = _footprint(tp)
    out = []
    top_run = layers[-1][2]
    for (lo, hi), m, run in layers[:-1]:
        lab = cv2.cvtColor(s.color[px[m, 1], px[m, 0]].reshape(-1, 1, 3), cv2.COLOR_BGR2LAB)[:, 0]
        # the top's colour run: the top face names it (side faces read darker / warmer)
        name = top.color if run == top_run else _side_colour_name(np.median(lab, axis=0))
        own, own_ang = _footprint(pts[m])  # wider than the top (a box under a cube): its own visible outline
        size, yaw = (own, own_ang) if own[1] > tsize[1] + 0.03 else (tsize, tang)  # (side faces smear the long side)
        o = SceneObject(0, top.xy.copy(), float(hi), table + float(hi), size, yaw,
                        name, top.reach, top.reachable,
                        tuple(px[m].mean(0).astype(int)), cv2.convexHull(px[m].astype(np.int32)), bottom=float(lo))
        out.append(o)
    lo = layers[-1][0][0]
    top.bottom, top.size, top.yaw_deg = float(lo), tsize, tang
    top.uv = tuple(px[layers[-1][1]].mean(0).astype(int))
    top.hull = cv2.convexHull(px[layers[-1][1]].astype(np.int32))
    out.append(top)
    for below, above in zip(out[:-1], out[1:]):
        above.on = below
    for o in out:
        o.layers, o.group_uv = len(out), top.uv
    return out


FLAT_H = (-0.004, 0.02)  # m; height band of things lying flat on the table (the table's own depth noise included)
FLAT_COLOUR = 14.0  # Lab a*b* distance from the table's colour: not the table (a shadow keeps the table's chroma)
FLAT_LIGHT = 45.0  # ...or this much lighter than the table (white paper); darker = a shadow, not counted
FLAT_SIZE = (0.06, 0.16)  # m; footprint sides: a plate or a saucer (larger than a tape mark, no table mat)
FLAT_ASPECT = 1.5  # long side at most this times the short one
FLAT_RISE = 0.003  # m; its surface stands at least this far above the table right around it
FLAT_FILL = 0.6  # share of its bounding rectangle a flat thing covers (a plate: 0.79)
FLAT_CLEAR = 0.02  # m; flat-coloured points this close to an object are its shadow rim / mixed pixels


def _flat_objects(s, P, h, uv, table, objects, arm_reach, bases):
    """Plates and mats: table-level regions whose colour is not the table's, away from the objects."""
    low = (h > FLAT_H[0]) & (h < FLAT_H[1])
    if low.sum() < 500:
        return []
    lab = cv2.cvtColor(s.color[uv[low, 1], uv[low, 0]].reshape(-1, 1, 3), cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(float)
    ref = np.median(lab[np.abs(h[low]) < 0.004], axis=0) if (np.abs(h[low]) < 0.004).sum() > 100 else np.median(lab, 0)
    odd = (np.linalg.norm(lab[:, 1:] - ref[1:], axis=1) > FLAT_COLOUR) | (lab[:, 0] - ref[0] > FLAT_LIGHT)
    Pl, hl, uvl = P[low][odd], h[low][odd], uv[low][odd]
    for o in objects:  # not the rim of an object
        if len(Pl):
            keep = np.linalg.norm(Pl[:, :2] - o.xy, axis=1) > max(o.size) / 2 + FLAT_CLEAR
            Pl, hl, uvl = Pl[keep], hl[keep], uvl[keep]
    if len(Pl) < MIN_PTS:
        return []
    flat_xy = np.c_[Pl[:, :2], np.zeros(len(Pl))]
    labels = np.array(o3d.geometry.PointCloud(o3d.utility.Vector3dVector(flat_xy)).cluster_dbscan(eps=0.012, min_points=10))
    out = []
    for k in [k for k in np.unique(labels) if k >= 0]:
        m = labels == k
        if m.sum() < MIN_PTS:
            continue
        (long_, short), ang = _footprint(Pl[m])
        if not (FLAT_SIZE[0] <= short and long_ <= FLAT_SIZE[1] and long_ <= FLAT_ASPECT * short):
            continue
        c0 = Pl[m, :2].mean(0)
        if not _in_reach(c0, arm_reach, bases):
            continue  # out of every arm's reach: of no use as a place target, and the table's far parts are noisy
        ring = (np.linalg.norm(P[:, :2] - c0, axis=1) < long_ / 2 + 0.05) & (np.abs(h) < 0.006)
        ring[low] &= ~odd  # table-coloured points around it
        if ring.sum() < 50 or np.median(hl[m]) - np.median(h[ring]) < FLAT_RISE:
            continue  # level with the table around it: a stain or a mark, not a thing lying there
        hull_xy = cv2.convexHull(Pl[m, :2].astype(np.float32))
        if cv2.contourArea(hull_xy) < FLAT_FILL * long_ * short:
            continue
        (cx, cy), _, _ = cv2.minAreaRect(Pl[m, :2].astype(np.float32))
        xy = np.array([cx, cy], float)
        height = float(max(0.003, np.percentile(hl[m], 80)))
        bgr = np.median(s.color[uvl[m, 1], uvl[m, 0]], axis=0)
        out.append(SceneObject(0, xy, height, table + height, (long_, short), ang, _color_name(bgr), float(np.hypot(*xy)),
                               _in_reach(xy, arm_reach, bases), tuple(uvl[m].mean(0).astype(int)),
                               cv2.convexHull(uvl[m].astype(np.int32)), flat=True))
    return out


FACE_TRY = 0.075  # m; a cluster longer than this may be several things standing together: look at its top faces
FACE_MIN_SIDE = 0.025  # m; a top face is at least this wide...
FACE_MIN_PTS = 30  # ...and has this many points (2 px step)
FACE_GROW = 0.008  # m; a top face's rectangle grown by this holds the object's side faces too
FACE_SAME_H = 0.012  # m; a column's lower layer this close in height to a neighbour's top IS that neighbour


def _rect_mask(xy, rect, grow):
    """Points inside a minimum-area rectangle ((cx, cy), (w, h), angle deg) grown by `grow` on every side."""
    (cx, cy), (w_, h_), ang = rect
    a = np.radians(ang)
    d = xy - np.array([cx, cy])
    u, v = d @ np.array([np.cos(a), np.sin(a)]), d @ np.array([-np.sin(a), np.cos(a)])
    return (np.abs(u) <= w_ / 2 + grow) & (np.abs(v) <= h_ / 2 + grow)


def _colour_groups(xy, ab):
    """Masks of one top face split where its colour changes (different cubes touching): the colours of a lit
    top face are tight groups in Lab a*b*, found as density clusters (any number of them); two colours in one
    place are a pattern on one object and stay together."""
    whole = [np.ones(len(xy), bool)]
    if len(xy) < 2 * FACE_MIN_PTS:
        return whole
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.c_[ab * 0.001, np.zeros(len(ab))]))
    lbl = np.array(pc.cluster_dbscan(eps=0.006, min_points=max(8, len(ab) // 40)))  # 6 a*b* units
    groups = [lbl == k for k in np.unique(lbl) if k >= 0 and (lbl == k).sum() >= FACE_MIN_PTS]
    merged = True
    while merged and len(groups) > 1:
        merged = False
        for a in range(len(groups)):
            for b in range(a + 1, len(groups)):
                same_colour = np.linalg.norm(np.median(ab[groups[a]], 0) - np.median(ab[groups[b]], 0)) < 20
                same_place = np.linalg.norm(np.median(xy[groups[a]], 0) - np.median(xy[groups[b]], 0)) < 0.03
                if same_colour or same_place:
                    groups[a] = groups[a] | groups[b]
                    del groups[b]
                    merged = True
                    break
            if merged:
                break
    return groups if len(groups) > 1 else whole


def _top_faces(pts, hh, colors):
    """The separate top faces of a cluster, highest first: [(mask of the face's points, rectangle)]. The top
    face of the highest thing is found (points within TOP_FACE of the top, split where they are apart or
    change colour), everything in the column under it is set aside, and the same is done with what is left:
    a cube standing against a box, cubes touching each other, a cube on a box."""
    lab = cv2.cvtColor(colors.reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_BGR2LAB).reshape(-1, 3)[:, 1:].astype(float)
    left = np.ones(len(pts), bool)
    faces = []
    for _ in range(8):
        if left.sum() < FACE_MIN_PTS:
            break
        H = float(np.percentile(hh[left], 97))
        if H < OBJ_MIN_H + 0.005:
            break
        idx = np.where(left & (hh >= H - TOP_FACE))[0]
        found = False
        if len(idx) >= FACE_MIN_PTS:
            flat = np.c_[pts[idx, :2], np.zeros(len(idx))]
            lab_k = np.array(o3d.geometry.PointCloud(o3d.utility.Vector3dVector(flat)).cluster_dbscan(eps=0.008, min_points=6))
            for k in [k for k in np.unique(lab_k) if k >= 0]:
                comp = idx[lab_k == k]
                for sub in _colour_groups(pts[comp, :2], lab[comp]):
                    f = comp[sub]
                    if len(f) < FACE_MIN_PTS:
                        continue
                    rect = cv2.minAreaRect(pts[f, :2].astype(np.float32))
                    if min(rect[1]) < FACE_MIN_SIDE:
                        continue
                    mask = np.zeros(len(pts), bool)
                    mask[f] = True
                    faces.append((mask, rect, H))
                    left &= ~_rect_mask(pts[:, :2], rect, FACE_GROW)
                    found = True
        if not found:
            left[idx] = False  # a rim, an edge: nothing stands there
            left &= hh < H - TOP_FACE
    # Two faces of one colour, at one height, next to each other are ONE top face with a gap in its depth (a
    # plain white top gives the stereo camera nothing to match in the middle).
    merged = True
    while merged:
        merged = False
        for i in range(len(faces)):
            for j in range(i + 1, len(faces)):
                (mi, _, Hi), (mj, _, Hj) = faces[i], faces[j]
                if abs(Hi - Hj) > TOP_FACE or np.linalg.norm(np.median(lab[mi], 0) - np.median(lab[mj], 0)) > FACE_SAME_COLOUR:
                    continue
                gap = np.min(np.linalg.norm(pts[mi][:, None, :2][::3] - pts[mj][None, ::3, :2], axis=2))
                if gap > FACE_GAP:
                    continue
                m = mi | mj
                faces[i] = (m, cv2.minAreaRect(pts[m, :2].astype(np.float32)), max(Hi, Hj))
                del faces[j]
                merged = True
                break
            if merged:
                break
    return faces


FACE_SIDES = (0.03, 0.13)  # m; a box-like top face: its sides in this range...
FACE_ASPECT = 2.3  # ...not longer than this times its width...
FACE_FILLED = 0.7  # ...at least this share of its rectangle's 1 cm cells holding a point (a rim or a ring: less)...
FACE_MIN_TOP = 0.03  # ...and at least this far above the table
FACE_COVER = 0.7  # the columns under the box-like faces hold at least this share of the cluster's points (the rest:
#                    mixed pixels around and between them; two touching cubes on the rig: 0.78)
FACE_SAME_COLOUR = 12.0  # Lab a*b* distance below which two faces have one colour
FACE_GAP = 0.025  # m; ...and this close together they are one face


def _boxes_standing_together(pts, hh, faces) -> bool:
    """Are these top faces (of _top_faces) 2-4 boxes / cubes that together explain the whole cluster?"""
    if not 2 <= len(faces) <= 4:
        return False
    covered = np.zeros(len(pts), bool)
    for mask, rect, H in faces:
        (cx, cy), (w_, h_), ang = rect
        long_, short = max(w_, h_), min(w_, h_)
        if not (FACE_SIDES[0] <= short and long_ <= FACE_SIDES[1] and long_ <= FACE_ASPECT * short and H >= FACE_MIN_TOP):
            return False
        a = np.radians(ang)
        d = pts[mask, :2] - np.array([cx, cy])
        u, v = d @ np.array([np.cos(a), np.sin(a)]), d @ np.array([-np.sin(a), np.cos(a)])
        nu, nv = max(1, int(round(w_ / 0.01))), max(1, int(round(h_ / 0.01)))
        cells = set(zip(np.clip(((u / w_ + 0.5) * nu).astype(int), 0, nu - 1).tolist(),
                        np.clip(((v / h_ + 0.5) * nv).astype(int), 0, nv - 1).tolist()))
        if len(cells) < FACE_FILLED * nu * nv:
            return False
        covered |= _rect_mask(pts[:, :2], rect, FACE_GROW) & (hh <= H + 0.005)
    return covered.mean() >= FACE_COVER


def _in_reach(xy, arm_reach, bases):
    """Within an arm's reach ring AND in front of that arm's base line (pick3d/guard.py: nothing behind the
    bases is offered; the frames of the bases are parallel)."""
    from pick3d import guard
    return any(arm_reach[0] < np.hypot(xy[0] - b[0], xy[1] - b[1]) < arm_reach[1] and guard.in_front(xy, b)
               for b in bases)


def _make_object(s, pts, hh, px, size, ang, table, arm_reach, bases=((0.0, 0.0),)):
    height = float(np.percentile(hh, 95))
    # the centre of the WHOLE top face: every point within TOP_FACE of the top. (The highest 30 % of the points
    # are one side of a level face whenever the fitted table plane is a touch tilted: in the MuJoCo twin, with
    # exact depth, that put a 9.6 cm box 28 mm and 4.8 cm cubes 7-9 mm off; the whole face: 3 mm median.)
    top = hh >= height - TOP_FACE
    xy = pts[top, :2].mean(0)
    tp = px[hh >= np.percentile(hh, 75)]  # top face: evenly lit, no table / shadow pixels
    bgr = np.median(s.color[tp[:, 1], tp[:, 0]], axis=0)
    r = float(np.hypot(*xy))
    hull = cv2.convexHull(px.astype(np.int32))
    return SceneObject(0, xy, height, table + height, size, ang, _color_name(bgr), r,
                       _in_reach(xy, arm_reach, bases), tuple(px.mean(0).astype(int)), hull)


SMALL_BAND = (0.005, 0.03)  # m; height band of small parts (a 20 x 20 x 10 mm nut) below OBJ_MIN_H's objects
SMALL_SIDE = (0.015, 0.04)  # m; their footprint's long side
SMALL_SHORT = 0.012  # m; ...and short side
SMALL_ASPECT = 1.6  # long / short at most (the rig's photos: table-edge and noise slivers are 2-3 x longer)
SMALL_MIN_PTS = 20  # points (2 px step)
SMALL_MIN_TOP = 0.007  # m; their top (95th percentile) at least this far above the table
SMALL_CONTRAST = 12.0  # Lab distance from the table around them (the table's depth noise has the table's colour)
SMALL_EDGE_PX = 25  # px; a small cluster this close (in the image) to a bigger object's outline is its edge
SMALL_CLEAR = 0.015  # m; points this close to a bigger object belong to it (its edge, its shadow)


def _small_parts(s, P, h, uv, keep, table, objects, big_pts, arm_reach, bases):
    """Small parts lying on the table that the main pass (h > OBJ_MIN_H, >= MIN_PTS) does not see: low,
    small clusters that differ in colour from the table around them. keep: points outside the grippers."""
    sel = keep & (h > SMALL_BAND[0]) & (h < SMALL_BAND[1])
    if sel.sum() < SMALL_MIN_PTS:
        return []
    if len(big_pts):
        from scipy.spatial import cKDTree
        d, _ = cKDTree(big_pts[:, :2]).query(P[sel, :2], distance_upper_bound=SMALL_CLEAR)
        idx = np.where(sel)[0][~np.isfinite(d)]
    else:
        idx = np.where(sel)[0]
    if len(idx) < SMALL_MIN_PTS:
        return []
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P[idx]))
    lab = np.array(pc.cluster_dbscan(eps=0.006, min_points=6))
    # the bigger objects' outlines in the image, grown: mixed-depth pixels along an occlusion edge (behind a tall
    # object, as the oblique D435i sees it) come out as low small clusters touching that outline
    near_big = np.zeros(s.color.shape[:2], np.uint8)
    for b in objects:
        if b.hull is not None and len(b.hull) >= 3:
            cv2.fillPoly(near_big, [np.asarray(b.hull, np.int32).reshape(-1, 1, 2)], 1)
    near_big = cv2.dilate(near_big, np.ones((SMALL_EDGE_PX, SMALL_EDGE_PX), np.uint8))
    out = []
    for k in [k for k in np.unique(lab) if k >= 0]:
        m = idx[lab == k]
        if len(m) < SMALL_MIN_PTS or np.percentile(h[m], 95) < SMALL_MIN_TOP:
            continue
        size, ang = _footprint(P[m])
        if not SMALL_SIDE[0] <= size[0] <= SMALL_SIDE[1] or size[1] < SMALL_SHORT or size[0] > SMALL_ASPECT * size[1]:
            continue
        if near_big[uv[m, 1], uv[m, 0]].any():
            continue
        o = _make_object(s, P[m], h[m], uv[m], size, ang, table, arm_reach, bases)
        if not o.reachable or _contrast(s, o) < SMALL_CONTRAST:  # (out of reach: near the bases, the table's edges)
            continue
        o.small = True
        out.append(o)
    return out


def _contrast(s, o) -> float:
    """Lab distance between an object's pixels and the table ring around them."""
    if o.hull is None or len(o.hull) < 3:
        return 0.0
    m = np.zeros(s.color.shape[:2], np.uint8)
    cv2.fillPoly(m, [np.asarray(o.hull, np.int32).reshape(-1, 1, 2)], 1)
    ring = cv2.dilate(m, np.ones((21, 21), np.uint8)) - cv2.dilate(m, np.ones((7, 7), np.uint8))
    if m.sum() < 5 or ring.sum() < 20:
        return 0.0
    lab = cv2.cvtColor(s.color, cv2.COLOR_BGR2LAB).astype(np.float32)
    return float(np.linalg.norm(lab[m > 0].mean(0) - lab[ring > 0].mean(0)))


BUMP_MAX_H = 0.05  # m; only objects lower than this can be dropped as depth bumps
BUMP_CONTRAST = 8.0  # LAB distance from the table around it below which a low object is a depth bump (measured
# on the rig 2026-12-09: bumps 0.3-4.4, real objects 34-90, the robot's base parts 13 and more; a black object on
# the black table could read low too - it would be missed)


def _depth_bump(s: Snapshot, o) -> bool:
    """A low object that looks exactly like the table around it (see BUMP_*)."""
    if o.height >= BUMP_MAX_H or o.hull is None or len(o.hull) < 3:
        return False
    m = np.zeros(s.color.shape[:2], np.uint8)
    cv2.fillPoly(m, [np.asarray(o.hull, np.int32).reshape(-1, 1, 2)], 1)
    ring = cv2.dilate(m, np.ones((25, 25), np.uint8)) - cv2.dilate(m, np.ones((9, 9), np.uint8))
    if m.sum() < 20 or ring.sum() < 20:
        return False
    lab = cv2.cvtColor(s.color, cv2.COLOR_BGR2LAB).astype(np.float32)
    return float(np.linalg.norm(lab[m > 0].mean(0) - lab[ring > 0].mean(0))) < BUMP_CONTRAST


def parse(s: Snapshot, arm_reach=REACH, only_reachable=True, max_h=None, bases=None, extra_tips=(), small=False):
    """-> (objects, place cells, table z). Deterministic (RANSAC seeded): same snapshot, same ids.
    Two arms: `bases` = the xy of every arm base in this frame (reachable / cells: within arm_reach of
    any of them; `reach` stays the distance from this frame's base), `extra_tips` = the other arms'
    fingertip poses (4x4, this frame), masked like s.T_base_tip. small: also small parts (_small_parts: ~1.5-4 cm,
    7-30 mm tall, e.g. a 20 x 20 x 10 mm nut) - off by default (they add ids to every scene with low things)."""
    bases = [(0.0, 0.0)] if bases is None else [tuple(b) for b in bases]
    o3d.utility.random.seed(0)
    P, h, uv, table = _base_points(s)
    # Objects rest on the table; arm parts hang above it. Cluster the band up to STACK_MAX_H, keep
    # clusters whose bottom touches the table; a cluster that reaches the band's top continues upwards
    # (an arm, a gripper hanging over an object) and is cut back to OBJ_MAX_H, while one ending below
    # it (a stack) is kept whole; then cut at the first height gap (fingertips just above an object).
    max_h = STACK_MAX_H if max_h is None else max_h
    keep = np.min([np.hypot(P[:, 0] - b[0], P[:, 1] - b[1]) for b in bases], 0) < 0.75
    for tip in ([s.T_base_tip] if s.T_base_tip is not None else []) + list(extra_tips):
        # the grippers: a cylinder about the tool axis from just below the tips up
        a = -tip[:3, 2]  # tool z points down at the table; a points up the gripper
        d = P - tip[:3, 3]
        along = d @ a
        radial = np.linalg.norm(d - along[:, None] * a, axis=1)
        keep &= ~((along > -GRIPPER_BELOW) & (radial < GRIPPER_RADIUS))
    sel = keep & (h > OBJ_MIN_H) & (h < max_h)
    Po, ho, uvo = P[sel], h[sel], uv[sel]
    objects = []
    if len(Po):
        pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(Po))
        labels = np.array(pc.cluster_dbscan(eps=0.010, min_points=12))
        for k in [k for k in np.unique(labels) if k >= 0]:
            m = labels == k
            if m.sum() < MIN_PTS:
                continue
            if np.percentile(ho[m], 3) > REST_H:  # does not reach down to the table: hanging (gripper, arm)
                continue
            if max_h > OBJ_MAX_H and np.percentile(ho[m], 99.5) > max_h - STACK_TOP_MARGIN:
                m = m & (ho < OBJ_MAX_H)  # continues above the band: keep the low part, as a 12 cm band would
            m = m & (ho <= _below_first_gap(ho[m]))
            if m.sum() < MIN_PTS:
                continue
            pts, hh, px = Po[m], ho[m], uvo[m]
            # Objects standing close together merge (the oblique view's side faces and edge pixels bridge
            # a 1-2 cm gap): a cluster too big for one object is split at its separate top faces.
            long_side = _footprint(pts)[0][0]
            faces = _top_faces(pts, hh, s.color[px[:, 1], px[:, 0]]) if FACE_TRY < long_side <= SPLIT_MAX_SIZE else []
            if not _boxes_standing_together(pts, hh, faces):
                faces = []  # one thing, or nothing this simple (a bowl, a cable, an arm): as before
            if len(faces) >= 2:  # several boxes / cubes standing together: one column per top face
                centres = np.array([f[1][0] for f in faces])
                owner = np.argmin(np.linalg.norm(pts[:, None, :2] - centres[None], axis=2), axis=1)
                found = []
                for k, (_, rect, H) in enumerate(faces):
                    part = _rect_mask(pts[:, :2], rect, FACE_GROW) & (owner == k) & (hh <= H + 0.005)
                    size = (max(rect[1]), min(rect[1]))
                    if part.sum() < MIN_PTS // 2 or size[0] > OBJ_MAX_SIZE or size[1] < MIN_SIDE:
                        continue
                    found.append(_layer_objects(s, pts[part], hh[part], px[part], size, float(rect[2]), table,
                                                arm_reach, bases, rect=rect))
                objects += _join_columns(found)
                continue
            if long_side <= OBJ_MAX_SIZE:
                parts = [np.ones(len(pts), bool)]
            elif long_side <= SPLIT_MAX_SIZE and np.percentile(hh, 95) <= OBJ_MAX_H:
                parts = _split_by_tops(pts, hh, s.color[px[:, 1], px[:, 0]])
            else:
                parts = []
            for part in parts:
                if part.sum() < MIN_PTS:
                    continue
                size, ang = _footprint(pts[part])
                if size[0] > OBJ_MAX_SIZE or size[1] < MIN_SIDE:
                    continue
                objects += _layer_objects(s, pts[part], hh[part], px[part], size, ang, table, arm_reach, bases)
    # Fragments: a small cluster hugging a bigger object (its far edge, a shadow, a flying-pixel rim
    # seen apart by the oblique D435i) is not an object - the model would plan to "clear" it first.
    big = [o for o in objects if o.size[0] >= FRAG_SIZE]
    def hugs(o):
        return o.size[0] < FRAG_SIZE and any(
            np.linalg.norm(o.xy - b.xy) - (b.size[0] + o.size[0]) / 2 < FRAG_GAP for b in big if b is not o)
    objects = [o for o in objects if o.on is not None or o.layers > 1 or not hugs(o)]
    # Depth bumps: a low "object" with the table's own colour is the D435i's depth noise (the far side of
    # the table bulges 2-4 cm here and there), not a thing: the survey went to look at them and found nothing.
    # (only within reach: what is out of reach is never planned with or surveyed, and the ids stay put)
    objects = [o for o in objects if o.on is not None or o.layers > 1 or not o.reachable or not _depth_bump(s, o)]
    small = _small_parts(s, P, h, uv, keep, table, objects, Po[ho < OBJ_MAX_H] if len(Po) else np.zeros((0, 3)),
                         arm_reach, bases) if small else []
    objects += small
    objects += _flat_objects(s, P, h, uv, table, objects, arm_reach, bases)
    objects = [o for o in objects if o.reachable] if only_reachable else objects
    # left to right in the image; a stack's layers bottom first, one after another
    # (flat things - plates, mats - are numbered after everything else)
    objects.sort(key=lambda o: (o.flat, *(o.group_uv or o.uv), o.bottom))
    for i, o in enumerate(objects):
        o.id = i + 1

    # Free table cells inside the reach annulus, seen by the camera and clear of objects.
    tab = np.abs(h) < 0.004
    Pt = P[tab]
    cells = []
    if len(Pt):
        low = ho < OBJ_MAX_H  # cells: what is near the table blocks them, not arm parts hanging higher
        obj_pts = Po[low, :2] if len(Po) else np.zeros((0, 2))
        for o in small:  # (their points are below the main band)
            obj_pts = np.vstack([obj_pts, o.xy[None, :] + np.array([[dx, dy] for dx in (-0.01, 0, 0.01)
                                                                    for dy in (-0.01, 0, 0.01)])])
        gx = np.arange(np.floor(Pt[:, 0].min() / CELL) * CELL, Pt[:, 0].max(), CELL)
        gy = np.arange(np.floor(Pt[:, 1].min() / CELL) * CELL, Pt[:, 1].max(), CELL)
        Tinv = np.linalg.inv(s.T_base_high)
        for x in gx:
            for y in gy:
                c = np.array([x, y])
                if not _in_reach((x, y), arm_reach, bases):
                    continue
                near = np.linalg.norm(Pt[:, :2] - c, axis=1) < CELL / 2
                if near.sum() < 30:  # not (fully) seen
                    continue
                # Not a cell hanging over the table's edge: where a quarter of its disc has (nearly) no table
                # points, the camera's ray to that spot either stops short (an object, a stereo shadow: fine) or
                # runs on past table level - then there is no table there.
                d = Pt[near, :2] - c
                over = False
                for sx in (1.0, -1.0):
                    for sy in (1.0, -1.0):
                        if (((d[:, 0] >= 0) == (sx > 0)) & ((d[:, 1] >= 0) == (sy > 0))).sum() >= CELL_QUADRANT:
                            continue
                        q = Tinv @ np.array([x + sx * CELL / 4, y + sy * CELL / 4, table, 1.0])
                        u_, v_ = int(round(s.K[0, 0] * q[0] / q[2] + s.K[0, 2])), int(round(s.K[1, 1] * q[1] / q[2] + s.K[1, 2]))
                        if not (2 <= u_ < s.z.shape[1] - 2 and 2 <= v_ < s.z.shape[0] - 2):
                            over = True  # outside the image: not seen, not offered
                            continue
                        seen = s.z[v_ - 2:v_ + 3, u_ - 2:u_ + 3]
                        if (seen > 0).sum() >= 5 and np.median(seen[seen > 0]) > q[2] + CELL_BELOW:
                            over = True
                if over:
                    continue
                if len(obj_pts) and np.min(np.linalg.norm(obj_pts - c, axis=1)) < CELL_CLEAR:
                    continue
                if any(np.linalg.norm(o.xy - c) < max(o.size) / 2 + 0.02 for o in objects if o.flat):
                    continue  # on a plate / mat: that is a place target of its own (by its object id)
                q = Tinv @ np.array([x, y, table, 1.0])
                uvc = (int(s.K[0, 0] * q[0] / q[2] + s.K[0, 2]), int(s.K[1, 1] * q[1] / q[2] + s.K[1, 2]))
                if 0 <= uvc[0] < s.z.shape[1] and 0 <= uvc[1] < s.z.shape[0]:
                    cells.append(PlaceCell("", c, table, uvc))
    cells.sort(key=lambda c: (c.uv[1] // 60, c.uv[0]))  # rows top to bottom, then left to right
    for i, c in enumerate(cells):
        c.id = f"T{i + 1}"
    return objects, cells, table


def annotate(s: Snapshot, objects: List[SceneObject], cells: List[PlaceCell]):
    """The image sent to the model: numbered objects (green = reachable, red = not), place cells."""
    img = s.color.copy()
    for c in cells:
        cv2.circle(img, c.uv, 7, (255, 200, 0), 2)
        cv2.putText(img, c.id, (c.uv[0] + 9, c.uv[1] + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4)
        cv2.putText(img, c.id, (c.uv[0] + 9, c.uv[1] + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 200, 0), 1)
    for o in objects:
        col = (0, 220, 0) if o.reachable else (0, 0, 255)
        cv2.polylines(img, [o.hull], True, col, 2)
        cv2.putText(img, str(o.id), (o.uv[0] - 10, o.uv[1] + 10), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 6)
        cv2.putText(img, str(o.id), (o.uv[0] - 10, o.uv[1] + 10), cv2.FONT_HERSHEY_SIMPLEX, 1.1, col, 2)
    return img


NOTE_BASE_R = 0.15  # m; closer to the arm base than this: the robot's own base / parked gripper
NOTE_WIDE = 0.13  # m; footprint short side (reads 2-5 cm large) beyond this: wider than the 145 mm jaw
NOTE_TALL = 0.085  # m; taller than a 5-6 cm cube: a tall object or a stack


def depth_notes(o) -> List[str]:
    """What the depth geometry says about an object beyond its numbers (for the planning prompt)."""
    notes = []
    if o.reach < NOTE_BASE_R:
        notes.append("at the arm base: probably part of the robot, not an object")
    if o.size[1] > NOTE_WIDE:
        notes.append("wider than the 14.5 cm open jaw: probably too big to grasp")
    if o.own_height > NOTE_TALL:
        notes.append("taller than a 5-6 cm cube: a tall object or a stack")
    if o.flat:
        notes.append("flat on the table (a plate or mat): too low to grasp; objects can be put ON it")
    if o.layers > 1:
        notes.append(f"one layer of a stack of {o.layers} (layers estimated from the side colours and the cube "
                     "height)")
    return notes


def describe(objects, cells, notes=False):
    """Plain-text scene table for the prompt. `notes`: add depth_notes() per object."""
    lines = ["Objects (id: colour, footprint long x short, height, distance from the arm base, reachable"
             + ("; depth notes" if notes else "") + "):"]
    for o in objects:
        extra = "; ".join(depth_notes(o)) if notes else ""
        lines.append(f"  {o.id}: {o.color}, {o.size[0] * 100:.1f} x {o.size[1] * 100:.1f} cm, "
                     f"{o.height * 100:.1f} cm tall, {o.reach:.2f} m, {'yes' if o.reachable else 'NO'}"
                     + (f"; {extra}" if extra else ""))
    lines.append("Free table cells for placing (id: x, y in the arm base frame, m): "
                 + ", ".join(f"{c.id} ({c.xy[0]:.2f}, {c.xy[1]:.2f})" for c in cells))
    return "\n".join(lines)


def height_image(s: Snapshot, objects: List[SceneObject], max_h=0.12):
    """Height above the table per pixel, colour-mapped (dark blue = table, red = max_h or higher), with
    the object ids: the depth channel as a second image for a vision-language model."""
    P, h, uv, _ = _base_points(s, step=1)
    hm = np.zeros(s.z.shape, np.float32)
    hm[uv[:, 1], uv[:, 0]] = np.clip(h, 0, max_h)
    img = cv2.applyColorMap((hm / max_h * 255).astype(np.uint8), cv2.COLORMAP_JET)
    img[s.z == 0] = 0  # no depth
    for o in objects:
        cv2.putText(img, str(o.id), (o.uv[0] - 10, o.uv[1] + 10), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 6)
        cv2.putText(img, str(o.id), (o.uv[0] - 10, o.uv[1] + 10), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2)
    cv2.putText(img, f"height above table: dark blue 0 cm -> red {max_h * 100:.0f} cm or more; black = no depth",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    return img
