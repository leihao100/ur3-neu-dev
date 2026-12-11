"""Putting a square nut (or any small square part) into a square pocket of a block (pick.py --insert).

The pocket: the hole in the block's top surface, seen by the wrist camera from straight above. The top surface
points (within TOP_BAND of its height) are rasterised; the empty region enclosed by them near the expected spot
is the pocket's mouth. Its four edges are then fitted from the surface points that border it (the median of
their position across each edge), which gives the centre and the yaw to a fraction of the 2 mm voxels.

Why the place can be this accurate without a force sensor (UR3 CB3): the nut and the pocket are both measured
by the same wrist camera looking straight down at the same wrist yaw, so its position error is in both readings
and cancels - except along the jaw's closing axis, where closing the jaw centres the nut on the pinch point; there
the camera's error learned from the grasps (fine_grasp.camera_error) is taken off. The nut is released
RELEASE_ABOVE over the mouth, squared with the pocket, and the chamfer guides it in. A wrist look afterwards
tells whether it went in (its top INSERTED_TOL of where an inserted nut's top is).
"""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

GRID = 0.001  # m; raster of the top surface
TOP_BAND = 0.0025  # m; points this close to the top surface's height are on it
SEARCH = 0.03  # m; the pocket's centre is looked for this far from the expected spot
POCKET_SIZE = (0.012, 0.05)  # m; sides of a pocket mouth that count
EDGE_BAND = 0.003  # m; surface points this close outside a mouth edge are that edge's points
EDGE_MIN = 6  # points per edge to fit it
SQUARE_ASPECT = 1.25  # a square pocket: its sides within this ratio
RELEASE_ABOVE = 0.003  # m; the nut's bottom above the block's top at the release (the chamfer catches it)
INSERTED_TOL = 0.0025  # m; the nut's top this close to its inserted height: in
SMALL_H = 0.02  # m; an object lower than this is a small part: scanned and grasped as such (pick.py)
SMALL_CLEARANCE = 0.004  # m; small part: fingertips this far above the table (they hold its lower part)


def pocket(P: np.ndarray, top_z: float, near_xy, expect: Optional[float] = None) -> Optional[dict]:
    """The pocket in a block's top surface at height top_z (base frame), near near_xy.

    P: the block's points (N x 3, base frame). expect: the pocket's width if known (a mouth much larger or
    smaller is not it). -> {"xy", "yaw" (rad, of one side; a square: modulo 90 deg), "size" (2,), "edges"
    (points per edge), "floor" (the pocket floor's height or None)} or None."""
    near_xy = np.asarray(near_xy, float)[:2]
    top = P[np.abs(P[:, 2] - top_z) < TOP_BAND]
    if len(top) < 50:
        return None
    lo = top[:, :2].min(0) - 2 * GRID
    ij = np.floor((top[:, :2] - lo) / GRID).astype(int)
    shape = ij.max(0) + 3
    occ = np.zeros((shape[1], shape[0]), np.uint8)  # rows: y, cols: x
    occ[ij[:, 1], ij[:, 0]] = 1
    # the voxelised scan leaves 1-2 mm gaps between points: close them (a pocket is much wider)
    occ = cv2.morphologyEx(occ, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab, stats, cent = cv2.connectedComponentsWithStats((1 - occ).astype(np.uint8), connectivity=4)
    best = None
    for k in range(1, n):
        x, y, w, h, area = stats[k]
        if x == 0 or y == 0 or x + w >= shape[0] or y + h >= shape[1]:
            continue  # touches the raster's border: outside the block, not enclosed
        c = lo + (cent[k] + 0.5) * GRID
        if np.linalg.norm(c - near_xy) > SEARCH:
            continue
        side = np.sqrt(area) * GRID
        if not POCKET_SIZE[0] <= side <= POCKET_SIZE[1]:
            continue
        if expect is not None and abs(side - expect) > 0.4 * expect:
            continue
        if best is None or area > best[1]:
            best = (k, area)
    if best is None:
        return None
    hole = np.argwhere(lab == best[0])[:, ::-1]  # (x, y) cells
    rect = cv2.minAreaRect((hole * GRID + lo + 0.5 * GRID).astype(np.float32))
    (cx, cy), (w, h), ang = rect
    yaw = np.radians(ang)
    centre = np.array([cx, cy], float)
    half = np.array([w, h], float) / 2
    # the four edges from the surface points just outside them
    u = np.array([np.cos(yaw), np.sin(yaw)])
    v = np.array([-u[1], u[0]])
    Q = top[:, :2] - centre
    a, b = Q @ u, Q @ v
    edges, counts = {}, []
    for name, along, across, hw, hl in (("+u", a, b, half[0], half[1]), ("-u", -a, b, half[0], half[1]),
                                        ("+v", b, a, half[1], half[0]), ("-v", -b, a, half[1], half[0])):
        m = (along > hw - 0.5 * EDGE_BAND) & (along < hw + EDGE_BAND) & (np.abs(across) < hl - 0.002)
        counts.append(int(m.sum()))
        if m.sum() < EDGE_MIN:
            return None
        edges[name] = float(np.percentile(along[m], 10))  # the edge: the innermost surface points of the band
    du = (edges["+u"] - edges["-u"]) / 2
    dv = (edges["+v"] - edges["-v"]) / 2
    centre = centre + du * u + dv * v
    size = np.array([edges["+u"] + edges["-u"], edges["+v"] + edges["-v"]])
    if max(size) > SQUARE_ASPECT * min(size):
        return None
    inside = P[(np.abs((P[:, :2] - centre) @ u) < size[0] / 2 - 0.002)
               & (np.abs((P[:, :2] - centre) @ v) < size[1] / 2 - 0.002) & (P[:, 2] < top_z - TOP_BAND)]
    floor = float(np.percentile(inside[:, 2], 50)) if len(inside) >= 10 else None
    return {"xy": centre, "yaw": float(np.arctan2(u[1], u[0])), "size": size, "edges": counts, "floor": floor}


def squared(R_grasp: np.ndarray, yaw: float) -> np.ndarray:
    """The gripper orientation (tool z down) whose closing frame is turned to the pocket's yaw, of the four
    (a square), the one nearest to R_grasp."""
    best, err = None, None
    for q in range(4):
        a = yaw + q * np.pi / 2
        R = np.array([[np.cos(a), np.sin(a), 0.0], [np.sin(a), -np.cos(a), 0.0], [0.0, 0.0, -1.0]])
        e = np.linalg.norm(cv2.Rodrigues(R_grasp.T @ R)[0])
        if err is None or e < err:
            best, err = R, e
    return best


def inserted_check(P: np.ndarray, pk: dict, top_z: float, part_h: float, depth: Optional[float]) -> dict:
    """After the release: the part's top inside the pocket's mouth against where it is when inserted.
    P: a wrist scan (base frame). -> {"ok", "top" (m above the block's top), "expected", "why"}."""
    u = np.array([np.cos(pk["yaw"]), np.sin(pk["yaw"])])
    v = np.array([-u[1], u[0]])
    Q = P[:, :2] - pk["xy"]
    m = (np.abs(Q @ u) < pk["size"][0] / 2 - 0.003) & (np.abs(Q @ v) < pk["size"][1] / 2 - 0.003)
    m &= P[:, 2] > top_z - 0.03
    if m.sum() < 10:
        return {"ok": False, "why": "nothing seen in the pocket's mouth"}
    h = float(np.percentile(P[m, 2], 90) - top_z)
    d = depth if depth is not None else part_h
    expected = part_h - d
    ok = abs(h - expected) <= INSERTED_TOL
    why = "" if ok else ("it sits on the block (not in the pocket)" if h > part_h - INSERTED_TOL
                         else "it is in the pocket only in part (tilted, or caught on the chamfer)"
                         if h > expected else "lower than expected (not there?)")
    return {"ok": bool(ok), "top": h, "expected": expected, "why": why}


# ---- what the insertions themselves teach: the place error in the gripper frame (closing axis, across it)

LEARN_GAIN = 0.8  # of a measured miss, this much goes into the offset
LEARN_MAX = 0.012  # m; the offset is kept within this (larger: not a small calibration error)
NUT_ABOVE = 0.004  # m; points this far above the block's top near the pocket are the part (not inserted)


def offset_file(arm):
    import os
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), f"insert_{arm}.json")


def load_offset(arm) -> np.ndarray:
    import json
    import os
    p = offset_file(arm)
    if not os.path.exists(p):
        return np.zeros(2)
    with open(p) as f:
        return np.array(json.load(f).get("offset_tcp", [0.0, 0.0]), float)


def learn(arm, d_tcp, inserted: bool) -> np.ndarray:
    """A measured place error d_tcp (part minus pocket, gripper x-y frame of the place) -> the new offset
    (saved). An inserted part teaches only what its clearance lets it be off by: half the gain."""
    import json
    import os
    import time
    old = load_offset(arm)
    g = LEARN_GAIN * (0.5 if inserted else 1.0)
    new = np.clip(old - g * np.asarray(d_tcp, float), -LEARN_MAX, LEARN_MAX)
    p = offset_file(arm)
    hist = []
    if os.path.exists(p):
        with open(p) as f:
            hist = json.load(f).get("history", [])
    hist = (hist + [{"time": time.strftime("%Y-%m-%d %H:%M:%S"), "d_tcp": [float(v) for v in d_tcp],
                     "inserted": bool(inserted), "offset_tcp": new.tolist()}])[-30:]
    d = _read(arm)
    d.update(offset_tcp=new.tolist(), history=hist)
    _write(arm, d)
    return new


def part_above(P: np.ndarray, pk: dict, top_z: float, reach=0.04) -> Optional[np.ndarray]:
    """The part where it stands out of the block (not inserted, or tilted in the mouth): the x-y centre of its
    highest points near the pocket, or None (nothing stands out: in, or gone)."""
    Q = P[(np.linalg.norm(P[:, :2] - pk["xy"], axis=1) < reach) & (P[:, 2] > top_z + NUT_ABOVE)]
    if len(Q) < 15:
        return None
    hi = Q[Q[:, 2] > np.percentile(Q[:, 2], 90) - 0.003]
    return np.median(hi[:, :2], axis=0)


REUSE_MOVE = 0.004  # m; the block's top face this close to where it was when its pocket was last seen: same pocket


def _read(arm) -> dict:
    import json
    import os
    p = offset_file(arm)
    if not os.path.exists(p):
        return {}
    with open(p) as f:
        return json.load(f)


def _write(arm, d: dict) -> None:
    import json
    with open(offset_file(arm), "w") as f:
        json.dump(d, f, indent=1)


def remember_pocket(arm, pk: dict, block_xy, top_z: float) -> None:
    """The pocket as last seen, with where its block's top face was (a part left in the mouth hides it)."""
    import time
    d = _read(arm)
    d["last_pocket"] = {"xy": [float(v) for v in pk["xy"]], "yaw": float(pk["yaw"]), "size": [float(v) for v in pk["size"]],
                        "floor": pk["floor"], "block_xy": [float(v) for v in block_xy], "top_z": float(top_z),
                        "time": time.time()}
    _write(arm, d)


def recall_pocket(arm, block_xy, top_z: float, max_age_s=6 * 3600) -> Optional[dict]:
    """The remembered pocket if its block has not moved since (top-face centre within REUSE_MOVE, same height)."""
    import time
    lp = _read(arm).get("last_pocket")
    if not lp or time.time() - lp["time"] > max_age_s:
        return None
    if np.linalg.norm(np.asarray(block_xy, float) - lp["block_xy"]) > REUSE_MOVE or abs(top_z - lp["top_z"]) > 0.003:
        return None
    return {"xy": np.array(lp["xy"]), "yaw": lp["yaw"], "size": np.array(lp["size"]), "floor": lp["floor"],
            "edges": "remembered"}


def block_top(P: np.ndarray) -> Optional[tuple]:
    """The block's own top surface from its points (a part standing on it does not count): the most populated
    1 mm height level -> (its height, the centre of its outline x, y) or None."""
    z = P[:, 2]
    if len(z) < 50:
        return None
    bins = np.arange(z.min(), z.max() + 0.002, 0.001)
    if len(bins) < 2:
        return None
    hist, edges = np.histogram(z, bins=bins)
    k = int(np.argmax(np.convolve(hist, [1, 1, 1], mode="same")))
    level = 0.5 * (edges[k] + edges[k + 1])
    S = P[np.abs(z - level) < TOP_BAND]
    top = float(np.median(S[:, 2]))
    (cx, cy), _, _ = cv2.minAreaRect(S[:, :2].astype(np.float32))
    return top, np.array([cx, cy], float)
