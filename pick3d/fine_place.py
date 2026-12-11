"""Look before the release: the held object against the object it is put on, in one top-camera photo.

The open-loop place trusts three things - the wrist camera's hand-eye, where the object sits in the jaw,
and the arm - and ends 9-12 mm off (runs of 2026-11-16). Here the gripper stops FINE_HOVER above the
target and the top camera (colour + depth) sees both boxes at once. They are squared up to each other,
so they show the camera the same side face; where that face is (plane, and its extent sideways) gives the
x-y offset between the two boxes, and the calibration error is the same for both and drops out. (The photo
is first moved onto the wrist's frame at the target, align(), so the faces are where they are looked for.) The
gripper then moves by that offset and comes straight down.

Of the held object only the part below the fingertips is looked at, where no finger covers its side. A
box: with two faces in view each gives the centre along its own normal; with one, its sideways extent gives
the other direction. An upright cylinder (found round by the wrist scan): the circle of its radius through
the side points. Either shape is the other's fallback (centre_of): a cylinder the wrist scan read as a
square box shows no side face, and is then fitted as a circle. When too few points lie on a side there is
no measurement and the place is the usual open-loop one.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

FINE_HOVER = 0.015  # m above the release pose where the photo is taken
FINE_TOL = 0.002  # m; an offset below this is left alone
FINE_MAX = 0.025  # m; a measured offset beyond this is not believed (no correction)
FINE_ROUNDS = 2  # photos at most (each: move by the offset, look again)
FINE_GAIN = 1.0
FINE_CONSISTENT, FINE_CONSISTENT_MIN = 0.5, 0.004  # moved by the first reading, a second one above
#   max(this x the first, this) means the readings do not follow the gripper: back to the planned spot
ROI = 0.10  # m around the target: the points looked at
BAND_MARGIN = 0.004  # m off the top and bottom edge of a face
BAND_MAX = 0.035  # m; at most this much of a face's height, from its top down (target) / bottom up (held)
SLAB_WIDE, SLAB = 0.018, 0.004  # m; face points: first this far from the expected plane, then from the found one
SIDE_EXTRA = 0.018  # m beyond the expected half width still looked at along the face
MIN_FACING = 0.25  # cos between the face normal and the horizontal direction to the camera
MIN_POINTS = 40
ALIGN_SEARCH = 0.08  # m; the photo may be this far off the wrist's frame (a drifted top-camera calibration):
#                      the target's top face is looked for this far around, and the photo moved onto it
ALIGN_TOP = 0.005  # m; points this close to the target's top height are its top face
ALIGN_Z = 0.06  # m; the table is looked for this far above / below the target's bottom
ROUND_FALLBACK_ASPECT = 1.15  # half sizes this close: a "box" may be a cylinder the wrist scan read square
ROUND_FALLBACK_INLIERS = 0.6  # ... if this share of the side points near its circle lie on it (a cube's sides
# run from its half size out to 1.41 x that: far fewer of them do)


def base_points(snapshot, centre, roi=ROI):
    """Base-frame points of the photo within `roi` of centre (x, y) - raw: no table fit, the same
    calibration for every point, which is all the difference of two objects needs."""
    z = snapshot.z
    v, u = np.nonzero((z > 0.2) & (z < 2.0))
    zz = z[v, u]
    K = snapshot.K
    P = np.c_[(u - K[0, 2]) / K[0, 0] * zz, (v - K[1, 2]) / K[1, 1] * zz, zz, np.ones(zz.size)] @ snapshot.T_base_high.T
    P = P[:, :3]
    near = np.hypot(P[:, 0] - centre[0], P[:, 1] - centre[1]) < roi
    return P[near]


def face(P, centre, n, t, half_n, half_t, z_lo, z_hi) -> Optional[dict]:
    """The side face with outward normal n (unit, x-y) of a box expected at `centre` (x, y):
    -> {"plane": its position along n, "mid": the middle of its extent along t, "n": points} or None."""
    if z_hi - z_lo < 0.006:
        return None
    Q = P[(P[:, 2] > z_lo) & (P[:, 2] < z_hi)]
    a = (Q[:, :2] - centre) @ n
    b = (Q[:, :2] - centre) @ t
    m = (np.abs(a - half_n) < SLAB_WIDE) & (np.abs(b) < half_t + SIDE_EXTRA)
    if m.sum() < MIN_POINTS:
        return None
    # the face is the densest layer along n in the wide slab (a finger's edge or the far side are sparse)
    hist, edges = np.histogram(a[m], bins=np.arange(half_n - SLAB_WIDE, half_n + SLAB_WIDE + 1e-9, 0.002))
    k = int(np.argmax(np.convolve(hist, [1, 1, 1], mode="same")))
    plane = 0.5 * (edges[k] + edges[k + 1])
    for _ in range(2):
        on = m & (np.abs(a - plane) < SLAB)
        if on.sum() < MIN_POINTS:
            return None
        plane = float(np.median(a[on]))
    lo, hi = np.percentile(b[on], [3, 97])
    return {"plane": float(centre @ n + plane), "mid": float(centre @ t + 0.5 * (lo + hi)), "n": int(on.sum()),
            "width": float(hi - lo)}


def box_centre(P, box: dict, axes, to_cam) -> Optional[dict]:
    """Centre (x, y) of a box from the side faces that look at the camera: two faces give it along both
    normals; one gives it along its normal and, from its sideways extent, along the face."""
    xy = np.asarray(box["xy"], float)
    seen = []
    for (a, i), (b, j) in (axes, axes[::-1]):
        n = a if a @ to_cam > 0 else -a
        facing = float(n @ to_cam)
        if facing < MIN_FACING:
            continue
        f = face(P, xy, n, b, box["half"][i], box["half"][j], *box["band"])
        if f is not None:
            seen.append((facing, n, b, f["plane"] - box["half"][i], f["mid"], f["n"]))
    if not seen:
        return None
    seen.sort(key=lambda f: -f[0])
    _, n, t, along, mid, count = seen[0]
    if len(seen) > 1:
        c = along * n + seen[1][3] * seen[1][1]
        return {"xy": c, "how": "two faces", "points": count + seen[1][5]}
    return {"xy": along * n + mid * t, "how": "one face and its extent", "points": count}


def round_centre(P, obj: dict) -> Optional[dict]:
    """Centre (x, y) of an upright cylinder of known radius from the part of its side the camera sees:
    the circle of that radius through the points (least squares on the centre, far points dropped)."""
    r = float(np.mean(obj["half"]))
    c = np.asarray(obj["xy"], float).copy()
    lo, hi = obj["band"]
    if hi - lo < 0.006:
        return None
    Q = P[(P[:, 2] > lo) & (P[:, 2] < hi), :2]
    Q = Q[np.abs(np.linalg.norm(Q - c, axis=1) - r) < SLAB_WIDE]
    keep = np.ones(len(Q), bool)
    for it in range(8):
        if keep.sum() < MIN_POINTS:
            return None
        d = Q[keep] - c
        dist = np.linalg.norm(d, axis=1)
        J = -d / dist[:, None]  # d(dist)/dc
        c = c + np.linalg.lstsq(J, r - dist, rcond=None)[0]
        res = np.abs(np.linalg.norm(Q - c, axis=1) - r)
        keep = res < (SLAB_WIDE if it < 2 else SLAB)
    if keep.sum() < MIN_POINTS:
        return None
    ang = np.arctan2(*(Q[keep] - c).T[::-1])
    span = float(np.degrees(np.ptp(np.unwrap(np.sort(ang)))))
    if span < 60.0:  # too short an arc: the centre along the view is not fixed by it
        return None
    return {"xy": c, "how": f"circle over {span:.0f} deg", "points": int(keep.sum()),
            "inliers": float(keep.mean())}


def align(P, target: dict):
    """The photo's points moved onto the wrist's frame at the target -> (P moved, (dx, dy, dz) or None).

    Only the difference of the two objects is measured, so a calibration error drops out of the offset - but
    the faces are looked for around the positions the wrist scan gives, and a top camera some cm off puts
    them outside those windows (2026-12-09: 6-7 cm off; a release 26 mm off the base). Height: the table
    (the densest layer near the target's bottom) to the target's bottom; then x, y: the target's top face
    (points at its top height, a mean shift from the expected centre) to the expected centre."""
    xy_t = np.asarray(target["xy"], float)
    tb, tt = target["z"]
    z = P[:, 2]
    bins = np.arange(tb - ALIGN_Z, tb + ALIGN_Z + 1e-9, 0.002)
    hist, edges = np.histogram(z, bins=bins)
    if hist.max() < 10 * MIN_POINTS:
        return P, None
    k = int(np.argmax(hist))
    near = (z > edges[k] - 0.003) & (z < edges[k + 1] + 0.003)
    dz = float(tb - np.median(z[near]))
    Q = P[np.abs(z + dz - tt) < ALIGN_TOP, :2]
    r = max(float(np.max(target["half"])), 0.01) + 0.01
    c = xy_t.copy()
    for radius in (ALIGN_SEARCH, ALIGN_SEARCH / 2, r, r, r):
        m = np.linalg.norm(Q - c, axis=1) < radius
        if m.sum() < MIN_POINTS:
            return P, None
        c = Q[m].mean(0)
    d = np.r_[xy_t - c, dz]
    if np.linalg.norm(d[:2]) > ALIGN_SEARCH:
        return P, None
    return P + d, tuple(float(v) for v in d)


def centre_of(P, o: dict, axes, to_cam) -> Optional[dict]:
    """The object's centre by its shape (round_centre / box_centre), else by the other one: the wrist scan
    can read an upright cylinder as a square box (and then no side face is found on it), or miss a
    cylinder's circle. A box is tried as a circle only when it is about square and the circle fits most
    of its side points."""
    if o.get("round"):
        m = round_centre(P, o)
        if m is None:
            m = box_centre(P, o, axes, to_cam)
            if m is not None:
                m = dict(m, how=m["how"] + " (no circle fitted)")
        return m
    m = box_centre(P, o, axes, to_cam)
    if m is not None:
        return m
    h = sorted(float(v) for v in o["half"])
    if h[1] > ROUND_FALLBACK_ASPECT * h[0]:
        return None
    m = round_centre(P, o)
    if m is None or m["inliers"] < ROUND_FALLBACK_INLIERS:
        return None
    return dict(m, how=m["how"] + " (no side face: taken as a cylinder)")


def measure(snapshot, held: dict, target: dict, closing) -> dict:
    """Offset (x, y; m) of the held object from the target.

    held / target: {"xy": expected centre, "z": (bottom, top) of the part to look at - for the held one
    below the fingertips, where no finger covers its side -, "half": (half size along the closing axis,
    half size across it), "round": an upright cylinder (half = its radius twice)}; closing: the jaw's
    closing direction (x, y) - boxes are squared up with it.
    -> {"ok": True, "offset": held minus target (move the gripper by its negative), ...} or
    {"ok": False, "why": ...}."""
    c = np.asarray(closing, float)[:2]
    c /= np.linalg.norm(c)
    axes = [(c, 0), (np.array([-c[1], c[0]]), 1)]  # (direction, index into "half")
    xy_t = np.asarray(target["xy"], float)
    to_cam = snapshot.T_base_high[:2, 3] - xy_t
    to_cam /= np.linalg.norm(to_cam)
    P, moved = align(base_points(snapshot, xy_t, ROI + ALIGN_SEARCH), target)
    P = P[np.hypot(P[:, 0] - xy_t[0], P[:, 1] - xy_t[1]) < ROI]
    hb, ht = held["z"]
    tb, tt = target["z"]
    held = dict(held, band=(hb + BAND_MARGIN, min(ht - BAND_MARGIN, hb + BAND_MARGIN + BAND_MAX)))
    target = dict(target, band=(max(tb + BAND_MARGIN, tt - BAND_MARGIN - BAND_MAX), tt - BAND_MARGIN))
    found = []
    for name, o in (("held object", held), ("target", target)):
        m = centre_of(P, o, axes, to_cam)
        if m is None:
            return {"ok": False, "why": f"too few depth points on the side of the {name}", "align": moved}
        found.append(m)
    d = found[0]["xy"] - found[1]["xy"]
    return {"ok": True, "offset": [float(d[0]), float(d[1])], "how": f"{found[0]['how']} / {found[1]['how']}",
            "points": [found[0]["points"], found[1]["points"]], "align": moved}
