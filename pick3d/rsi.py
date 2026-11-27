"""Self-correction from the runs themselves (the camera, the arms and the table do not move, so the
systematic errors are constants that many executions measure again and again).

Every run appends records to pick3d/rsi/log.jsonl - pairs of two measurements of the same thing:
    top    the top camera's position of an object  vs  the wrist camera's (per arm)
    pair   the left arm's wrist position of an object  vs  the right arm's
    place  where an object was measured after its release  vs  where it was told to go (per arm)
    grasp  the jaw opening when it caught the object  vs  the scanned width (report only)
update() fits, from all records made under the calibration files as they are now:
    top[arm]    planar correction (x, y, yaw) of cam_high_<arm>.json            -> scene_high.capture
    frame       the two-arm frame T_right_left (x, y, yaw)                      -> dual_frame.load
    grasp[arm]  constant x, y error of the wrist scans as the fingers meet it   -> pick.py / survey.py
and writes pick3d/rsi/corrections.json. A correction is used only if it is supported (enough records,
several runs), bounded, and predicts held-out runs better than no correction (leave-one-run-out).
Records are raw (before any correction), so every fit is absolute: corrections do not pile up.
A record made under another hand-eye / top-camera / frame file is ignored (new calibration, new start).

    .venv/bin/python pick3d/rsi.py            # report: records, errors before / after, what is applied
    .venv/bin/python pick3d/rsi.py --update   # fit and write corrections.json (the agent does this per run)
    .venv/bin/python pick3d/rsi.py --off      # remove the corrections (the log is kept)
"""

import argparse
import json
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DIR = os.path.join(HERE, "rsi")
LOG = os.path.join(DIR, "log.jsonl")
CORR = os.path.join(DIR, "corrections.json")
HISTORY = os.path.join(DIR, "history.jsonl")
ARMS = ("right", "left")

MIN_N = {"top": 6, "frame": 4, "grasp": 8}  # records needed
MIN_RUNS = 2  # ...from at least this many runs
YAW_SPREAD = 0.15  # m; points spread at least this far: the yaw is fitted too (else the shift only)
MAX_FIX = {"top": (0.05, 5.0), "frame": (0.05, 5.0), "grasp": (0.010, 0.0)}  # m, deg: larger = not a small error
GAIN = 0.8  # held-out rms after the correction must be below this x the rms without it
OUTLIER = (3.0, 0.010)  # a record off by more than max(3 robust sigmas, 1 cm) after the fit is left out
PAIR_WEIGHT, BRIDGE_WEIGHT = 1.0, 0.25  # frame: both arms' wrist pairs vs pairs through the top camera
SAME_SURFACE = 0.02  # m; a photo point and a wrist reading this far apart in height are not one surface
#                      (a stack's lower layer, measured only after the top was taken off): not a pair
PLACE_OK = (0.025, 0.015)  # m; a release measured within this (x-y, height) of its target is a normal one


def _mtime(name):
    p = os.path.join(HERE, name)
    return int(os.path.getmtime(p)) if os.path.exists(p) else 0


def sig(arm=None):
    """What the records / corrections depend on: the calibration files as they are now."""
    s = {"cam_high_right": _mtime("cam_high_right.json"), "cam_high_left": _mtime("cam_high_left.json"),
         "dual_frame": _mtime("dual_frame.json")}
    for a in ARMS if arm is None else (arm,):
        s[f"handeye_{a}"] = _mtime(f"handeye_{a}.json")
        s[f"xy_offset_{a}"] = _mtime(f"xy_offset_{a}.json")
    return s


def record(kind, run, **fields):
    """Append one record (called by the agent adapter after a survey / an execution)."""
    os.makedirs(DIR, exist_ok=True)
    rec = {"kind": kind, "run": str(run), "time": time.strftime("%Y-%m-%d %H:%M:%S"), "sig": sig(), **fields}
    with open(LOG, "a") as f:
        f.write(json.dumps(rec) + "\n")
    return rec


def load_log(path=None):
    path = path or LOG
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def corrections(path=None):
    path = path or CORR
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f)


def _valid(c, keys):
    now = sig()
    return bool(c) and c.get("applied") and all(c.get("sig", {}).get(k) == now[k] for k in keys)


def top_correction(arm):
    """4x4 to put before cam_high_<arm> (T_base_high' = C @ T_base_high), or None."""
    c = corrections().get("top", {}).get(arm)
    return np.array(c["C"]) if _valid(c, (f"cam_high_{arm}", f"handeye_{arm}", f"xy_offset_{arm}")) else None


def frame_correction():
    """(T_right_left 4x4, text, cross-arm jaw margin m) learned from the runs, or None."""
    c = corrections().get("frame")
    if not _valid(c, ("dual_frame", "handeye_left", "handeye_right", "cam_high_right", "xy_offset_left",
                      "xy_offset_right")):
        return None
    return np.array(c["T_right_left"]), c["text"], float(c["jaw_margin"])


def grasp_offset(arm):
    """(dx, dy) m to add to this arm's wrist-scanned x, y (on top of xy_offset_<arm>.json)."""
    c = corrections().get("grasp", {}).get(arm)
    return tuple(c["offset"]) if _valid(c, (f"handeye_{arm}", f"xy_offset_{arm}")) else (0.0, 0.0)


def taught_offset(arm):
    p = os.path.join(HERE, f"xy_offset_{arm}.json")
    if not os.path.exists(p):
        return np.zeros(2)
    with open(p) as f:
        d = json.load(f)
    return np.array([float(d["dx"]), float(d["dy"])])


# ---------------------------------------------------------------- fitting (pure)

def planar(src, dst, w=None, yaw=True):
    """Weighted 2D rigid transform src -> dst as a 4x4 (z untouched); yaw=False: the shift only."""
    A, B = np.asarray(src, float)[:, :2], np.asarray(dst, float)[:, :2]
    w = np.ones(len(A)) if w is None else np.asarray(w, float)
    ca, cb = (w[:, None] * A).sum(0) / w.sum(), (w[:, None] * B).sum(0) / w.sum()
    ang = 0.0
    if yaw:
        a, b = A - ca, B - cb
        ang = float(np.arctan2((w * (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])).sum(), (w * (a * b).sum(1)).sum()))
    c, s = np.cos(ang), np.sin(ang)
    T = np.eye(4)
    T[:2, :2] = [[c, -s], [s, c]]
    T[:2, 3] = cb - T[:2, :2] @ ca
    return T


def _apply(T, P):
    P = np.asarray(P, float)[:, :2]
    return P @ T[:2, :2].T + T[:2, 3]


def _rms(e):
    e = np.asarray(e, float).reshape(len(e), -1)
    return float(np.sqrt((e ** 2).sum(1).mean())) if len(e) else 0.0


def _folds(runs):
    """Held-out groups: by run when there are 3 or more runs, else one record at a time."""
    runs = np.asarray(runs)
    names = sorted(set(runs.tolist()))
    return [runs == r for r in names] if len(names) >= 3 else [np.arange(len(runs)) == i for i in range(len(runs))]


def fit_rigid(src, dst, runs, kind, w=None):
    """A planar correction src -> dst with its evidence. -> dict (applied: bool, why, T, n, rms_before,
    rms_cv, rms_fit, shift, yaw_deg)."""
    src, dst, runs = np.asarray(src, float)[:, :2], np.asarray(dst, float)[:, :2], np.asarray(runs)
    w = np.ones(len(src)) if w is None else np.asarray(w, float)
    out = {"n": int(len(src)), "runs": int(len(set(runs.tolist()))), "applied": False}
    if len(src) < 2:
        return {**out, "why": f"{len(src)} record(s)"}
    spread = float(np.max(np.linalg.norm(src - src.mean(0), axis=1)) * 2)
    yaw = spread >= YAW_SPREAD and len(src) >= 3
    keep = np.ones(len(src), bool)
    for _ in range(2):  # fit, drop what clearly is not this error (a bumped object, a wrong match), fit again
        T = planar(src[keep], dst[keep], w[keep], yaw)
        res = np.linalg.norm(_apply(T, src) - dst, axis=1)
        lim = max(OUTLIER[0] * 1.4826 * float(np.median(res[keep])), OUTLIER[1])
        new = res <= lim
        if new.sum() < 2 or (new == keep).all():
            break
        keep = new
    src, dst, runs, w = src[keep], dst[keep], runs[keep], w[keep]
    T = planar(src, dst, w, yaw)
    cv = np.zeros((len(src), 2))
    for hold in _folds(runs):
        if (~hold).sum() < 2:
            cv[hold] = src[hold] - dst[hold]
            continue
        cv[hold] = _apply(planar(src[~hold], dst[~hold], w[~hold], yaw), src[hold]) - dst[hold]
    shift = float(np.max(np.linalg.norm(_apply(T, src) - src, axis=1)))
    out.update(n=int(len(src)), dropped=int((~keep).sum()), runs=int(len(set(runs.tolist()))), T=T.tolist(),
               rms_before=_rms(src - dst), rms_fit=_rms(_apply(T, src) - dst), rms_cv=_rms(cv), shift=shift,
               yaw_deg=float(np.degrees(np.arctan2(T[1, 0], T[0, 0]))), with_yaw=bool(yaw))
    out["why"] = _gate(out, kind)
    out["applied"] = out["why"] == ""
    return out


def _gate(f, kind):
    if f["n"] < MIN_N[kind]:
        return f"{f['n']} record(s), needs {MIN_N[kind]}"
    if f["runs"] < MIN_RUNS:
        return f"from {f['runs']} run, needs {MIN_RUNS}"
    if f["shift"] > MAX_FIX[kind][0] or (kind != "grasp" and abs(f.get("yaw_deg", 0.0)) > MAX_FIX[kind][1]):
        return (f"it would move things by {f['shift'] * 1000:.0f} mm / {f.get('yaw_deg', 0.0):+.1f} deg: more than a "
                "small error (recalibrate)")
    if f["rms_cv"] > GAIN * f["rms_before"]:
        return (f"held-out error {f['rms_cv'] * 1000:.1f} mm is not clearly below the {f['rms_before'] * 1000:.1f} mm "
                "without it")
    return ""


def fit_grasp(recs):
    """Constant x-y error e of the wrist scans, as the fingers meet it, from releases measured afterwards.
    The jaw centres the object along its closing axis c, so after the release the object reads
    target + [I - R (I - c c^T)] e (R = the wrist turn between grasp and release). Records hold the offsets
    in use, so e is the error of the raw scans; the correction is -e - the taught offset."""
    out = {"n": len(recs), "runs": len({r["run"] for r in recs}), "applied": False}
    if len(recs) < 3:
        return {**out, "why": f"{len(recs)} record(s), needs {MIN_N['grasp']}"}
    A, y, runs = [], [], []
    for r in recs:
        c = np.asarray(r["closing"], float)[:2]
        c /= np.linalg.norm(c)
        a = np.radians(r.get("turn_deg", 0.0))
        R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        M = np.eye(2) - R @ (np.eye(2) - np.outer(c, c))
        A.append(M)
        y.append(np.asarray(r["error"], float)[:2] - M @ np.asarray(r["offset"], float)[:2])  # of the raw scans
        runs.append(r["run"])
    A, y, runs = np.array(A), np.array(y), np.array(runs)

    def solve(m):
        N = sum(a.T @ a for a in A[m]) + 1e-9 * np.eye(2)
        return np.linalg.solve(N, sum(a.T @ b for a, b in zip(A[m], y[m]))), float(np.linalg.cond(N))

    keep = np.ones(len(A), bool)
    for _ in range(2):
        e, cond = solve(keep)
        res = np.linalg.norm(np.einsum("nij,j->ni", A, e) - y, axis=1)
        new = res <= max(OUTLIER[0] * 1.4826 * float(np.median(res[keep])), OUTLIER[1])
        if new.sum() < 3 or (new == keep).all():
            break
        keep = new
    A, y, runs = A[keep], y[keep], runs[keep]
    e, cond = solve(np.ones(len(A), bool))
    cv = np.zeros_like(y)
    for hold in _folds(runs):
        cv[hold] = np.einsum("nij,j->ni", A[hold], solve(~hold)[0]) - y[hold] if (~hold).sum() >= 3 else -y[hold]
    out.update(n=int(len(A)), dropped=int((~keep).sum()), runs=int(len(set(runs.tolist()))), error=e.tolist(),
               rms_before=_rms(y), rms_fit=_rms(np.einsum("nij,j->ni", A, e) - y), rms_cv=_rms(cv),
               shift=float(np.linalg.norm(e)), cond=cond)
    why = _gate(out, "grasp")
    if not why and cond > 20:  # all grasps closed along one direction: the other component is not seen
        why = "the grasps so far close along nearly one direction: the error across it is not measured yet"
    out["why"], out["applied"] = why, why == ""
    return out


def _cam(arm):
    with open(os.path.join(HERE, f"cam_high_{arm}.json")) as f:
        return np.array(json.load(f)["T_base_camhigh"])


def _current(recs, keys):
    now = sig()
    return [r for r in recs if all(r.get("sig", {}).get(k) == now[k] for k in keys)]


def fit_all(recs, cams=None, T_rl=None, offsets=None):
    """All corrections from the records. cams {arm: T_base_high}, T_rl, offsets {arm: (dx, dy) taught}
    default to the files (given explicitly in tests)."""
    out = {"top": {}, "grasp": {}, "frame": None, "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    offsets = offsets or {a: taught_offset(a) for a in ARMS}
    wrist = {}  # arm -> its corrected wrist readings need the grasp offset: fit that first
    for arm in ARMS:
        rs = [r for r in _current(recs, (f"handeye_{arm}", f"xy_offset_{arm}")) if r["kind"] == "place"
              and r["arm"] == arm and r.get("own_scan") and r.get("ok")]
        g = fit_grasp(rs)
        g["offset"] = (-np.asarray(g["error"]) - offsets[arm]).tolist() if g["applied"] else [0.0, 0.0]
        g["sig"] = sig(arm)
        out["grasp"][arm] = g
        wrist[arm] = offsets[arm] + np.asarray(g["offset"])  # what is added to a raw reading from now on

    def reading(r, arm, key="wrist", off="offset"):  # a raw wrist reading as this arm will read it from now on
        return np.asarray(r[key], float)[:2] - np.asarray(r[off], float)[:2] + wrist[arm]

    for arm in ARMS:  # the top camera against this arm's wrist camera, photos taken through its own calibration
        rs = [r for r in _current(recs, (f"cam_high_{arm}", f"handeye_{arm}", f"xy_offset_{arm}"))
              if r["kind"] == "top" and r["arm"] == arm and r["cam_file"] == arm]
        if cams is None and not os.path.exists(os.path.join(HERE, f"cam_high_{arm}.json")):
            continue
        H = cams[arm] if cams else _cam(arm)
        rs = [r for r in rs if abs((H @ np.r_[r["cam"], 1.0])[2] - r["wrist"][2]) <= SAME_SURFACE]
        src = [(H @ np.r_[r["cam"], 1.0])[:2] for r in rs]
        f = fit_rigid(src, [reading(r, arm) for r in rs], [r["run"] for r in rs], "top") if rs else \
            {"n": 0, "runs": 0, "applied": False, "why": "no records"}
        f["C"] = f.pop("T", np.eye(4).tolist())
        f["dz"] = float(np.median([(H @ np.r_[r["cam"], 1.0])[2] - r["wrist"][2] for r in rs])) if rs else 0.0
        f["sig"] = sig(arm)
        out["top"][arm] = f
    # the two-arm frame: left point -> right point, from both wrists on one object, and through the photo
    keys = ("dual_frame", "handeye_left", "handeye_right", "xy_offset_left", "xy_offset_right")
    if T_rl is None and os.path.exists(os.path.join(HERE, "dual_frame.json")):
        with open(os.path.join(HERE, "dual_frame.json")) as fh:
            T_rl = np.array(json.load(fh)["T_right_left"])
    if T_rl is None:
        return out
    src, dst, runs, w = [], [], [], []
    for r in _current(recs, keys):
        if r["kind"] == "pair":
            src.append(reading(r, "left", "left", "offset_left"))
            dst.append(reading(r, "right", "right", "offset_right"))
            runs.append(r["run"])
            w.append(PAIR_WEIGHT)
    n_pairs = len(src)
    top_r = out["top"].get("right", {})
    if cams is not None or os.path.exists(os.path.join(HERE, "cam_high_right.json")):
        H = (np.array(top_r["C"]) if top_r.get("applied") else np.eye(4)) @ (cams["right"] if cams else _cam("right"))
        for r in _current(recs, keys + ("cam_high_right",)):
            if r["kind"] == "top" and r["arm"] == "left" and r["cam_file"] == "right":
                if abs((np.linalg.inv(T_rl) @ H @ np.r_[r["cam"], 1.0])[2] - r["wrist"][2]) > SAME_SURFACE + 0.01:  # (+ the table height difference of the bases)
                    continue
                src.append(reading(r, "left"))
                dst.append((H @ np.r_[r["cam"], 1.0])[:2])
                runs.append(r["run"])
                w.append(BRIDGE_WEIGHT)
    if src:
        base = _apply(T_rl, src)  # where the frame in use puts the left points: the fit corrects that
        f = fit_rigid(base, dst, runs, "frame", w)
        f["pairs"], f["through_photo"] = n_pairs, len(src) - n_pairs
        if "T" in f:
            T = np.array(f.pop("T")) @ T_rl
            f["T_right_left"] = T.tolist()
            f["jaw_margin"] = float(np.clip(3.0 * f["rms_cv"], 0.006, 0.015))
            f["text"] = (f"learned by rsi from {n_pairs} wrist pair(s) + {len(src) - n_pairs} through the photo, "
                         f"{f['runs']} run(s): held-out error {f['rms_cv'] * 1000:.1f} mm "
                         f"(was {f['rms_before'] * 1000:.1f} mm)")
        f["sig"] = sig()
        out["frame"] = f
    return out


def update(verbose=True):
    """Fit from the log and write corrections.json; -> the corrections. Appends to history.jsonl when
    what is applied changes."""
    recs = load_log()
    new = fit_all(recs)
    old = corrections()
    os.makedirs(DIR, exist_ok=True)
    with open(CORR, "w") as f:
        json.dump(new, f, indent=1)

    def applied(c):
        return json.dumps([[a, np.round(c.get("top", {}).get(a, {}).get("C", 0), 4).tolist()
                            if c.get("top", {}).get(a, {}).get("applied") else None,
                            np.round(c.get("grasp", {}).get(a, {}).get("offset", 0), 4).tolist()
                            if c.get("grasp", {}).get(a, {}).get("applied") else None] for a in ARMS]
                          + [np.round((c.get("frame") or {}).get("T_right_left", 0), 4).tolist()
                             if (c.get("frame") or {}).get("applied") else None])
    if applied(new) != applied(old):
        with open(HISTORY, "a") as f:
            f.write(json.dumps({"time": new["time"], "records": len(recs), "applied": json.loads(applied(new))}) + "\n")
    if verbose:
        print(report(new, len(recs)))
    return new


def report(c=None, n_records=None):
    c = corrections() if c is None else c
    n_records = len(load_log()) if n_records is None else n_records
    lines = [f"[rsi] {n_records} record(s) in {os.path.relpath(LOG)}"]

    def line(name, f, what):
        if not f or not f.get("n"):
            return f"[rsi]   {name}: no records yet"
        if "rms_before" not in f:
            return f"[rsi]   {name}: {f['n']} record(s) - {f['why']}"
        s = (f"[rsi]   {name}: {f['n']} record(s) from {f['runs']} run(s), error {f['rms_before'] * 1000:.1f} mm, "
             f"held-out after correction {f['rms_cv'] * 1000:.1f} mm")
        return s + (f" -> APPLIED ({what})" if f["applied"] else f" -> not applied: {f['why']}")
    for a in ARMS:
        f = c.get("top", {}).get(a)
        if f is not None:
            lines.append(line(f"top camera / {a} arm", f, f"{f.get('shift', 0) * 1000:.0f} mm, "
                                                         f"{f.get('yaw_deg', 0):+.2f} deg" if f.get("n") else ""))
    f = c.get("frame")
    lines.append(line("two-arm frame", f, f"{f.get('shift', 0) * 1000:.0f} mm, {f.get('yaw_deg', 0):+.2f} deg, "
                                         f"cross-arm jaw margin {f.get('jaw_margin', 0) * 1000:.0f} mm") if f
                 else "[rsi]   two-arm frame: no records yet")
    for a in ARMS:
        f = c.get("grasp", {}).get(a)
        if f is not None:
            lines.append(line(f"grasp position / {a} arm", f,
                              "scans shifted by ({:+.1f}, {:+.1f}) mm".format(*(np.array(f.get("offset", [0, 0])) * 1000))))
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--update", action="store_true", help="fit from the log and write corrections.json")
    ap.add_argument("--off", action="store_true", help="remove corrections.json (nothing is corrected; log kept)")
    args = ap.parse_args()
    if args.off:
        if os.path.exists(CORR):
            os.remove(CORR)
        print("[rsi] corrections removed; the log is kept")
        return
    if args.update:
        update()
        return
    print(report(fit_all(load_log()), len(load_log())) + "\n(what the log supports now; --update writes it)")


if __name__ == "__main__":
    main()
