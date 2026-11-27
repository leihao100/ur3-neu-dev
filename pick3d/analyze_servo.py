"""Servo tracking report from an RTDE recording (pick.py --record-servo rec.csv).

    .venv/bin/python pick3d/analyze_servo.py rec.csv

Reports, for the TCP position:
  - tracking lag: the time shift that best aligns actual with target while moving
  - tracking error |target - actual| while moving (median / p95 / max)
  - arrival: for every stop of the target, how long the actual TCP takes to get within 0.7 mm
    (that is the "settle" time in the [motion] logs)
Use it to compare --servo-lookahead / --servo-gain settings on the same task.
"""

import argparse
import csv

import numpy as np

MOVING = 0.005  # m/s; target faster than this counts as moving
ARRIVE = 0.0007  # m; same tolerance as motion.SETTLE_POS


def load(path):
    with open(path) as f:
        rows = list(csv.reader(f))
    head, data = rows[0], np.array(rows[1:], dtype=float)

    def cols(prefix, n):
        idx = [i for i, h in enumerate(head) if h.strip().startswith(prefix)]
        if len(idx) < n:
            raise SystemExit(f"{path}: no {prefix} columns (have {head[:8]}...)")
        return data[:, idx[:n]]
    t = cols("timestamp", 1)[:, 0]
    return t - t[0], cols("target_TCP_pose", 6)[:, :3], cols("actual_TCP_pose", 6)[:, :3]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    args = ap.parse_args()
    t, tgt, act = load(args.csv)
    dt = float(np.median(np.diff(t)))
    v_tgt = np.r_[0.0, np.linalg.norm(np.diff(tgt, axis=0), axis=1) / dt]
    moving = v_tgt > MOVING
    print(f"{len(t)} samples, {t[-1]:.1f} s at {1 / dt:.0f} Hz, moving {moving.mean() * 100:.0f}% of the time")

    # Lag: shift k (samples) minimising |act(t) - tgt(t - k)| over moving samples.
    best = min(range(0, int(0.4 / dt)), key=lambda k: np.mean(np.linalg.norm(
        act[k:][moving[:len(act) - k]] - tgt[:len(tgt) - k][moving[:len(tgt) - k]], axis=1)) if k else
        np.mean(np.linalg.norm(act[moving] - tgt[moving], axis=1)))
    err = np.linalg.norm(act - tgt, axis=1)[moving] * 1000
    print(f"tracking lag ~{best * dt * 1000:.0f} ms; error while moving: median {np.median(err):.1f} mm, "
          f"p95 {np.percentile(err, 95):.1f} mm, max {err.max():.1f} mm")

    # Arrival after every target stop (moving -> still transition).
    stops = np.where(moving[:-1] & ~moving[1:])[0] + 1
    waits = []
    for i in stops:
        far = np.linalg.norm(act[i:] - tgt[i], axis=1) > ARRIVE
        j = int(np.argmax(~far)) if np.any(~far) else None
        waits.append(np.nan if j is None else j * dt)
    if waits:
        w = np.array(waits) * 1000
        print(f"{len(w)} stops; time to arrive within {ARRIVE * 1000:.1f} mm after the target stopped: "
              f"median {np.nanmedian(w):.0f} ms, max {np.nanmax(w):.0f} ms"
              f"{'' if not np.isnan(w).any() else f', {int(np.isnan(w).sum())} never arrived'}")


if __name__ == "__main__":
    main()
