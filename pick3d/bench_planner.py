"""Replay saved gpt_pick runs (pick3d/gpt_runs/*) through a planner backend and compare with the
answer recorded at the time (the reference, normally GPT via codex).

    pick3d/serve_qwen.sh &                         # local model server
    .venv/bin/python pick3d/bench_planner.py --backend local
    .venv/bin/python pick3d/bench_planner.py --backend local --task "put the pink cube on the blue one"

Scenes are re-parsed from the saved snapshot with the current scene_high, so ids can differ from
the recorded run: answers are compared by the objects' colours/positions, not by raw ids.
"""

import argparse
import glob
import json
import os
import statistics
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pick3d import gpt_planner, scene_high  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def colours_from_scene_text(text):
    """id -> colour from a describe() table (the scene as the recorded model saw it)."""
    out = {}
    for line in text.splitlines():
        line = line.strip()
        if line[:1].isdigit() and ":" in line:
            i, rest = line.split(":", 1)
            out[int(i)] = rest.split(",")[0].strip()
    return out


def verdict(plan, id_colour):
    """Comparable summary: ('declined',) or ('ok', pick colours, place kind, place colour / cell)."""
    if not plan.get("ok"):
        return ("declined",)
    pl = plan.get("place", {})
    pid = str(pl.get("id", "")).strip()
    place = id_colour.get(int(pid), "?") if pl.get("type") == "object" and pid.isdigit() else pid.upper()
    return ("ok", tuple(id_colour.get(int(i), "?") for i in plan.get("pick", [])), pl.get("type"), place)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backends", default="local,codex",
                    help="comma list; every saved scene is parsed once and asked to each backend")
    ap.add_argument("--task", default=None, help="override the recorded instruction")
    ap.add_argument("--runs", default=os.path.join(HERE, "gpt_runs", "*"))
    args = ap.parse_args()
    backends = args.backends.split(",")

    times = {b: [] for b in backends}
    agree = n = 0
    rows = []
    for d in sorted(glob.glob(args.runs)):
        if not (os.path.exists(f"{d}/snapshot.npz") and os.path.exists(f"{d}/gpt.json")):
            continue
        rec = json.load(open(f"{d}/gpt.json"))
        snap = scene_high.Snapshot.load(f"{d}/snapshot.npz")
        objects, cells, _ = scene_high.parse(snap)
        img = scene_high.annotate(snap, objects, cells)
        text = scene_high.describe(objects, cells)
        task = args.task or rec["task"]
        colour = {o.id: o.color for o in objects}
        res = {}
        for b in backends:
            t0 = time.monotonic()
            try:
                plan, _ = gpt_planner.ask(task, img, text, backend=b, schema=gpt_planner.schema_for(objects, cells))
            except Exception as e:
                res[b] = ("error", str(e)[:40])
                continue
            times[b].append(time.monotonic() - t0)
            try:
                gpt_planner.validate(plan, objects, cells)
                v = verdict(plan, colour)
            except ValueError as e:
                v = ("invalid", str(e)[:30]) if plan.get("ok") else ("declined",)
            res[b] = v
            with open(f"{d}/bench_{b}.json", "w") as f:
                json.dump({"backend": b, "task": task, "seconds": times[b][-1], "answer": plan, "scene": text},
                          f, indent=2, ensure_ascii=False)
        n += 1
        same_all = len({res[b] for b in backends}) == 1
        agree += same_all
        fmt = lambda v: ("declined" if v[0] == "declined" else f"{'+'.join(v[1])}->{v[3]}" if v[0] == "ok"
                         else f"{v[0]}: {v[1]}")
        print(f"{os.path.basename(d)} | {task.strip()[:20]:20s} | "
              + " | ".join(f"{b}: {fmt(res[b]):24s} {times[b][-1] if times[b] else 0:4.1f}s" for b in backends)
              + ("" if same_all else "   <-- differ"))
        rows.append((d, res))
    print()
    for b in backends:
        if times[b]:
            print(f"{b:6s}: decision median {statistics.median(times[b]):.2f} s (min {min(times[b]):.2f}, "
                  f"max {max(times[b]):.2f}) over {len(times[b])}")
    print(f"all backends agree on {agree}/{n} scenes")


if __name__ == "__main__":
    main()
