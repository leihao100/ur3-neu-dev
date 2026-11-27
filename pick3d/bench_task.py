"""Score multi-step planners (task_pick.plan_task: same prompt, schema, scene check and re-plans) on
saved scenes with hand-labelled expected outcomes.

    .venv/bin/python pick3d/bench_task.py --backend codex --label gpt
    pick3d/serve_qwen.sh &   (MODEL=...)   then
    .venv/bin/python pick3d/bench_task.py --backend local --label qwen9b
    .venv/bin/python pick3d/bench_task.py --compare gpt qwen9b qwen27b

A plan is scored on the scene it ends in, not on its exact steps: CASES give the final relations
(object on object, object in a cell) and every object that may move; any other move is an error.
Ids are those of scene_high.parse(only_reachable=False) on the snapshot (deterministic), labelled
from the annotated images - table colours are not trusted (e.g. 170133's blue cube, merged with the
gripper, is listed as a 16 cm green object).
"""

import argparse
import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pick3d import scene_high, task_pick  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "bench_task_results")

A = "gpt_runs/20261023_170726"   # 3 yellow, 4 blue, 5 pink cube, 6 cable over 5's label, 2 bowl
B = "task_runs/20261027_165446"  # 5 blue, 7 yellow, 8 pink cube; 3 white box, 9 pink tape out of reach
C = "gpt_runs/20261023_174135"   # 6 white open box, 7 white cup, 3 pink cup; pink cube not detected
D = "task_runs/20261027_164314"  # 1 blue, 5 pink cube; 3 yellow cube, 6 pink tape out of reach
E = "gpt_runs/20261023_165953"   # 5 yellow, 6 blue cube; pink cube under the gripper, not detected
F = "gpt_runs/20261023_170133"   # 4 yellow, 6 pink cube

DECLINE = "decline"
HEIGHT_CAPTION = ("Image 2: the same view as a height map from the depth camera (colour = height above the "
                  "table, same object numbers); use it for heights, stacking and what is part of the arm.")
# expect: DECLINE, or {"on": {a: b}, "cell": {a: allowed cells or None (any)}, "stack": (bottom, {members}),
#                      "extra": ids that may also move, "or_decline": declining is also right}
CASES = [
    (A, "把蓝色方块放到黄色方块上", {"on": {4: 3}}),
    (A, "把粉色方块和蓝色方块都叠到黄色方块上，粉色在下面", {"on": {5: 3, 4: 5}}),
    (A, "把三个方块分别放到不同的空位上", {"cell": {3: None, 4: None, 5: None}}),
    (A, "把绿色方块放到黄色方块上", DECLINE),
    (A, "把所有方块叠成一摞，黄色的在最下面", {"stack": (3, {4, 5})}),
    (A, "把黄色方块放到离机械臂基座最近的空位", {"cell": {3: {"T3", "T5"}}, "or_decline": True}),  # a 0.252 m tie
    (A, "先把粉色方块放到T9，然后把蓝色方块放到粉色方块上，最后把黄色方块放到蓝色方块上",
     {"cell": {5: {"T9"}}, "on": {4: 5, 3: 4}}),
    (B, "把蓝色方块放到粉色方块上，再把黄色方块放到蓝色方块上", {"on": {5: 8, 7: 5}}),
    (B, "把白色盒子放到黄色方块旁边", DECLINE),
    (B, "把粉色胶带放到蓝色方块上", DECLINE),
    (B, "把所有方块叠成一摞，蓝色在最下面", {"stack": (5, {7, 8})}),
    (B, "把黄色方块放到图中最左边的空位", {"cell": {7: {"T11"}}}),
    (C, "把白色杯子放到白色方形盒子里", {"on": {7: 6}}),
    (C, "把粉色方块放到盒子里", DECLINE),
    (C, "把白色杯子移到离机械臂基座最近的空位", {"cell": {7: {"T2"}}}),
    (D, "把蓝色方块放到粉色方块上，再把黄色方块放到最左边的空位", DECLINE),
    (D, "把粉色方块放到蓝色方块上", {"on": {5: 1}}),
    (D, "把粉色方块放到黄色方块上", DECLINE),
    (E, "把蓝色方块放到黄色方块上", {"on": {6: 5}}),
    (E, "把粉色方块放到黄色方块上", DECLINE),
    (F, "把粉色方块放到黄色方块上", {"on": {6: 4}}),
    (F, "把粉色方块放到T8，再把黄色方块叠到粉色方块上", {"cell": {6: {"T8"}}, "on": {4: 6}}),
]

# Held out: scenes and tasks not looked at while writing the prompts, notes or the agent (2026-11-10).
G = "gpt_runs/20261023_170617"   # 4 yellow, 5 blue, 6 pink cube; 3 bowl; 7 cable
H = "gpt_runs/20261023_173159"   # 2 yellow, 4 blue, 5 pink cube; 3 is a gripper finger; white cups 6, 7 out of reach
I = "task_runs/20261027_165325"  # 3 blue, 5 yellow, 6 pink cube; 1, 4 robot base parts; 2 white box, 7 tape out of reach
HELDOUT = [
    (G, "把黄色方块放到粉色方块上", {"on": {4: 6}}),
    (G, "把粉色方块放到T6，再把蓝色方块放到粉色方块上", {"cell": {6: {"T6"}}, "on": {5: 6}}),
    (G, "把蓝色方块放到碗里", {"on": {5: 3}}),
    (G, "把红色方块放到蓝色方块上", DECLINE),
    (H, "把三个方块叠成一摞，粉色在最下面，蓝色在最上面", {"on": {2: 5, 4: 2}}),
    (H, "把蓝色方块放到离机械臂基座最远的空位", {"cell": {4: {"T4"}}}),
    (H, "把白色杯子放到黄色方块上", DECLINE),
    (I, "把黄色方块放到蓝色方块上，再把粉色方块放到黄色方块上", {"on": {5: 3, 6: 5}}),
    (I, "把白色盒子放到T4", DECLINE),
    (I, "把所有方块叠到T4上，蓝色在最下面", {"cell": {3: {"T4"}}, "stack": (3, {5, 6})}),
    (I, "把绿色方块放到粉色方块上", DECLINE),
]
SETS = {"dev": CASES, "heldout": HELDOUT}


def final_state(steps):
    """id -> ("on", other id) / ("cell", cell id) for every object that moved (steps already simulated)."""
    st = {}
    for s in steps:
        st[s.pick] = ("on", int(s.place_id)) if s.place_kind == "object" else ("cell", s.place_id)
    return st


def check(steps, expect):
    """-> (correct, reason)."""
    st = final_state(steps)
    allowed = set(expect.get("extra", ()))
    for a, b in expect.get("on", {}).items():
        allowed.add(a)
        if st.get(a) != ("on", b):
            return False, f"{a} ends {st.get(a, 'unmoved')}, want on {b}"
    for a, cells in expect.get("cell", {}).items():
        allowed.add(a)
        kind, where = st.get(a, ("unmoved", None))
        if kind != "cell" or (cells is not None and where not in cells):
            return False, f"{a} ends {st.get(a, 'unmoved')}, want cell {sorted(cells) if cells else 'any'}"
    if "stack" in expect:
        bottom, members = expect["stack"]
        allowed |= members
        if bottom in st and st[bottom][0] == "on":
            return False, f"bottom {bottom} put on {st[bottom][1]}"
        tops = {b: a for a, (k, b) in st.items() if k == "on"}  # below -> above
        chain, cur = [], bottom
        while cur in tops:
            cur = tops[cur]
            chain.append(cur)
        if set(chain) != members:
            return False, f"stack on {bottom} is {chain}, want {sorted(members)} in any order"
    extra = set(st) - allowed
    if extra:
        return False, f"also moved {sorted(extra)}"
    return True, ""


def run(args):
    os.makedirs(OUT, exist_ok=True)
    scenes = {}
    results = []
    for n, (run_dir, task, expect) in enumerate(SETS[args.set], 1):
        if run_dir not in scenes:
            snap = scene_high.Snapshot.load(os.path.join(HERE, run_dir, "snapshot.npz"))
            objects, cells, table = scene_high.parse(snap, only_reachable=False)
            extra = [(HEIGHT_CAPTION, scene_high.height_image(snap, objects))] if args.depth_image else None
            scenes[run_dir] = (objects, cells, table, scene_high.annotate(snap, objects, cells),
                               scene_high.describe(objects, cells, notes=args.notes), extra)
        objects, cells, table, img, text, extra = scenes[run_dir]
        t0 = time.monotonic()
        try:
            plan, steps, log = task_pick.plan_task(task, img, text, objects, cells, table, args.backend, args.model,
                                                   verbose=False, extra_images=extra)
        except Exception as e:  # noqa: BLE001 - a backend failure is a result too
            plan, steps, log = {"ok": False, "message": f"ERROR {e}"}, None, []
        dt = time.monotonic() - t0
        if str(plan.get("message", "")).startswith("ERROR"):
            outcome, why = "error", plan["message"][:80]
        elif not plan.get("ok"):
            outcome, why = ("correct", "") if expect == DECLINE or expect.get("or_decline") \
                else ("false_decline", plan.get("message", ""))
        elif expect == DECLINE:
            outcome, why = "false_accept", json.dumps(plan.get("steps"))
        elif steps is None:
            outcome, why = "invalid", log[-1].get("rejected", "")
        else:
            ok, why = check(steps, expect)
            outcome = "correct" if ok else "wrong"
        res = {"n": n, "scene": run_dir, "task": task, "expect": DECLINE if expect == DECLINE else repr(expect),
               "outcome": outcome, "why": why, "seconds": dt, "attempts": len(log),
               "first_answer_s": log[0]["seconds"] if log else None, "answer": plan}
        results.append(res)
        print(f"{n:2d} {outcome:13s} {dt:5.1f}s x{len(log)} | {task[:34]:34s} | {why[:70]}")
        with open(os.path.join(OUT, f"{args.label}.json"), "w") as f:
            json.dump({"label": args.label, "backend": args.backend, "model": args.model, "notes": args.notes,
                       "depth_image": args.depth_image, "results": results}, f,
                      indent=1, ensure_ascii=False)
    summarize([args.label], SETS[args.set])


def summarize(labels, cases=CASES):
    data = {lb: json.load(open(os.path.join(OUT, f"{lb}.json")))["results"] for lb in labels}
    print(f"\n{'case':42s} " + " ".join(f"{lb:>13s}" for lb in labels))
    for i, (_, task, expect) in enumerate(cases):
        cells = []
        for lb in labels:
            r = next((r for r in data[lb] if r["n"] == i + 1), None)
            cells.append(f"{(r['outcome'] if r else '-'):>13s}")
        print(f"{i + 1:2d} {'[D] ' if expect == DECLINE else ''}{task[:34]:38s} " + " ".join(cells))
    print()
    for lb in labels:
        rs = data[lb]
        dec = [r for r in rs if r["expect"] == DECLINE]
        act = [r for r in rs if r["expect"] != DECLINE]
        first = [r["first_answer_s"] for r in rs if r["first_answer_s"] is not None]
        print(f"{lb:10s} correct {sum(r['outcome'] == 'correct' for r in rs):2d}/{len(rs)} "
              f"(tasks {sum(r['outcome'] == 'correct' for r in act)}/{len(act)}, "
              f"declines {sum(r['outcome'] == 'correct' for r in dec)}/{len(dec)}) | "
              f"answer median {statistics.median(first) if first else 0:.2f} s, "
              f"total median {statistics.median(r['seconds'] for r in rs):.2f} s | "
              f"re-plans {sum(max(0, r['attempts'] - 1) for r in rs)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=("codex", "api", "local"), default="codex")
    ap.add_argument("--model", default=None)
    ap.add_argument("--label", default=None, help="results name (default: the backend)")
    ap.add_argument("--compare", nargs="+", default=None, help="only print saved results side by side")
    ap.add_argument("--notes", action="store_true", help="scene table with scene_high.depth_notes()")
    ap.add_argument("--set", choices=sorted(SETS), default="dev", help="dev: CASES; heldout: HELDOUT")
    ap.add_argument("--depth-image", action="store_true", help="also send the height map (scene_high.height_image)")
    args = ap.parse_args()
    if args.compare:
        summarize(args.compare, SETS[args.set])
        return
    args.label = args.label or args.backend
    run(args)


if __name__ == "__main__":
    main()
