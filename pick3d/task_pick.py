"""Multi-step language tasks: one instruction -> an ordered list of pick/place steps -> executed.

    .venv/bin/python pick3d/task_pick.py "把所有方块叠成一摞，黄色的在最下面" --dry-run
    .venv/bin/python pick3d/task_pick.py "按颜色分开：黄色的放左边，其他放右边"
    .venv/bin/python pick3d/task_pick.py "把那一摞拆开，平铺在桌上" --backend local --views 3

Steps: D435i snapshot -> numbered objects + free cells (scene_high) -> the model returns steps
(gpt_planner SYSTEM_MULTI, ids of the initial scene) -> simulate(): every step is checked against
the evolving scene (picked object must be clear on top, place must be free / clear, nothing on
itself, one object per cell) and gives each step's pick / place points -> plan shown, confirmed
-> each step (or a run of consecutive steps onto the same spot, merged into one stack) is one
`pick.py --targets` call: the wrist camera re-scans every object and every stack base, so the
simulated positions only need to be good to a few cm. Runs are saved in pick3d/task_runs/<time>/.
"""

import argparse
import json
import os
import select
import subprocess
import sys
import time
from dataclasses import dataclass, field
from typing import Dict, List

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pick3d import gpt_planner, scene_high  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RETRIES = 2  # re-plans after a scene-check rejection


# ---------------------------------------------------------------- simulation (pure)

@dataclass
class Placed:
    xy: np.ndarray
    bottom: float  # z of its bottom face (base frame)
    height: float
    below: int = None  # id of the object it rests on (None: the table)
    above: int = None  # id of the object resting on it

    @property
    def top(self):
        return self.bottom + self.height


@dataclass
class Step:
    pick: int
    place_kind: str  # "object" / "cell" / "point" (a table point given as x, y: place["xy"])
    place_id: str
    pick_pt: list = field(default_factory=list)  # pick.py --targets point (x, y, h above table, z top)
    place_pt: list = field(default_factory=list)
    came_off: int = None  # the object it was resting on when picked (None: the table)
    rest_h: float = 0.0  # its bottom above the table when picked


POINT_CLEAR = 0.075  # m; a table point to place on keeps this far from every object centre on the table
POINT_BLOCKS = 0.085  # m; cells this close to an object placed on a point are not offered while it is there


def simulate(steps_json, objects, cells, table) -> List[Step]:
    """Check the steps against the evolving scene; returns resolved steps or raises ValueError."""
    out, _, _ = simulate_world(steps_json, objects, cells, table)
    if not out:
        raise ValueError("no steps")
    return out


def simulate_world(steps_json, objects, cells, table):
    """simulate() that also returns the scene after the steps: (steps, {id: Placed}, occupied cell ids).
    A cell is free again once the object put there is picked up."""
    by_id = {o.id: o for o in objects}
    cell_by_id = {c.id: c for c in cells}
    # a stack seen in the photo starts as one: each layer rests on the one below it (scene_high.stack_layers)
    world: Dict[int, Placed] = {o.id: Placed(o.xy.copy(), o.z_top - o.height + getattr(o, "bottom", 0.0),
                                             o.height - getattr(o, "bottom", 0.0)) for o in objects}
    for o in objects:
        below = getattr(o, "on", None)
        if below is not None and below.id in world:
            world[o.id].below, world[below.id].above = below.id, o.id
    used_cells = set()
    cell_of = {}  # object -> the cell it was put on
    out = []
    for n, st in enumerate(steps_json, 1):
        i = int(st["pick"])
        kind, pid = st["place"]["type"], str(st["place"].get("id", "")).strip().upper()
        if i not in by_id:
            raise ValueError(f"step {n}: unknown object {i}")
        if not by_id[i].reachable:
            raise ValueError(f"step {n}: object {i} is out of reach")
        w = world[i]
        if w.above is not None:
            raise ValueError(f"step {n}: object {i} has object {w.above} on top")
        pick_pt = [float(w.xy[0]), float(w.xy[1]), float(w.top - table), float(w.top)]
        rest = float(w.bottom - table)  # where its bottom is: > 0 when it comes off something
        came_off = w.below
        for c in cell_of.pop(i, []):
            used_cells.discard(c)
        # lift it off whatever it was on
        if w.below is not None:
            world[w.below].above = None
        w.below = None
        if kind == "object":
            if not pid.isdigit() or int(pid) not in by_id:
                raise ValueError(f"step {n}: unknown place object {pid}")
            j = int(pid)
            if j == i:
                raise ValueError(f"step {n}: object {i} placed on itself")
            t = world[j]
            if t.above is not None:
                raise ValueError(f"step {n}: object {j} already has object {t.above} on top")
            if not by_id[j].reachable:
                raise ValueError(f"step {n}: place object {j} is out of reach")
            place_pt = [float(t.xy[0]), float(t.xy[1]), float(t.top - table), float(t.top)]
            w.xy, w.bottom, w.below = t.xy.copy(), t.top, j
            t.above = i
        elif kind == "cell":
            c = cell_by_id.get(pid)
            if c is None:
                raise ValueError(f"step {n}: unknown place cell {pid}")
            if pid in used_cells:
                raise ValueError(f"step {n}: cell {pid} already used; stack on the object there instead")
            near = [k.id for k in cells if k.id != pid and k.id not in used_cells
                    and np.linalg.norm(k.xy - c.xy) < POINT_BLOCKS]  # its neighbours: no room for the jaw there
            used_cells.update([pid] + near)
            cell_of[i] = [pid] + near
            place_pt = [float(c.xy[0]), float(c.xy[1]), 0.0, float(table)]
            w.xy, w.bottom = c.xy.copy(), table
        elif kind == "point":  # a table point (composite skills: beside an object, a swapped spot)
            xy = np.array(st["place"]["xy"], float)[:2]
            for j, t in world.items():
                if j != i and t.bottom - table < 0.01 and np.linalg.norm(t.xy - xy) < POINT_CLEAR:
                    raise ValueError(f"step {n}: object {j} stands {np.linalg.norm(t.xy - xy) * 100:.0f} cm from "
                                     f"that point (needs {POINT_CLEAR * 100:.0f} cm)")
            near = [c.id for c in cells if np.linalg.norm(c.xy - xy) < POINT_BLOCKS and c.id not in used_cells]
            used_cells.update(near)  # the cells it stands on / next to are not free while it is there
            cell_of[i] = near
            pid = "({:.3f}, {:.3f})".format(*xy)
            place_pt = [float(xy[0]), float(xy[1]), 0.0, float(table)]
            w.xy, w.bottom = xy.copy(), table
        else:
            raise ValueError(f"step {n}: place type {kind!r}")
        out.append(Step(i, kind, pid, pick_pt, place_pt, came_off, rest))
    return out, world, used_cells


def batches(steps: List[Step]) -> List[List[Step]]:
    """Merge consecutive steps that build one stack (each placed on the object the previous step put
    down, or the same base) into one pick.py call, which then scans all of them first."""
    out = []
    for s in steps:
        prev = out[-1][-1] if out else None
        # pick.py scans a whole batch before moving anything: s may only join if it is already clear
        # then (no earlier pick of the batch came off it) and not picked twice
        if prev is not None and s.place_kind == "object" and int(s.place_id) == prev.pick \
                and all(s.pick != b.pick and b.came_off != s.pick for b in out[-1]):
            out[-1].append(s)
        else:
            out.append([s])
    return out


def batch_targets(batch: List[Step]):
    return {"pick": [s.pick_pt for s in batch], "place": batch[0].place_pt, "rest_h": [s.rest_h for s in batch]}


def plan_task(task, img, text, objects, cells, table, backend="codex", model=None, workdir=None, verbose=True,
              extra_images=None):
    """Ask for a plan; if the scene check rejects it, tell the model why and let it fix the plan (up to
    RETRIES). -> (last answer, resolved steps or None, attempt log). `extra_images`: see gpt_planner.ask."""
    task_text, steps, plan = task, None, None
    log = []
    for attempt in range(1 + RETRIES):
        t0 = time.monotonic()
        plan, raw = gpt_planner.ask(task_text, img, text, model=model, backend=backend, workdir=workdir,
                                    schema=gpt_planner.schema_multi_for(objects, cells),
                                    system=gpt_planner.SYSTEM_MULTI, extra_images=extra_images)
        dt = time.monotonic() - t0
        if verbose:
            print(f"[plan] {backend} answered in {dt:.1f} s: {raw}")
        log.append({"prompt_task": task_text, "answer": plan, "seconds": dt})
        if not plan.get("ok"):
            break
        try:
            steps = simulate(plan["steps"], objects, cells, table)
            break
        except ValueError as e:
            log[-1]["rejected"] = str(e)
            if verbose:
                print(f"[plan] rejected by the scene check: {e}" + ("; asking for a fix" if attempt < RETRIES else ""))
            task_text = (f"{task}\n\nYour previous plan {json.dumps(plan['steps'])} was rejected: {e}. "
                         "Return a corrected plan.")
    return plan, steps, log


# ---------------------------------------------------------------- CLI

def wait_key(img, title, no_window):
    """Show the plan; returns 'y' / other key / None. ENTER or a line in the terminal also works."""
    if no_window:
        return None
    cv2.namedWindow(title, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(title, 1280, 720)
    cv2.imshow(title, img)
    key = None
    try:
        while True:
            k = cv2.waitKey(100)
            if k != -1:
                key = chr(k & 0xFF)
                break
            if cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                break
            if select.select([sys.stdin], [], [], 0)[0]:
                line = sys.stdin.readline().strip()
                key = line[:1] if line else "\n"
                break
    finally:
        cv2.destroyAllWindows()
        for _ in range(3):
            cv2.waitKey(1)
    return key


def draw_plan(img, steps, objects, cells):
    by_id = {o.id: o for o in objects}
    cell_uv = {c.id: c.uv for c in cells}
    for n, s in enumerate(steps, 1):
        a = by_id[s.pick].uv
        b = by_id[int(s.place_id)].uv if s.place_kind == "object" else cell_uv[s.place_id]
        cv2.arrowedLine(img, a, b, (255, 0, 255), 3, tipLength=0.04)
        mid = ((a[0] + b[0]) // 2, (a[1] + b[1]) // 2)
        cv2.putText(img, str(n), mid, cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 6)
        cv2.putText(img, str(n), mid, cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 0, 255), 2)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task", help="the instruction, any language")
    ap.add_argument("--arm", choices=("left", "right"), default="right")
    ap.add_argument("--backend", choices=("codex", "api", "manual", "local"), default="codex")
    ap.add_argument("--model", default=None)
    ap.add_argument("--snapshot", default=None, help="saved snapshot .npz instead of the camera")
    ap.add_argument("--dry-run", action="store_true", help="plan + check + show; do not move")
    ap.add_argument("--yes", action="store_true", help="no confirmation")
    ap.add_argument("--no-window", action="store_true")
    args, pick_args = ap.parse_known_args()  # the rest goes to pick.py (e.g. --vmax 0.4 --views 3)

    run_dir = os.path.join(HERE, "task_runs", time.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(run_dir, exist_ok=True)
    snap = scene_high.Snapshot.load(args.snapshot) if args.snapshot else scene_high.capture(args.arm)
    snap.save(os.path.join(run_dir, "snapshot.npz"))
    objects, cells, table = scene_high.parse(snap, only_reachable=False)  # out-of-reach ones shown in red, not pickable
    img = scene_high.annotate(snap, objects, cells)
    cv2.imwrite(os.path.join(run_dir, "annotated.jpg"), img)
    text = scene_high.describe(objects, cells, notes=True)  # depth notes: measured to help (bench_task --notes)
    print(text)
    if not objects:
        raise SystemExit("no objects found on the table")

    plan, steps, log = plan_task(args.task, img, text, objects, cells, table, args.backend, args.model, run_dir)
    with open(os.path.join(run_dir, "plan.json"), "w") as f:
        json.dump({"task": args.task, "backend": args.backend, "scene": text, "attempts": log}, f, indent=2,
                  ensure_ascii=False)
    if not plan.get("ok"):
        raise SystemExit(f"model declined: {plan.get('message')}")
    if steps is None:
        raise SystemExit("no valid plan after the retries")

    by_id = {o.id: o for o in objects}
    print(f"PLAN ({plan['reason']}):")
    for n, s in enumerate(steps, 1):
        tgt = f"on object {s.place_id} ({by_id[int(s.place_id)].color})" if s.place_kind == "object" \
            else f"on cell {s.place_id}"
        print(f"  {n}. object {s.pick} ({by_id[s.pick].color}) -> {tgt}")
    groups = batches(steps)
    print(f"executed as {len(groups)} pick.py call(s): " + "; ".join(
        "+".join(str(s.pick) for s in g) for g in groups))
    img = draw_plan(img, steps, objects, cells)
    cv2.imwrite(os.path.join(run_dir, "plan.jpg"), img)
    with open(os.path.join(run_dir, "steps.json"), "w") as f:
        json.dump([batch_targets(g) for g in groups], f, indent=2)

    if args.dry_run:
        print(f"dry run (saved in {run_dir}); any key / ENTER / closing the window ends")
        wait_key(img, "task plan - any key closes", args.no_window)
        return
    if not args.yes:
        print("run it? Y in the plan window or y + ENTER here; anything else cancels")
        key = wait_key(img, "task plan - Y = run", args.no_window) if not args.no_window \
            else input("run it? [y/N] ")[:1]
        if (key or "").lower() != "y":
            print("not run")
            return

    for g_i, g in enumerate(groups, 1):
        tpath = os.path.join(run_dir, f"step{g_i}_targets.json")
        with open(tpath, "w") as f:
            json.dump(batch_targets(g), f, indent=2)
        cmd = [sys.executable, os.path.join(HERE, "pick.py"), "--arm", args.arm, "--targets", tpath,
               "--depth", "0.015", "--clearance", "0.015"] + pick_args
        print(f"===== task step {g_i}/{len(groups)}: objects {'+'.join(str(s.pick) for s in g)} =====")
        rc = subprocess.call(cmd)
        if rc != 0:
            raise SystemExit(f"step {g_i} failed (pick.py exit {rc}); stopped - the scene has changed, re-plan")
    print("task done")


if __name__ == "__main__":
    main()
