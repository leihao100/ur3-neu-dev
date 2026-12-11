"""Pick one object and put it on another, chosen by colour (or scene id) - no model, no clicking.

    .venv/bin/python pick3d/color_pick.py red yellow                       # red object onto the yellow one
    .venv/bin/python pick3d/color_pick.py red yellow --fine-grasp --fine-place
    .venv/bin/python pick3d/color_pick.py 3 yellow --dry-run               # object 3 of the scene table
    .venv/bin/python pick3d/color_pick.py red table:0.30,-0.10             # onto the table at (x, y), base frame
    .venv/bin/python pick3d/color_pick.py 5 blue --insert                  # small part 5 into the blue block's pocket

One D435i snapshot -> the scene table (scene_high, as task_pick prints it) -> the two objects by colour
(names as in the table: red, pink, orange, yellow, green, cyan, blue, purple, white, gray, black, wood) or
by id -> shown and confirmed -> one `pick.py --targets` call (the wrist camera scans both, as with --click).
Everything after the two names goes to pick.py. A colour must name exactly one object; otherwise the
candidates are listed and an id is asked for. Runs are saved in pick3d/task_runs/<time>_color/.
"""

import argparse
import json
import os
import subprocess
import sys
import time

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pick3d import scene_high  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def choose(objects, key, what):
    """The object `key` names (an id or a colour) -> SceneObject; SystemExit with the candidates otherwise."""
    if key.isdigit():
        hit = [o for o in objects if o.id == int(key)]
    else:
        hit = [o for o in objects if o.color == key.lower()]
    if len(hit) == 1:
        return hit[0]
    if not hit:
        raise SystemExit(f"no object for {what} '{key}'; colours in the scene: "
                         + ", ".join(sorted({o.color for o in objects})))
    raise SystemExit(f"{len(hit)} objects are '{key}' (ids " + ", ".join(str(o.id) for o in hit)
                     + f"); give the {what} by id")


def point(o, table):
    return [float(o.xy[0]), float(o.xy[1]), float(o.z_top - table), float(o.z_top)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pick", help="colour or id of the object to pick")
    ap.add_argument("place", help="colour or id of the object to put it on, or table:x,y (m, base frame)")
    ap.add_argument("--arm", choices=("left", "right"), default="right")
    ap.add_argument("--dry-run", action="store_true", help="show the choice; do not move")
    ap.add_argument("--yes", action="store_true", help="no confirmation")
    ap.add_argument("--snapshot", default=None, help="a saved snapshot .npz instead of the camera (with --dry-run)")
    args, pick_args = ap.parse_known_args()

    run_dir = os.path.join(HERE, "task_runs", time.strftime("%Y%m%d_%H%M%S") + "_color")
    os.makedirs(run_dir, exist_ok=True)
    snap = scene_high.Snapshot.load(args.snapshot) if args.snapshot else scene_high.capture(args.arm)
    snap.save(os.path.join(run_dir, "snapshot.npz"))
    objects, cells, table = scene_high.parse(snap, only_reachable=False, small="--insert" in pick_args)
    cv2.imwrite(os.path.join(run_dir, "annotated.jpg"), scene_high.annotate(snap, objects, cells))
    print(scene_high.describe(objects, cells))
    if not objects:
        raise SystemExit("no objects found on the table")

    a = choose(objects, args.pick, "object to pick")
    if not a.reachable:
        raise SystemExit(f"object {a.id} ({a.color}) is out of the {args.arm} arm's reach")
    if a.flat:
        raise SystemExit(f"object {a.id} ({a.color}) is a flat plate: too low to grasp")
    above = [o for o in objects if o.on is a]
    if above:
        raise SystemExit(f"object {a.id} ({a.color}) has object {above[0].id} ({above[0].color}) on top of it")
    if args.place.lower().startswith("table:"):
        x, y = (float(v) for v in args.place.split(":", 1)[1].split(","))
        place, where = [x, y, 0.0, float(table)], f"the table at ({x:.3f}, {y:.3f})"
    else:
        b = choose(objects, args.place, "object to put it on")
        if b is a:
            raise SystemExit("the object cannot go onto itself")
        if not b.reachable:
            raise SystemExit(f"object {b.id} ({b.color}) is out of the {args.arm} arm's reach")
        on_b = [o for o in objects if o.on is b]
        if on_b:
            raise SystemExit(f"object {b.id} ({b.color}) already has object {on_b[0].id} ({on_b[0].color}) on it")
        place, where = point(b, table), f"object {b.id} ({b.color}, top {b.height * 100:.1f} cm)"
    targets = {"pick": [point(a, table)], "place": place, "rest_h": [float(a.bottom)]}
    tpath = os.path.join(run_dir, "targets.json")
    with open(tpath, "w") as f:
        json.dump(targets, f, indent=2)
    cmd = [sys.executable, os.path.join(HERE, "pick.py"), "--arm", args.arm, "--targets", tpath,
           "--depth", "0.015", "--clearance", "0.015"] + pick_args
    print(f"PLAN: object {a.id} ({a.color}) -> {where}")
    print("pick.py " + " ".join(cmd[2:]))
    if args.dry_run:
        print(f"dry run (saved in {run_dir})")
        return
    if not args.yes and input("run it? [y/N] ").strip().lower()[:1] != "y":
        print("not run")
        return
    raise SystemExit(subprocess.call(cmd))


if __name__ == "__main__":
    main()
