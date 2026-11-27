"""Describe a pick-and-place task in words; GPT chooses the objects and the place spot; pick.py runs it.

    # default backend: Codex CLI on the ChatGPT subscription (once: codex login, "Sign in with ChatGPT")
    .venv/bin/python pick3d/gpt_pick.py "把红色方块放到绿色方块上"
    .venv/bin/python pick3d/gpt_pick.py "..." --backend manual        # paste into the ChatGPT app yourself
    .venv/bin/python pick3d/gpt_pick.py "..." --backend api           # OPENAI_API_KEY + pip install openai
    .venv/bin/python pick3d/gpt_pick.py "stack both cubes on the right side" --dry-run   # plan only
    .venv/bin/python pick3d/gpt_pick.py --scene-only                  # annotate the scene, no GPT

Steps: D435i snapshot -> numbered objects + free cells (scene_high) -> GPT picks ids (gpt_planner)
-> plan shown and confirmed -> pick.py --targets <plan.json> (wrist scan, grasp, stack). Every
run is saved under pick3d/gpt_runs/<time>/ (snapshot, annotated image, prompt, answer, targets).
The annotated camera image and the scene table are sent to OpenAI (codex / api backends).
"""

import argparse
import json
import os
import select
import subprocess
import sys
import time

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pick3d import gpt_planner, scene_high  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task", nargs="?", default=None, help="the instruction, any language")
    ap.add_argument("--arm", choices=("left", "right"), default="right")
    ap.add_argument("--backend", choices=("codex", "api", "manual", "local"), default="codex",
                    help="codex: ChatGPT subscription via the Codex CLI (default); api: OpenAI API key; "
                         "manual: copy/paste into ChatGPT; local: local Qwen (pick3d/serve_qwen.sh)")
    ap.add_argument("--model", default=None, help="model name (default: codex's own / gpt-4o for api)")
    ap.add_argument("--snapshot", default=None, help="use a saved snapshot .npz instead of the camera")
    ap.add_argument("--scene-only", action="store_true", help="parse + show the scene, do not ask GPT")
    ap.add_argument("--dry-run", action="store_true", help="ask GPT and show the plan; do not move")
    ap.add_argument("--yes", action="store_true", help="run without the confirmation prompt")
    ap.add_argument("--no-window", action="store_true", help="do not open the image window")
    args, pick_args = ap.parse_known_args()  # anything else goes to pick.py (e.g. --vmax 0.4)
    if not args.scene_only and not args.task:
        ap.error("give the task text (or --scene-only)")

    run_dir = os.path.join(HERE, "gpt_runs", time.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(run_dir, exist_ok=True)
    snap = scene_high.Snapshot.load(args.snapshot) if args.snapshot else scene_high.capture(args.arm)
    snap.save(os.path.join(run_dir, "snapshot.npz"))
    objects, cells, table = scene_high.parse(snap, only_reachable=False)  # out-of-reach ones shown in red, not pickable
    img = scene_high.annotate(snap, objects, cells)
    cv2.imwrite(os.path.join(run_dir, "annotated.jpg"), img)
    text = scene_high.describe(objects, cells)
    print(text)
    print(f"(table z {table:.3f} m; saved in {run_dir})")

    def show(title):
        """Show `img` until a key in the window, a line typed in the terminal, or the window is closed.
        Returns the key / first typed character (None: closed or no window). Short waits, so Ctrl+C
        works and a window without focus (e.g. over SSH) cannot hang the script."""
        if args.no_window:
            return None
        cv2.namedWindow(title, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(title, 1280, 720)
        cv2.imshow(title, img)
        key = None
        try:
            while True:
                k = cv2.waitKey(100)
                if k != -1:
                    key = k & 0xFF
                    break
                if cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                    break
                if select.select([sys.stdin], [], [], 0)[0]:
                    line = sys.stdin.readline().strip()
                    key = ord(line[0]) if line else 13
                    break
        finally:
            cv2.destroyAllWindows()
            for _ in range(3):
                cv2.waitKey(1)
        return key

    if args.scene_only:
        show("scene (any key closes)")
        return
    if not objects:
        raise SystemExit("no objects found on the table")

    t0 = time.monotonic()
    plan, raw = gpt_planner.ask(args.task, img, text, model=args.model, backend=args.backend, workdir=run_dir,
                                schema=gpt_planner.schema_for(objects, cells))
    print(f"[gpt] {args.backend}{' ' + args.model if args.model else ''} answered in "
          f"{time.monotonic() - t0:.1f} s: {raw}")
    with open(os.path.join(run_dir, "gpt.json"), "w") as f:
        json.dump({"task": args.task, "backend": args.backend, "model": args.model, "scene": text,
                   "answer": plan}, f, indent=2,
                  ensure_ascii=False)
    try:
        picks, place = gpt_planner.validate(plan, objects, cells)
    except ValueError as e:
        raise SystemExit(f"plan rejected: {e}")
    where = f"on object {place[1].id}" if place[0] == "object" else f"on table cell {place[1].id}"
    print(f"PLAN: pick {', '.join(f'{o.id} ({o.color})' for o in picks)} -> {where}   ({plan['reason']})")

    for k, o in enumerate(picks):  # highlight the chosen ones
        cv2.putText(img, f"#{k + 1}", (o.uv[0] + 20, o.uv[1] - 20), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 0, 255), 3)
    cv2.drawMarker(img, place[1].uv, (255, 0, 255), cv2.MARKER_STAR, 40, 3)
    cv2.putText(img, "PLAN: " + ", ".join(f"#{k + 1}=obj {o.id}" for k, o in enumerate(picks)) + f" -> {where}",
                (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 0, 255), 3)
    cv2.imwrite(os.path.join(run_dir, "plan.jpg"), img)

    targets = gpt_planner.to_targets(picks, place)
    tpath = os.path.join(run_dir, "targets.json")
    with open(tpath, "w") as f:
        json.dump(targets, f, indent=2)
    print(f"plan image {os.path.join(run_dir, 'plan.jpg')}")
    if args.dry_run:
        print(f"dry run: targets in {tpath}\n(any key in the window, ENTER here, or close the window)")
        show("GPT plan - any key closes")
        return
    if not args.yes:
        if args.no_window:
            ok = input("run it? [y/N] ").strip().lower() == "y"
        else:
            print("run it? Y in the plan window or type y + ENTER here; anything else / closing the window cancels")
            ok = show("GPT plan - Y = run, other key = cancel") in (ord("y"), ord("Y"))
        if not ok:
            print("not run")
            return
    cmd = [sys.executable, os.path.join(HERE, "pick.py"), "--arm", args.arm, "--targets", tpath,
           "--depth", "0.015", "--clearance", "0.015"] + pick_args
    print("running:", " ".join(cmd))
    raise SystemExit(subprocess.call(cmd))


if __name__ == "__main__":
    main()
