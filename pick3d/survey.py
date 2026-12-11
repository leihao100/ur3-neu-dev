"""One look at every object before a task: the arm visits each object once, takes ONE wrist depth shot
from straight above it (the scan pick.py does with --views 1) and plans its grasp. pick.py then takes
those poses as "known" targets and grasps without scanning.

    .venv/bin/python pick3d/survey.py --arm right --targets survey_targets.json --out survey.json
    .venv/bin/python pick3d/survey.py --arm right --targets survey_targets.json --plan-only   # no motion

targets (this arm's base frame; written by the agent adapter from the top-camera scene):
    {"objects": [{"id": 5, "point": [x, y, h, z], "rest_h": 0.0}, ...],     to look at (h = top above the
                                                                           table, z = top in the base frame)
     "obstacles": [[x, y, h], ...]}                                        everything on the table (tops)
out: {"status": "done" | "partial", "objects": {"5": {"T_grasp", "width", "width_alt", "top_z", "bottom_z",
      "table_z", "size", "height", "xy_shift"} | {"error": why}}}

Path between two looks: a look pose keeps the fingertips only ~4-5 cm above its object, so the arm
travels at the height of whatever stands near the straight line between two looks (+ TRANSIT_CLEAR),
and an object standing next to a taller one is looked at from higher up. An object whose look or transit
is outside the reach model is skipped (pick.py scans it when it is picked).
"""

import argparse
import dataclasses
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pick3d import guard, ur3_reach  # noqa: E402

CORRIDOR = 0.10  # m; an obstacle this close to the straight line between two looks is flown over
#                  (open jaw radius ~7.5 cm + position error of the top camera)
TRANSIT_CLEAR = 0.04  # m; fingertips above the obstacles on the way (pick.LOOK_TIP_CLEAR)
NEAR = 0.12  # m; an obstacle this close to a look pose raises it
LOOK_CLEAR = 0.04  # m; fingertips above everything near the look pose
HEIGHT_TOL = 0.025  # m; the wrist-measured top must agree with the top camera's this well
FAR = 0.5  # m; wrist depth range used by the scan (WristDepth far)
RELOOK = 0.025  # m; found this far from where it was looked for: one more shot straight above it (seen off to
#                the side it is partly hidden by the fingers / its own side: its footprint and centre are off)
SHIFT_MAX = 0.12  # m; a wrist-vs-top-camera shift larger than this is no calibration drift (not followed)
BASE_KEEP = ur3_reach.INNER + 0.03  # m; a transit line closer to the base axis than this...
BASE_ROUND = ur3_reach.INNER + 0.08  # ...gets a waypoint this far out, on the side it passes


def look_for(point, obstacles, T_tcp_cam, pose_now, pick):
    """Look pose (TCP) above `point`, raised if something near it stands taller. -> pose or raises."""
    point = np.asarray(point, float)
    if not hasattr(pick, "LOOK_CAM_DISTS_DEFAULT"):
        pick.LOOK_CAM_DISTS_DEFAULT = tuple(pick.LOOK_CAM_DISTS)
    extra = 0.0
    for _ in range(3):  # the TCP is offset from the point, so "near the look pose" depends on its height
        dists = tuple(d + extra for d in pick.LOOK_CAM_DISTS_DEFAULT)
        if dists[0] + point[2] > FAR:  # the table must stay in depth range (for its plane)
            raise RuntimeError("something next to it stands too tall to look at it from above")
        pick.LOOK_CAM_DISTS = dists
        look = pick.look_pose_for(point, T_tcp_cam, pose_now)
        tall = [o[2] for o in obstacles if np.hypot(o[0] - look[0], o[1] - look[1]) < NEAR]
        need = (max(tall) + LOOK_CLEAR - look[2]) if tall else 0.0
        if need <= 1e-3:  # (1 mm: the look point shifts a little as it rises)
            return look
        extra += need
    return look


def transit(a, b, obstacles):
    """Poses from look/pose a to b (orientation of b on the way): straight, or up to the height of the
    obstacles near the line, across, and down. -> (list of poses ending with b, transit z)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ab = b[:2] - a[:2]
    tops = []
    for o in obstacles:
        u = float(np.clip(((np.asarray(o[:2]) - a[:2]) @ ab) / max(ab @ ab, 1e-9), 0.0, 1.0))
        if np.linalg.norm(np.asarray(o[:2]) - (a[:2] + u * ab)) < CORRIDOR:
            tops.append(o[2])
    z = max([a[2], b[2]] + [t + TRANSIT_CLEAR for t in tops])
    # the arm's own base column: a line passing too close to the base axis goes round it instead - along an
    # arc BASE_ROUND from the axis, on the FRONT side (through -y), never behind the base
    u0 = float(np.clip((-a[:2] @ ab) / max(ab @ ab, 1e-9), 0.0, 1.0))
    mid = []
    if np.linalg.norm(a[:2] + u0 * ab) < BASE_KEEP and 0.0 < u0 < 1.0:
        ta, tb = (np.arctan2(p[1], p[0]) for p in (a, b))
        # angles from the front (-y), in -180..180: going from one to the other never crosses the back (+-180)
        ta, tb = ((t + np.pi / 2 + np.pi) % (2 * np.pi) - np.pi for t in (ta, tb))
        for t in np.linspace(ta, tb, max(2, int(np.ceil(abs(tb - ta) / np.radians(35))) + 1))[1:-1]:
            m = b.copy()
            m[:2], m[2] = BASE_ROUND * np.array([np.cos(t - np.pi / 2), np.sin(t - np.pi / 2)]), z
            mid.append(m.tolist())
    if not mid and z <= max(a[2], b[2]) + 1e-4 and (not tops or max(tops) + TRANSIT_CLEAR <= min(a[2], b[2])):
        return [b.tolist()], float(min(a[2], b[2]))
    up_a, up_b = a.copy(), b.copy()
    up_a[2] = up_b[2] = z
    way, last = [], a
    for p in [up_a] + [np.asarray(m) for m in mid] + [up_b, b]:  # no zero-length legs
        if np.linalg.norm(p[:3] - last[:3]) > 1e-3 or p is b:
            way.append(p.tolist())
            last = p
    return way, float(z)


def reach_problem(poses, start=None):
    """'' if every (vertical-tool) pose is inside the reach model and in front of the base line, and no leg
    (from `start`) cuts through the base column; else why not."""
    pts = ([np.asarray(start, float)] if start is not None else []) + [np.asarray(p, float) for p in poses]
    for p, q in zip(pts[:-1], pts[1:]):
        d = q[:2] - p[:2]
        u = float(np.clip((-p[:2] @ d) / max(d @ d, 1e-9), 0.0, 1.0))
        if np.linalg.norm(p[:2] + u * d) < ur3_reach.INNER:
            return "the way passes through the arm's own base column"
    for p in poses:
        why = guard.point_problem(p, "a point of the way")
        if why:
            return why
        r, lim = float(np.hypot(p[0], p[1])), ur3_reach.table_limit(p[2])  # the limit shrinks with the height
        if r < ur3_reach.INNER:
            return f"{r:.2f} m from the base axis, inside the base column"
        if r > lim:
            return f"{r:.2f} m from the base at z {p[2]:.2f} m (limit there {lim:.2f} m)"
    return ""


def plan(objects, obstacles, start_pose, T_tcp_cam, pick):
    """Visit order (nearest next) with the look pose and the way there for every object.
    -> [{"id", "look", "via": poses, "z"} | {"id", "skip": why}], the way back to the start."""
    obstacles = [list(map(float, o)) for o in obstacles]
    todo, out = list(objects), []
    here = np.asarray(start_pose, float)
    while todo:
        o = min(todo, key=lambda o: np.hypot(o["point"][0] - here[0], o["point"][1] - here[1]))
        todo.remove(o)
        pt = np.asarray(o["point"], float)
        why = guard.point_problem(pt, "it")
        if why:
            out.append({"id": o["id"], "skip": why})
            continue
        try:
            look = look_for(pt[[0, 1, 3]], obstacles, T_tcp_cam, here.tolist(), pick)
        except RuntimeError as e:
            out.append({"id": o["id"], "skip": str(e)})
            continue
        via, z = transit(here, look, obstacles)
        why = reach_problem(via, here)
        if why:
            out.append({"id": o["id"], "skip": f"look / way there out of reach: {why}"})
            continue
        out.append({"id": o["id"], "look": list(look), "via": via, "z": z, "point": pt.tolist(),
                    "rest_h": float(o.get("rest_h") or 0.0)})
        here = np.asarray(look, float)
    back, _ = transit(here, start_pose, obstacles)
    return out, back


def relook(found, m, point, obstacles, T_tcp_cam, rtde_r, mover, pick):
    """Move the camera straight above `found` (the first reading of the object) -> True, or None when that
    look or the way there is out of reach / the move fails (the first reading is kept)."""
    target = np.array([found[0], found[1], float(m["top_z"])])
    now = rtde_r.getActualTCPPose()
    try:
        look = look_for(target, obstacles, T_tcp_cam, now, pick)
    except RuntimeError:
        return None
    way, _ = transit(now, look, obstacles)
    if reach_problem(way, now) or guard.point_problem(np.r_[found[:2], point[2:]], "it"):
        return None
    if not mover.go([mover.travel(p) for p in way[:-1]] + [mover.travel(way[-1], stop=True)], "look again"):
        return None
    return True


def measure(pcd, point, R_ref, rest_h, depth, clearance, pick):
    """One object from a wrist cloud (base frame): its grasp and geometry, as pick.py plans it.
    Raises RuntimeError when it is not found or does not match the top camera's height."""
    from pick3d import insert
    point = np.asarray(point, float)
    small = 0.005 <= point[2] < insert.SMALL_H  # a small part (a 2 cm nut): lower floors, grasped low
    obj, table_z, plane = pick.find_object(pcd, point[:2], expect_h=float(point[2]) if point[2] >= 0.005 else None,
                                           small=small)
    info = {}
    T, width, top_z = pick.plan_grasp(obj, table_z, R_ref, depth, pick.grasp_clearance(obj, table_z, clearance), 0.0,
                                      plane=plane, info=info, scene=np.asarray(pcd.points))
    h = float(top_z - table_z)
    if abs(h - point[2]) > HEIGHT_TOL:
        raise RuntimeError(f"top {h * 100:.1f} cm above the table, the top camera saw {point[2] * 100:.1f} cm: "
                           "not the same object?")
    bottom_z = float(table_z + (max(0.0, rest_h - pick.REST_MARGIN) if rest_h > pick.TABLE_SNAP else 0.0))
    return {"T_grasp": T.tolist(), "width": float(width), "width_alt": info.get("width_alt"), "round": bool(info.get("round")),
            "top_z": float(top_z), "bottom_z": bottom_z, "table_z": float(table_z),
            "size": sorted([float(width), float(info.get("width_alt") or width)], reverse=True),
            "height": float(top_z - bottom_z), "graspable": bool(width <= pick.MAX_GRASP_WIDTH),
            "xy_shift": float(np.linalg.norm(T[:2, 3] - point[:2])), "pocket": _pocket(obj, insert)}


def _pocket(obj, insert):
    """A square pocket in the object's top surface (a block a small part goes into), or None."""
    P = np.asarray(obj.points)
    bt = insert.block_top(P)
    if bt is None or np.ptp(P[:, 0]) < 0.03:
        return None
    pk = insert.pocket(P, bt[0], bt[1])
    if pk is None:
        return None
    return {"xy": pk["xy"].tolist(), "size_mm": float(np.mean(pk["size"]) * 1000),
            "depth_mm": None if pk["floor"] is None else float((bt[0] - pk["floor"]) * 1000)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", choices=["left", "right"], default="right")
    ap.add_argument("--targets", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--plan-only", action="store_true", help="print the look poses and the way; nothing moves")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--depth", type=float, default=0.020)
    ap.add_argument("--clearance", type=float, default=0.008)
    ap.add_argument("--scan-settle", type=float, default=None)
    ap.add_argument("--handeye", default=None)
    ap.add_argument("--no-rsi", action="store_true", help="do not apply the corrections learned by pick3d/rsi.py")
    args, _ = ap.parse_known_args()  # other pick.py options of the agent's pick_args are not for the survey
    from rtde_receive import RTDEReceiveInterface
    from bimanual.config import DEFAULT_RUN_CONFIG
    from pick3d import motion, pick
    pick.VIEW_OFFSETS = pick.VIEW_OFFSETS_1  # one shot at the look pose
    if args.scan_settle is not None:
        pick.SCAN_SETTLE_S = args.scan_settle
    with open(args.targets) as f:
        tg = json.load(f)
    here = os.path.dirname(os.path.abspath(__file__))
    arm_cfg = getattr(DEFAULT_RUN_CONFIG, args.arm)
    with open(args.handeye or os.path.join(here, f"handeye_{args.arm}.json")) as f:
        T_tcp_cam = np.linalg.inv(pick.pose_to_T(pick.TCP_OFFSET)) @ np.array(json.load(f)["T_flange_cam"])
    z_offset, xy_offset = 0.0, (0.0, 0.0)  # the corrections pick.py applies to its scans
    if os.path.exists(pick.z_offset_file(args.arm)):
        with open(pick.z_offset_file(args.arm)) as f:
            z_offset = float(json.load(f)["z_offset"])
    if os.path.exists(pick.xy_offset_file(args.arm)):
        with open(pick.xy_offset_file(args.arm)) as f:
            d = json.load(f)
            xy_offset = (float(d["dx"]), float(d["dy"]))
    from pick3d import rsi
    learned = (0.0, 0.0) if args.no_rsi else rsi.grasp_offset(args.arm)  # as pick.py (pick3d/rsi.py)
    xy_offset = (xy_offset[0] + learned[0], xy_offset[1] + learned[1])

    rtde_r = RTDEReceiveInterface(arm_cfg.robot_host)
    if args.plan_only:  # the flange pose -> the fingertip pose, without touching the controller's TCP
        from pick3d import ur3_ik
        start = pick.T_to_pose(ur3_ik.fk(np.array(rtde_r.getActualQ()), pick.pose_to_T(pick.TCP_OFFSET)))
        views, back = plan(tg["objects"], tg.get("obstacles", []), start, T_tcp_cam, pick)
        for v in views:
            print(f"object {v['id']}: " + (f"SKIPPED - {v['skip']}" if "skip" in v else
                  f"look from {np.round(v['look'][:3], 3).tolist()}, way there at z >= {v['z']:.3f} m "
                  f"({len(v['via'])} leg(s))"))
        return
    from rtde_control import RTDEControlInterface
    from bimanual.gripper import DHGripper
    rtde_c = RTDEControlInterface(arm_cfg.robot_host)
    rtde_c.setTcp(pick.TCP_OFFSET)
    time.sleep(0.1)
    start = rtde_r.getActualTCPPose()
    R_ref = pick.pose_to_T(start)[:3, :3]  # grasps are planned for the wrist yaw the arm starts with
    views, back = plan(tg["objects"], tg.get("obstacles", []), start, T_tcp_cam, pick)
    result = {"arm": args.arm, "status": "running", "objects": {}, "time": time.strftime("%Y-%m-%d %H:%M:%S"),
              "xy_offset": [float(xy_offset[0]), float(xy_offset[1])]}
    mover = motion.Mover(rtde_c, rtde_r, motion.Profile().scaled(args.speed), host=arm_cfg.robot_host,
                         tcp=pick.TCP_OFFSET, arm=args.arm)  # arm: every move passes the motion guard
    gripper = DHGripper(dataclasses.replace(arm_cfg.gripper, open_position=pick.OPEN_POSITION))
    gripper.ensure_initialized()
    gripper.open_jaw()  # the gripper pixel mask was made with the jaw open
    cam = pick.WristDepth(getattr(DEFAULT_RUN_CONFIG.cameras, f"cam_{args.arm}_wrist"),
                          os.path.join(here, f"gripper_mask_{args.arm}.png"))
    t0, tables, moved, failed, shifts = time.monotonic(), [], True, 0, []
    obstacles = [list(map(float, o)) for o in tg.get("obstacles", [])]
    try:
        if not mover.unwind():  # a wrist wound by a full turn or more: undone before the looks
            raise RuntimeError("the last wrist joint is wound up and could not be turned back; "
                               "scripts/ur3_real.sh home")
        for v in views:
            oid = str(v["id"])
            if "skip" in v:
                result["objects"][oid] = {"error": v["skip"]}
                print(f"[survey] object {oid}: skipped - {v['skip']}")
                continue
            # the top camera's drift as measured so far (each wrist reading minus its photo position): the
            # later looks and searches follow it, so a camera some cm off still finds its objects
            d = np.median(shifts, axis=0) if shifts else np.zeros(2)
            point = np.array(v["point"], float)
            point[:2] += d
            look_v = list(map(float, v["look"]))
            look_v[0] += float(d[0])
            look_v[1] += float(d[1])
            if shifts:
                print(f"[survey] object {oid}: looked for {np.linalg.norm(d) * 1000:.0f} mm from the top camera's "
                      f"position (the shift measured on {len(shifts)} object(s))")
            # from where the arm really is (an earlier look may have been skipped or not reached)
            now = rtde_r.getActualTCPPose()
            way, _ = transit(now, look_v, obstacles)
            why = reach_problem(way, now)
            if why:
                result["objects"][oid] = {"error": f"way there out of reach: {why}"}
                print(f"[survey] object {oid}: skipped - way there out of reach: {why}")
                continue
            if not mover.go([mover.travel(p) for p in way[:-1]] + [mover.travel(way[-1], stop=True)],
                            f"to object {oid}"):
                result["objects"][oid] = {"error": "the move to its look pose failed"}
                print(f"[survey] object {oid}: the move to its look pose failed")
                failed += 1
                if failed >= 2:  # not a single awkward pose: stop asking the arm to move
                    moved = False
                    break
                continue
            try:
                pcd, look = pick.scan(mover, rtde_r, cam, T_tcp_cam, z_offset, xy_offset=xy_offset,
                                      focus_xy=point[:2])
                m = measure(pcd, point, R_ref, v["rest_h"], args.depth, args.clearance, pick)
                found = np.array(m["T_grasp"])[:3, 3]
                off = float(np.linalg.norm(found[:2] - point[:2]))
                if off > RELOOK:
                    again = relook(found, m, point, obstacles, T_tcp_cam, rtde_r, mover, pick)
                    if again is not None:
                        print(f"[survey] object {oid}: found {off * 1000:.0f} mm from where it was looked for: "
                              "one more shot straight above it")
                        point2 = point.copy()
                        point2[:2] = found[:2]
                        pcd, look = pick.scan(mover, rtde_r, cam, T_tcp_cam, z_offset, xy_offset=xy_offset,
                                              focus_xy=point2[:2])
                        m = measure(pcd, point2, R_ref, v["rest_h"], args.depth, args.clearance, pick)
            except RuntimeError as e:
                result["objects"][oid] = {"error": str(e)}
                print(f"[survey] object {oid}: {e}")
                continue
            m["xy_shift"] = float(np.linalg.norm(np.array(m["T_grasp"])[:2, 3] - np.asarray(v["point"][:2], float)))
            sh = np.array(m["T_grasp"])[:2, 3] - np.asarray(v["point"][:2], float)
            if np.linalg.norm(sh) <= SHIFT_MAX:
                shifts.append(sh)
            result["objects"][oid] = m
            tables.append(m["table_z"])
            print(f"[survey] object {oid}: {m['size'][0] * 100:.1f} x {m['size'][1] * 100:.1f} cm, "
                  f"{m['height'] * 100:.1f} cm tall, grasp width {m['width'] * 1000:.0f} mm, "
                  f"{m['xy_shift'] * 1000:.0f} mm from the top camera's position")
        if moved:
            now = rtde_r.getActualTCPPose()
            way, _ = transit(now, start, obstacles)
            if not mover.go([mover.travel(p) for p in way[:-1]] + [mover.travel(way[-1], stop=True)],
                            "back to the start pose"):
                moved = False
        ok = [o for o in result["objects"].values() if "error" not in o]
        result["status"] = "done" if moved else "partial"
        result["seconds"] = time.monotonic() - t0
        if shifts:
            result["top_shift"] = np.median(shifts, axis=0).tolist()
        if tables:
            result["table_z"] = float(np.median(tables))
            with open(pick.table_file(args.arm), "w") as f:
                json.dump({"table_z": result["table_z"], "table_z_raw": result["table_z"] - z_offset,
                           "z_offset": z_offset, "time": time.strftime("%Y-%m-%d %H:%M:%S")}, f)
        print(f"[survey] {args.arm} arm: {len(ok)} of {len(views)} object(s) measured in {result['seconds']:.0f} s"
              + ("" if moved else "; a move failed - stopped there"))
    except BaseException as e:
        result.update(status="failed", error=f"{type(e).__name__}: {e}")
        raise
    finally:
        if args.out:
            with open(args.out, "w") as f:
                json.dump(result, f, indent=1)
        cam.stop()
        gripper.shutdown()
        rtde_c.stopScript()
    if not moved:
        sys.exit(2)


if __name__ == "__main__":
    main()
