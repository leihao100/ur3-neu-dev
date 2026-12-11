"""Pick from fused wrist-D405 point clouds: vertical gripper, slanted (curved) reach/carry/retreat paths.

Either click in the top D435i image (the arm goes to look at the object by itself):

    .venv/bin/python pick3d/pick.py --arm right --click     # click the object, then the place spot

or freedrive the arm to a look pose ~25 cm above the object (largest object in view is picked), then:

    .venv/bin/python pick3d/pick.py --arm right --dry-run   # look at the grasp + path, robot does not move
    .venv/bin/python pick3d/pick.py --arm right             # scan + pick
    .venv/bin/python pick3d/pick.py --arm right --reach curve         # curved reach via a point above the object
    .venv/bin/python pick3d/pick.py --arm right --reach box           # old up-over-down boxy paths (= --straight)
    .venv/bin/python pick3d/pick.py --arm right --tilt 30             # lean the gripper too (default 0)

Pipeline: scan N views (TCP shifted in x/y) -> fuse in base frame -> RANSAC table
plane -> DBSCAN objects -> PCA grasp, leaned outward from the base by --tilt -> one curved,
blended reach that ends coming in along the tool axis -> DH gripper.
The TCP is set here (TCP_OFFSET), the pendant TCP is ignored; calib_handeye.py gives flange->camera.
"""

import argparse
import dataclasses
import json
import os
import sys
import time

import cv2
import numpy as np
import open3d as o3d
import pyrealsense2 as rs
from rtde_control import RTDEControlInterface
from rtde_receive import RTDEReceiveInterface

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bimanual.config import DEFAULT_RUN_CONFIG  # noqa: E402
from bimanual.gripper import DHGripper  # noqa: E402
from pick3d import arm_home, fine_grasp, fine_place, fusion, guard, insert, motion, rs_util, rsi, ur3_ik, ur3_reach  # noqa: E402

GRIP_STATE_CAUGHT = 2
# Flange -> fingertip (m / rotvec), measured at 500 permille (~72 mm). The AG-105-145 linkage
# moves the tips: 203.9 mm fully open (datasheet), ~215 mm at 40-72 mm, ~211 mm closed. So the
# open approach is ~11 mm higher than this TCP and the tips drop to it as the jaws close.
TCP_OFFSET = [0.0, 0.0, 0.215, 0.0, 0.0, 0.0]
# Jaw position while scanning/approaching: 1000 permille = full 145 mm stroke. The gripper
# mask (make_gripper_mask.py) must be made at the same opening.
OPEN_POSITION = 1000
WRIST_W, WRIST_H = 1280, 720  # wrist D405 scan resolution
WRIST_PRESET = "Default"  # D405 preset; measured: Default 80% fill, 0.16 mm local noise; High Accuracy only 30% fill (no emitter)
GRIP_FORCE = 100  # %, DH AG range 20-100; also sets the jaw speed (the AG series has no speed register)
# Tool axis the jaws close along; check with the gripper on the pendant (TCP x or y).
CLOSE_AXIS = "y"
TOP_BAND = 0.008  # m; top-face candidates: within this of the highest points
TOP_RANSAC = 0.0025  # m; top-face plane inlier distance (views a few mm apart still fit)
TOP_MIN_PTS = 80
TOP_MAX_TILT_DEG = 10.0  # the face must be roughly parallel to the table
SQUARE_RATIO = 1.25  # long/short side below this: either side may be gripped (least wrist turn wins)
MAX_GRASP_WIDTH = 0.140  # m; physical limit only (145 mm stroke)
VIEW_OFFSETS = [(0, 0), (0.04, 0), (-0.04, 0), (0, 0.04), (0, -0.04)]  # m, TCP shifts in base x/y
VIEW_OFFSETS_3 = [(0, 0), (0.04, 0), (-0.04, 0)]  # --views 3: two scan hops per object instead of four
VIEW_OFFSETS_1 = [(0, 0)]  # --views 1: one depth shot at the look pose, no scan hops
# Speeds/accelerations/blending live in motion.py; only the last APPROACH_DIST before
# contact / set-down runs at the slow approach limits.
APPROACH_DIST = 0.02
SCAN_SETTLE_S = 0.3  # after each scan stop, before grabbing frames
GRIP_STATE_MOVING = 0
PRE_CLEAR = 0.08  # m; pre-grasp fingertip height above the object top (along the tool axis)
PAD_MID = 0.010  # m; the pad contact is this far behind the fingertip along the tool axis
FINGER_THICK = 0.014  # m; a finger's thickness along the closing direction (pad to its outer face)
FINGER_ZONE_PTS = 25  # scan points (2 mm voxels) in a finger's landing zone above which it is not free
FINGER_HALF = 0.0105  # m; half the 21 mm finger width: how far a tilted tip's low corner sticks out
REACH_SAMPLES = 6  # Bezier samples of the reach curve (each a blended moveL waypoint)
ROT_DONE = 0.7  # the wrist reaches the grasp orientation by this fraction of the reach
REACH_MIN_CLEAR = 0.02  # m; reach samples before the last one stay this far above the object top
LOOK_CAM_DISTS = (0.24, 0.26)  # m; wrist camera to the clicked object top, tried in order (lower look = less rise)
LOOK_SLACK_OK = 0.02  # m; reach margin at which the look pose keeps the current wrist yaw
LOOK_TIP_CLEAR = 0.04  # m; min fingertip height above the clicked object top at the look pose / scan views
TIP_FILTER_MARGIN = 0.005  # m; scan points above (fingertip z - this) are the gripper, dropped
MIN_OBJ_PTS = 150  # a cluster needs this many points (2 mm voxels) to count as an object
MIN_OBJ_HEIGHT = 0.01  # m; ...and to rise this far above the table
SMALL_OBJ_PTS, SMALL_OBJ_HEIGHT = 40, 0.006  # the same for a small part (find_object(small=True))
PICK_MERGED = 0.10  # m; a target cluster wider than this is several objects merged...
PICK_CROP = 0.055  # m; ...and is cropped to this radius around the clicked object
PICK_FACE_TRY = 0.06  # m; a cluster wider than this is checked for several top faces (two cubes touching: 9.6 cm)
FACE_BAND = 0.006  # m; points this close in height to the top at the click belong to that top face
PICK_SNAP = 0.06  # m; the scanned cluster centroid must be this close to the clicked point
OBJ_MIN_EXPECT = 0.01  # m; a pick point's height below this is not a top-camera height (none given)
PICK_HEIGHT_TIE = 0.008  # m; of those, heights within this of the best fit count as equal (the nearest wins)
PICK_HEIGHT_MATCH = 0.025  # m; with the top camera's height of the object: candidates whose top is this close
# to it come first, and with none the scan stops (2026-12-09: the top camera ~6 cm off, a 1.7 cm speck 3 mm
# nearer the point than the 7.9 cm cylinder was taken as the base - the object went down next to it)
JAW_OPEN = 0.145  # m; finger gap at OPEN_POSITION 1000 (full stroke)
PRE_OPEN_MARGIN = 0.025  # m; jaw pre-set to object width + this before a grasp / after a release:
#                         the fingers then close ~12 mm each instead of ~40 mm from fully open
LINE_SIDE_MARGIN = 0.010  # m; kept between an open finger and the object while sliding in sideways
LINE_LIFT = 0.04  # m; --path line: vertical lift off the table / release before the straight leg
CARRY_SAMPLES = 8  # Bezier samples of the carry / retreat curves (streamed, so more samples cost nothing)
ROUND_FILL, ROUND_ASPECT = 0.88, 1.12  # a top face is round below this share of its rectangle (disc 0.785,
# square 1.0) and with its sides this close to each other
JAW_HELD_MIN = 0.55  # a caught object holds the jaw at >= this fraction of its measured width (real grasps:
# 0.77-0.81, the reading is ~11 mm under the width; a cube caught by a corner: 0.29, run of 2026-11-16 18:29)
RELEASE_CLEAR = 0.01  # m; after a release the fingertips rise this far above the object's top before moving sideways
RETREAT_RISE = 0.06  # m; retreat curve control point straight above the release pose
CARRY_ARC = 0.04  # m; min control-point height of the carry arc above its end points
CARRY_ARC_RATIO = 0.3  # ...and at least this fraction of the horizontal carry distance


def pose_to_T(pose):
    T = np.eye(4)
    T[:3, :3] = cv2.Rodrigues(np.asarray(pose[3:], dtype=np.float64))[0]
    T[:3, 3] = pose[:3]
    return T


def T_to_pose(T):
    return list(T[:3, 3]) + list(cv2.Rodrigues(T[:3, :3])[0].ravel())


class WristDepth:
    def __init__(self, serial, mask_path, width=WRIST_W, height=WRIST_H, preset=WRIST_PRESET):
        # Gripper fingers in view (make_gripper_mask.py); 255 = drop the pixel.
        self.keep = None
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE) if os.path.exists(mask_path) else None
        if mask is None:
            print(f"WARNING: no gripper mask {mask_path}; fingers may be fused into the object")
        self.pipe = rs.pipeline()
        cfg = rs.config()
        cfg.enable_device(serial)
        # 1280x720: focal length 645 vs 385 px at 640x480 -> ~1.7x finer depth (RMS ~0.43 vs ~0.71 mm at 25 cm).
        cfg.enable_stream(rs.stream.depth, width, height, rs.format.z16, 30)
        cfg.enable_stream(rs.stream.color, width, height, rs.format.rgb8, 30)
        profile = rs_util.start(self.pipe, cfg, serial)
        ds = profile.get_device().first_depth_sensor()
        # The D405 had been left in manual exposure 12000 / gain 48 (noisier depth): back to auto
        # exposure at base gain, and a preset that rejects doubtful depth (fewer flying pixels).
        got = rs_util.set_preset(ds, preset) if preset else "unchanged"
        opts = rs_util.set_options(ds, gain=16, enable_auto_exposure=1)
        print(f"wrist D405 {width}x{height}: preset {got}; {', '.join(opts)}")
        usb = profile.get_device().get_info(rs.camera_info.usb_type_descriptor)
        if usb.startswith("2"):
            self.pipe.stop()
            raise RuntimeError(f"D405 {serial} enumerated as USB {usb} and will deliver no frames; "
                               "replug it into a USB 3 port (unplug, wait 3 s, plug in firmly)")
        self.scale = profile.get_device().first_depth_sensor().get_depth_scale()
        self.align = rs.align(rs.stream.color)
        self.intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        # Per-pixel undistorted normalized coords (the SDK's coeffs follow OpenCV's model).
        i = self.intr
        K = np.array([[i.fx, 0, i.ppx], [0, i.fy, i.ppy], [0, 0, 1]])
        v, u = np.indices((i.height, i.width))
        uv = np.stack([u, v], -1).reshape(-1, 1, 2).astype(np.float64)
        crit = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 20, 1e-9)
        xy = cv2.undistortPointsIter(uv, K, np.array(i.coeffs), None, None, crit).reshape(i.height, i.width, 2)
        self.x_norm, self.y_norm = xy[..., 0], xy[..., 1]
        self.K = K
        self.undistort = fusion.Undistorter(K, i.coeffs, (i.width, i.height))
        if mask is not None:
            if mask.shape != (i.height, i.width):
                # Same sensor at another crop/scale: identical (distorted) normalised coordinates,
                # so pixels map affinely. Outside the mask's field of view = kept (the geometric
                # above-the-fingertips filter still removes gripper parts there).
                mi = rs_util.color_intrinsics(profile.get_device(), mask.shape[1], mask.shape[0])
                if mi is None:
                    raise RuntimeError(f"gripper mask {mask.shape[::-1]} matches no colour mode; remake it")
                vv, uu = np.indices((i.height, i.width)).astype(np.float32)
                mx = (uu - i.ppx) / i.fx * mi.fx + mi.ppx
                my = (vv - i.ppy) / i.fy * mi.fy + mi.ppy
                mask = cv2.remap(mask, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                print(f"gripper mask {mask_path}: mapped from {mi.width}x{mi.height} to {i.width}x{i.height}")
            self.keep = mask == 0
            print(f"gripper mask: {100 * (1 - self.keep.mean()):.1f}% of pixels removed")
        for _ in range(30):  # auto-exposure settle; the first frame after a restart can take > 5 s
            rs_util.wait_frames(self.pipe, 10000)

    def points_cam(self, near=0.07, far=0.5, frames=5, on_frame=None):
        """Point cloud (N,3) + colors (N,3) in the camera frame, `frames` frames temporally filtered.

        A fresh temporal filter per call: one shared across scan views blends (and hole-fills) the
        new view with the previous view's depth. The first frame is dropped: it can predate the stop.
        frames=1: the next single frame, nothing dropped (a shot while moving: fine_grasp.DescentLook);
        on_frame(t) is called the moment the (last) frame arrives, t its exposure in host time (None: unknown)."""
        if frames > 1:
            rs_util.wait_frames(self.pipe)
        temporal = rs.temporal_filter()
        for _ in range(frames):
            fs = rs_util.wait_frames(self.pipe)
            if on_frame is not None and _ + 1 == frames:
                d = fs.get_depth_frame()  # librealsense global time = the host clock (time.time()), in ms
                on_frame(d.get_timestamp() / 1000.0
                         if d.get_frame_timestamp_domain() == rs.timestamp_domain.global_time else None)
            fs = self.align.process(fs)
            depth = fs.get_depth_frame() if frames == 1 else temporal.process(fs.get_depth_frame())
        frames = fs
        color = np.asanyarray(frames.get_color_frame().get_data())
        z = np.asanyarray(depth.get_data()).astype(np.float64) * self.scale
        m = (z > near) & (z < far)
        if self.keep is not None:
            m &= self.keep
        x = self.x_norm[m] * z[m]
        y = self.y_norm[m] * z[m]
        return np.stack([x, y, z[m]], 1), color[m] / 255.0

    def rgbd(self, near=0.07, far=0.5):
        """(depth float32 m, colour uint8 RGB) undistorted to the pinhole self.K; masked pixels = 0.
        Same frame handling as points_cam (first frame dropped, fresh temporal filter)."""
        rs_util.wait_frames(self.pipe)
        temporal = rs.temporal_filter()
        for _ in range(5):
            frames = self.align.process(rs_util.wait_frames(self.pipe))
            depth = temporal.process(frames.get_depth_frame())
        color = np.asanyarray(frames.get_color_frame().get_data()).copy()
        z = (np.asanyarray(depth.get_data()) * self.scale).astype(np.float32)
        m = (z > near) & (z < far)
        if self.keep is not None:
            m &= self.keep
        z[~m] = 0.0
        return self.undistort(z, color)

    def stop(self):
        try:
            self.pipe.stop()
        except RuntimeError:  # the camera already dropped off USB; keep the original error visible
            pass


def descend_wps(mover, T):
    """Waypoints: travel to APPROACH_DIST back along T's tool axis (blended), then approach onto T at rest."""
    T_near = T.copy()
    T_near[:3, 3] -= APPROACH_DIST * T[:3, 2]
    return [mover.travel(T_to_pose(T_near)), mover.approach(T_to_pose(T))]


def pre_grasp(T_grasp, top_z):
    """Back off along the tool axis until the fingertip is PRE_CLEAR above the object top."""
    z_tool = T_grasp[:3, 2]
    s = (top_z + PRE_CLEAR - T_grasp[2, 3]) / max(-z_tool[2], 0.3)
    T = T_grasp.copy()
    T[:3, 3] -= s * z_tool
    return T


def slerp_R(R0, R1, s):
    return R0 @ cv2.Rodrigues(cv2.Rodrigues(R0.T @ R1)[0] * s)[0]


def jaw_for(width):
    """Jaw position (permille) for a gap of `width` + PRE_OPEN_MARGIN; fully open at most."""
    return int(np.clip(np.ceil((width + PRE_OPEN_MARGIN) / JAW_OPEN * 1000), 0, OPEN_POSITION))


def line_reach_wps(mover, start_pose, T_grasp, top_z, width, jaw_gap=JAW_OPEN):
    """One straight line from the current pose onto the grasp (slow over its last APPROACH_DIST).

    The gripper is vertical, so a slanted line slides the open fingers in sideways. Sliding
    along the jaw-closing axis, the leading finger must clear the object: when the fingertips
    pass the object top, their sideways offset must stay inside the free gap
    (jaw_gap - width) / 2 - LINE_SIDE_MARGIN. Returns (waypoints, None) or (None, reason).
    """
    P0, P = np.asarray(start_pose[:3], dtype=np.float64), T_grasp[:3, 3]
    d = P0 - P
    L = float(np.linalg.norm(d))
    if L < APPROACH_DIST:
        return [mover.approach(T_to_pose(T_grasp))], None
    u = d / L
    if u[2] < 0.2:
        return None, f"line too flat ({np.degrees(np.arcsin(u[2])):.0f} deg above horizontal)"
    s_top = (top_z - P[2]) / u[2]  # distance back along the line where the tips cross the object top
    close_axis = T_grasp[:3, 1] if CLOSE_AXIS == "y" else T_grasp[:3, 0]
    side = abs(float(np.dot(s_top * u, close_axis)))
    free = (jaw_gap - width) / 2 - LINE_SIDE_MARGIN
    if side > free:
        return None, f"open finger would hit the object (sideways {side * 1000:.0f} mm > free {free * 1000:.0f} mm)"
    T_near = T_grasp.copy()
    T_near[:3, 3] = P + APPROACH_DIST * u  # on the same line
    return [mover.travel(T_to_pose(T_near)), mover.approach(T_to_pose(T_grasp))], None


def reach_wps(mover, start_pose, T_pre, T_grasp, top_z):
    """Human-like reach: one curved, blended sweep from the current pose onto the grasp.

    Cubic Bezier from the start to APPROACH_DIST before the grasp. Its third control point is
    T_pre, on the approach axis, so the path arrives tangent to the tool axis instead of
    stopping above the object. The wrist turns during the first ROT_DONE of the sweep, the
    speed tapers toward the end, and the last APPROACH_DIST is the usual slow approach at rest.
    Returns None if the curve would pass low over the object (use the straight path then).
    """
    T0 = pose_to_T(start_pose)
    P0, P2 = T0[:3, 3], T_pre[:3, 3]
    P3 = T_grasp[:3, 3] - APPROACH_DIST * T_grasp[:3, 2]
    P1 = P0 + 0.35 * (P2 - P0) + np.array([0.0, 0.0, 0.02])  # slight arc, like a lifted hand
    v_hi, v_lo, a = mover.profile.travel.v, mover.profile.approach.v, mover.profile.travel.a
    wps = []
    for k in range(1, REACH_SAMPLES + 1):
        u = k / REACH_SAMPLES
        p = (1 - u) ** 3 * P0 + 3 * (1 - u) ** 2 * u * P1 + 3 * (1 - u) * u ** 2 * P2 + u ** 3 * P3
        if k < REACH_SAMPLES and p[2] < top_z + REACH_MIN_CLEAR:
            return None
        s = min(1.0, u / ROT_DONE)
        s = s * s * (3 - 2 * s)  # smoothstep: the wrist starts and finishes turning gently
        T = np.eye(4)
        T[:3, :3] = slerp_R(T0[:3, :3], T_grasp[:3, :3], s)
        T[:3, 3] = p
        wps.append(motion.Waypoint(T_to_pose(T), motion.Limits(max(2 * v_lo, v_hi * (1 - 0.6 * u ** 2)), a)))
    return wps + [mover.approach(T_to_pose(T_grasp))]


def bezier_wps(mover, P0, P1, P2, P3, R, n=REACH_SAMPLES, R1=None):
    """Travel waypoints sampled on a cubic Bezier (P1..P3, excluding P0); tool orientation R, or
    turning smoothly from R to R1 along the curve."""
    wps = []
    for k in range(1, n + 1):
        u = k / n
        p = (1 - u) ** 3 * P0 + 3 * (1 - u) ** 2 * u * P1 + 3 * (1 - u) * u ** 2 * P2 + u ** 3 * P3
        T = np.eye(4)
        T[:3, :3] = R if R1 is None else slerp_R(R, R1, u * u * (3 - 2 * u))
        T[:3, 3] = p
        wps.append(mover.travel(T_to_pose(T)))
    return wps


def carry_wps(mover, T_from, T_to):
    """One continuous carry, gripper orientation unchanged: a Bezier arc from the grasp to
    APPROACH_DIST above T_to whose control points sit straight above both ends (CARRY_ARC or 30% of
    the distance up), so it lifts the object vertically, sweeps over and comes down vertically
    straight into the slow set-down onto T_to - no corner anywhere."""
    P0 = T_from[:3, 3]
    P3 = T_to[:3, 3] + np.array([0.0, 0.0, APPROACH_DIST])
    h = max(CARRY_ARC, CARRY_ARC_RATIO * float(np.linalg.norm(P3[:2] - P0[:2])))  # longer carry, higher arc
    arc = bezier_wps(mover, P0, P0 + [0, 0, h], P3 + [0, 0, h], P3, T_from[:3, :3], n=CARRY_SAMPLES,
                     R1=T_to[:3, :3])  # any wrist turn (e.g. to square up on a stack) happens on the way
    return arc + [mover.approach(T_to_pose(T_to))]


def transfer_wps(mover, T_from, T_to, clear=0.0, top_next=None):
    """From a release straight into the next grasp, one continuous curve: up off the released object
    (RETREAT_RISE), over, and down vertically into the slow final APPROACH_DIST onto T_to; the
    wrist turns to T_to's yaw on the way.
    clear (m): first straight up by this much in the release orientation (see retreat_wps), so neither the
    sideways move nor the wrist turn starts beside the released object. top_next: the next object's top z;
    the curve then ends REACH_MIN_CLEAR above it and the gripper comes straight down beside it (a curve
    ending below the top slides a finger into the object)."""
    P0 = T_from[:3, 3]
    first = []
    if clear > 0.0:
        up = T_from.copy()
        up[2, 3] += clear
        first, P0 = [mover.travel(T_to_pose(up))], up[:3, 3]
    P3 = T_to[:3, 3] + np.array([0.0, 0.0, APPROACH_DIST])
    if top_next is not None:
        P3[2] = max(P3[2], top_next + REACH_MIN_CLEAR)
    h = max(CARRY_ARC, CARRY_ARC_RATIO * float(np.linalg.norm(P3[:2] - P0[:2])))
    arc = bezier_wps(mover, P0, P0 + [0, 0, max(RETREAT_RISE, h)], P3 + [0, 0, h], P3, T_from[:3, :3],
                     n=CARRY_SAMPLES, R1=T_to[:3, :3])
    return first + arc + descend_wps(mover, T_to)


def keep_orientation(pose, T):
    """`pose`'s position with T's orientation (go back to a place without turning the wrist)."""
    return list(pose[:3]) + T_to_pose(T)[3:]


def carry_line_wps(mover, T_from, T_to):
    """Straight-line carry: straight up LINE_LIFT, one straight line to APPROACH_DIST above T_to
    (the wrist turns to T_to's yaw along it), then the slow set-down. Corners are only the small
    blends; the long middle leg is a full-speed straight acceleration."""
    up = np.array([0.0, 0.0, LINE_LIFT])
    lift, above = T_from.copy(), T_to.copy()
    lift[:3, 3] = T_from[:3, 3] + up
    above[:3, 3] = T_to[:3, 3] + np.array([0.0, 0.0, APPROACH_DIST])
    return [mover.travel(T_to_pose(lift)), mover.travel(T_to_pose(above)), mover.approach(T_to_pose(T_to))]


def retreat_line_wps(mover, T_from, look):
    """Straight up LINE_LIFT off the released object, then one straight line to the look position
    (orientation kept)."""
    lift = T_from.copy()
    lift[2, 3] += LINE_LIFT
    return [mover.travel(T_to_pose(lift)), mover.travel(keep_orientation(look, T_from), stop=True)]


def retreat_wps(mover, T_from, look, turn_to_look=False, clear=0.0):
    """One continuous curve back to the look position: leaves the released object vertically
    (control point RETREAT_RISE straight up), then bends over towards the look position; gripper
    orientation unchanged (no wrist turn on the way). clear (m): first straight up by this much - the
    depth the fingers reach down beside the object they just released, plus a margin - so that the
    curve's sideways part starts above the object (a curve that bends at once drags the object along:
    it is 15 mm sideways after rising 24 mm)."""
    P0, P3 = T_from[:3, 3], np.asarray(look[:3], dtype=np.float64)
    first = []
    if clear > 0.0:
        up = T_from.copy()
        up[2, 3] += clear
        first, P0 = [mover.travel(T_to_pose(up))], up[:3, 3]
    wps = first + bezier_wps(mover, P0, P0 + [0, 0, RETREAT_RISE], P3, P3, T_from[:3, :3], n=CARRY_SAMPLES)
    if turn_to_look:  # heading for the next object's look pose: arrive in its orientation
        T_look = pose_to_T(look)
        for i, w in enumerate(wps):
            if i < len(first):
                continue  # the straight rise keeps the release orientation
            u = (i + 1 - len(first)) / (len(wps) - len(first))
            T = pose_to_T(w.pose)
            T[:3, :3] = slerp_R(T_from[:3, :3], T_look[:3, :3], u * u * (3 - 2 * u))
            wps[i] = mover.travel(T_to_pose(T))
        wps[-1] = mover.travel(list(look), stop=True)
    else:
        wps[-1] = mover.travel(keep_orientation(look, T_from), stop=True)
    return wps


def grip_command(gripper, command, timeout=2.5):
    """Send a jaw command and block until it is done; returns (final grip state, seconds).

    The state register keeps the previous result for a moment after a command, and a short jaw
    move may be "moving" for less than one poll: so it is done as soon as the state is not moving
    and either differs from the pre-command state or was seen moving."""
    before = gripper.read_grip_state()
    start = time.monotonic()
    command()
    seen_moving = False
    state = before
    while time.monotonic() - start < timeout:
        state = gripper.read_grip_state()
        if state == GRIP_STATE_MOVING:
            seen_moving = True
        elif seen_moving or state != before:
            break
        elif time.monotonic() - start > 0.4:  # never moved (already there)
            break
        time.sleep(0.01)
    return state, time.monotonic() - start


def level_pose(pose):
    """Same position, tool z straight down, yaw kept from the current tool x axis."""
    R = pose_to_T(pose)[:3, :3]
    z = np.array([0.0, 0.0, -1.0])
    x = R[:, 0] - R[2, 0] * np.array([0.0, 0.0, 1.0])
    if np.linalg.norm(x) < 1e-3:  # x nearly vertical: take the yaw from y instead
        x = np.cross(R[:, 1] - R[2, 1] * np.array([0.0, 0.0, 1.0]), z)
    x /= np.linalg.norm(x)
    T = np.eye(4)
    T[:3, :3] = np.column_stack([x, np.cross(z, x), z])
    T[:3, 3] = pose[:3]
    return T_to_pose(T)


def scan(mover, rtde_r, cam, T_tcp_cam, z_offset=0.0, fuse="icp", focus_xy=None, xy_offset=(0.0, 0.0)):
    """Level the gripper in place, then shoot every view (shortest order, a stop at each) with it
    vertical; the arm ends at the last view. Returns the levelled look pose."""
    look = level_pose(rtde_r.getActualTCPPose())
    if not mover.go([mover.travel(look, stop=True)], "level gripper"):
        raise RuntimeError("moveL to level the gripper failed")
    pcd = o3d.geometry.PointCloud()
    views = []
    for i in motion.shortest_tour(VIEW_OFFSETS, start=0):
        dx, dy = VIEW_OFFSETS[i]
        target = list(look)
        target[0] += dx
        target[1] += dy
        if not mover.go([mover.travel(target, stop=True)], f"scan view {i}"):
            raise RuntimeError(f"moveL to scan view {i} failed (out of reach?)")
        time.sleep(SCAN_SETTLE_S)  # (set by --scan-settle)
        if fuse in ("icp", "tsdf"):
            depth, color = cam.rgbd()
            tcp = rtde_r.getActualTCPPose()
            T_base_cam = pose_to_T(tcp) @ T_tcp_cam
            # Anything above the fingertips is the gripper itself (see below): drop it in the image.
            depth = fusion.mask_above(depth, cam.K, T_base_cam, tcp[2] - TIP_FILTER_MARGIN)
            views.append(fusion.View(depth, color, cam.K, T_base_cam))
            continue
        pts, cols = cam.points_cam()
        tcp = rtde_r.getActualTCPPose()
        T_base_cam = pose_to_T(tcp) @ T_tcp_cam
        view = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts))
        view.colors = o3d.utility.Vector3dVector(cols)
        view.transform(T_base_cam)
        # The scan keeps the fingertips above every object, so anything above them is the gripper
        # itself (links/fingers the pixel mask missed): drop it regardless of the mask.
        low = np.where(np.asarray(view.points)[:, 2] < tcp[2] - TIP_FILTER_MARGIN)[0]
        view = view.select_by_index(low)
        # Height correction (touch_table.py / --z-offset): scanned heights vs where the fingertips
        # really are, e.g. -0.01 if the gripper ended up 1 cm too high.
        view.translate([xy_offset[0], xy_offset[1], z_offset])
        pcd += view
    if fuse in ("icp", "tsdf"):
        # Align the views to each other (point-to-plane ICP around the object), then merge them:
        # "icp" concatenates (best in the synthetic test: height error 0.0 +- 0.5 mm, centre 1.8 mm),
        # "tsdf" integrates a TSDF (smoother, but it erodes box edges: height ~2 mm low there).
        t0 = time.monotonic()
        for line in fusion.refine_poses(views, focus_xy=focus_xy):
            print(f"[fusion] {line}")
        if fuse == "tsdf":
            pcd = fusion.tsdf_fuse(views)
        else:
            pcd = o3d.geometry.PointCloud()
            for v in views:
                pcd += fusion.view_cloud(v)
            pcd = pcd.voxel_down_sample(0.002)
        pcd.translate([xy_offset[0], xy_offset[1], z_offset])  # see the z_offset note above
        pcd, _ = pcd.remove_statistical_outlier(20, 2.0)
        print(f"[fusion] {fuse}: {len(pcd.points)} points in {time.monotonic() - t0:.2f} s")
        return pcd, look
    pcd = pcd.voxel_down_sample(0.002)
    pcd, _ = pcd.remove_statistical_outlier(20, 2.0)
    return pcd, look


def _clicked_face(P, h, click, colors=None):
    """In a cluster of several things (or one large thing): the points under the top face the click is on, or
    None. The face = the points level with the top right at the click, connected to each other and, where
    the cloud has colour, of one colour (two cubes touching side by side are two faces). A crop by radius
    instead cuts a 9.6 cm box down to a part of its top - its centre then comes out centimetres off."""
    from pick3d import scene_high
    near = np.linalg.norm(P[:, :2] - click, axis=1) < 0.025
    if near.sum() < 20:
        return None
    H = float(np.percentile(h[near], 95))
    idx = np.where(np.abs(h - H) <= FACE_BAND)[0]
    if len(idx) < 40:
        return None
    flat = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.c_[P[idx, :2], np.zeros(len(idx))]))
    lab = np.array(flat.cluster_dbscan(eps=0.006, min_points=8))
    comps = [idx[lab == k] for k in np.unique(lab) if k >= 0]
    if colors is not None:
        ab = cv2.cvtColor((np.clip(colors, 0, 1) * 255).astype(np.uint8).reshape(-1, 1, 3), cv2.COLOR_RGB2LAB).reshape(-1, 3)[:, 1:].astype(float)
        comps = [c[g] for c in comps for g in scene_high._colour_groups(P[c, :2], ab[c])]
    comps = [c for c in comps if len(c) >= 40]
    if not comps:
        return None
    comp = min(comps, key=lambda c: np.linalg.norm(P[c, :2] - click, axis=1).min())
    if np.linalg.norm(P[comp, :2] - click, axis=1).min() > 0.02:
        return None
    rect = cv2.minAreaRect(P[comp, :2].astype(np.float32))
    if min(rect[1]) < 0.02:
        return None
    return scene_high._rect_mask(P[:, :2], rect, 0.004) & (h <= H + FACE_BAND)


def find_object(pcd, near_xy=None, expect_h=None, small=False):
    """Table plane + clusters above it -> (target cluster, table z, plane).

    Target: with `near_xy` (the clicked object) the cluster that has a point nearest the click - so
    it still works when the object touches a neighbour and both form one cluster - cropped to
    PICK_CROP around the clicked object if the cluster is wider than one object; else the largest.
    expect_h: the top camera's height of it above the table - of the candidates within PICK_SNAP whose top
    is within PICK_HEIGHT_MATCH of it, the best height fit (the nearest of those within PICK_HEIGHT_TIE of
    it); RuntimeError if none is."""
    plane, inliers = pcd.segment_plane(distance_threshold=0.004, ransac_n=3, num_iterations=2000)
    a, b, c, d = plane
    if c < 0:
        a, b, c, d = -a, -b, -c, -d
    if c < 0.9:
        raise RuntimeError(f"dominant plane is not horizontal (normal {a:.2f},{b:.2f},{c:.2f})")
    pts = np.asarray(pcd.points)
    height = (pts @ np.array([a, b, c]) + d) / np.linalg.norm([a, b, c])
    # small: a part ~1 cm tall (insert.SMALL_H): lower floors (the D405 at ~25 cm reads the table to ~1 mm)
    h_min, min_pts, min_h, min_cl = (0.004, SMALL_OBJ_PTS, SMALL_OBJ_HEIGHT, 15) if small else (
        0.006, MIN_OBJ_PTS, MIN_OBJ_HEIGHT, 40)
    above = pcd.select_by_index(np.where(height > h_min)[0])
    labels = np.array(above.cluster_dbscan(eps=0.008, min_points=min_cl))
    if labels.size == 0 or labels.max() < 0:
        raise RuntimeError("no object above the table")
    P_above, h_above = np.asarray(above.points), height[height > h_min]
    ids = [k for k in np.unique(labels[labels >= 0])  # real objects: enough points and some height
           if np.sum(labels == k) >= min_pts and h_above[labels == k].max() >= min_h]
    print(f"{len(ids)} objects in the scan ({len(np.unique(labels[labels >= 0])) - len(ids)} specks ignored)")
    if not ids:
        raise RuntimeError("no object above the table")
    if near_xy is None:
        idx = np.where(labels == max(ids, key=lambda k: np.sum(labels == k)))[0]
    else:
        click = np.asarray(near_xy, dtype=np.float64)[:2]
        gap = np.array([np.linalg.norm(P_above[labels == k][:, :2] - click, axis=1).min() for k in ids])
        order = np.argsort(gap)
        for j in order[:4]:
            m = labels == ids[j]
            print(f"  candidate: nearest point {gap[j] * 1000:.0f} mm / centre "
                  f"{np.linalg.norm(P_above[m].mean(0)[:2] - click) * 1000:.0f} mm from the click, "
                  f"{m.sum()} pts, top {h_above[m].max() * 1000:.0f} mm")
        j = int(order[0])
        if gap[j] > PICK_SNAP:
            raise RuntimeError(f"no scanned object within {PICK_SNAP * 1000:.0f} mm of the clicked point "
                               "(candidates above; do the D435i click and the wrist scan disagree?)")
        if expect_h is not None:
            tops = np.array([h_above[labels == k].max() for k in ids])
            ok = [i for i in order if gap[i] <= PICK_SNAP and abs(tops[i] - expect_h) <= PICK_HEIGHT_MATCH]
            if ok:  # the height that fits best, of those about as good the nearest (a clicked cube next to a
                #     taller one is still the cube; a speck in front of the real base is not taken for it)
                best = min(abs(tops[i] - expect_h) for i in ok)
                ok = [i for i in ok if abs(tops[i] - expect_h) <= best + PICK_HEIGHT_TIE]
            if not ok:
                raise RuntimeError(
                    f"no scanned object within {PICK_SNAP * 1000:.0f} mm of the point is {expect_h * 100:.1f} cm tall "
                    f"as the top camera saw it (candidates above) - is the top camera off? "
                    "(scripts/ur3_real.sh calib); nothing was done with it")
            if ok[0] != j:
                print(f"  the nearest candidate is {tops[j] * 1000:.0f} mm tall, the top camera saw "
                      f"{expect_h * 1000:.0f} mm: taking the one {tops[ok[0]] * 1000:.0f} mm tall, "
                      f"{gap[ok[0]] * 1000:.0f} mm from the point")
            j = int(ok[0])
        idx = np.where(labels == ids[j])[0]
        xy = P_above[idx, :2]
        span = float(np.ptp(xy, axis=0).max())
        face = None
        if span > PICK_FACE_TRY:  # larger than one small cube: several things together, or one large one
            cols = np.asarray(above.colors)[idx] if above.has_colors() else None
            face = _clicked_face(P_above[idx], h_above[idx], click, cols)
            if face is not None and face.sum() < 0.97 * len(idx):  # everything under the top face the click is on
                idx = idx[face]
                print(f"cluster {span * 1000:.0f} mm across: kept what stands under the clicked top face "
                      f"({len(idx)} pts)")
        if span > PICK_MERGED:  # several objects merged into one cluster
            if face is not None:
                pass
            else:
                centre = xy[np.linalg.norm(xy - click, axis=1) < PICK_CROP].mean(0)  # local mass near the click
                idx = idx[np.linalg.norm(xy - centre, axis=1) < PICK_CROP]
                print(f"merged cluster {span * 1000:.0f} mm across: cropped to {PICK_CROP * 1000:.0f} mm around "
                      f"the clicked object ({len(idx)} pts)")
        print(f"picked the object whose nearest point is {gap[j] * 1000:.0f} mm from the click")
    obj = above.select_by_index(idx)
    table_z = -(d + a * obj.get_center()[0] + b * obj.get_center()[1]) / c
    return obj, table_z, np.array([a, b, c, d]) / np.linalg.norm([a, b, c])


def fit_top_face(obj, plane):
    """Box-like objects: RANSAC the top face (parallel to the table) out of the highest points and
    take its rectangle on the table plane. Returns dict(center, axes (2, 2) narrow-then-long xy
    directions, size (narrow, long), height above the table plane, rms) or None."""
    n, d = plane[:3], plane[3]
    P = np.asarray(obj.points)
    h = P @ n + d
    cand = P[h > np.percentile(h, 99) - TOP_BAND]
    if len(cand) < TOP_MIN_PTS:
        return None
    tp, inl = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(cand)).segment_plane(TOP_RANSAC, 3, 500)
    nt = np.asarray(tp[:3]) / np.linalg.norm(tp[:3])
    top = cand[inl]
    if len(top) < TOP_MIN_PTS or abs(nt @ n) < np.cos(np.radians(TOP_MAX_TILT_DEG)):
        return None
    ht = top @ n + d
    # 2D coordinates on the table plane
    e1 = np.array([1.0, 0.0, 0.0]) - n[0] * n
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    o = top.mean(0)
    uv = (top - o) @ np.column_stack([e1, e2])
    (cx, cy), (rw, rh), ang = cv2.minAreaRect(uv.astype(np.float32))
    a = np.array([np.cos(np.radians(ang)), np.sin(np.radians(ang))])
    b = np.array([-a[1], a[0]])
    ax = [a, b] if rw <= rh else [b, a]  # narrow side first
    ext = [float(np.subtract(*np.percentile(uv @ q, [99, 1]))) for q in ax]  # robust to edge specks
    c3 = o + cx * e1 + cy * e2
    to_xy = lambda q: (q[0] * e1 + q[1] * e2)[:2] / np.linalg.norm((q[0] * e1 + q[1] * e2)[:2])
    fill = float(cv2.contourArea(cv2.convexHull(uv.astype(np.float32))) / max(rw * rh, 1e-9))  # disc: pi/4
    return dict(center=c3, axes=np.column_stack([to_xy(ax[0]), to_xy(ax[1])]), size=ext,
                height=float(np.median(ht)), rms=float(np.std(ht)), n=len(top), fill=fill)


def symmetric_grasp(T_grasp, width, R_ref, width_alt=None):
    """A parallel jaw is symmetric: half a turn about the tool axis is the same grasp, and on a near-square
    object (width_alt = its other side, graspable) so are the quarter turns, closing across that side.
    -> (the equivalent pose needing the least wrist turn from R_ref, its width, the turn saved in deg)."""
    def turned(a):
        T = T_grasp.copy()
        T[:3, :3] = T_grasp[:3, :3] @ cv2.Rodrigues(np.array([0.0, 0.0, a]))[0]
        return T

    def turn(T):
        return float(np.linalg.norm(cv2.Rodrigues(R_ref.T @ T[:3, :3])[0]))

    options = [(turned(0.0), width), (turned(np.pi), width)]
    if (width_alt is not None and width_alt <= MAX_GRASP_WIDTH
            and max(width, width_alt) <= SQUARE_RATIO * min(width, width_alt)):
        options += [(turned(np.pi / 2), width_alt), (turned(-np.pi / 2), width_alt)]
    T, w = min(options, key=lambda o: turn(o[0]))
    return T, w, float(np.degrees(turn(T_grasp) - turn(T)))


UNWIND_DEG = 135.0  # a grasp or carry that would leave the last wrist joint farther than this from its home...


def unwound_grasp(T_grasp, width, R_ref, width_alt, q_ref, home_q, place_xy=None):
    """symmetric_grasp, but the last wrist joint must not wind up (the base joint's turn adds to it: holding
    the tool's yaw while the base swings turns the wrist the other way). The joint is followed by inverse
    kinematics from q_ref to the grasp and on to the place spot; if it would end more than UNWIND_DEG from
    its home value, an equivalent grasp (half a turn round; a quarter on a square object) that keeps it
    nearest is taken, with the turn done in place before the reach so that its direction is the unwinding
    one. -> (pose, width, signed turn of the last joint to make first (rad, 0 = none), note for the log)."""
    T0, w0, _ = symmetric_grasp(T_grasp, width, R_ref, width_alt)
    tcp = pose_to_T(TCP_OFFSET)
    try:
        q = ur3_ik.ik_reach(T0, q_ref, tcp)
    except ur3_ik.IKError:  # the straight line from here is not the planned reach: no forecast, least turn
        return T0, w0, 0.0, ""
    offs = [float(q[5] - home_q[5])]
    if place_xy is not None:
        T_p = T0.copy()
        T_p[:2, 3] = place_xy[:2]
        try:
            offs.append(float(ur3_ik.ik_reach(T_p, q, tcp)[5] - home_q[5]))
        except ur3_ik.IKError:
            pass
    worst = lambda a: max(abs(o + a) for o in offs)
    if worst(0.0) <= np.radians(UNWIND_DEG):
        return T0, w0, 0.0, ""
    other = width_alt if w0 == width else width  # the side a quarter turn closes across
    quarter = (width_alt is not None and other <= MAX_GRASP_WIDTH
               and max(width, width_alt) <= SQUARE_RATIO * min(width, width_alt))
    a = min((np.pi, -np.pi) + ((np.pi / 2, -np.pi / 2) if quarter else ()), key=worst)
    turned = np.degrees(q_ref[5] + a)  # the in-place turn itself must stay inside the guard's wrist range
    if (worst(a) >= worst(0.0) - np.radians(1.0) or abs(turned) > guard.WRIST3_ABS
            or abs(turned - np.degrees(home_q[5])) > guard.WRIST3_TURN):
        return T0, w0, 0.0, ""
    T = T0.copy()
    T[:3, :3] = T0[:3, :3] @ cv2.Rodrigues(np.array([0.0, 0.0, a]))[0]
    return T, (w0 if abs(abs(a) - np.pi) < 1e-6 else other), float(a), (
        f"last wrist joint would end {np.degrees(worst(0.0)):.0f} deg from its home: turned {np.degrees(a):+.0f} "
        f"deg in place first (the same grasp for a symmetric jaw), ending {np.degrees(worst(a)):.0f} deg from it")


INSERT_RELOOK = 0.02  # m; --insert: a block found this far from the look point is scanned again, centred on it
BASE_SHIFT_MIN, BASE_SHIFT_MAX = 0.02, 0.10  # m; a base found this far from the photo's position: the picks are
#   looked for shifted by the same (less: the photo's usual few mm, the scans find them; more: a wrong match)
INSERT_ALIGN_DEG = 2.0  # --insert: a scan whose wrist yaw differs more from the grasp / place yaw is taken again at it


def yaw_between(Ra, Rb):
    """deg of turn about the vertical between two gripper-vertical orientations."""
    return float(np.degrees(np.linalg.norm(cv2.Rodrigues(Ra.T @ Rb)[0])))


def scan_at_yaw(mover, rtde_r, cam, T_tcp_cam, z_offset, xy_offset, fusion, point, R):
    """--insert: look at point (x, y, z) with the gripper turned to R (the camera's error is fixed in the gripper's
    frame: a nut and a pocket seen at the yaws they are grasped / placed at carry the same error, which cancels).
    -> (cloud, look pose, the look's gripper orientation - R, or R turned by 90/180 deg when R is out of reach)."""
    now = rtde_r.getActualTCPPose()
    pose = T_to_pose(np.block([[R, np.asarray(now[:3], float)[:, None]], [np.zeros((1, 3)), np.ones((1, 1))]]))
    look = look_pose_for(np.asarray(point, float), T_tcp_cam, pose)
    go_to_look(mover, rtde_r, look)
    pcd, look = scan(mover, rtde_r, cam, T_tcp_cam, z_offset, xy_offset=xy_offset, fuse=fusion, focus_xy=point[:2])
    return pcd, look, pose_to_T(look)[:3, :3]


class _Checked(Exception):
    """--insert: the check view's scan was read by insert_check (no placed-object measurement)."""


def insert_check(P, pk, top_z, part_h, R_place, arm):
    """--insert: after the release, one wrist scan: in the pocket or not, and the part against the pocket
    (learned into insert_<arm>.json). -> the receipt's check fields."""
    depth = None if pk.get("floor") is None else float(top_z - pk["floor"])
    c = insert.inserted_check(P, pk, top_z, part_h, depth)
    out = {"ok": bool(c["ok"]), "inserted": bool(c["ok"]), "top_above_block": c.get("top"),
           "expected": c.get("expected"), "why": c.get("why", "")}
    at = insert.part_above(P, pk, top_z)
    if at is not None:  # it stands out of the block: where, against the pocket (both in this one scan)
        d = at - pk["xy"]
        d_tcp = R_place[:2, :2].T @ d
        new = insert.learn(arm, d_tcp, c["ok"]) if np.linalg.norm(d) < 0.03 else None
        out.update(part_xy=at.tolist(), miss=d.tolist(), miss_tcp=d_tcp.tolist())
        print(f"[insert] the part stands out of the block {np.linalg.norm(d) * 1000:.1f} mm from the pocket's centre "
              f"(gripper x {d_tcp[0] * 1000:+.1f}, y {d_tcp[1] * 1000:+.1f} mm)"
              + (f"; place offset now ({new[0] * 1000:+.1f}, {new[1] * 1000:+.1f}) mm" if new is not None else
                 "; too far to be a place error: not learned"))
    if c["ok"]:
        print(f"[insert] IN THE POCKET: its top {c['top'] * 1000:.1f} mm above the block (inserted: "
              f"{c['expected'] * 1000:.1f} mm)")
    else:
        print(f"[insert] NOT INSERTED: {c.get('why')}"
              + (f" (its top {c['top'] * 1000:.1f} mm above the block, inserted: {c['expected'] * 1000:.1f} mm)"
                 if c.get("top") is not None else ""))
    return out


def grasp_clearance(obj, table_z, clearance):
    """The fingertips' height above the table for this object: a small part (lower than insert.SMALL_H) is
    held by its lower part, insert.SMALL_CLEARANCE above the table (else the jaw would close over it)."""
    h = float(np.percentile(np.asarray(obj.points)[:, 2], 98) - table_z)
    if h < insert.SMALL_H and clearance > insert.SMALL_CLEARANCE:
        print(f"small part ({h * 1000:.0f} mm tall): fingertips {insert.SMALL_CLEARANCE * 1000:.0f} mm above the table")
        return insert.SMALL_CLEARANCE
    return clearance


def plan_grasp(obj, table_z, current_R, depth, clearance, tilt_deg=0.0, plane=None, info=None, scene=None):
    """info (a dict, optional) receives the footprint: "width_alt" = the side not closed across (None when the
    jaw cannot close across it: too wide, or something stands where a finger would come down).
    scene (N x 3, optional): every point of the scan; a closing direction with something in the way of a
    finger (a neighbour touching the object) is not taken while the other direction is free."""
    pts = np.asarray(obj.points)
    top = fit_top_face(obj, plane) if plane is not None else None
    if top is not None:
        # Box top face: centre, axes and size from the face itself; height = face to table plane.
        center = top["center"]
        top_z = float(center[2])
        eigvecs, ext = top["axes"], top["size"]
        print(f"top face fit: {top['size'][1] * 1000:.1f} x {top['size'][0] * 1000:.1f} mm, "
              f"{top['height'] * 1000:.1f} mm above the table plane (face rms {top['rms'] * 1000:.1f} mm, "
              f"{top['n']} pts)")
    else:
        center = pts.mean(0)
        top_z = np.percentile(pts[:, 2], 95)
        xy = pts[:, :2] - center[:2]
        # Footprint axes from the minimum-area rectangle: PCA is ill-defined for near-square boxes
        # (both axes have about the same spread) and was ~10 deg off on the 6 cm cube.
        (_, _), (rw, rh), ang = cv2.minAreaRect(xy.astype(np.float32))
        u = np.array([np.cos(np.radians(ang)), np.sin(np.radians(ang))])
        v = np.array([-u[1], u[0]])
        eigvecs = np.column_stack([u, v] if rw <= rh else [v, u])  # column 0 = narrow side, 1 = long side
        # 2-98 percentile extents: robust to stray points from imperfect view registration.
        ext = [float(np.subtract(*np.percentile(xy @ eigvecs[:, k], [98, 2]))) for k in (0, 1)]
        if plane is not None:
            print("top face fit failed (not box-like?): using percentiles")
    print(f"object footprint {ext[1] * 1000:.1f} x {ext[0] * 1000:.1f} mm, height above table {(top_z - table_z) * 1000:.1f} mm")
    # Close across the narrow side; for a near-square footprint the long side works too. Of the
    # allowed closing axes (each +-, a parallel jaw is symmetric) take the one needing the least
    # wrist turn from the current yaw - often none.
    axes = [0] + ([1] if ext[1] <= SQUARE_RATIO * ext[0] and ext[1] <= MAX_GRASP_WIDTH else [])
    cur_close = current_R[:, 1] if CLOSE_AXIS == "y" else current_R[:, 0]
    in_the_way = {k: 0 for k in axes}
    if scene is not None and len(scene):  # points where the two fingers come down, from the grasp depth upwards
        d = np.asarray(scene)[:, :2] - np.asarray(center)[:2]
        high = np.asarray(scene)[:, 2] > top_z - depth - 0.003
        for k in axes:
            along, across = np.abs(d @ eigvecs[:, k]), np.abs(d @ eigvecs[:, 1 - k])
            zone = (along > ext[k] / 2 + 0.004) & (along < ext[k] / 2 + PRE_OPEN_MARGIN / 2 + FINGER_THICK) \
                & (across < FINGER_HALF + 0.004) & high
            in_the_way[k] = int(zone.sum())
    free = [k for k in axes if in_the_way[k] <= FINGER_ZONE_PTS] or axes
    k_best = max(free, key=lambda k: abs(float(np.dot(eigvecs[:, k], cur_close[:2]))))
    if len(free) < len(axes):
        print(f"something stands where a finger would come down across the {'long' if 1 - k_best else 'narrow'} side "
              f"({max(in_the_way.values())} scan points): closing across the other side")
    elif in_the_way[k_best] > FINGER_ZONE_PTS:
        print(f"WARNING: {in_the_way[k_best]} scan points where a finger comes down (a neighbour touching the object?)")
    minor = np.array([*eigvecs[:, k_best], 0.0])  # the chosen closing direction
    width, length = ext[k_best], ext[1 - k_best]
    if info is not None:
        # a round top face (an upright cylinder): as long as wide and filling its rectangle like a disc
        info["round"] = bool(top is not None and top["fill"] < ROUND_FILL and ext[1] <= ROUND_ASPECT * ext[0])
        if info["round"]:
            print(f"round top face (fills {top['fill']:.2f} of its rectangle): an upright cylinder")
        # the other side is an equivalent grasp only if a jaw fits there too
        info["width_alt"] = float(length) if (1 - k_best) in free and len(axes) > 1 else None
        info["in_the_way"] = in_the_way[k_best]
    if k_best == 1:
        print("near-square footprint: closing across the long side, which needs less wrist turn")
    # Lean the approach outward from the base, like a reaching hand. The lean is about the
    # closing axis (pads stay parallel to the gripped faces), so an object whose narrow side
    # faces the base would lean sideways; scale the lean down by how radial it would be.
    up = np.array([0.0, 0.0, 1.0])
    h = np.cross(minor, up)
    radial = np.array([*center[:2], 0.0]) / np.linalg.norm(center[:2])
    if np.dot(h, radial) < 0:
        h = -h
    tilt = np.radians(tilt_deg) * abs(np.dot(h, radial))
    print(f"approach tilt {np.degrees(tilt):.1f} deg (asked {tilt_deg:.0f})")
    z_tool = -np.cos(tilt) * up + np.sin(tilt) * h
    if CLOSE_AXIS == "y":
        y_tool = minor
        x_tool = np.cross(y_tool, z_tool)
    else:
        x_tool = minor
        y_tool = np.cross(z_tool, x_tool)
    # Yaw is symmetric for a parallel gripper; take the one closest to the current wrist.
    if np.dot(x_tool, current_R[:, 0]) < 0:
        x_tool, y_tool = -x_tool, -y_tool
    T = np.eye(4)
    T[:3, :3] = np.column_stack([x_tool, y_tool, z_tool])
    # TCP is the fingertip: go `depth` into the object (pads are 26 mm), keep `clearance` off the
    # table, counting the low corner a tilted finger sticks out below its tip.
    grasp_z = max(table_z + clearance + FINGER_HALF * np.sin(tilt), top_z - depth)
    # Centre the pad contact (PAD_MID behind the tip along the tilted axis) over the object, not the tip.
    tip_xy = center[:2] + PAD_MID * np.sin(tilt) * h[:2]
    T[:3, 3] = [tip_xy[0], tip_xy[1], grasp_z]
    return T, width, top_z


def show(pcd, obj, T_grasp, path=None):
    obj = o3d.geometry.PointCloud(obj)
    obj.paint_uniform_color([1, 0, 0])
    frame = o3d.geometry.TriangleMesh.create_coordinate_frame(0.05).transform(T_grasp)
    geoms = [pcd, obj, frame]
    if path:
        pts = np.array([p[:3] for p in path])
        line = o3d.geometry.LineSet(o3d.utility.Vector3dVector(pts),
                                    o3d.utility.Vector2iVector([[i, i + 1] for i in range(len(pts) - 1)]))
        line.paint_uniform_color([0.0, 0.6, 1.0])
        geoms.append(line)
        for p in path[1:-1]:
            geoms.append(o3d.geometry.TriangleMesh.create_coordinate_frame(0.02).transform(pose_to_T(p)))
    o3d.visualization.draw_geometries(geoms, window_name="grasp (red = target, frame = TCP, blue = reach path)")


def place_object(mover, gripper, T_grasp, T_pre, table_z, place, look, straight=False, R_place=None,
                 known_height=False, look_orient=False, retreat=True, line=False, release_to=OPEN_POSITION,
                 bottom_z=None, clear=0.0, fine=None):
    """Carry the held object to `place` (x, y, height of the target surface above the table) and
    release, then go to `look`. R_place: gripper orientation at release (default: as grasped);
    known_height: the surface height is from wrist scans (e.g. a stack), not the D435i.
    look_orient: arrive at `look` in its own orientation (next object's look pose), not the release one.
    retreat: go to `look` after the release (False: stay; the caller continues from the release pose).
    bottom_z: where the held object's bottom was at the grasp (default table_z: it stood on the table).
    fine: --fine-place, fine(T_hover, surface_z) -> pick3d.fine_place.measure() result: the gripper stops
    FINE_HOVER above the release pose, the top camera measures the held object against the target, the
    gripper moves by the offset (FINE_ROUNDS looks at most) and comes straight down.
    Returns the release pose. Raises if a move fails."""
    if place[2] < TABLE_SNAP:
        # on the table: the wrist-scanned table height; on something flat lying on it (a plate, a mat: the top
        # camera gives its few mm), that much higher
        surface_z = table_z + max(0.0, float(place[2]))
    elif known_height:
        surface_z = table_z + place[2]
    else:
        surface_z = table_z + place[2] + 0.005  # on something: D435i depth noise, release a little high
    T_place = T_grasp.copy()
    if R_place is not None:
        T_place[:3, :3] = R_place
    T_place[:2, 3] = place[:2]
    T_place[2, 3] = surface_z + (T_grasp[2, 3] - (table_z if bottom_z is None else bottom_z)) + 0.003  # keep the
    # fingertip-to-bottom offset
    transit_z = max(T_pre[2, 3], T_place[2, 3] + 0.08)
    T_lift, T_above = T_pre.copy(), T_place.copy()
    T_lift[2, 3] = T_above[2, 3] = transit_z
    # Lift, transit and set-down as one blended path; only the place pose is reached at rest.
    T_to = T_place.copy()
    if fine is not None:  # stop above the target first
        T_to[2, 3] += fine_place.FINE_HOVER
    if straight:
        carry = [mover.travel(T_to_pose(T_pre)), mover.travel(T_to_pose(T_lift)), mover.travel(T_to_pose(T_above))]
        carry += descend_wps(mover, T_to)
    else:
        carry = carry_line_wps(mover, T_grasp, T_to) if line else carry_wps(mover, T_grasp, T_to)
    print(f"placing at {np.round(T_place[:3, 3], 3).tolist()} (surface z {surface_z:.3f})")
    if not mover.go(carry, "carry + set down" if fine is None else "carry to above the target"):
        raise RuntimeError("moveL to the place spot failed; still holding the object")
    if fine is not None:
        for look_no in range(fine_place.FINE_ROUNDS):
            m = fine(T_to, surface_z)
            if not m.get("ok"):
                print(f"[fine] no measurement ({m.get('why')}): placing as planned")
                break
            d = np.array(m["offset"])
            size = float(np.linalg.norm(d))
            al = m.get("align")
            print(f"[fine] look {look_no + 1}: the held object is {size * 1000:.1f} mm from the target's centre "
                  f"({d[0] * 1000:+.1f}, {d[1] * 1000:+.1f}; {m['how']})"
                  + (f"; photo moved {np.hypot(al[0], al[1]) * 1000:.0f} mm / {al[2] * 1000:+.0f} mm onto the wrist's frame"
                     if al else "; photo not aligned to the wrist's frame"))
            if look_no > 0 and size > max(fine_place.FINE_CONSISTENT * first, fine_place.FINE_CONSISTENT_MIN):
                # moved by the first reading, the second should be ~0: they disagree
                print(f"[fine] after moving {first * 1000:.1f} mm the object is still {size * 1000:.1f} mm off: the "
                      "readings do not follow the move, not believed - placing as planned")
                T_to[:2, 3], T_place[:2, 3] = planned[0], planned[1]
                if not mover.go([mover.approach(T_to_pose(T_to))], "back above the planned spot"):
                    raise RuntimeError("fine correction move failed; still holding the object")
                break
            if look_no == 0:
                first, planned = size, (T_to[:2, 3].copy(), T_place[:2, 3].copy())
            if size > fine_place.FINE_MAX:
                print(f"[fine] more than {fine_place.FINE_MAX * 1000:.0f} mm: not believed, placing as planned")
                break
            if size < fine_place.FINE_TOL:
                break
            T_to[:2, 3] -= fine_place.FINE_GAIN * d
            T_place[:2, 3] -= fine_place.FINE_GAIN * d
            if not mover.go([mover.approach(T_to_pose(T_to))], "fine correction"):
                raise RuntimeError("fine correction move failed; still holding the object")
        if not mover.go([mover.approach(T_to_pose(T_place))], "set down"):
            raise RuntimeError("set-down failed; still holding the object")
    _, t_open = grip_command(gripper, lambda: gripper.move_to(release_to))
    print(f"released (jaw to {release_to} permille in {t_open:.2f} s)")
    back = ([mover.travel(T_to_pose(T_above)), mover.travel(keep_orientation(look, T_above))] if straight
            else retreat_line_wps(mover, T_place, look) if line and not look_orient
            else retreat_wps(mover, T_place, look, turn_to_look=look_orient, clear=clear))
    if retreat:
        mover.go(back, "retreat")
    print("placed")
    return T_place


HIGH_DISPLAY_SCALE = 1.5  # 1280x720 shown at 853x480
TABLE_SNAP = 0.015  # m; a clicked surface this close to the scanned table counts as the table
REST_MARGIN = 0.005  # m; a layer's bottom from the top camera (~5 mm): assumed this much lower
def xy_offset_file(arm):
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), f"xy_offset_{arm}.json")


def teach_offset(rtde_c, rtde_r, mover, T_grasp, top_z, arm, xy_offset, z_offset):
    """Hover the fingertips 1 cm over the planned top-face centre, let the user hand-guide them to the
    real centre (jaw axis across the object as planned), and store the difference as a correction of
    the scanned positions: xy into xy_offset_<arm>.json (cumulative); the height difference is printed."""
    T_hover = T_grasp.copy()
    T_hover[2, 3] = top_z + 0.01
    if not mover.go([mover.travel(T_to_pose(T_hover), stop=True)], "hover over the planned centre"):
        raise RuntimeError("move to the hover pose failed")
    rtde_c.teachMode()
    try:
        input("teach mode: push the gripper so the fingertips straddle the object CENTRE "
              "(about 1 cm above its top), let go, ENTER: ")
        time.sleep(0.3)
        act = np.asarray(rtde_r.getActualTCPPose()[:3])
    finally:
        rtde_c.endTeachMode()
    d = act - T_hover[:3, 3]
    new = (xy_offset[0] + d[0], xy_offset[1] + d[1])
    print(f"planned centre was off by dx {d[0] * 1000:+.1f} mm, dy {d[1] * 1000:+.1f} mm "
          f"(height {d[2] * 1000:+.1f} mm; z_offset now {z_offset * 1000:+.1f} mm, fix it with touch_table.py)")
    with open(xy_offset_file(arm), "w") as f:
        json.dump({"dx": new[0], "dy": new[1], "time": time.strftime("%Y-%m-%d %H:%M:%S")}, f, indent=2)
    print(f"saved xy offset ({new[0] * 1000:+.1f}, {new[1] * 1000:+.1f}) mm to {xy_offset_file(arm)}")


def top_snapshot(arm):
    """--fine-place: one photo of the top camera (colour + depth) in this arm's base frame."""
    from pick3d import scene_high
    return scene_high.capture(arm, frames=10)


def grasp_half(pl, ci):
    """--fine-grasp: the object's planned half sizes along TCP x, y."""
    along, across = pl["width"] / 2, (pl.get("width_alt") or FINE_GRASP_LONG) / 2
    return (along, across) if ci == 0 else (across, along)


def descent_look(args, mover, rtde_r, cam, T_tcp_cam, pl, ci):
    """--fine-grasp: watch the coming descent onto pl's grasp pose (fine_grasp.DescentLook), or None."""
    if not args.fine_grasp or args.fine_grasp_at_rest or args.calib_pinch or args.dry_run or args.insert:
        return None
    e, known = fine_grasp.camera_error(args.arm, ci)  # (an axis not known: only gross offsets, fine_grasp.COARSE)
    size = [pl["width"], pl.get("width_alt")]  # (along the closing axis, across it), as scanned
    look = fine_grasp.DescentLook(cam, T_tcp_cam, rtde_r, mover, pl["T_grasp"], grasp_half(pl, ci),
                                  float(pl["top_z"] - pl["T_grasp"][2, 3]), e, known,
                                  size=size if ci == 0 else size[::-1])
    mover.watch = look.start()
    return look


def end_look(mover, look):
    mover.watch = None
    return look.close() if look is not None else None


FINE_GRASP_LONG = 0.10  # m; --fine-grasp: the side not closed across when it is not known (too long to grasp)


def calibrate_pinch(mover, rtde_r, gripper, cam, T_tcp_cam, half, depth, arm):
    """--calib-pinch: the jaw fully open around an object that does not move, the wrist turned to each of
    fine_grasp.CALIB_TURNS: the top-face centres fit the wrist camera's error in the TCP frame (see
    pick3d/fine_grasp.py), saved to pinch_<arm>.json. The wrist ends where it started."""
    grip_command(gripper, gripper.open_jaw)
    big = (max(half) + 0.01, max(half) + 0.01)  # the turned object: its sides fall on either tool axis
    measured, rotations, turned = [], [], 0.0
    for turn in fine_grasp.CALIB_TURNS:
        if not mover.turn_wrist(np.radians(turn) - turned, label=f"calibration view at {turn:+.0f} deg"):
            print(f"[calib] wrist turn to {turn:+.0f} deg refused: view skipped")
            continue
        turned = np.radians(turn)
        time.sleep(SCAN_SETTLE_S)
        f = fine_grasp.top_centre(fine_grasp.tcp_points(cam, T_tcp_cam), big, depth)
        if f is None:
            print(f"[calib] {turn:+.0f} deg: too few points on the top face")
            continue
        T = pose_to_T(rtde_r.getActualTCPPose())
        measured.append((T @ np.r_[f["xy"], f["top"], 1.0])[:2])
        rotations.append(T[:2, :2])
        print(f"[calib] {turn:+.0f} deg: top face centre at tool ({f['xy'][0] * 1000:+.1f}, {f['xy'][1] * 1000:+.1f}) "
              f"mm, base {np.round(measured[-1], 4).tolist()} ({f['n']} pts)")
    mover.turn_wrist(-turned, label="wrist back")
    if len(measured) < 2:
        raise RuntimeError("pinch calibration: fewer than 2 views measured")
    t, e, rms = fine_grasp.solve(np.array(measured), np.array(rotations))
    print(f"[calib] wrist camera error in the TCP frame: x {e[0] * 1000:+.1f}, y {e[1] * 1000:+.1f} mm "
          f"(fit rms {rms * 1000:.1f} mm over {len(measured)} views; object at {np.round(t, 4).tolist()})")
    if np.linalg.norm(e) > fine_grasp.CALIB_MAX or rms > 0.003:
        raise RuntimeError("pinch calibration not saved: error or fit residual too large")
    fine_grasp.save(arm, e, rms, len(measured), {"object_xy": [float(t[0]), float(t[1])]})
    print(f"[calib] saved {fine_grasp.pinch_file(arm)}")


def z_offset_file(arm):
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), f"z_offset_{arm}.json")


def table_file(arm):
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), f"table_{arm}.json")


def click_points(arm, rtde_r, prompts):
    """Click one point per prompt in the top D435i image -> list of (x, y, h, z): base-frame x, y,
    the height h of the clicked surface above the table, and its raw base z.

    h is measured against the table plane fitted in the same D435i depth frame, so the D435i's
    ~2 cm height bias in the base frame cancels; add the wrist-scanned table z to get a base z.
    ENTER confirms the current click and moves to the next prompt; Q cancels.
    """
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), f"cam_high_{arm}.json")) as f:
        T_base_high = np.array(json.load(f)["T_base_camhigh"])
    pipe = rs.pipeline()
    cfg = rs.config()
    cfg.enable_device(DEFAULT_RUN_CONFIG.cameras.cam_high)
    cfg.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, 15)
    cfg.enable_stream(rs.stream.depth, 1280, 720, rs.format.z16, 15)
    profile = rs_util.start(pipe, cfg, DEFAULT_RUN_CONFIG.cameras.cam_high)
    scale = profile.get_device().first_depth_sensor().get_depth_scale()
    intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
    align = rs.align(rs.stream.color)
    temporal = rs.temporal_filter()
    try:
        for _ in range(20):
            frames = align.process(rs_util.wait_frames(pipe, 10000))
            depth = temporal.process(frames.get_depth_frame())
        color = np.asanyarray(frames.get_color_frame().get_data())
        z = np.asanyarray(depth.get_data()) * scale
    finally:
        pipe.stop()

    # Table plane (dominant horizontal plane) in the base frame, from this depth frame.
    v_, u_ = np.indices(z.shape)
    m = (z > 0.3) & (z < 1.6)
    m &= (u_ % 4 == 0) & (v_ % 4 == 0)  # subsample for the plane fit
    xn = (u_[m] - intr.ppx) / intr.fx * z[m]
    yn = (v_[m] - intr.ppy) / intr.fy * z[m]
    P = (T_base_high @ np.vstack([xn, yn, z[m], np.ones(m.sum())]))[:3].T
    plane, _ = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P)).segment_plane(0.01, 3, 2000)
    n_up, d_up = np.array(plane[:3]), plane[3]
    if n_up[2] < 0:
        n_up, d_up = -n_up, -d_up

    # Depth-scale correction along the D435i rays: the D435i table plane should sit at the table
    # height the wrist scan last measured (its ~2% depth bias shows as a ~2 cm high table).
    c_high = T_base_high[:3, 3]
    table_true = None
    if os.path.exists(table_file(arm)):
        with open(table_file(arm)) as f:
            table_true = json.load(f)["table_z"]
    else:
        print(f"WARNING: no {table_file(arm)} yet (written by the first scan); D435i points uncorrected")

    # Current TCP drawn into the image: a visual check of the D435i calibration.
    tcp = np.linalg.inv(T_base_high) @ np.append(rtde_r.getActualTCPPose()[:3], 1.0)
    tcp_uv = rs.rs2_project_point_to_pixel(intr, tcp[:3].tolist())

    clicked, done = {}, []  # done: (uv, base point, prompt)

    def on_mouse(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN:
            u, v = int(x * HIGH_DISPLAY_SCALE), int(y * HIGH_DISPLAY_SCALE)
            win = z[max(0, v - 4):v + 5, max(0, u - 4):u + 5]
            if not np.any(win > 0):
                print("no depth at that pixel, click elsewhere")
                return
            p_cam = rs.rs2_deproject_pixel_to_point(intr, [float(u), float(v)], float(np.median(win[win > 0])))
            q = (T_base_high @ np.append(p_cam, 1.0))[:3]
            h = float(n_up @ q + d_up) / np.linalg.norm(n_up)  # relative: the depth bias cancels
            if table_true is not None:
                k = (c_high[2] - table_true) / (c_high[2] - (q[2] - h))  # table under this ray -> table_true
                q = c_high + k * (q - c_high)
                print(f"click depth-corrected x{k:.3f}")
            clicked["uv"] = (u, v)
            # (x, y, height above table, base z)
            clicked["base"] = np.array([q[0], q[1], h, q[2]])

    win_name = "D435i: click, ENTER = confirm, Q = cancel"
    cv2.namedWindow(win_name)
    cv2.setMouseCallback(win_name, on_mouse)
    while len(done) < len(prompts):
        prompt = prompts[len(done)]
        vis = color.copy()
        cv2.drawMarker(vis, (int(tcp_uv[0]), int(tcp_uv[1])), (0, 255, 0), cv2.MARKER_CROSS, 40, 3)
        cv2.putText(vis, "green = current TCP (calibration check)", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                    (0, 255, 0), 2)
        cv2.putText(vis, f"step {len(done) + 1}/{len(prompts)}: click the {prompt}", (20, 85),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
        for uv, _, name in done:
            cv2.drawMarker(vis, uv, (255, 0, 0), cv2.MARKER_TILTED_CROSS, 40, 3)
            cv2.putText(vis, name.split(" (")[0], (uv[0] + 25, uv[1] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                        (255, 0, 0), 2)
        if "uv" in clicked:
            cv2.drawMarker(vis, clicked["uv"], (0, 0, 255), cv2.MARKER_TILTED_CROSS, 40, 3)
            x, y, zz, _ = clicked["base"]
            cv2.putText(vis, f"base x {x:.3f} y {y:.3f}, {zz * 100:.1f} cm above table, "
                             f"{np.hypot(x, y):.2f} m from base", (20, 130),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
        cv2.imshow(win_name, cv2.resize(vis, (int(1280 / HIGH_DISPLAY_SCALE), int(720 / HIGH_DISPLAY_SCALE))))
        key = cv2.waitKey(20) & 0xFF
        if key in (13, 10) and "base" in clicked:
            done.append((clicked["uv"], clicked["base"], prompt))
            x, y, hh, _ = clicked["base"]
            print(f"{prompt}: base x {x:.3f} y {y:.3f}, {hh * 100:.1f} cm above the table, "
                  f"{np.hypot(x, y):.2f} m from the base")
            clicked.clear()
        if key in (ord("q"), 27):
            cv2.destroyWindow(win_name)
            raise SystemExit("cancelled")
    cv2.destroyWindow(win_name)
    return [b for _, b, _ in done]


def click_place_point(arm, rtde_r):
    """Click the place spot in the top D435i image -> (x, y, height above the table)."""
    return click_points(arm, rtde_r, ["place spot"])[0]


def look_pose_for(point, T_tcp_cam, current_pose):
    """Gripper-vertical TCP pose whose wrist camera looks straight at `point`.

    The camera sits off the tool axis and tilted, so the TCP is offset from the point, and a
    farther camera means a higher TCP, where the UR3 reaches less far. Tries camera distances
    LOOK_CAM_DISTS in order and, for each, the current yaw first: if that keeps every scan view
    LOOK_SLACK_OK inside the reach model it is taken - the wrist does not turn just for more
    margin. Only otherwise the +-90/180 deg turns compete (most margin wins); falls back to the
    overall best."""
    R0 = pose_to_T(level_pose(current_pose))[:3, :3]
    best = None
    for dist in LOOK_CAM_DISTS:
        for k, yaw in enumerate((0.0, np.pi / 2, -np.pi / 2, np.pi)):
            Rz = cv2.Rodrigues(np.array([0.0, 0.0, yaw]))[0]
            R_cam = Rz @ R0 @ T_tcp_cam[:3, :3]
            T_cam = np.eye(4)
            T_cam[:3, :3] = R_cam
            T_cam[:3, 3] = np.asarray(point) - dist * R_cam[:, 2]
            T_tcp = T_cam @ np.linalg.inv(T_tcp_cam)
            z = T_tcp[2, 3]
            if z - point[2] < LOOK_TIP_CLEAR:
                continue  # fingertips too close to the object top
            # Choose by the real (height-dependent) reach so the look pose is the easiest one to reach.
            slack = min(ur3_reach.table_limit(z) - np.hypot(T_tcp[0, 3] + dx, T_tcp[1, 3] + dy)
                        for dx, dy in VIEW_OFFSETS)
            if k == 0 and slack >= LOOK_SLACK_OK:  # reachable without turning the wrist: done
                best = (-slack, slack, T_tcp, 0.0, dist)
                break
            score = -slack + 0.01 * (k > 0) + 0.01 * (k == 3)  # small preference for small turns
            if best is None or score < best[0]:
                best = (score, slack, T_tcp, np.degrees(yaw), dist)
        if best is not None and best[1] >= 0:
            break
    if best is None:
        raise RuntimeError(f"no look pose keeps the fingertips {LOOK_TIP_CLEAR * 100:.0f} cm above the object")
    _, slack, T_tcp, yaw, dist = best
    print(f"look pose: camera {dist:.2f} m from the object, wrist turned {yaw:+.0f} deg, "
          f"reach slack of the scan views {slack * 100:.1f} cm")
    return T_to_pose(T_tcp)


def go_to_look(mover, rtde_r, look):
    """One straight line from the current pose to the look pose (stop there for the scan)."""
    if not mover.go([mover.travel(look, stop=True)], "to look pose"):
        raise RuntimeError("moveL to the look pose failed")


def main():
    global VIEW_OFFSETS, SCAN_SETTLE_S
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=("left", "right"), default="right")
    ap.add_argument("--handeye", default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--show", action="store_true", help="show the scan/grasp/path window before moving (blocks)")
    ap.add_argument("--hold", action="store_true", help="keep holding after the lift (no put-back)")
    ap.add_argument("--speed", type=float, default=1.0,
                    help="scale the travel limits of motion.Profile (0.25 m/s, 0.8 m/s^2 at 1.0; capped)")
    ap.add_argument("--vmax", type=float, default=None, help="travel TCP speed limit, m/s (overrides --speed)")
    ap.add_argument("--amax", type=float, default=None, help="travel TCP acceleration limit, m/s^2")
    ap.add_argument("--approach-v", type=float, default=0.05,
                    help="TCP speed of the last APPROACH_DIST onto a grasp / set-down, m/s")
    ap.add_argument("--views", type=int, choices=(1, 3, 5), default=5,
                    help="wrist depth shots per object (1 = only at the look pose: fastest, top face still "
                         "fully seen; more views fill the sides and average the noise)")
    ap.add_argument("--force", type=int, default=GRIP_FORCE, choices=range(20, 101), metavar="20-100",
                    help=f"gripper force %% (also its speed), default {GRIP_FORCE}")
    ap.add_argument("--scan-settle", type=float, default=SCAN_SETTLE_S, help="wait after each scan stop, s")
    ap.add_argument("--smooth", type=float, default=0.15,
                    help="jerk-limiting smoothing window of streamed moves, s (smaller = snappier, harsher)")
    ap.add_argument("--fine-grasp", action="store_true",
                    help="wrist frames of the object between the fingers on the way down onto the grasp pose; the "
                         "correction onto its centre is folded into the descent (pick3d/fine_grasp.py; the camera's "
                         "error is learned from the grasps, or from --calib-pinch), then close")
    ap.add_argument("--fine-grasp-at-rest", action="store_true",
                    help="--fine-grasp with the shot taken at rest at the grasp pose instead of on the way down")
    ap.add_argument("--calib-pinch", action="store_true",
                    help="calibrate --fine-grasp on the (first) clicked object: at its grasp pose, jaw fully open, "
                         "look at it with the wrist turned to 3 angles, save pinch_<arm>.json; nothing is grasped")
    ap.add_argument("--fine-place", action="store_true",
                    help="placing onto an object: stop 15 mm above it, let the top camera measure the held object "
                         "against it (pick3d/fine_place.py), move by the offset and come straight down "
                         "(+ ~2-3 s per look, at most 2 looks)")
    ap.add_argument("--insert", action="store_true",
                    help="the place target is a block with a square pocket: put the (small, square) object into it "
                         "(pick3d/insert.py): the pocket from the wrist scan of the block, the object squared with it "
                         "and released just above the chamfered mouth; a wrist look after the release tells whether "
                         "it went in, and teaches the place offset (insert_<arm>.json)")
    ap.add_argument("--pocket", type=float, default=None, help="--insert: the pocket's width (m), if known")
    ap.add_argument("--verify-place", action="store_true",
                    help="after the (last) release take one wrist depth shot of the placed object and write "
                         "where it really is to the receipt (\"verify\": measured grasp pose, x-y / height "
                         "error against the target); the next grasp can use it, and pick3d/rsi.py learns from it")
    ap.add_argument("--no-guard", action="store_true",
                    help="switch off the motion guard (pick3d/guard.py: fingertips in front of the base line, base "
                         "joint and last wrist joint inside their ranges; moves that would leave it are refused)")
    ap.add_argument("--no-rsi", action="store_true", help="do not apply the corrections learned by pick3d/rsi.py")
    ap.add_argument("--no-base-scan", action="store_true",
                    help="placing onto an object: trust the D435i position/height of it, do not wrist-scan it")
    ap.add_argument("--no-home", action="store_true",
                    help="start picking right from the last scan view instead of going back to the start pose")
    ap.add_argument("--servo-lookahead", type=float, default=motion.SERVO_LOOKAHEAD,
                    help="servoL look-ahead, s (0.03-0.2; lower = tighter, less lag)")
    ap.add_argument("--servo-gain", type=float, default=motion.SERVO_GAIN,
                    help="servoL gain (100-2000; higher = stiffer tracking)")
    ap.add_argument("--record-servo", default=None, metavar="CSV",
                    help="record target vs actual TCP/joints at 125 Hz for tuning (pick3d/analyze_servo.py)")
    ap.add_argument("--xy-offset", type=float, nargs=2, default=None, metavar=("DX", "DY"),
                    help="m added to all scanned x, y (base frame); default: pick3d/xy_offset_<arm>.json "
                         "from --teach-offset, else 0")
    ap.add_argument("--teach-offset", action="store_true",
                    help="scan + plan the first object, hover over it, hand-guide to the real centre, save the "
                         "xy correction; no grasp")
    ap.add_argument("--z-offset", type=float, default=None,
                    help="m added to all scanned heights (negative if the gripper ends up too high); "
                         "default: pick3d/z_offset_<arm>.json from touch_table.py, else 0")
    ap.add_argument("--wrist-res", choices=("1280x720", "640x480"), default=f"{WRIST_W}x{WRIST_H}",
                    help="wrist D405 scan resolution (1280x720: ~1.7x finer depth)")
    ap.add_argument("--fusion", choices=("icp", "tsdf", "points"), default="icp",
                    help="scan views: icp = ICP-aligned (around the object) and merged; tsdf = ICP-aligned and "
                         "TSDF-fused; points = plain concatenation (no alignment)")
    ap.add_argument("--path", choices=("curve", "line"), default="curve",
                    help="air moves: curve = Bezier arcs; line = lift, one straight full-speed leg, set down")
    ap.add_argument("--click", action="store_true",
                    help="click the object to pick AND the place spot in the top D435i image; the arm "
                         "goes to look at the object by itself (needs calib_high.py)")
    ap.add_argument("--targets", default=None, metavar="JSON",
                    help='pick/place points from a file instead of clicking: {"pick": [[x, y, h, z], ...], '
                         '"place": [x, y, h, z]} (h = height above the table); written by gpt_pick.py. '
                         'Optional, from earlier runs (no wrist scan of those): "known": [null | {"T_grasp": 4x4, '
                         '"width": m, "top_z": m, "bottom_z": m, "table_z": m, "width_alt": m (optional: the other side of the '
                         'footprint; near-square objects may then be gripped a quarter turn round)}, ...] per '
                         'pick (a parallel jaw is symmetric: the half-turn twin of T_grasp is used when it needs '
                         'less wrist turn), "base": {"xy", "R", '
                         '"height"} for the object to stack on, "jaw_margin": m (extra jaw opening per side)')
    ap.add_argument("--receipt", default=None, metavar="JSON",
                    help="write what was executed (per object: scanned width/height, grip state, grasped = "
                         "the jaw held it when it closed, placed spot, released; status, error) to this file - "
                         "the execution receipt of the agent skills")
    ap.add_argument("--count", type=int, default=1,
                    help="with --click: click this many objects, then one place spot; all are scanned first, "
                         "then picked in click order and stacked there (each on top of the previous)")
    ap.add_argument("--place-click", action="store_true",
                    help="click the place spot in the top D435i image (needs calib_high.py)")
    ap.add_argument("--place-offset", type=float, nargs=2, metavar=("DX", "DY"), default=None,
                    help="place on the table at the pick spot + (DX, DY) in the base frame, m")
    ap.add_argument("--depth", type=float, default=0.020, help="fingertip depth below the object top, m")
    ap.add_argument("--clearance", type=float, default=0.008, help="min fingertip height above the table, m")
    ap.add_argument("--tilt", type=float, default=0.0,
                    help="lean of the approach from vertical, outward from the base, deg (0 = top-down)")
    ap.add_argument("--wrist-turn", choices=("move", "inplace"), default="move",
                    help="move: turn the wrist while travelling to the grasp; inplace: turn on the spot first")
    ap.add_argument("--executor", choices=("servoj", "servo", "movel"), default="servoj",
                    help="servoj: smoothed trajectories followed in joint space (elbow up, joint limits) and "
                         "streamed with servoJ; servo: the same streamed with servoL; movel: controller moveL")
    ap.add_argument("--joint-vel", type=float, default=ur3_ik.JOINT_V_MAX,
                    help="rad/s; joint speed limit (moves are slowed down to keep it)")
    ap.add_argument("--joint-acc", type=float, default=ur3_ik.JOINT_A_MAX,
                    help="rad/s^2; joint acceleration limit (moves are slowed down to keep it)")
    ap.add_argument("--resume", choices=("wait", "unlock", "off"), default="wait",
                    help="after a cut-off move (RTDE / script lost, protective stop): wait = continue once "
                         "the robot is running again (clear stops on the pendant); unlock = also unlock a "
                         "protective stop via the dashboard after 5 s; off = fail")
    ap.add_argument("--reach", choices=("line", "curve", "box"), default="line",
                    help="line: straight onto the grasp; curve: Bezier via a point above it; box: stop above, go down")
    ap.add_argument("--straight", action="store_true",
                    help="boxy paths: stop above the object, up-over-down carry, straight up on retreat")
    args = ap.parse_args()
    if args.insert:  # the jaw-centred reading of the camera's error along the closing axis is part of the place
        args.fine_grasp = True
    args.fine_grasp = args.fine_grasp or args.fine_grasp_at_rest
    if args.straight:
        args.reach = "box"
    profile = motion.Profile().scaled(args.speed)
    if args.vmax or args.amax:
        profile = dataclasses.replace(profile, travel=motion.Limits(args.vmax or profile.travel.v,
                                                                    args.amax or profile.travel.a))
    profile = dataclasses.replace(profile, approach=motion.Limits(args.approach_v, max(0.5, 10 * args.approach_v)))
    if args.views == 3:
        VIEW_OFFSETS = VIEW_OFFSETS_3
    elif args.views == 1:
        VIEW_OFFSETS = VIEW_OFFSETS_1
    SCAN_SETTLE_S = args.scan_settle
    profile = dataclasses.replace(profile, smooth_s=args.smooth)
    print(f"motion limits: travel {profile.travel}, approach {profile.approach}; {len(VIEW_OFFSETS)} scan views")
    z_offset = args.z_offset
    if z_offset is None:
        z_offset = 0.0
        if os.path.exists(z_offset_file(args.arm)):
            with open(z_offset_file(args.arm)) as f:
                z_offset = float(json.load(f)["z_offset"])
    print(f"height correction z_offset {z_offset * 1000:+.1f} mm")
    xy_offset = tuple(args.xy_offset) if args.xy_offset else (0.0, 0.0)
    if args.xy_offset is None and os.path.exists(xy_offset_file(args.arm)):
        with open(xy_offset_file(args.arm)) as f:
            d = json.load(f)
            xy_offset = (float(d["dx"]), float(d["dy"]))
    if args.xy_offset is None and not args.no_rsi:  # learned from measured releases (pick3d/rsi.py)
        learned = rsi.grasp_offset(args.arm)
        xy_offset = (xy_offset[0] + learned[0], xy_offset[1] + learned[1])
        if any(learned):
            print(f"rsi: scans shifted by ({learned[0] * 1000:+.1f}, {learned[1] * 1000:+.1f}) mm (included below)")
    print(f"position correction xy_offset ({xy_offset[0] * 1000:+.1f}, {xy_offset[1] * 1000:+.1f}) mm")
    arm_cfg = getattr(DEFAULT_RUN_CONFIG, args.arm)
    serial = getattr(DEFAULT_RUN_CONFIG.cameras, f"cam_{args.arm}_wrist")
    handeye = args.handeye or os.path.join(os.path.dirname(__file__), f"handeye_{args.arm}.json")
    with open(handeye) as f:
        T_flange_cam = np.array(json.load(f)["T_flange_cam"])
    T_tcp_cam = np.linalg.inv(pose_to_T(TCP_OFFSET)) @ T_flange_cam

    rtde_r = RTDEReceiveInterface(arm_cfg.robot_host)
    rtde_c = RTDEControlInterface(arm_cfg.robot_host)
    rtde_c.setTcp(TCP_OFFSET)
    time.sleep(0.1)
    home = rtde_r.getActualTCPPose()  # the start pose: after the scans the arm returns here before picking
    q_start = np.array(rtde_r.getActualQ())
    home_q = arm_home.get(args.arm)  # the arm's home joints (the reference of the motion guard)
    # After setTcp, so getActualTCPPose() (drawn as the calibration check) is the fingertip, not the flange.
    pick_pts = [None]
    known, base_known, jaw_margin = [], None, 0.0  # --targets: poses known from earlier runs (no wrist scan)
    rest_h = []  # --targets: per pick, its bottom above the table (taken off a stack); [] / 0 = on the table
    if args.targets:
        with open(args.targets) as f:
            tg = json.load(f)
        pick_pts = [np.array(p, dtype=np.float64) for p in tg["pick"]]
        place = np.array(tg["place"], dtype=np.float64)
        known = list(tg.get("known") or [])
        base_known = tg.get("base")
        jaw_margin = float(tg.get("jaw_margin", 0.0))
        rest_h = [float(r or 0.0) for r in tg.get("rest_h") or []]
        why = "" if args.no_guard else next((g for g in [guard.point_problem(p, f"object {i + 1}")
                                                         for i, p in enumerate(pick_pts)]
                                             + [guard.point_problem(place, "the place spot")] if g), "")
        if why:  # refused before anything is switched on
            if args.receipt:
                with open(args.receipt, "w") as f:
                    json.dump({"status": "failed", "error": f"refused by the motion guard: {why}", "objects": []}, f)
            rtde_c.stopScript()
            raise SystemExit(f"refused by the motion guard: {why}")
        print(f"targets from {args.targets}: {len(pick_pts)} object(s) -> place {np.round(place[:2], 3).tolist()}")
    elif args.click:
        prompts = [f"object {i + 1} of {args.count} to pick (click its top)" if args.count > 1
                   else "object to pick (click its top)" for i in range(args.count)]
        clicked = click_points(args.arm, rtde_r, prompts + ["place spot"])
        pick_pts, place = clicked[:-1], clicked[-1]
    else:
        place = click_place_point(args.arm, rtde_r) if args.place_click else None
    if len(pick_pts) > 1 and args.place_offset is not None:
        raise SystemExit("--count > 1 stacks at the clicked place spot; drop --place-offset")
    if len(pick_pts) > 1 and (place is None or args.hold):
        raise SystemExit("--count > 1 needs a place spot to stack on (and no --hold)")
    mover = motion.Mover(rtde_c, rtde_r, profile, executor=args.executor,
                         servo_lookahead=args.servo_lookahead, servo_gain=args.servo_gain,
                         joint_v=args.joint_vel, joint_a=args.joint_acc, resume=args.resume,
                         host=arm_cfg.robot_host, tcp=TCP_OFFSET, arm=None if args.no_guard else args.arm)
    print(f"servoL look-ahead {mover.servo_lookahead:.3f} s, gain {mover.servo_gain:.0f}")
    if not args.dry_run and not mover.unwind():  # a wrist wound by a full turn or more: undone before anything else
        rtde_c.stopScript()
        raise SystemExit("the last wrist joint is wound up and could not be turned back; scripts/ur3_real.sh home")
    if args.record_servo:
        rtde_r.startFileRecording(args.record_servo, [
            "timestamp", "target_TCP_pose", "actual_TCP_pose", "target_TCP_speed", "actual_TCP_speed",
            "target_q", "actual_q"])
        print(f"recording RTDE to {args.record_servo}")
    gripper = DHGripper(dataclasses.replace(arm_cfg.gripper, open_position=OPEN_POSITION, force_percent=args.force))
    if not gripper.set_low_latency():
        print("note: gripper serial low-latency mode not available (reads stay ~15 ms)")
    gripper.ensure_initialized()
    gripper.open_jaw()
    ww, wh = map(int, args.wrist_res.split("x"))
    cam = WristDepth(serial, os.path.join(os.path.dirname(os.path.abspath(__file__)), f"gripper_mask_{args.arm}.png"),
                     ww, wh)
    stack_h, stack_xy, stack_R = 0.0, None, None  # what is already stacked at the place spot
    stack_box = None  # --fine-place: (size along stack_R's closing axis, size across it, own height, round)
    ci = 1 if CLOSE_AXIS == "y" else 0  # the gripper-frame axis the jaw closes along
    multi = len(pick_pts) > 1
    receipt = {"status": "running", "base": None, "objects": [{} for _ in pick_pts],
               "xy_offset": [float(xy_offset[0]), float(xy_offset[1])]}
    known = (known + [None] * len(pick_pts))[:len(pick_pts)]
    try:
        # ---- Phase 0: placing onto an object (the clicked / chosen place is above the table): scan it
        # with the wrist camera too, so the first object lands on its real top-face centre, at its
        # measured height and squared up with it - the D435i alone is ~2-3 cm off, half a cube.
        pk = None  # --insert: the pocket (pick3d/insert.py), from the base scan
        if args.insert and (place is None or len(pick_pts) != 1 or args.place_offset is not None):
            raise SystemExit("--insert needs --targets with one object and a place on the block")
        if args.insert:  # the pocket and the part are measured on these scans, every time, at the place /
            base_known = None  # grasp yaws (their camera errors cancel): no pose from an earlier run
            known = [None] * len(pick_pts)
        if base_known is not None and place is not None:  # where an earlier run put / saw it
            stack_xy, stack_R = np.array(base_known["xy"], float), np.array(base_known["R"], float)
            stack_h = float(base_known["height"])
            receipt["base"] = {"xy": stack_xy.tolist(), "height": stack_h, "scanned": False}
            if base_known.get("width"):
                stack_box = (float(base_known["width"]), float(base_known.get("width_alt") or base_known["width"]),
                             float(base_known.get("own_height") or stack_h), bool(base_known.get("round")))
            print(f"base object known from an earlier run: top face centre {np.round(stack_xy, 4).tolist()}, "
                  f"{stack_h * 100:.1f} cm tall (no scan)")
        elif (place is not None and args.place_offset is None and (place[2] >= TABLE_SNAP or args.insert)
                and not args.no_base_scan):
            print("===== scanning the object to stack on =====")
            look_target = look_pose_for(place[[0, 1, 3]], T_tcp_cam, rtde_r.getActualTCPPose())
            go_to_look(mover, rtde_r, look_target)
            pcd_b, look_b = scan(mover, rtde_r, cam, T_tcp_cam, z_offset, xy_offset=xy_offset,
                                 fuse=args.fusion, focus_xy=place[:2])
            o3d.io.write_point_cloud(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                  "last_scan_base.ply"), pcd_b)
            obj_b, table_b, plane_b = find_object(pcd_b, place[:2], expect_h=float(place[2]))
            info_b = {}
            T_b, width_b, top_b = plan_grasp(obj_b, table_b, pose_to_T(look_b)[:3, :3], args.depth,
                                             args.clearance, 0.0, plane=plane_b, info=info_b)
            stack_xy, stack_R, stack_h = T_b[:2, 3].copy(), T_b[:3, :3].copy(), float(top_b - table_b)
            stack_box = (float(width_b), float(info_b.get("width_alt") or width_b), stack_h,
                         bool(info_b.get("round")))
            receipt["base"] = {"xy": stack_xy.tolist(), "height": stack_h, "scanned": True, "R": stack_R.tolist(),
                               "T_grasp": T_b.tolist(), "width": float(width_b), "top_z": float(top_b),
                               "table_z": float(table_b), "bottom_z": float(table_b), "round": stack_box[3],
                               "width_alt": info_b.get("width_alt")}
            print(f"base object: top face centre {np.round(stack_xy, 4).tolist()}, {stack_h * 100:.1f} cm tall "
                  f"(D435i said {np.round(place[:2], 3).tolist()}, {place[2] * 100:.1f} cm; "
                  f"{np.linalg.norm(stack_xy - place[:2]) * 1000:.0f} mm apart)")
            if args.insert:
                bt = insert.block_top(np.asarray(obj_b.points))
                if bt is None:
                    raise RuntimeError("the block's top surface was not found (pick3d/insert.py)")
                top_b, block_xy = bt  # its own top (a part standing on it, from an earlier try, does not count)
                if np.linalg.norm(block_xy - place[:2]) > INSERT_RELOOK:  # seen off to the side: partly out of view
                    print(f"[insert] the block is {np.linalg.norm(block_xy - place[:2]) * 1000:.0f} mm from where it was "
                          "looked for: once more, centred on it")
                    pcd_b, look_b, _ = scan_at_yaw(mover, rtde_r, cam, T_tcp_cam, z_offset, xy_offset, args.fusion,
                                                   [*block_xy, top_b], pose_to_T(look_b)[:3, :3])
                    obj_b, table_b, plane_b = find_object(pcd_b, block_xy, expect_h=float(top_b - table_b))
                    bt = insert.block_top(np.asarray(obj_b.points))
                    if bt is None:
                        raise RuntimeError("the block's top surface was not found (pick3d/insert.py)")
                    top_b, block_xy = bt
                stack_h = float(top_b - table_b)
                pk = insert.pocket(np.asarray(obj_b.points), float(top_b), block_xy, args.pocket)
                if pk is None:  # a part left in the mouth (an earlier try) hides it: as seen last, if the block is put
                    pk = insert.recall_pocket(args.arm, block_xy, float(top_b))
                    if pk is not None:
                        print("pocket not seen (covered?): the block has not moved, its pocket as seen last time")
                if pk is None:
                    raise RuntimeError("no square pocket found in the block's top surface (pick3d/insert.py)")
                R_look = pose_to_T(look_b)[:3, :3]
                stack_R = insert.squared(R_look, pk["yaw"])
                if pk["edges"] != "remembered" and yaw_between(R_look, stack_R) > INSERT_ALIGN_DEG:
                    print(f"[insert] the pocket again, with the wrist turned {yaw_between(R_look, stack_R):.0f} deg to "
                          "the yaw it is placed at")
                    pcd_b, look_b, R_look = scan_at_yaw(mover, rtde_r, cam, T_tcp_cam, z_offset, xy_offset, args.fusion,
                                                        [*pk["xy"], top_b], stack_R)
                    o3d.io.write_point_cloud(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                          "last_scan_base.ply"), pcd_b)
                    obj_b, table_b, plane_b = find_object(pcd_b, pk["xy"], expect_h=float(top_b - table_b))
                    bt = insert.block_top(np.asarray(obj_b.points))
                    pk2 = None if bt is None else insert.pocket(np.asarray(obj_b.points), bt[0], bt[1], args.pocket)
                    if pk2 is None:
                        raise RuntimeError("the pocket was not found again from the turned look")
                    (top_b, block_xy), pk = bt, pk2
                    stack_h = float(top_b - table_b)
                    stack_R = insert.squared(R_look, pk["yaw"])
                if pk["edges"] != "remembered":
                    insert.remember_pocket(args.arm, pk, block_xy, float(top_b))
                pk["R"] = stack_R
                stack_xy = pk["xy"].copy()
                stack_box = None  # (no top-camera fine place: the pocket is much finer than it)
                receipt["base"].update(xy=stack_xy.tolist(), R=stack_R.tolist(), pocket={
                    "xy": pk["xy"].tolist(), "yaw_deg": float(np.degrees(pk["yaw"])), "size": pk["size"].tolist(),
                    "floor": pk["floor"], "top_z": float(top_b)})
                print(f"pocket: centre {np.round(pk['xy'], 4).tolist()}, {pk['size'][0] * 1000:.1f} x "
                      f"{pk['size'][1] * 1000:.1f} mm, yaw {np.degrees(pk['yaw']):.1f} deg"
                      + (f", {(top_b - pk['floor']) * 1000:.1f} mm deep" if pk["floor"] is not None else "")
                      + f" (edges from {pk['edges']} points)")

        # The base was found by the wrist: the top camera's error there (its calibration drifts by cm) is taken
        # off the objects' photo positions too, so their scans look in the right place (small parts above all).
        if receipt.get("base") and receipt["base"].get("scanned") and place is not None:
            d = np.asarray(receipt["base"]["xy"], float) - place[:2]
            if pk is not None:
                d = block_xy - place[:2]  # (the block's top-face centre: the photo's object centre)
            if BASE_SHIFT_MIN < np.linalg.norm(d) < BASE_SHIFT_MAX:
                for k, p_ in enumerate(pick_pts):
                    if p_ is not None and known[k] is None:
                        pick_pts[k] = p_.copy()
                        pick_pts[k][:2] += d
                print(f"the base is {np.linalg.norm(d) * 1000:.0f} mm from the top camera's position: the objects to "
                      f"pick are looked for shifted by the same ({d[0] * 1000:+.0f}, {d[1] * 1000:+.0f} mm)")

        # ---- Phase 1: scan every object and plan its grasp, before anything is moved. Reverse click
        # order, so the arm ends next to the first object to pick.
        plans = [None] * len(pick_pts)
        for k in reversed(range(len(pick_pts))):
            pick_pt = pick_pts[k]
            if known[k] is not None:  # pose from an earlier run: no scan
                kn = known[k]
                top_z, bottom_z, table_z = float(kn["top_z"]), float(kn["bottom_z"]), float(kn["table_z"])
                # The recorded pose may be half a turn (from the other arm, or an earlier wrist yaw) or, on a
                # square object, a quarter turn from what this wrist reaches most easily: take that equivalent.
                # (the reach starts where the arm is now, or at the start pose if other objects are scanned first)
                back_home = not args.no_home and any(x is None for x in known)
                R_now = pose_to_T(home if back_home else rtde_r.getActualTCPPose())[:3, :3]
                T_rec = np.array(kn["T_grasp"], float)
                T_grasp, width, pre_turn, note = unwound_grasp(
                    T_rec, float(kn["width"]), R_now, kn.get("width_alt"),
                    q_start if back_home else np.array(rtde_r.getActualQ()), home_q, place)
                width_alt = float(kn["width"]) if width != float(kn["width"]) else kn.get("width_alt")
                saved = np.degrees(np.linalg.norm(cv2.Rodrigues(R_now.T @ T_rec[:3, :3])[0])
                                   - np.linalg.norm(cv2.Rodrigues(R_now.T @ T_grasp[:3, :3])[0]))
                if saved > 1.0 and not pre_turn:
                    print(f"object {k + 1}: symmetric jaw - the equivalent grasp saves {saved:.0f} deg of wrist turn")
                if note:
                    print(f"object {k + 1}: {note}")
                T_look = T_grasp.copy()
                T_look[2, 3] = top_z + 0.12
                plans[k] = dict(T_grasp=T_grasp, T_pre=pre_grasp(T_grasp, top_z), width=width, top_z=top_z,
                                table_z=table_z, bottom_z=bottom_z, look=T_to_pose(T_look), pcd=None, obj=None,
                                jaw_width=min(width + 2 * jaw_margin, MAX_GRASP_WIDTH), pre_turn=pre_turn,
                                width_alt=width_alt, round=bool(kn.get("round")))
                receipt["objects"][k].update(xy=T_grasp[:2, 3].tolist(), width=width, height=top_z - bottom_z,
                                             scanned=False, T_grasp=T_grasp.tolist(), top_z=top_z,
                                             bottom_z=bottom_z, table_z=table_z, width_alt=width_alt,
                                             round=bool(kn.get("round")))
                print(f"object {k + 1}: known from an earlier run (no scan): width {width * 1000:.1f} mm, top "
                      f"{top_z:.3f} m, grasp at {np.round(T_grasp[:3, 3], 4)}, jaw margin {jaw_margin * 1000:.0f} mm")
                continue
            if multi:
                print(f"===== scanning object {k + 1} of {len(pick_pts)} =====")
            if pick_pt is not None:
                look_target = look_pose_for(pick_pt[[0, 1, 3]], T_tcp_cam, rtde_r.getActualTCPPose())
                go_to_look(mover, rtde_r, look_target)
            pcd, look = scan(mover, rtde_r, cam, T_tcp_cam, z_offset, xy_offset=xy_offset, fuse=args.fusion,
                             focus_xy=None if pick_pt is None else pick_pt[:2])
            scan_ply = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    f"last_scan_obj{k + 1}.ply" if multi else "last_scan.ply")
            o3d.io.write_point_cloud(scan_ply, pcd)  # before find_object, so a failed run can be inspected
            print(f"saved fused cloud {scan_ply}")
            small = bool(args.insert or (pick_pt is not None and len(pick_pt) >= 3
                                         and OBJ_MIN_EXPECT <= pick_pt[2] < insert.SMALL_H))
            obj, table_z, plane = find_object(pcd, None if pick_pt is None else pick_pt[:2],
                                              expect_h=None if pick_pt is None or len(pick_pt) < 3
                                              or pick_pt[2] < OBJ_MIN_EXPECT else float(pick_pt[2]), small=small)
            with open(table_file(args.arm), "w") as f:
                json.dump({"table_z": float(table_z), "table_z_raw": float(table_z - z_offset),
                           "z_offset": z_offset, "time": time.strftime("%Y-%m-%d %H:%M:%S")}, f)
            info = {}
            T_grasp, width, top_z = plan_grasp(obj, table_z, pose_to_T(look)[:3, :3], args.depth,
                                               grasp_clearance(obj, table_z, args.clearance),
                                               args.tilt, plane=plane, info=info, scene=np.asarray(pcd.points))
            # the same jaw-symmetry choice as for known poses, so the wrist does not wind up grasp after grasp
            T_grasp, width_new, pre_turn, note = unwound_grasp(
                T_grasp, width, pose_to_T(home if not args.no_home else look)[:3, :3], info.get("width_alt"),
                q_start if not args.no_home else np.array(rtde_r.getActualQ()), home_q, place)
            if width_new != width:
                info["width_alt"], width = width, width_new
            if note:
                print(f"object {k + 1}: {note}")
            if args.insert and yaw_between(pose_to_T(look)[:3, :3], T_grasp[:3, :3]) > INSERT_ALIGN_DEG:
                print(f"[insert] the part again, with the wrist turned "
                      f"{yaw_between(pose_to_T(look)[:3, :3], T_grasp[:3, :3]):.0f} deg to the yaw it is grasped at")
                pcd, look, R_look = scan_at_yaw(mover, rtde_r, cam, T_tcp_cam, z_offset, xy_offset, args.fusion,
                                                [*T_grasp[:2, 3], top_z], T_grasp[:3, :3])
                obj, table_z, plane = find_object(pcd, T_grasp[:2, 3], small=True)
                info = {}
                T_grasp, width, top_z = plan_grasp(obj, table_z, R_look, args.depth,
                                                   grasp_clearance(obj, table_z, args.clearance), args.tilt,
                                                   plane=plane, info=info, scene=np.asarray(pcd.points))
            print(f"object: {len(obj.points)} pts, width {width * 1000:.1f} mm, "
                  f"top {top_z:.3f} m, table {table_z:.3f} m, grasp at {np.round(T_grasp[:3, 3], 4)}")
            if width > MAX_GRASP_WIDTH:
                raise RuntimeError(f"object {width * 1000:.0f} mm wider than the open jaw ({MAX_GRASP_WIDTH * 1000:.0f} mm)")
            # Off a stack, the wrist scan sees the whole stack: its bottom is the top camera's layer height,
            # lowered by REST_MARGIN (released a little high rather than pressed into the surface below).
            r = rest_h[k] if k < len(rest_h) else 0.0
            bottom_z = table_z + (max(0.0, r - REST_MARGIN) if r > TABLE_SNAP else 0.0)
            if bottom_z > table_z:
                print(f"object {k + 1} comes off a stack: its bottom {(bottom_z - table_z) * 1000:.0f} mm above the "
                      f"table (top camera layer {r * 1000:.0f} mm - {REST_MARGIN * 1000:.0f} mm)")
            plans[k] = dict(T_grasp=T_grasp, T_pre=pre_grasp(T_grasp, top_z), width=width, top_z=top_z,
                            table_z=table_z, bottom_z=bottom_z, look=look, pcd=pcd, obj=obj, jaw_width=width,
                            pre_turn=pre_turn, width_alt=info.get("width_alt"),
                            round=bool(info.get("round")))
            receipt["objects"][k].update(xy=T_grasp[:2, 3].tolist(), width=float(width),
                                         height=float(top_z - bottom_z), scanned=True, T_grasp=T_grasp.tolist(),
                                         top_z=float(top_z), bottom_z=float(bottom_z), table_z=float(table_z),
                                         width_alt=info.get("width_alt"), round=bool(info.get("round")))

        if not args.no_home and any(k is None for k in known):  # scans moved the arm away from the start
            if not mover.go([mover.travel(home, stop=True)], "back to the start pose"):
                raise RuntimeError("move back to the start pose failed")

        # ---- Phase 2: pick and place in click order without scanning again. Between objects the
        # release flows straight into the next reach (one continuous motion).
        for k, pl in enumerate(plans):
            T_grasp, T_pre, width, top_z = pl["T_grasp"], pl["T_pre"], pl["width"], pl["top_z"]
            table_z, look = pl["table_z"], pl["look"]
            last = k + 1 == len(plans)
            if multi:
                print(f"===== object {k + 1} of {len(plans)} =====")
            if k == 0:
                # Wrist turn to the grasp yaw (plan_grasp already picked the smallest one):
                #   move    - turned while travelling; done before the final slow APPROACH_DIST
                #   inplace - turned first on the spot (moveJ, last joint), then the reach only translates
                if pl.get("pre_turn") and not args.dry_run:  # unwind the wrist where it stands (see unwound_grasp)
                    if not mover.turn_wrist(pl["pre_turn"], label="unwind wrist"):
                        raise RuntimeError("wrist turn (unwinding) failed")
                start_raw = rtde_r.getActualTCPPose()  # the start pose (or the last scan view with --no-home)
                R_rel = pose_to_T(start_raw)[:3, :3].T @ T_grasp[:3, :3]
                wrist_turn = float(np.arctan2(R_rel[1, 0], R_rel[0, 0]))  # about the (vertical) tool z
                print(f"wrist turn to the grasp: {np.degrees(wrist_turn):+.1f} deg ({args.wrist_turn})")
                start = start_raw
                if args.wrist_turn == "inplace":
                    c, s_ = np.cos(wrist_turn), np.sin(wrist_turn)
                    start = T_to_pose(pose_to_T(start_raw) @ np.array([[c, -s_, 0, 0], [s_, c, 0, 0],
                                                                       [0, 0, 1, 0], [0, 0, 0, 1]]))
                approach = None
                if args.reach == "line":
                    approach, why = line_reach_wps(mover, start, T_grasp, top_z, width,
                                                   jaw_for(pl["jaw_width"]) / 1000 * JAW_OPEN)
                    if approach is None:
                        print(f"straight-line reach rejected: {why}; using the curved reach")
                if approach is None and args.reach in ("line", "curve"):
                    approach = reach_wps(mover, start, T_pre, T_grasp, top_z)
                    if approach is None:
                        print("curved reach would pass low over the object; using the boxy path")
                if approach is None:
                    approach = [mover.travel(T_to_pose(T_pre))] + descend_wps(mover, T_grasp)
                print(f"reach: {len(approach)} waypoints")
                if (args.dry_run or args.show) and pl["pcd"] is not None:  # the window blocks until closed
                    show(pl["pcd"], pl["obj"], T_grasp, [start] + [w.pose for w in approach])
                if args.dry_run:
                    return
                if args.teach_offset:
                    teach_offset(rtde_c, rtde_r, mover, T_grasp, top_z, args.arm, xy_offset, z_offset)
                    return
                if args.wrist_turn == "inplace" and not mover.turn_wrist(wrist_turn, label="align wrist to the grasp"):
                    raise RuntimeError("wrist turn failed")
                gripper.move_to(jaw_for(pl["jaw_width"]))  # pre-close while the arm travels
                pl["descent"] = descent_look(args, mover, rtde_r, cam, T_tcp_cam, pl, ci)
                try:
                    reached = mover.go(approach, "reach + grasp")
                finally:
                    end_look(mover, pl["descent"])
                if not reached:
                    raise RuntimeError("moveL to the grasp pose failed")
            # (k > 0: the previous release already flowed into this grasp)
            if (args.fine_grasp or args.calib_pinch) and not args.dry_run:
                # the jaw is open at the grasp pose: the wrist camera sees the object between the fingers
                half = grasp_half(pl, ci)
                depth_now = float(top_z - T_grasp[2, 3])
                if args.calib_pinch:
                    calibrate_pinch(mover, rtde_r, gripper, cam, T_tcp_cam, half, depth_now, args.arm)
                    mover.go([mover.travel(T_to_pose(T_pre))], "lift (calibration done)")
                    receipt["status"] = "calibrated"
                    return
                e_tcp, known = fine_grasp.camera_error(args.arm, ci)
                if not known.any():
                    got = fine_grasp.samples_of(args.arm, ci)
                    if len(got) < fine_grasp.SELF_MIN:
                        print("[fine grasp] camera error not learned yet (needs "
                              f"{fine_grasp.SELF_MIN} grasps, has {len(got)}): frames on the way down correct only gross offsets, measuring after closing")
                    else:
                        print(f"[fine grasp] camera error readings disagree ({len(got)} grasps, spread "
                              f"{fine_grasp.spread(got) * 1000:.1f} mm > {fine_grasp.SELF_SPREAD_MAX * 1000:.0f} mm: "
                              f"{[round(v * 1000, 1) for v in got]} mm): not correcting, measuring after closing")
                looks, rounds = [], fine_grasp.GRASP_ROUNDS if known.any() and not args.insert else 0
                # (--insert: the grasp stays where the nut was seen - its camera error cancels against the pocket's)
                dl = pl.get("descent")
                if dl is not None:  # frames on the way down (fine_grasp.DescentLook)
                    looks.append(dl.summary())
                    if dl.offset is not None:
                        rounds = 0
                        d = dl.offset
                        print(f"[fine grasp] on the way down ({len(dl.readings)} frames, the last "
                              f"{dl.readings[-1]['up_mm']:.0f} mm above): the object is {np.linalg.norm(d) * 1000:.1f} mm "
                              f"from the pinch point (tool x {d[0] * 1000:+.1f}, y {d[1] * 1000:+.1f} mm"
                              + ("" if known.all() else f", camera error not known on {int((~known).sum())} axis: "
                                 f"only what is beyond {fine_grasp.COARSE * 1000:.0f} mm corrected") + ") - "
                              + {"folded": "corrected during the descent",
                                 "within tol": "close enough", "too far": f"more than {fine_grasp.GRASP_MAX * 1000:.0f}"
                                 " mm: not believed, grasping as planned"}.get(dl.status, f"correcting at rest ({dl.why})"))
                        shift = None
                        if dl.status == "folded":
                            shift = dl.shift_base
                        elif dl.status == "at rest":
                            T_now = pose_to_T(rtde_r.getActualTCPPose())
                            T_now[:3, 3] += dl.shift_base
                            if not mover.go([mover.approach(T_to_pose(T_now))], "fine grasp correction"):
                                raise RuntimeError("fine grasp correction move failed")
                            shift = dl.shift_base
                        if shift is not None:
                            T_grasp, T_pre = T_grasp.copy(), T_pre.copy()
                            T_grasp[:3, 3] += shift
                            T_pre[:3, 3] += shift
                    else:
                        print("[fine grasp] no agreeing frames on the way down: one shot here at rest")
                for _ in range(rounds):
                    m = fine_grasp.measure(cam, T_tcp_cam, half, depth_now, e_tcp, known)
                    looks.append(m)
                    if not m["ok"]:
                        print(f"[fine grasp] no measurement ({m['why']}): grasping as planned")
                        break
                    d = np.array(m["offset"])
                    print(f"[fine grasp] the object's top face is {np.linalg.norm(d) * 1000:.1f} mm from the pinch "
                          f"point (tool x {d[0] * 1000:+.1f}, y {d[1] * 1000:+.1f} mm"
                          + ("" if known.all() else ", across the closing axis not corrected")
                          + f"; {m['points']} pts)")
                    if np.linalg.norm(d) > fine_grasp.GRASP_MAX:
                        print(f"[fine grasp] more than {fine_grasp.GRASP_MAX * 1000:.0f} mm: not believed, "
                              "grasping as planned")
                        break
                    if np.linalg.norm(d) < fine_grasp.GRASP_TOL:
                        break
                    T_now = pose_to_T(rtde_r.getActualTCPPose())
                    shift = T_now[:3, :3] @ np.array([d[0], d[1], 0.0])
                    T_now[:3, 3] += shift
                    if not mover.go([mover.approach(T_to_pose(T_now))], "fine grasp correction"):
                        raise RuntimeError("fine grasp correction move failed")
                    T_grasp = T_grasp.copy()
                    T_grasp[:3, 3] += shift
                    T_pre = T_pre.copy()
                    T_pre[:3, 3] += shift
                receipt["objects"][k]["fine_grasp"] = looks
                receipt["objects"][k]["T_grasp"] = T_grasp.tolist()
            state, t_close = grip_command(gripper, gripper.close_jaw)
            print(("picked" if state == GRIP_STATE_CAUGHT else f"grip state {state}: probably missed")
                  + f" (jaw closed in {t_close:.2f} s)")
            receipt["objects"][k].update(grip_state=int(state), grasped=state == GRIP_STATE_CAUGHT)
            try:  # the jaw opening it was caught at (for the records; the scanned width is `width`)
                receipt["objects"][k]["jaw_width"] = float(gripper.read_position()) / 1000.0 * JAW_OPEN
            except Exception:  # noqa: BLE001 - a missed serial read must not stop a grasp
                pass
            held = receipt["objects"][k].get("jaw_width")
            if (args.fine_grasp and state == GRIP_STATE_CAUGHT and held is not None and held >= JAW_HELD_MIN * width
                    and not args.dry_run and (len(fine_grasp.samples_of(args.arm, ci)) < fine_grasp.SELF_KEEP
                                              or args.insert)):  # --insert: this grasp's own reading is used
                # the jaw has pushed the object to the pinch point along the closing axis. Opened again (the arm
                # has not lifted: the object stays where it was pushed), the fingers are out of the shot (closed,
                # they are outside the open-jaw pixel mask and read as part of the face): what the camera reads
                # there along the closing axis is its own error (fine_grasp.camera_error). Then closed again.
                grip_command(gripper, lambda: gripper.move_to(jaw_for(pl["jaw_width"])))
                time.sleep(SCAN_SETTLE_S)
                if args.receipt:  # the shot itself, to check what it saw
                    try:
                        z_c, rgb_c = cam.rgbd()
                        stem = os.path.splitext(args.receipt)[0] + f"_centred{k + 1}"
                        np.savez_compressed(stem + ".npz", depth=z_c.astype(np.float16))
                        cv2.imwrite(stem + ".jpg", cv2.cvtColor(rgb_c, cv2.COLOR_RGB2BGR))
                    except Exception as ex:  # noqa: BLE001 - a debugging aid must not stop a grasp
                        print(f"[fine grasp] centred shot not saved: {ex}")
                f = fine_grasp.top_centre(fine_grasp.tcp_points(cam, T_tcp_cam), half, depth_now)
                if f is None:
                    print("[fine grasp] centred: the object's top face not found: not recorded")
                elif abs(float(f["size"][ci]) - width) > fine_grasp.SELF_SIZE_TOL:
                    print(f"[fine grasp] centred: the face reads {f['size'][ci] * 1000:.1f} mm wide along the closing "
                          f"axis, scanned {width * 1000:.1f} mm (partly hidden?): not recorded")
                    receipt["objects"][k]["closing_rejected"] = [float(f["xy"][ci]), float(f["size"][ci])]
                else:
                    n = fine_grasp.add_sample(args.arm, ci, f["xy"][ci])
                    print(f"[fine grasp] centred by the jaw: the object reads {f['xy'][ci] * 1000:+.1f} mm along the "
                          f"closing axis, face {f['size'][ci] * 1000:.1f} mm wide (the camera's error there; "
                          f"{n} grasp(s) recorded)")
                    receipt["objects"][k]["closing_reading"] = float(f["xy"][ci])
                state, t_close = grip_command(gripper, gripper.close_jaw)
                print(("picked again" if state == GRIP_STATE_CAUGHT else f"grip state {state} on closing again")
                      + f" (jaw closed in {t_close:.2f} s)")
                receipt["objects"][k].update(grip_state=int(state), grasped=state == GRIP_STATE_CAUGHT)
                try:
                    receipt["objects"][k]["jaw_width"] = float(gripper.read_position()) / 1000.0 * JAW_OPEN
                except Exception:  # noqa: BLE001
                    pass
                held = receipt["objects"][k].get("jaw_width")
            if state == GRIP_STATE_CAUGHT and held is not None and held < JAW_HELD_MIN * width and not args.dry_run:
                # caught, but far narrower than the object: a corner or an edge, not its two faces
                receipt["objects"][k].update(grasped=False, grasp_problem="jaw closed to "
                                             f"{held * 1000:.0f} mm on an object measured {width * 1000:.0f} mm wide")
                print(f"NOT held: the jaw closed to {held * 1000:.0f} mm, the object is {width * 1000:.0f} mm wide "
                      "(caught a corner or an edge; is the object lying flat?) - opening, nothing is carried")
                grip_command(gripper, lambda: gripper.move_to(jaw_for(pl["jaw_width"])))
                mover.go([mover.travel(T_to_pose(T_pre))], "lift (nothing held)")
                raise RuntimeError(f"object {k + 1} not held: " + receipt["objects"][k]["grasp_problem"]
                                   + "; it may have been pushed - it was not carried")
            if (state != GRIP_STATE_CAUGHT and held is not None and held < JAW_HELD_MIN * width
                    and not args.dry_run):  # closed past the object: nothing between the fingers
                receipt["objects"][k].update(grasped=False, grasp_problem=f"jaw closed to {held * 1000:.0f} mm "
                                             f"(grip state {state}) on an object measured {width * 1000:.0f} mm wide")
                print(f"MISSED: the jaw closed to {held * 1000:.0f} mm, the object is {width * 1000:.0f} mm wide - "
                      "opening, nothing is carried")
                grip_command(gripper, lambda: gripper.move_to(jaw_for(pl["jaw_width"])))
                mover.go([mover.travel(T_to_pose(T_pre))], "lift (nothing held)")
                raise RuntimeError(f"object {k + 1} missed: " + receipt["objects"][k]["grasp_problem"]
                                   + "; it may have been pushed - it was not carried")
            if args.hold:
                mover.go([mover.travel(T_to_pose(T_pre))], "lift")
                return

            if args.place_offset is not None:
                place = np.array([T_grasp[0, 3] + args.place_offset[0], T_grasp[1, 3] + args.place_offset[1], 0.0])
            if place is not None:
                target, R_place = place, None
                if stack_xy is not None:  # on top of the previous object: its real spot and height, squared up
                    target = np.array([stack_xy[0], stack_xy[1], stack_h])
                    R_g = T_grasp[:3, :3]
                    R_place = min((stack_R @ cv2.Rodrigues(np.array([0.0, 0.0, q * np.pi / 2]))[0] for q in range(4)),
                                  key=lambda R: np.linalg.norm(cv2.Rodrigues(R_g.T @ R)[0]))
                    if pk is not None:
                        R_place = pk["R"]  # the yaw the pocket was seen at (its camera error then cancels)
                    print(f"stacking on {stack_h * 100:.1f} cm at {np.round(stack_xy, 3).tolist()}, wrist turn "
                          f"{np.degrees(np.linalg.norm(cv2.Rodrigues(R_g.T @ R_place)[0])):.0f} deg on the way")
                    if pk is not None:
                        # The nut and the pocket were both measured by the wrist camera from the look height: its
                        # error is in both and cancels - except along the closing axis, where the jaw has centred
                        # the nut on the pinch point. There the camera's error (read after this grasp with the jaw
                        # reopened; else the learned one) is taken off the pocket's position. On top: what earlier
                        # insertions measured (insert_<arm>.json), in the gripper frame.
                        e_c = receipt["objects"][k].get("closing_reading")
                        src = "this grasp"
                        if e_c is None:
                            got = fine_grasp.samples_of(args.arm, ci)
                            e_c, src = (float(np.median(got)), f"median of {len(got)} grasps") if got else (0.0, "none")
                        off_tcp = insert.load_offset(args.arm)
                        target = target.copy()
                        target[:2] -= R_place[:2, ci] * e_c
                        target[:2] += R_place[:2, :2] @ off_tcp
                        receipt["objects"][k]["insert"] = {"offset_tcp": off_tcp.tolist(), "closing_error": e_c}
                        print(f"[insert] into the pocket, squared with it: camera error along the closing axis "
                              f"{e_c * 1000:+.1f} mm ({src}) taken off; learned place offset "
                              f"({off_tcp[0] * 1000:+.1f}, {off_tcp[1] * 1000:+.1f}) mm (gripper x, y)")
                # --verify-place: after the release, look at the placed object once before going back
                look_v = None
                surface = table_z + max(0.0, float(target[2])) if target[2] < TABLE_SNAP else table_z + target[2] + (
                    0.0 if stack_xy is not None else 0.005)
                top_expected = float(surface + (top_z - pl["bottom_z"]))
                if (args.verify_place or pk is not None) and last:
                    T_rel = T_grasp.copy()
                    if R_place is not None:
                        T_rel[:3, :3] = R_place
                    try:
                        VIEW_OFFSETS, views_before = VIEW_OFFSETS_1, VIEW_OFFSETS
                        look_v = look_pose_for(np.array([target[0], target[1], top_expected]), T_tcp_cam,
                                               T_to_pose(T_rel))
                        if np.hypot(look_v[0], look_v[1]) > ur3_reach.table_limit(look_v[2]):
                            look_v = None
                            print("check view of the placed object out of reach: not checked")
                    except RuntimeError as e:
                        look_v = None
                        print(f"no check view of the placed object ({e}): not checked")
                    finally:
                        VIEW_OFFSETS = views_before
                fine, fine_log = None, []
                own_h = float(top_z - pl["bottom_z"])
                held_box = (float(width), float(pl.get("width_alt") or width), own_h, bool(pl.get("round")))
                if args.fine_place and stack_xy is not None and stack_box is not None and not args.dry_run:
                    def fine(T_hover, surface_z, box=stack_box, R_t=stack_R, xy_t=stack_xy.copy()):
                        c = T_hover[:3, ci]
                        # the target's size along the jaw's closing direction / across it (it is squared up)
                        along = abs(float(R_t[:2, ci] @ c[:2])) > 0.707
                        t_half = (box[0] / 2, box[1] / 2) if along else (box[1] / 2, box[0] / 2)
                        bottom = surface_z + 0.003 + fine_place.FINE_HOVER
                        snap = top_snapshot(args.arm)
                        if args.receipt:  # kept with the run, so a look can be measured again
                            try:
                                snap.save(f"{os.path.splitext(args.receipt)[0]}_fine{len(fine_log) + 1}.npz")
                            except Exception as e:  # noqa: BLE001 - a full disk must not stop a place
                                print(f"[fine] photo not saved: {e}")
                        m = fine_place.measure(
                            snap,
                            {"xy": T_hover[:2, 3], "z": (bottom, float(T_hover[2, 3]) - 0.003),
                             "half": (held_box[0] / 2, held_box[1] / 2), "round": held_box[3]},
                            {"xy": xy_t, "z": (surface_z - box[2], surface_z), "half": t_half, "round": box[3]}, c)
                        fine_log.append(m)
                        return m
                elif args.fine_place and stack_xy is not None:
                    print("[fine] the target's size is not known: placing as planned")
                T_placed = place_object(mover, gripper, T_grasp, T_pre, table_z, target, look,
                                        args.reach == "box", R_place, known_height=stack_xy is not None,
                                        retreat=last and look_v is None, line=args.path == "line",
                                        clear=float(top_z - T_grasp[2, 3]) + RELEASE_CLEAR,
                                        release_to=jaw_for(max(width, plans[k + 1]["jaw_width"] if not last else 0.0)),
                                        bottom_z=pl["bottom_z"], fine=fine)
                if fine_log:
                    receipt["objects"][k]["fine"] = fine_log
                stack_box = held_box  # the next object goes onto this one
                # The released object now sits on the stack: its height adds to the stack.
                if stack_xy is None:  # first object: on the table, or on the clicked surface (+ release margin)
                    stack_h = 0.0 if place[2] < TABLE_SNAP else place[2] + 0.005
                stack_h += top_z - pl["bottom_z"]
                stack_xy, stack_R = T_placed[:2, 3].copy(), T_placed[:3, :3].copy()
                receipt["objects"][k].update(placed_xy=stack_xy.tolist(), stack_height=float(stack_h), released=True,
                                             T_placed=T_placed.tolist(), placed_bottom_z=float(
                                                 T_placed[2, 3] - 0.003 - (T_grasp[2, 3] - pl["bottom_z"])))
                if look_v is not None:
                    Rr = T_grasp[:3, :3].T @ T_placed[:3, :3]
                    check = {"ok": False, "closing": T_grasp[:3, 1 if CLOSE_AXIS == "y" else 0].tolist(),
                             "turn_deg": float(np.degrees(np.arctan2(Rr[1, 0], Rr[0, 0]))),
                             "target": [float(T_placed[0, 3]), float(T_placed[1, 3]), top_expected]}
                    receipt["objects"][k]["verify"] = check
                    at = np.array(rtde_r.getActualTCPPose()[:3])
                    if not mover.go(retreat_wps(mover, T_placed, look_v, turn_to_look=True,
                                                clear=float(top_z - T_grasp[2, 3]) + RELEASE_CLEAR), "to the check view"):
                        if np.linalg.norm(np.array(rtde_r.getActualTCPPose()[:3]) - at) > 0.005:
                            raise RuntimeError("move to the check view failed")
                        # refused before moving (the view is out of the arm's range): the object is placed,
                        # only not measured
                        print("check view not reachable: the placed object is not measured")
                        receipt["objects"][k].pop("verify", None)
                        look_v = None
                        if not mover.go(retreat_wps(mover, T_placed, look,
                                                    clear=float(top_z - T_grasp[2, 3]) + RELEASE_CLEAR), "retreat"):
                            raise RuntimeError("retreat after the release failed")
                if look_v is not None:
                    gripper.open_jaw()  # the gripper pixel mask is for the open jaw
                    try:
                        VIEW_OFFSETS, views_before = VIEW_OFFSETS_1, VIEW_OFFSETS
                        pcd_v, _ = scan(mover, rtde_r, cam, T_tcp_cam, z_offset, xy_offset=xy_offset,
                                        fuse=args.fusion, focus_xy=T_placed[:2, 3])
                        if pk is not None:  # did it go in? and where is it against the pocket (one scan)
                            check.update(insert_check(np.asarray(pcd_v.points), pk, receipt["base"]["pocket"]["top_z"],
                                                      float(top_z - pl["bottom_z"]), R_place, args.arm))
                            receipt["objects"][k]["insert"].update(check)
                            raise _Checked()
                        obj_v, table_v, plane_v = find_object(pcd_v, T_placed[:2, 3])
                        info_v = {}
                        T_v, width_v, top_v = plan_grasp(obj_v, table_v, T_placed[:3, :3], args.depth, args.clearance,
                                                         args.tilt, plane=plane_v, info=info_v)
                        err = [float(T_v[0, 3] - T_placed[0, 3]), float(T_v[1, 3] - T_placed[1, 3]),
                               float(top_v - top_expected)]
                        check.update(T_grasp=T_v.tolist(), width=float(width_v), width_alt=info_v.get("width_alt"),
                                     top_z=float(top_v), table_z=float(table_v), error=err,
                                     ok=bool(np.hypot(err[0], err[1]) <= rsi.PLACE_OK[0]
                                             and abs(err[2]) <= rsi.PLACE_OK[1]))
                        print(f"placed object measured: {np.hypot(err[0], err[1]) * 1000:.1f} mm from its target in "
                              f"x-y ({err[0] * 1000:+.1f}, {err[1] * 1000:+.1f}), top {err[2] * 1000:+.1f} mm"
                              + ("" if check["ok"] else " - NOT where it should be"))
                    except _Checked:
                        pass
                    except RuntimeError as e:
                        check["error_text"] = str(e)
                        print(f"placed object not found by the check view: {e}")
                    finally:
                        VIEW_OFFSETS = views_before
                    mover.go(retreat_wps(mover, pose_to_T(rtde_r.getActualTCPPose()), look), "retreat")
                if not last:
                    nxt = plans[k + 1]["T_grasp"]
                    plans[k + 1]["descent"] = descent_look(args, mover, rtde_r, cam, T_tcp_cam, plans[k + 1], ci)
                    try:
                        reached = mover.go(transfer_wps(mover, T_placed, nxt,
                                                        clear=float(top_z - T_grasp[2, 3]) + RELEASE_CLEAR,
                                                        top_next=float(plans[k + 1]["top_z"])),
                                           f"release -> grasp object {k + 2}")
                    finally:
                        end_look(mover, plans[k + 1]["descent"])
                    if not reached:
                        raise RuntimeError("move to the next object failed")
            if place is None:
                mover.go([mover.travel(T_to_pose(T_pre))], "lift")
                input("ENTER = put it back and release (Ctrl+C = keep holding) ")
                T_place = T_grasp.copy()
                T_place[2, 3] += 0.003  # set down just above where it was picked
                mover.go(descend_wps(mover, T_place), "set down")
                grip_command(gripper, lambda: gripper.move_to(jaw_for(width)))
                mover.go([mover.travel(T_to_pose(T_pre)), mover.travel(keep_orientation(look, T_pre))], "retreat")
                print("released, back at the look pose")
        missed = [k + 1 for k, o in enumerate(receipt["objects"]) if o.get("grasped") is False]
        receipt["status"] = "dry_run" if args.dry_run else "failed" if missed else "succeeded"
        if missed:
            receipt["error"] = f"grip did not detect an object: object(s) {missed}"
        ins = receipt["objects"][-1].get("insert") if pk is not None else None
        if ins is not None and not args.dry_run and not missed and not ins.get("inserted"):
            receipt["status"] = "failed"
            receipt["error"] = ("not inserted: " + (ins.get("why") or "the check view did not see it")
                                + ("; it stands out of the block at the pocket" if ins.get("part_xy") else ""))
    except BaseException as e:
        receipt.update(status="failed", error=f"{type(e).__name__}: {e}")
        raise
    finally:
        if args.receipt:
            if receipt["status"] == "running":  # an early return: dry run, --teach-offset, --hold
                receipt["status"] = "dry_run" if args.dry_run else "incomplete"
            with open(args.receipt, "w") as f:
                json.dump(receipt, f, indent=1)
        if args.record_servo:
            rtde_r.stopFileRecording()
        cam.stop()
        gripper.shutdown()
        rtde_c.stopScript()


if __name__ == "__main__":
    main()
