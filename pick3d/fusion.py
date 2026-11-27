"""Multi-view wrist RGB-D fusion: per-view ICP pose refinement + TSDF integration.

The scan views come with poses from robot FK x hand-eye, which are a few mm apart from each
other (hand-eye error, robot accuracy): plain concatenation ghosts edges and smears surfaces.
Here every view is first aligned to the reference view with point-to-plane ICP (table: height
and tilt; object: in-plane position), then all views are integrated into one TSDF volume, which
averages the depth noise and drops flying pixels; the surface is extracted as a point cloud.

Depth and colour are undistorted to a pinhole first (TSDF integration assumes one); pure
Open3D / OpenCV / numpy, no robot or camera code.
"""

from dataclasses import dataclass, field
from typing import List

import cv2
import numpy as np
import open3d as o3d

ICP_VOXELS = (0.004, 0.002)  # m; coarse to fine
ICP_MAX_TRANS = 0.015  # m; larger corrections are treated as a failed registration
ICP_MAX_ROT = np.radians(3.0)
ICP_MIN_FITNESS = 0.3
ICP_RADIUS = 0.08  # m; ICP uses only points within this of the object (horizontal distance)
ICP_MIN_GAIN = 0.95  # accept a correction only if it cuts the fine-scale inlier rmse by >= 5% (or adds overlap)
TSDF_VOXEL = 0.002  # m
TSDF_TRUNC = 0.008  # m


@dataclass
class View:
    depth: np.ndarray  # (H, W) float32 metres on the undistorted pinhole, 0 = no data
    color: np.ndarray  # (H, W, 3) uint8 RGB, undistorted
    K: np.ndarray  # 3x3 pinhole
    T_base_cam: np.ndarray  # 4x4, refined in place by refine_poses
    correction: np.ndarray = field(default_factory=lambda: np.eye(4))  # applied ICP delta (base frame)


class Undistorter:
    """Remaps depth (nearest) and colour (linear) of one camera to its pinhole with the same K."""

    def __init__(self, K, dist, size_wh):
        self.K = np.asarray(K, dtype=np.float64)
        self.map = cv2.initUndistortRectifyMap(self.K, np.asarray(dist, dtype=np.float64), None, self.K,
                                               size_wh, cv2.CV_32FC1)

    def __call__(self, depth, color):
        d = cv2.remap(depth.astype(np.float32), *self.map, cv2.INTER_NEAREST)
        c = cv2.remap(color, *self.map, cv2.INTER_LINEAR)
        return d, c


def mask_above(depth, K, T_base_cam, z_max):
    """Zero the depth pixels whose base-frame point lies above z_max (e.g. the gripper itself)."""
    H, W = depth.shape
    v, u = np.indices((H, W))
    z = depth
    x = (u - K[0, 2]) / K[0, 0] * z
    y = (v - K[1, 2]) / K[1, 1] * z
    zb = T_base_cam[2, 0] * x + T_base_cam[2, 1] * y + T_base_cam[2, 2] * z + T_base_cam[2, 3]
    out = depth.copy()
    out[(z > 0) & (zb > z_max)] = 0.0
    return out


def _rgbd(view: View, depth_trunc=1.0):
    return o3d.geometry.RGBDImage.create_from_color_and_depth(
        o3d.geometry.Image(np.ascontiguousarray(view.color)), o3d.geometry.Image(view.depth),
        depth_scale=1.0, depth_trunc=depth_trunc, convert_rgb_to_intensity=False)


def _intrinsic(view: View):
    H, W = view.depth.shape
    K = view.K
    return o3d.camera.PinholeCameraIntrinsic(W, H, K[0, 0], K[1, 1], K[0, 2], K[1, 2])


def view_cloud(view: View, T=None) -> o3d.geometry.PointCloud:
    """The view as a coloured point cloud in the base frame (with pose T, default its own)."""
    pc = o3d.geometry.PointCloud.create_from_rgbd_image(_rgbd(view), _intrinsic(view))
    return pc.transform(view.T_base_cam if T is None else T)


def _crop(pc, center_xy, radius):
    P = np.asarray(pc.points)
    return pc.select_by_index(np.where(np.linalg.norm(P[:, :2] - center_xy, axis=1) < radius)[0])


def refine_poses(views: List[View], ref: int = 0, focus_xy=None, radius=ICP_RADIUS) -> List[str]:
    """Point-to-plane ICP (Tukey-robust, coarse to fine) of every view onto views[ref] in the base
    frame; updates T_base_cam. Geometry, not colour: the table fixes height and tilt, the object
    fixes the in-plane position (table texture is too weak or repetitive to trust). Only points
    within `radius` of focus_xy (the object; default: the reference view's highest points) are
    used - on the whole view the big flat table drowns the object (synthetic test: mean
    misalignment 6.0 -> 4.0 mm whole view, -> 1.25 mm cropped to 8 cm). Returns log lines."""
    log = []
    target_full = view_cloud(views[ref])
    if focus_xy is None:
        P0 = np.asarray(target_full.points)
        focus_xy = P0[P0[:, 2] > np.percentile(P0[:, 2], 98)][:, :2].mean(0)
    focus_xy = np.asarray(focus_xy, dtype=np.float64)[:2]
    target_full = _crop(target_full, focus_xy, radius)
    for i, v in enumerate(views):
        if i == ref:
            continue
        source_full = _crop(view_cloud(v), focus_xy, radius)
        delta = np.eye(4)
        res = None
        fine = ICP_VOXELS[-1]
        src_f, tgt_f = source_full.voxel_down_sample(fine), target_full.voxel_down_sample(fine)
        before = o3d.pipelines.registration.evaluate_registration(src_f, tgt_f, fine * 1.5, np.eye(4))
        for vox in ICP_VOXELS:
            src = source_full.voxel_down_sample(vox)
            tgt = target_full.voxel_down_sample(vox)
            tgt.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=vox * 3, max_nn=30))
            loss = o3d.pipelines.registration.TukeyLoss(k=vox)
            res = o3d.pipelines.registration.registration_icp(
                src, tgt, vox * 1.5, delta,
                o3d.pipelines.registration.TransformationEstimationPointToPlane(loss),
                o3d.pipelines.registration.ICPConvergenceCriteria(relative_fitness=1e-7,
                                                                  relative_rmse=1e-7, max_iteration=60))
            delta = res.transformation
        trans = float(np.linalg.norm(delta[:3, 3]))
        rot = float(np.arccos(np.clip((np.trace(delta[:3, :3]) - 1) / 2, -1, 1)))
        after = o3d.pipelines.registration.evaluate_registration(src_f, tgt_f, fine * 1.5, delta)
        better = (after.inlier_rmse < ICP_MIN_GAIN * before.inlier_rmse) or (after.fitness > before.fitness + 0.05)
        if res.fitness >= ICP_MIN_FITNESS and trans <= ICP_MAX_TRANS and rot <= ICP_MAX_ROT and better:
            v.T_base_cam = delta @ v.T_base_cam
            v.correction = delta
            log.append(f"view {i}: ICP {trans * 1000:.1f} mm / {np.degrees(rot):.2f} deg "
                       f"(fitness {res.fitness:.2f}, rmse {res.inlier_rmse * 1000:.2f} mm)")
        else:
            log.append(f"view {i}: ICP rejected ({trans * 1000:.1f} mm / {np.degrees(rot):.2f} deg, fitness "
                       f"{before.fitness:.2f}->{after.fitness:.2f}, rmse {before.inlier_rmse * 1000:.2f}->"
                       f"{after.inlier_rmse * 1000:.2f} mm); kept the FK pose")
    return log


def tsdf_fuse(views: List[View], voxel=TSDF_VOXEL, trunc_voxels=TSDF_TRUNC / TSDF_VOXEL,
              weight_threshold=1.0, device="CPU:0") -> o3d.geometry.PointCloud:
    """Integrate all views into a TSDF voxel block grid and extract the surface (base frame).

    Uses the tensor VoxelBlockGrid: the legacy ScalableTSDFVolume of this Open3D (0.20) extracts
    nothing. device "CUDA:0" runs it on the GPU."""
    import open3d.core as o3c
    dev = o3c.Device(device)
    vbg = o3d.t.geometry.VoxelBlockGrid(
        attr_names=("tsdf", "weight", "color"), attr_dtypes=(o3c.float32, o3c.float32, o3c.float32),
        attr_channels=((1), (1), (3)), voxel_size=voxel, block_resolution=16, block_count=40000, device=dev)
    for v in views:
        depth = o3d.t.geometry.Image(o3c.Tensor(np.ascontiguousarray(v.depth, dtype=np.float32))).to(dev)
        color = o3d.t.geometry.Image(o3c.Tensor(np.ascontiguousarray(v.color, dtype=np.float32) / 255.0)).to(dev)
        K = o3c.Tensor(v.K, o3c.float64)
        ext = o3c.Tensor(np.linalg.inv(v.T_base_cam), o3c.float64)
        blocks = vbg.compute_unique_block_coordinates(depth, K, ext, depth_scale=1.0, depth_max=1.0,
                                                      trunc_voxel_multiplier=trunc_voxels)
        vbg.integrate(blocks, depth, color, K, K, ext, depth_scale=1.0, depth_max=1.0,
                      trunc_voxel_multiplier=trunc_voxels)
    return vbg.extract_point_cloud(weight_threshold=weight_threshold).to_legacy()
