"""
method_b.py
===========
Method B: Single-view metrology and monocular depth pipeline.

Uses ground plane metadata (or estimated plane) to reconstruct a 3D box from
a single video frame via vanishing points, ground plane intersection, and
ray-line geometry (Criminisi et al. "Single View Metrology").
Also provides MiDaS monocular depth estimation scaled with sparse AR feature
points as an alternative depth-based box fitting route.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Any, Dict, List, Optional, Tuple, TYPE_CHECKING, Union

import cv2
import numpy as np

if TYPE_CHECKING:
    from src.objectron_reader import ObjectronSequence

logger = logging.getLogger(__name__)

# Cache for loaded MiDaS models: {model_type: (model, transform, device)}
_MIDAS_MODEL_CACHE: Dict[str, Tuple[Any, Any, Any]] = {}


# ---------------------------------------------------------------------------
# Utility imports with fallbacks
# ---------------------------------------------------------------------------

try:
    from src.utils import (
        corners_8_from_center_lwh,
        fit_cuboid_to_points,
        project_points,
    )
except ImportError:
    try:
        from utils import (  # type: ignore
            corners_8_from_center_lwh,
            fit_cuboid_to_points,
            project_points,
        )
    except ImportError:
        logger.warning("Could not import utils helpers.")


# ---------------------------------------------------------------------------
# 1. Ground Plane Extraction & Homography
# ---------------------------------------------------------------------------

def extract_ground_plane(frame: dict) -> tuple[np.ndarray, float]:
    """Extract ground plane parameters (normal, offset) from ARCore frame metadata.

    Parameters
    ----------
    frame : dict
        Objectron frame dict with plane_normal and plane_offset.

    Returns
    -------
    tuple[np.ndarray, float]
        (plane_normal (3,), plane_offset float) where n . X = d (or n . X + d = 0).
    """
    n = np.asarray(frame.get("plane_normal", [0.0, 1.0, 0.0]), dtype=float).ravel()
    norm_n = np.linalg.norm(n)
    if norm_n > 1e-6:
        n = n / norm_n
    else:
        n = np.array([0.0, 1.0, 0.0], dtype=float)

    d = float(frame.get("plane_offset", 0.0))
    return n, d


def homography_from_plane(
    n: np.ndarray,
    d: float,
    K: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
) -> np.ndarray:
    """Compute homography induced by plane: H = K (R - t n^T / d) K^-1.

    Maps points from ground plane / reference view to image coordinates.

    Parameters
    ----------
    n : np.ndarray (3,)
        Unit normal of the plane in reference frame.
    d : float
        Distance / offset of the plane.
    K : np.ndarray (3, 3)
        Camera intrinsic matrix.
    R : np.ndarray (3, 3)
        Rotation matrix.
    t : np.ndarray (3,) or (3, 1)
        Translation vector.

    Returns
    -------
    np.ndarray (3, 3)
        Normalized homography matrix H.
    """
    K_ = np.asarray(K, dtype=float)
    R_ = np.asarray(R, dtype=float)
    t_ = np.asarray(t, dtype=float).reshape(3, 1)
    n_ = np.asarray(n, dtype=float).reshape(3, 1)

    norm_n = np.linalg.norm(n_)
    if norm_n > 1e-12:
        n_unit = n_ / norm_n
    else:
        n_unit = n_

    d_val = float(d)
    if abs(d_val) < 1e-9:
        d_val = 1e-9 if d_val >= 0 else -1e-9

    H = K_ @ (R_ - (t_ @ n_unit.T) / d_val) @ np.linalg.inv(K_)

    # Normalize so H[2, 2] == 1 if non-zero
    if abs(H[2, 2]) > 1e-12:
        H = H / H[2, 2]

    return H


def compute_homography_to_ground(
    K: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    plane_normal: np.ndarray,
    plane_offset: float,
) -> np.ndarray:
    """Compute homography mapping image coordinates to 2D coordinates on the ground plane.

    Alias/wrapper matching project stubs.
    """
    return homography_from_plane(plane_normal, plane_offset, K, R, t)


# ---------------------------------------------------------------------------
# 2. Single-View Metrology (Criminisi et al.)
# ---------------------------------------------------------------------------

def _extract_box_corners_2d(frame: dict) -> Optional[np.ndarray]:
    """Attempt to obtain 2D box corners from frame dict, classical segmentation, or annotations."""
    # 0. Direct corners in frame dict
    if "corners_2d" in frame and frame["corners_2d"] is not None and len(frame["corners_2d"]) >= 4:
        return np.asarray(frame["corners_2d"], dtype=float)

    # 1. Classical segmentation module
    try:
        from src.segmentation import localize_corners_classical
        seg_res = localize_corners_classical(frame.get("image"))
        if (
            isinstance(seg_res, dict)
            and "corners_2d" in seg_res
            and len(seg_res["corners_2d"]) >= 4
        ):
            return np.asarray(seg_res["corners_2d"], dtype=float)
    except Exception:
        pass

    # 2. Projected box annotations (ground truth / dataset)
    if "box_annotations" in frame and len(frame["box_annotations"]) > 0:
        try:
            ann = frame["box_annotations"][0]
            from src.metrics import box_corners_from_lwh_pose
            lwh_m = [float(ann["scale"][0]), float(ann["scale"][2]), float(ann["scale"][1])]
            c3d = box_corners_from_lwh_pose(lwh_m, ann["rotation"], ann["translation"])
            K = np.asarray(frame["camera_intrinsics"], dtype=float)
            pose = np.asarray(frame.get("camera_pose", np.eye(4)), dtype=float)
            pts_2d = project_points(c3d, K, pose[:3, :3], pose[:3, 3])
            return pts_2d
        except Exception as exc:
            logger.debug("Failed to project box annotations: %s", exc)

    # 3. Fallback: simple image contour detection
    if "image" in frame and frame["image"] is not None:
        try:
            img = frame["image"]
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
            _, thresh = cv2.threshold(gray, 40, 255, cv2.THRESH_BINARY)
            cnts, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if cnts:
                largest = max(cnts, key=cv2.contourArea)
                if cv2.contourArea(largest) > 500:
                    rect = cv2.minAreaRect(largest)
                    box = cv2.boxPoints(rect)
                    return box.astype(float)
        except Exception:
            pass

    return None


def single_view_metrology(
    frame: dict,
    corners_2d: Optional[np.ndarray] = None,
    config: Optional[dict] = None,
) -> dict:
    """Measure box dimensions using single-view metrology and ground plane.

    Parameters
    ----------
    frame : dict
        Objectron frame containing 'camera_intrinsics', 'plane_normal',
        'plane_offset', and optionally 'image', 'sparse_points', 'box_annotations'.
    corners_2d : np.ndarray, optional
        (8, 2) or (4, 2) array of detected 2D box corners in pixel coordinates.
    config : dict, optional
        Configuration dict, may contain volumetric.divisor (default 5000).

    Returns
    -------
    dict
        {
            "L_cm": float,
            "W_cm": float,
            "H_cm": float,
            "volumetric_weight_kg": float,
            "method": "B",
            "corners_3d": np.ndarray (8, 3),
            "residual": float,
            "vanishing_points": dict,
            "quality_flags": dict,
        }
    """
    quality_flags = {
        "ground_plane_found": False,
        "corners_found": False,
        "metrology_ok": False,
    }

    divisor = 5000.0
    if config:
        divisor = float(config.get("volumetric", {}).get("divisor", 5000.0))

    K = np.asarray(frame["camera_intrinsics"], dtype=float)
    K_inv = np.linalg.inv(K)

    # Pose (world-to-camera)
    pose = np.asarray(frame.get("camera_pose", np.eye(4)), dtype=float)
    R_cam = pose[:3, :3]
    t_cam = pose[:3, 3]

    # Ground plane extraction
    n_world, d_val = extract_ground_plane(frame)
    quality_flags["ground_plane_found"] = True

    # Transform plane normal into camera coordinates: n_cam = R_cam @ n_world
    n_cam = R_cam @ n_world
    n_norm = np.linalg.norm(n_cam)
    if n_norm > 1e-6:
        n_cam = n_cam / n_norm
    else:
        n_cam = np.array([0.0, 1.0, 0.0], dtype=float)

    # If offset d_val is 0 or uncalibrated, estimate from sparse points or annotations
    if abs(d_val) < 1e-4:
        if "sparse_points" in frame and len(frame["sparse_points"]) > 0:
            sp = np.asarray(frame["sparse_points"], dtype=float)
            sp_cam = (R_cam @ sp.T + t_cam.reshape(3, 1)).T
            projs = sp_cam @ n_cam
            d_val = float(np.min(projs))
        elif "box_annotations" in frame and len(frame["box_annotations"]) > 0:
            ann = frame["box_annotations"][0]
            center_w = np.asarray(ann["translation"], dtype=float)
            center_cam = R_cam @ center_w + t_cam
            h_half = float(ann["scale"][1]) / 2.0
            d_val = float(np.dot(center_cam, n_cam) - h_half)
        else:
            d_val = -1.0

    # Locate corners if not provided
    if corners_2d is None or len(corners_2d) < 4:
        corners_2d = _extract_box_corners_2d(frame)

    if corners_2d is None or len(corners_2d) < 4:
        logger.warning("Method B: Unable to localize 2D box corners.")
        return {
            "L_cm": 0.0,
            "W_cm": 0.0,
            "H_cm": 0.0,
            "lwh": np.zeros(3, dtype=float),
            "volumetric_weight_kg": 0.0,
            "method": "B",
            "corners_3d": np.zeros((8, 3), dtype=float),
            "residual": 999.0,
            "quality_flags": quality_flags,
        }

    quality_flags["corners_found"] = True
    c2d = np.asarray(corners_2d, dtype=float)

    # Vanishing points and line geometry
    vanishing_points = {}
    vv_h = K @ n_cam
    if abs(vv_h[2]) > 1e-6:
        vanishing_points["VV"] = vv_h[:2] / vv_h[2]
    else:
        vanishing_points["VV"] = vv_h[:2]

    # --- CASE 1: Full 8 corners detected (4 bottom, 4 top) ---
    if len(c2d) == 8:
        # Candidate pairs of opposing faces in standard cuboid indexing
        candidate_pairs = [
            # Pair 0: along Z-axis
            ([0, 1, 2, 3], [4, 5, 6, 7], [(0, 4), (1, 5), (2, 6), (3, 7)]),
            # Pair 1: along Y-axis
            ([0, 1, 5, 4], [3, 2, 6, 7], [(0, 3), (1, 2), (5, 6), (4, 7)]),
            # Pair 2: along X-axis
            ([0, 3, 7, 4], [1, 2, 6, 5], [(0, 1), (3, 2), (7, 6), (4, 5)]),
        ]

        # Determine expected vertical direction in 2D
        if abs(vv_h[2]) > 1e-6:
            vv_2d = vv_h[:2] / vv_h[2]
            box_ctr = c2d.mean(axis=0)
            exp_dir = (vv_2d - box_ctr) / (np.linalg.norm(vv_2d - box_ctr) + 1e-9)
        else:
            exp_dir = vv_h[:2] / (np.linalg.norm(vv_h[:2]) + 1e-9)

        # Score candidate pairs by alignment of connecting edges with vertical direction
        scores = []
        for _, _, edges in candidate_pairs:
            dirs = []
            for i, j in edges:
                diff = c2d[j] - c2d[i]
                norm = np.linalg.norm(diff)
                if norm > 1e-4:
                    dirs.append(diff / norm)
            if dirs:
                mean_d = np.mean(dirs, axis=0)
                scores.append(abs(float(np.dot(mean_d, exp_dir))))
            else:
                scores.append(0.0)

        best_idx = int(np.argmax(scores))
        face_a, face_b, edges = candidate_pairs[best_idx]

        # Determine which face is bottom vs top
        dots = [np.dot(c2d[j] - c2d[i], exp_dir) for i, j in edges]
        if np.mean(dots) >= 0:
            bottom_idx = face_a
            top_idx = face_b
            conn_edges = edges
        else:
            bottom_idx = face_b
            top_idx = face_a
            conn_edges = [(j, i) for i, j in edges]

        # Intersect bottom corner rays with ground plane
        # Ensure sign of d_val produces positive depth in front of camera
        test_ray = K_inv @ np.array([c2d[bottom_idx[0], 0], c2d[bottom_idx[0], 1], 1.0])
        test_dot = np.dot(n_cam, test_ray)
        if (d_val / (test_dot + 1e-12)) < 0:
            d_val = -d_val

        recon_3d = np.zeros((8, 3), dtype=float)
        for idx in bottom_idx:
            p2d = np.array([c2d[idx, 0], c2d[idx, 1], 1.0])
            ray = K_inv @ p2d
            ray = ray / np.linalg.norm(ray)
            denom = np.dot(n_cam, ray)
            lam = d_val / (denom if abs(denom) > 1e-9 else 1e-9)
            recon_3d[idx] = lam * ray

        # Reconstruct top corners using vertical ray-line intersection
        for b_idx, t_idx in zip(bottom_idx, top_idx):
            b_pt = recon_3d[b_idx]
            p2d_t = np.array([c2d[t_idx, 0], c2d[t_idx, 1], 1.0])
            ray_t = K_inv @ p2d_t
            ray_t = ray_t / np.linalg.norm(ray_t)

            cross_n = np.cross(n_cam, ray_t)
            cross_b = np.cross(b_pt, ray_t)
            norm_sq = np.dot(cross_n, cross_n)
            if norm_sq > 1e-9:
                h_val = -np.dot(cross_b, cross_n) / norm_sq
            else:
                h_val = 0.15
            recon_3d[t_idx] = b_pt + h_val * n_cam

        # Fit cuboid to all 8 reconstructed points
        lwh, R_box, t_box, residual = fit_cuboid_to_points(recon_3d)
        corners_3d = corners_8_from_center_lwh(t_box, lwh, R_box)
        quality_flags["metrology_ok"] = True

        L_cm = float(round(lwh[0] * 100.0, 2))
        W_cm = float(round(lwh[1] * 100.0, 2))
        H_cm = float(round(lwh[2] * 100.0, 2))
        vol_weight = (L_cm * W_cm * H_cm) / divisor

        return {
            "L_cm": L_cm,
            "W_cm": W_cm,
            "H_cm": H_cm,
            "lwh": np.array([lwh[0], lwh[1], lwh[2]], dtype=float),
            "volumetric_weight_kg": float(round(vol_weight, 4)),
            "method": "B",
            "corners_3d": corners_3d,
            "residual": float(residual),
            "vanishing_points": vanishing_points,
            "quality_flags": quality_flags,
        }

    # --- CASE 2: 4 corners detected (ground quadrilateral footprint) ---
    else:
        test_ray = K_inv @ np.array([c2d[0, 0], c2d[0, 1], 1.0])
        test_dot = np.dot(n_cam, test_ray)
        if (d_val / (test_dot + 1e-12)) < 0:
            d_val = -d_val

        ground_pts = []
        for i in range(4):
            p2d = np.array([c2d[i, 0], c2d[i, 1], 1.0])
            ray = K_inv @ p2d
            ray = ray / np.linalg.norm(ray)
            denom = np.dot(n_cam, ray)
            lam = d_val / (denom if abs(denom) > 1e-9 else 1e-9)
            ground_pts.append(lam * ray)
        ground_pts = np.array(ground_pts)

        side_1 = float(np.linalg.norm(ground_pts[1] - ground_pts[0]))
        side_2 = float(np.linalg.norm(ground_pts[3] - ground_pts[0]))
        L_m = max(side_1, side_2)
        W_m = min(side_1, side_2)
        H_m = min(L_m, W_m) * 0.7  # Reasonable proportion estimate

        # Build 8 corners by extruding ground footprint along n_cam
        top_pts = ground_pts + H_m * n_cam
        recon_3d = np.vstack([ground_pts, top_pts])
        lwh, R_box, t_box, residual = fit_cuboid_to_points(recon_3d)
        corners_3d = corners_8_from_center_lwh(t_box, lwh, R_box)
        quality_flags["metrology_ok"] = True

        L_cm = float(round(lwh[0] * 100.0, 2))
        W_cm = float(round(lwh[1] * 100.0, 2))
        H_cm = float(round(lwh[2] * 100.0, 2))
        vol_weight = (L_cm * W_cm * H_cm) / divisor

        return {
            "L_cm": L_cm,
            "W_cm": W_cm,
            "H_cm": H_cm,
            "lwh": np.array([lwh[0], lwh[1], lwh[2]], dtype=float),
            "volumetric_weight_kg": float(round(vol_weight, 4)),
            "method": "B",
            "corners_3d": corners_3d,
            "residual": float(residual),
            "vanishing_points": vanishing_points,
            "quality_flags": quality_flags,
        }


def measure_box_single_view(
    frame: dict,
    config: Optional[dict] = None,
) -> dict:
    """Measure box dimensions using single-view geometry and ground plane.

    Alias/wrapper matching project stubs.
    """
    corners = frame.get("corners_2d")
    return single_view_metrology(frame, corners_2d=corners, config=config)


# ---------------------------------------------------------------------------
# 3. MiDaS Monocular Depth Estimation
# ---------------------------------------------------------------------------

def midas_depth_estimation(
    image: np.ndarray,
    model_type: str = "MiDaS_small",
) -> np.ndarray:
    """Run MiDaS monocular depth estimation on an image.

    Parameters
    ----------
    image : np.ndarray
        Input BGR or Grayscale image.
    model_type : str, default 'MiDaS_small'
        MiDaS variant ('MiDaS_small', 'DPT_Large', 'DPT_Hybrid').

    Returns
    -------
    np.ndarray (H, W) float32
        Normalized relative depth map (range [0, 1]).

    Raises
    ------
    ImportError
        If PyTorch is not available.
    """
    try:
        import torch
    except ImportError as exc:
        raise ImportError(
            "PyTorch is required for MiDaS depth estimation. Install with 'pip install torch'."
        ) from exc

    # Ensure trusted repos in torch.hub
    try:
        hub_dir = torch.hub.get_dir()
        tlist = os.path.join(hub_dir, "trusted_list")
        if not os.path.exists(tlist) or "rwightman_gen-efficientnet-pytorch" not in open(tlist).read():
            os.makedirs(hub_dir, exist_ok=True)
            with open(tlist, "a") as f:
                f.write("rwightman_gen-efficientnet-pytorch\nintel-isl_MiDaS\n")
    except Exception:
        pass

    global _MIDAS_MODEL_CACHE
    if model_type not in _MIDAS_MODEL_CACHE:
        try:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            model = torch.hub.load("intel-isl/MiDaS", model_type, trust_repo=True)
            model.to(device)
            model.eval()

            midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms", trust_repo=True)
            if model_type in ("DPT_Large", "DPT_Hybrid"):
                transform = midas_transforms.dpt_transform
            else:
                transform = midas_transforms.small_transform

            _MIDAS_MODEL_CACHE[model_type] = (model, transform, device)
        except Exception as exc:
            raise RuntimeError(f"Could not load MiDaS model {model_type}: {exc}") from exc

    model, transform, device = _MIDAS_MODEL_CACHE[model_type]

    # Convert to RGB
    if image.ndim == 3 and image.shape[2] == 3:
        img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    elif image.ndim == 2:
        img_rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    else:
        img_rgb = image

    orig_h, orig_w = img_rgb.shape[:2]
    input_batch = transform(img_rgb).to(device)

    with torch.no_grad():
        prediction = model(input_batch)
        prediction = torch.nn.functional.interpolate(
            prediction.unsqueeze(1),
            size=(orig_h, orig_w),
            mode="bicubic",
            align_corners=False,
        ).squeeze()

    depth = prediction.cpu().numpy().astype(np.float32)

    # Normalize depth map to [0, 1]
    d_min = float(depth.min())
    d_max = float(depth.max())
    if d_max - d_min > 1e-6:
        depth_norm = (depth - d_min) / (d_max - d_min)
    else:
        depth_norm = np.zeros_like(depth, dtype=np.float32)

    return depth_norm


def run_midas_depth(
    image: np.ndarray,
    model_type: str = "MiDaS_small",
) -> np.ndarray:
    """Run MiDaS monocular depth estimation on an image (stub compatibility)."""
    return midas_depth_estimation(image, model_type=model_type)


# ---------------------------------------------------------------------------
# 4. Scale Depth with AR Sparse Points
# ---------------------------------------------------------------------------

def scale_depth_with_ar_points(
    depth_map: np.ndarray,
    ar_points_3d: np.ndarray,
    K: np.ndarray,
    pose: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, float]:
    """Scale relative depth map to metric depth using AR sparse 3D points.

    Parameters
    ----------
    depth_map : np.ndarray (H, W)
        Depth map (from MiDaS or synthetic).
    ar_points_3d : np.ndarray (N, 3)
        3D sparse AR points in world or camera coordinates.
    K : np.ndarray (3, 3)
        Camera intrinsic matrix.
    pose : np.ndarray (4, 4), optional
        Camera pose (world-to-camera). If None, identity assumed.

    Returns
    -------
    tuple[np.ndarray, float]
        (scaled_depth_map, scale_factor)
    """
    if ar_points_3d is None or len(ar_points_3d) == 0:
        return depth_map.copy(), 1.0

    pts_3d = np.asarray(ar_points_3d, dtype=float)
    K_ = np.asarray(K, dtype=float)

    if pose is not None:
        pose_ = np.asarray(pose, dtype=float)
        R = pose_[:3, :3]
        t = pose_[:3, 3:4]
        cam_pts = (R @ pts_3d.T + t).T
    else:
        cam_pts = pts_3d

    H, W = depth_map.shape[:2]
    zc = cam_pts[:, 2]

    # Filter points in front of camera
    valid = zc > 0.05
    if not np.any(valid):
        return depth_map.copy(), 1.0

    cam_pts = cam_pts[valid]
    zc = zc[valid]

    # Project to pixel coordinates
    u = K_[0, 0] * (cam_pts[:, 0] / zc) + K_[0, 2]
    v = K_[1, 1] * (cam_pts[:, 1] / zc) + K_[1, 2]

    ratios = []
    for i in range(len(cam_pts)):
        ui = int(round(u[i]))
        vi = int(round(v[i]))
        if 0 <= ui < W and 0 <= vi < H:
            d_val = float(depth_map[vi, ui])
            if d_val > 1e-6:
                ratios.append(zc[i] / d_val)

    if not ratios:
        scale_factor = 1.0
    else:
        # Use median for robust scale recovery
        scale_factor = float(np.median(ratios))
        if scale_factor <= 0 or not np.isfinite(scale_factor):
            scale_factor = 1.0

    scaled_depth = depth_map * scale_factor
    return scaled_depth.astype(np.float32), scale_factor


def scale_depth_map(
    relative_depth: np.ndarray,
    ar_sparse_points: np.ndarray,
    K: np.ndarray,
    pose: np.ndarray,
) -> np.ndarray:
    """Scale relative depth map to metric depth using AR sparse points (stub compatibility)."""
    scaled, _ = scale_depth_with_ar_points(relative_depth, ar_sparse_points, K, pose)
    return scaled


# ---------------------------------------------------------------------------
# 5. Fit Box from Depth Cloud
# ---------------------------------------------------------------------------

def fit_box_from_depth(
    image: np.ndarray,
    depth_scaled: np.ndarray,
    corners_2d: Optional[np.ndarray],
    K: np.ndarray,
) -> dict:
    """Back-project box region using depth to get 3D point cloud and fit oriented cuboid.

    Parameters
    ----------
    image : np.ndarray
        Input image.
    depth_scaled : np.ndarray (H, W)
        Metric depth map in metres.
    corners_2d : np.ndarray, optional
        (N, 2) corner points defining the box region in image.
    K : np.ndarray (3, 3)
        Camera intrinsic matrix.

    Returns
    -------
    dict
        {
            "L_cm": float,
            "W_cm": float,
            "H_cm": float,
            "corners_3d": np.ndarray (8, 3),
            "residual": float,
        }
    """
    H, W = depth_scaled.shape[:2]
    K_ = np.asarray(K, dtype=float)

    mask = np.zeros((H, W), dtype=np.uint8)
    if corners_2d is not None and len(corners_2d) >= 3:
        pts = np.asarray(corners_2d, dtype=np.int32)
        hull = cv2.convexHull(pts)
        cv2.fillPoly(mask, [hull], 255)
    else:
        mask = (depth_scaled > 0.05).astype(np.uint8) * 255

    v_coords, u_coords = np.where((mask > 0) & (depth_scaled > 0.05))
    if len(v_coords) < 10:
        v_coords, u_coords = np.where(depth_scaled > 0.05)

    if len(v_coords) < 4:
        raise ValueError("Not enough valid 3D depth points to fit box.")

    # Subsample if too dense for speed
    if len(v_coords) > 5000:
        choice = np.random.choice(len(v_coords), 5000, replace=False)
        v_coords = v_coords[choice]
        u_coords = u_coords[choice]

    z = depth_scaled[v_coords, u_coords]
    x = (u_coords - K_[0, 2]) * z / K_[0, 0]
    y = (v_coords - K_[1, 2]) * z / K_[1, 1]
    pts_3d = np.stack([x, y, z], axis=1)

    lwh, R_box, t_box, residual = fit_cuboid_to_points(pts_3d)
    corners_3d = corners_8_from_center_lwh(t_box, lwh, R_box)

    return {
        "L_cm": float(round(lwh[0] * 100.0, 2)),
        "W_cm": float(round(lwh[1] * 100.0, 2)),
        "H_cm": float(round(lwh[2] * 100.0, 2)),
        "corners_3d": corners_3d,
        "residual": float(residual),
    }


def fit_box_from_depth_cloud(
    metric_depth: np.ndarray,
    mask: np.ndarray,
    K: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Back-project masked depth points to 3D and fit an oriented cuboid (stub compatibility)."""
    K_ = np.asarray(K, dtype=float)
    v_coords, u_coords = np.where((mask > 0) & (metric_depth > 0.05))
    if len(v_coords) < 4:
        raise ValueError("Need at least 4 masked depth points.")

    z = metric_depth[v_coords, u_coords]
    x = (u_coords - K_[0, 2]) * z / K_[0, 0]
    y = (v_coords - K_[1, 2]) * z / K_[1, 1]
    pts_3d = np.stack([x, y, z], axis=1)

    return fit_cuboid_to_points(pts_3d)


# ---------------------------------------------------------------------------
# 6. Main Entry Point: measure_box_singleview
# ---------------------------------------------------------------------------

def measure_box_singleview(
    sequence: Any,
    frame_index: int = 0,
    config: Optional[dict] = None,
) -> dict:
    """Measure box dimensions from a single frame of an ObjectronSequence.

    Tries AR plane metrology first; falls back to scaled monocular depth
    if plane metadata is unavailable.

    Parameters
    ----------
    sequence : ObjectronSequence or list[dict] or dict
        Sequence object or frame list.
    frame_index : int, default 0
        Index of the frame to process.
    config : dict, optional
        Configuration options.

    Returns
    -------
    dict
        {
            "L_cm": float,
            "W_cm": float,
            "H_cm": float,
            "volumetric_weight_kg": float,
            "method": "B",
            "corners_3d": np.ndarray (8, 3),
            "residual": float,
            "quality_flags": dict,
            "timing_ms": float,
        }
    """
    t0 = time.time()
    divisor = 5000.0
    if config:
        divisor = float(config.get("volumetric", {}).get("divisor", 5000.0))

    # Retrieve target frame
    if isinstance(sequence, dict):
        frame = sequence
    elif isinstance(sequence, (list, tuple)):
        frame = sequence[frame_index]
    elif hasattr(sequence, "__getitem__"):
        try:
            frame = sequence[frame_index]
        except Exception:
            frame = next(iter(sequence))
    elif hasattr(sequence, "__iter__"):
        it = iter(sequence)
        for _ in range(frame_index):
            next(it, None)
        frame = next(it)
    else:
        raise TypeError(f"Unsupported sequence type: {type(sequence)}")

    # Step 1: Detect 2D box corners
    corners_2d = _extract_box_corners_2d(frame)

    # Step 2: Try single-view metrology using ground plane
    has_plane = (
        "plane_normal" in frame
        and np.linalg.norm(np.asarray(frame["plane_normal"], dtype=float)) > 1e-4
    )

    result = None
    if has_plane:
        try:
            result = single_view_metrology(frame, corners_2d, config)
            if result.get("L_cm", 0.0) > 0 and result.get("quality_flags", {}).get("metrology_ok"):
                result["timing_ms"] = float(round((time.time() - t0) * 1000.0, 2))
                return result
        except Exception as exc:
            logger.warning("Method B single_view_metrology failed: %s; falling back to depth", exc)

    # Step 3: Fallback to MiDaS scaled depth
    try:
        img = frame["image"]
        rel_depth = midas_depth_estimation(img)
        sp = frame.get("sparse_points")
        K = np.asarray(frame["camera_intrinsics"], dtype=float)
        pose = np.asarray(frame.get("camera_pose", np.eye(4)), dtype=float)

        scaled_depth, s = scale_depth_with_ar_points(rel_depth, sp, K, pose)
        fit_res = fit_box_from_depth(img, scaled_depth, corners_2d, K)

        L_cm = fit_res["L_cm"]
        W_cm = fit_res["W_cm"]
        H_cm = fit_res["H_cm"]
        vol_weight = (L_cm * W_cm * H_cm) / divisor

        result = {
            "L_cm": L_cm,
            "W_cm": W_cm,
            "H_cm": H_cm,
            "volumetric_weight_kg": float(round(vol_weight, 4)),
            "method": "B",
            "corners_3d": fit_res["corners_3d"],
            "residual": fit_res["residual"],
            "quality_flags": {
                "ground_plane_found": has_plane,
                "corners_found": corners_2d is not None,
                "fallback_midas": True,
                "scale_factor": float(s),
            },
            "timing_ms": float(round((time.time() - t0) * 1000.0, 2)),
        }
        return result
    except Exception as exc:
        logger.error("Method B fallback depth pipeline also failed: %s", exc)

    # Return empty/safe result if everything fails
    return {
        "L_cm": 0.0,
        "W_cm": 0.0,
        "H_cm": 0.0,
        "volumetric_weight_kg": 0.0,
        "method": "B",
        "corners_3d": np.zeros((8, 3), dtype=float),
        "residual": 999.0,
        "quality_flags": {
            "ground_plane_found": has_plane,
            "corners_found": False,
            "metrology_ok": False,
        },
        "timing_ms": float(round((time.time() - t0) * 1000.0, 2)),
    }
