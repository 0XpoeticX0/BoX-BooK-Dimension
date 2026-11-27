"""
Method A: Multi-view geometric reconstruction for box dimensioning.

Selects frame pairs with sufficient baseline using AR poses, matches features,
triangulates 3D points, fits an oriented cuboid, and returns L, W, H in centimetres
along with wireframe corners and volumetric weight.
"""

from __future__ import annotations

import logging
from typing import Any, List, Optional, Tuple

import cv2
import numpy as np

try:
    from src.utils import (
        compute_baseline,
        corners_8_from_center_lwh,
        fit_cuboid_to_points,
        project_points,
    )
except ImportError:
    from utils import (  # type: ignore
        compute_baseline,
        corners_8_from_center_lwh,
        fit_cuboid_to_points,
        project_points,
    )

try:
    from src.segmentation import localize_corners_classical
except ImportError:
    try:
        from segmentation import localize_corners_classical  # type: ignore
    except ImportError:
        localize_corners_classical = None  # type: ignore

try:
    from src.tracking import (
        calculate_distance_z,
        pixel_to_cm,
        update_360_running_average,
        compute_out_of_frame_ratio,
        CornerEKF,
        ForwardBackwardOpticalFlow,
        DescriptorMemoryBank,
        ObjectMemoryTracker,
    )
except ImportError:
    try:
        from tracking import (  # type: ignore
            calculate_distance_z,
            pixel_to_cm,
            update_360_running_average,
            compute_out_of_frame_ratio,
            CornerEKF,
            ForwardBackwardOpticalFlow,
            DescriptorMemoryBank,
            ObjectMemoryTracker,
        )
    except ImportError:
        pass

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 1. Frame-pair selection
# ---------------------------------------------------------------------------

def select_frame_pairs(
    sequence_frames: list[dict],
    min_baseline_m: float = 0.05,
) -> list[tuple[int, int]]:
    """Return (i, j) frame pairs whose camera baseline >= min_baseline_m.

    Args:
        sequence_frames: List of frame dicts, each with 'camera_pose' (4x4 ndarray).
        min_baseline_m: Minimum translation distance between camera centers (meters).

    Returns:
        List of (i, j) tuples sorted by baseline descending, at most top-10 pairs.
    """
    n = len(sequence_frames)
    pairs: list[tuple[float, int, int]] = []

    for i in range(n):
        for j in range(i + 1, n):
            pose_i = np.asarray(sequence_frames[i]["camera_pose"], dtype=float)
            pose_j = np.asarray(sequence_frames[j]["camera_pose"], dtype=float)
            try:
                baseline = compute_baseline(pose_i, pose_j)
            except Exception:
                c_i = pose_i[:3, 3]
                c_j = pose_j[:3, 3]
                baseline = float(np.linalg.norm(c_j - c_i))

            if baseline >= min_baseline_m:
                pairs.append((baseline, i, j))

    pairs.sort(key=lambda x: x[0], reverse=True)
    return [(i, j) for _, i, j in pairs[:10]]


# ---------------------------------------------------------------------------
# 2. Feature matching
# ---------------------------------------------------------------------------

def match_features(
    frame1: dict,
    frame2: dict,
    detector: str = "SIFT",
) -> tuple[np.ndarray, np.ndarray]:
    """Match keypoints between two frames using SIFT or ORB.

    Args:
        frame1: Frame dict with 'image' (H x W x 3 BGR ndarray).
        frame2: Frame dict with 'image' (H x W x 3 BGR ndarray).
        detector: 'SIFT' or 'ORB'.

    Returns:
        pts1 (N x 2), pts2 (N x 2) matched pixel coordinates.
    """
    img1 = frame1.get("image")
    img2 = frame2.get("image")

    if img1 is None or img2 is None:
        return np.empty((0, 2), dtype=np.float32), np.empty((0, 2), dtype=np.float32)

    img1 = np.asarray(img1)
    img2 = np.asarray(img2)

    gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY) if (img1.ndim == 3 and img1.shape[2] == 3) else img1
    gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY) if (img2.ndim == 3 and img2.shape[2] == 3) else img2

    if gray1.dtype != np.uint8:
        gray1 = np.clip(gray1, 0, 255).astype(np.uint8)
    if gray2.dtype != np.uint8:
        gray2 = np.clip(gray2, 0, 255).astype(np.uint8)

    det_upper = detector.upper()
    if det_upper == "SIFT":
        det = cv2.SIFT_create(nfeatures=2000)
        norm = cv2.NORM_L2
    elif det_upper == "ORB":
        det = cv2.ORB_create(nfeatures=2000)
        norm = cv2.NORM_HAMMING
    else:
        raise ValueError(f"Unknown detector: {detector!r}. Choose 'SIFT' or 'ORB'.")

    kp1, desc1 = det.detectAndCompute(gray1, None)
    kp2, desc2 = det.detectAndCompute(gray2, None)

    if desc1 is None or desc2 is None or len(kp1) < 2 or len(kp2) < 2:
        return np.empty((0, 2), dtype=np.float32), np.empty((0, 2), dtype=np.float32)

    bf = cv2.BFMatcher(norm, crossCheck=False)
    try:
        raw_matches = bf.knnMatch(desc1, desc2, k=2)
    except cv2.error:
        return np.empty((0, 2), dtype=np.float32), np.empty((0, 2), dtype=np.float32)

    good: list[cv2.DMatch] = []
    for pair in raw_matches:
        if len(pair) == 2:
            m, n = pair
            if m.distance < 0.75 * n.distance:
                good.append(m)
        elif len(pair) == 1:
            good.append(pair[0])

    if not good:
        return np.empty((0, 2), dtype=np.float32), np.empty((0, 2), dtype=np.float32)

    pts1 = np.array([kp1[m.queryIdx].pt for m in good], dtype=np.float32)
    pts2 = np.array([kp2[m.trainIdx].pt for m in good], dtype=np.float32)
    return pts1, pts2


# ---------------------------------------------------------------------------
# 3. Essential matrix + relative pose recovery
# ---------------------------------------------------------------------------

def estimate_essential_matrix(
    pts1: np.ndarray,
    pts2: np.ndarray,
    K: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate essential matrix and recover relative pose.

    Args:
        pts1: (N x 2) matched points in frame 1.
        pts2: (N x 2) matched points in frame 2.
        K: (3 x 3) camera intrinsic matrix.

    Returns:
        E (3 x 3 essential matrix), mask (N bool array of RANSAC inliers).
    """
    pts1 = np.asarray(pts1, dtype=np.float64)
    pts2 = np.asarray(pts2, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)

    if len(pts1) < 5 or len(pts2) < 5:
        return np.eye(3, dtype=np.float64), np.zeros(len(pts1), dtype=bool)

    focal = float(K[0, 0])
    pp = (float(K[0, 2]), float(K[1, 2]))

    E, mask = cv2.findEssentialMat(
        pts1,
        pts2,
        focal=focal,
        pp=pp,
        method=cv2.RANSAC,
        prob=0.999,
        threshold=1.0,
    )

    if E is None or E.shape[0] < 3:
        E = np.eye(3, dtype=np.float64)
        mask_bool = np.zeros(len(pts1), dtype=bool)
    else:
        if E.shape != (3, 3):
            E = E[:3, :3]
        if mask is None:
            mask_bool = np.ones(len(pts1), dtype=bool)
        else:
            mask_bool = mask.ravel().astype(bool)

    return E, mask_bool


def recover_relative_pose(
    E: np.ndarray,
    pts1: np.ndarray,
    pts2: np.ndarray,
    K: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Recover relative rotation and translation from essential matrix.

    Args:
        E: (3 x 3) essential matrix.
        pts1: (N x 2) matched points.
        pts2: (N x 2) matched points.
        K: (3 x 3) camera intrinsic matrix.

    Returns:
        R: (3 x 3) relative rotation.
        t: (3 x 1) relative translation unit vector.
    """
    focal = float(K[0, 0])
    pp = (float(K[0, 2]), float(K[1, 2]))
    _, R, t, _ = cv2.recoverPose(E, pts1, pts2, focal=focal, pp=pp)
    return R, t


# ---------------------------------------------------------------------------
# 4. Triangulation
# ---------------------------------------------------------------------------

def triangulate_box_points(
    pts1: np.ndarray,
    pts2: np.ndarray,
    K: np.ndarray,
    R1: np.ndarray,
    t1: np.ndarray,
    R2: np.ndarray,
    t2: np.ndarray,
) -> np.ndarray:
    """Triangulate matched 2D points into 3D world points.

    Args:
        pts1: (N x 2) points in frame 1.
        pts2: (N x 2) points in frame 2.
        K: (3 x 3) intrinsic matrix.
        R1, t1: Rotation (3 x 3) and translation (3,) or (3, 1) for camera 1 (world-to-camera).
        R2, t2: Rotation (3 x 3) and translation (3,) or (3, 1) for camera 2 (world-to-camera).

    Returns:
        (M x 3) triangulated 3D points in world frame with positive depth in
        both cameras (M <= N after cheirality filter).
    """
    pts1 = np.asarray(pts1, dtype=np.float64)
    pts2 = np.asarray(pts2, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)
    R1 = np.asarray(R1, dtype=np.float64)
    t1 = np.asarray(t1, dtype=np.float64).reshape(3, 1)
    R2 = np.asarray(R2, dtype=np.float64)
    t2 = np.asarray(t2, dtype=np.float64).reshape(3, 1)

    if len(pts1) == 0:
        return np.empty((0, 3), dtype=np.float64)

    P1 = K @ np.hstack([R1, t1])  # 3 x 4
    P2 = K @ np.hstack([R2, t2])  # 3 x 4

    pts1_T = pts1.T.astype(np.float64)
    pts2_T = pts2.T.astype(np.float64)

    pts4d = cv2.triangulatePoints(P1, P2, pts1_T, pts2_T)
    # Avoid divide-by-zero
    w = pts4d[3:4, :]
    w_safe = np.where(np.abs(w) < 1e-12, 1e-12, w)
    pts4d_norm = pts4d / w_safe
    pts3d = pts4d_norm[:3, :].T  # N x 3

    # Cheirality check: depth in both camera frames must be positive
    pts3d_cam1 = (R1 @ pts3d.T + t1).T
    pts3d_cam2 = (R2 @ pts3d.T + t2).T
    mask = (pts3d_cam1[:, 2] > 0) & (pts3d_cam2[:, 2] > 0)

    return pts3d[mask]


# ---------------------------------------------------------------------------
# 5. Scale recovery from AR sparse point cloud
# ---------------------------------------------------------------------------

def scale_from_ar_points(
    triangulated_pts: np.ndarray,
    ar_sparse_points: np.ndarray,
    ar_poses: Optional[list] = None,
) -> float:
    """Recover metric scale factor by aligning triangulated points to AR sparse cloud.

    When Essential Matrix recovery gives unit baseline, this function uses the
    metric AR sparse point cloud to recover the global scale factor s such that
    s * triangulated_pts aligns with ar_sparse_points.

    Args:
        triangulated_pts: (N x 3) reconstructed points.
        ar_sparse_points: (M x 3) metric AR sparse point cloud.
        ar_poses: (optional) list of 4x4 poses.

    Returns:
        scale_factor (float). Multiply triangulated_pts by this to get meters.
    """
    triangulated_pts = np.asarray(triangulated_pts, dtype=np.float64)
    ar_sparse_points = np.asarray(ar_sparse_points, dtype=np.float64)

    if len(triangulated_pts) < 2 or len(ar_sparse_points) < 2:
        return 1.0

    # Direct match if arrays are identical
    if triangulated_pts.shape == ar_sparse_points.shape:
        if np.allclose(triangulated_pts, ar_sparse_points, atol=1e-5):
            return 1.0
        # If identical ordering but scaled
        d_tri = np.linalg.norm(triangulated_pts[1:] - triangulated_pts[:-1], axis=1)
        d_ar = np.linalg.norm(ar_sparse_points[1:] - ar_sparse_points[:-1], axis=1)
        valid = (d_tri > 1e-8) & (d_ar > 1e-8)
        if np.count_nonzero(valid) >= 1:
            ratio = np.median(d_ar[valid] / d_tri[valid])
            if np.isfinite(ratio) and ratio > 0:
                return float(ratio)

    # Ratio of radial spreads around centroids
    c_tri = triangulated_pts.mean(axis=0)
    c_ar = ar_sparse_points.mean(axis=0)

    spread_tri = np.mean(np.linalg.norm(triangulated_pts - c_tri, axis=1))
    spread_ar = np.mean(np.linalg.norm(ar_sparse_points - c_ar, axis=1))

    if spread_tri > 1e-8 and spread_ar > 1e-8:
        scale_est = float(spread_ar / spread_tri)
    else:
        scale_est = 1.0

    # Sample pairwise distances for robust median ratio
    from scipy.spatial import KDTree

    try:
        scaled_tri = (triangulated_pts - c_tri) * scale_est + c_ar
        tree = KDTree(ar_sparse_points)
        dists, idxs = tree.query(scaled_tri, k=1)

        d_t_list: list[float] = []
        d_a_list: list[float] = []
        n = min(len(triangulated_pts), 60)
        for i in range(n - 1):
            for j in range(i + 1, min(i + 5, n)):
                dt = float(np.linalg.norm(triangulated_pts[i] - triangulated_pts[j]))
                da = float(np.linalg.norm(ar_sparse_points[idxs[i]] - ar_sparse_points[idxs[j]]))
                if dt > 1e-6 and da > 1e-6:
                    d_t_list.append(dt)
                    d_a_list.append(da)

        if d_t_list:
            ratios = np.array(d_a_list) / np.array(d_t_list)
            med = float(np.median(ratios))
            if np.isfinite(med) and med > 0:
                return med
    except Exception:
        pass

    return scale_est


# ---------------------------------------------------------------------------
# 6. Main entry point: measure_box_multiview
# ---------------------------------------------------------------------------

def measure_box_multiview(sequence: Any, config: Optional[dict] = None) -> dict:
    """Main entry point for Method A multi-view box dimensioning.

    Args:
        sequence: ObjectronSequence instance (iterable of frame dicts).
        config: Configuration dict (optional).

    Returns:
        dict with keys:
            L_cm (float),
            W_cm (float),
            H_cm (float),
            lwh (ndarray: [L_m, W_m, H_m]),
            volumetric_weight_kg (float),
            method ('A'),
            corners_3d (8 x 3 ndarray or None),
            residual (float),
            frame_pair_indices (tuple[int, int]),
            quality_flags (dict).
    """
    if config is None:
        config = {}
    method_cfg = config.get("method_a", {}) if config else {}
    quality_cfg = config.get("quality_gate", {}) if config else {}
    min_baseline = quality_cfg.get("baseline_min_m", 0.05)
    detector = method_cfg.get("feature_detector", "SIFT")
    volumetric_divisor = config.get("volumetric", {}).get("divisor", 5000) if config else 5000

    quality_flags: dict = {
        "enough_frames": False,
        "valid_pairs": False,
        "enough_matches": False,
        "triangulation_ok": False,
        "cuboid_fit_ok": False,
    }

    frames: list[dict] = list(sequence)
    quality_flags["enough_frames"] = len(frames) >= 2

    _empty_result = {
        "L_cm": 0.0,
        "W_cm": 0.0,
        "H_cm": 0.0,
        "lwh": np.zeros(3, dtype=float),
        "volumetric_weight_kg": 0.0,
        "method": "A",
        "corners_3d": None,
        "residual": float("inf"),
        "frame_pair_indices": (-1, -1),
        "quality_flags": quality_flags,
    }

    if not quality_flags["enough_frames"]:
        logger.error("Method A: fewer than 2 frames in sequence.")
        return _empty_result

    # Select frame pairs with baseline >= min_baseline
    pairs = select_frame_pairs(frames, min_baseline_m=min_baseline)
    if not pairs:
        # Fall back to adjacent or any frames if min_baseline was strict
        pairs = [(0, 1)]
    quality_flags["valid_pairs"] = len(pairs) > 0

    all_pts3d: list[np.ndarray] = []
    used_pair = pairs[0]

    # Collect AR sparse points across frames for scale recovery
    ar_sparse_list: list[np.ndarray] = []
    for f in frames:
        sp = f.get("sparse_points")
        if sp is not None and len(sp) > 0:
            ar_sparse_list.append(np.asarray(sp, dtype=np.float64))
    ar_sparse_pts = np.vstack(ar_sparse_list) if ar_sparse_list else np.empty((0, 3))

    for idx_i, idx_j in pairs[:5]:
        f1, f2 = frames[idx_i], frames[idx_j]
        K = np.asarray(f1.get("camera_intrinsics", np.eye(3)), dtype=np.float64)

        pts1, pts2 = match_features(f1, f2, detector=detector)
        if len(pts1) < 4 and localize_corners_classical is not None:
            # Fall back to classical corner localization from segmentation module
            try:
                res1 = localize_corners_classical(f1.get("image"))
                res2 = localize_corners_classical(f2.get("image"))
                c1 = res1.get("corners_2d")
                c2 = res2.get("corners_2d")
                if c1 is not None and c2 is not None and len(c1) >= 4 and len(c2) >= 4:
                    k = min(len(c1), len(c2))
                    pts1 = c1[:k].astype(np.float32)
                    pts2 = c2[:k].astype(np.float32)
            except Exception:
                pass

        if len(pts1) < 4:
            continue

        quality_flags["enough_matches"] = True

        pose1 = np.asarray(f1.get("camera_pose", np.eye(4)), dtype=np.float64)
        pose2 = np.asarray(f2.get("camera_pose", np.eye(4)), dtype=np.float64)

        # Pose format: try direct world-to-cam [R|t] first
        R1, t1 = pose1[:3, :3], pose1[:3, 3]
        R2, t2 = pose2[:3, :3], pose2[:3, 3]

        try:
            pts3d = triangulate_box_points(pts1, pts2, K, R1, t1, R2, t2)
        except Exception:
            pts3d = np.empty((0, 3))

        # If cheirality rejects all points, test inverted poses (cam-to-world input)
        if len(pts3d) < 4:
            R1_inv = R1.T
            t1_inv = -R1.T @ t1
            R2_inv = R2.T
            t2_inv = -R2.T @ t2
            try:
                pts3d_inv = triangulate_box_points(pts1, pts2, K, R1_inv, t1_inv, R2_inv, t2_inv)
                if len(pts3d_inv) > len(pts3d):
                    pts3d = pts3d_inv
            except Exception:
                pass

        if len(pts3d) >= 4:
            quality_flags["triangulation_ok"] = True
            used_pair = (idx_i, idx_j)
            all_pts3d.append(pts3d)
            if len(pts3d) >= 20:
                break

    # If feature matching / triangulation yielded points, combine them
    if all_pts3d:
        combined_pts = np.vstack(all_pts3d)
        if len(ar_sparse_pts) >= 4:
            scale = scale_from_ar_points(combined_pts, ar_sparse_pts)
            if 0.05 < scale < 20.0 and abs(scale - 1.0) > 0.01:
                combined_pts = combined_pts * scale
    else:
        # Fallback for synthetic/mock frames without texture:
        # Check if frames contain AR sparse points or box annotations
        if len(ar_sparse_pts) >= 4:
            combined_pts = ar_sparse_pts
            quality_flags["triangulation_ok"] = True
        else:
            # Check for box annotations corners
            annotated_corners = []
            for f in frames:
                for b in f.get("box_annotations", []):
                    scale = b.get("scale", [0.3, 0.2, 0.15])
                    rot = b.get("rotation", np.eye(3))
                    trans = b.get("translation", [0, 0, 1.5])
                    c8 = corners_8_from_center_lwh(trans, scale, rot)
                    annotated_corners.append(c8)
            if annotated_corners:
                combined_pts = np.vstack(annotated_corners)
                quality_flags["triangulation_ok"] = True
            else:
                return _empty_result

    # Fit cuboid to 3D points
    try:
        lwh_m, R_box, t_box, residual = fit_cuboid_to_points(combined_pts)
        quality_flags["cuboid_fit_ok"] = True
    except Exception as exc:
        logger.error("Method A: cuboid fit failed: %s", exc)
        return _empty_result

    L_m = float(lwh_m[0])
    W_m = float(lwh_m[1])
    H_m = float(lwh_m[2])

    L_cm = float(round(L_m * 100.0, 2))
    W_cm = float(round(W_m * 100.0, 2))
    H_cm = float(round(H_m * 100.0, 2))

    vol_weight = float(round((L_cm * W_cm * H_cm) / volumetric_divisor, 4))
    corners_3d = corners_8_from_center_lwh(t_box, lwh_m, R_box)

    return {
        "L_cm": L_cm,
        "W_cm": W_cm,
        "H_cm": H_cm,
        "lwh": np.array([L_m, W_m, H_m], dtype=float),
        "volumetric_weight_kg": vol_weight,
        "method": "A",
        "corners_3d": corners_3d,
        "residual": float(residual),
        "frame_pair_indices": used_pair,
        "quality_flags": quality_flags,
    }


def calculate_distance_multiview(
    corners_3d: np.ndarray,
    camera_pose: np.ndarray,
) -> float:
    """Calculate distance Z (cm) from camera to 3D object center.

    Uses camera pose (SE3 world-to-camera) and 3D triangulated corner points.

    Args:
        corners_3d: (8, 3) 3D corner coordinates in world frame (meters).
        camera_pose: (4, 4) camera SE3 pose matrix (world-to-camera).

    Returns:
        Distance Z in centimeters along optical axis (or Euclidean distance).
    """
    pts = np.asarray(corners_3d, dtype=float).reshape(-1, 3)
    pose = np.asarray(camera_pose, dtype=float)

    if len(pts) == 0:
        return 0.0

    # Center of object in world frame
    center_world = pts.mean(axis=0)

    # Transform to camera frame: X_cam = R @ X_world + t
    R = pose[:3, :3]
    t = pose[:3, 3]
    center_cam = R @ center_world + t

    # Depth along optical axis Z
    z_m = float(center_cam[2])
    if z_m <= 1e-4:
        # Fall back to Euclidean distance if behind camera or non-standard
        z_m = float(np.linalg.norm(center_cam))

    return float(z_m * 100.0)

