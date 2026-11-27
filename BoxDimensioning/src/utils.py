"""
utils.py
========
Shared geometry and image-processing utilities for the Box Dimensioning project.

Functions
---------
project_points         -- project 3-D points to 2-D pixel coordinates
triangulate_points     -- DLT triangulation from two views
fit_cuboid_to_points   -- PCA-based oriented bounding box fit
laplacian_variance     -- sharpness / blur metric
compute_baseline       -- translation distance between two camera poses
rotation_matrix_from_vectors -- align one 3-D vector to another
decompose_homography   -- recover 4 candidate RT pairs from a homography
normalize_points       -- Hartley normalisation for DLT
oriented_bbox_from_mask -- 2-D oriented bounding box from a binary mask
corners_8_from_center_lwh -- 8 corner 3-D points from box centre, size, rotation
"""

from __future__ import annotations

import logging
from typing import Optional, Tuple

import numpy as np

try:
    import cv2  # type: ignore
    _HAS_CV2 = True
except ImportError:  # pragma: no cover
    _HAS_CV2 = False

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Projection
# ---------------------------------------------------------------------------

def project_points(
    points_3d: np.ndarray,
    K: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
) -> np.ndarray:
    """Project 3-D world points into a camera's image plane.

    Parameters
    ----------
    points_3d : array-like (N, 3)
        3-D points in world (or object) frame.
    K : array-like (3, 3)
        Camera intrinsic matrix.
    R : array-like (3, 3)
        Rotation from world to camera.
    t : array-like (3,) or (3,1)
        Translation from world to camera.

    Returns
    -------
    pts_2d : np.ndarray (N, 2)
        Pixel coordinates (u, v).
    """
    pts = np.asarray(points_3d, dtype=float)
    K_ = np.asarray(K, dtype=float)
    R_ = np.asarray(R, dtype=float)
    t_ = np.asarray(t, dtype=float).reshape(3, 1)

    # Camera coordinates
    cam_pts = (R_ @ pts.T + t_).T  # (N, 3)

    # Perspective divide
    cam_pts_h = cam_pts / cam_pts[:, 2:3]  # normalise by depth

    # Apply intrinsics
    px = K_[0, 0] * cam_pts_h[:, 0] + K_[0, 2]
    py = K_[1, 1] * cam_pts_h[:, 1] + K_[1, 2]
    return np.stack([px, py], axis=1)


# ---------------------------------------------------------------------------
# Point normalisation (Hartley)
# ---------------------------------------------------------------------------

def normalize_points(pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Hartley normalisation for DLT.

    Translate centroid to origin, scale so mean distance from origin = √2.

    Parameters
    ----------
    pts : array-like (N, 2)

    Returns
    -------
    pts_norm : np.ndarray (N, 2)
    T : np.ndarray (3, 3)  — normalisation matrix such that pts_norm = (T @ pts_h.T).T
    """
    pts = np.asarray(pts, dtype=float)
    centroid = pts.mean(axis=0)
    shifted = pts - centroid
    mean_dist = np.sqrt((shifted ** 2).sum(axis=1)).mean()
    if mean_dist < 1e-10:
        mean_dist = 1.0
    scale = np.sqrt(2) / mean_dist

    T = np.array(
        [[scale, 0.0, -scale * centroid[0]],
         [0.0, scale, -scale * centroid[1]],
         [0.0, 0.0, 1.0]],
        dtype=float,
    )
    pts_h = np.hstack([pts, np.ones((len(pts), 1))])
    pts_norm = (T @ pts_h.T).T[:, :2]
    return pts_norm, T


# ---------------------------------------------------------------------------
# DLT Triangulation
# ---------------------------------------------------------------------------

def triangulate_points(
    pts1: np.ndarray,
    pts2: np.ndarray,
    P1: np.ndarray,
    P2: np.ndarray,
) -> np.ndarray:
    """Triangulate 3-D points from two sets of 2-D correspondences.

    Uses the DLT (Direct Linear Transform) method: for each point pair,
    build a 4×4 system and extract the solution via SVD.

    Parameters
    ----------
    pts1 : array-like (N, 2)   — 2-D points in view 1
    pts2 : array-like (N, 2)   — 2-D points in view 2
    P1   : array-like (3, 4)   — projection matrix of camera 1 (K [R|t])
    P2   : array-like (3, 4)   — projection matrix of camera 2

    Returns
    -------
    pts_3d : np.ndarray (N, 3)  — triangulated 3-D points
    """
    p1 = np.asarray(pts1, dtype=float)
    p2 = np.asarray(pts2, dtype=float)
    P1_ = np.asarray(P1, dtype=float)   # (3,4)
    P2_ = np.asarray(P2, dtype=float)

    N = len(p1)
    pts_3d = np.zeros((N, 3), dtype=float)

    for i in range(N):
        u1, v1 = p1[i]
        u2, v2 = p2[i]

        A = np.array([
            u1 * P1_[2] - P1_[0],
            v1 * P1_[2] - P1_[1],
            u2 * P2_[2] - P2_[0],
            v2 * P2_[2] - P2_[1],
        ], dtype=float)  # (4, 4)

        _, _, Vt = np.linalg.svd(A)
        X = Vt[-1]       # last row
        X /= X[3]        # de-homogenise
        pts_3d[i] = X[:3]

    return pts_3d


# ---------------------------------------------------------------------------
# Oriented bounding box (PCA)
# ---------------------------------------------------------------------------

def fit_cuboid_to_points(
    points_3d: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Fit an oriented cuboid to a set of 3-D points using PCA.

    Parameters
    ----------
    points_3d : array-like (N, 3)

    Returns
    -------
    lwh : np.ndarray (3,)        — Length, Width, Height in the same units as input
    R   : np.ndarray (3, 3)      — Rotation from box frame to world frame (columns = axes)
    t   : np.ndarray (3,)        — Box centre in world frame
    residual : float             — Mean squared distance of points from box surface
    """
    pts = np.asarray(points_3d, dtype=float)
    if len(pts) < 4:
        raise ValueError("Need at least 4 points to fit a cuboid.")

    centroid = pts.mean(axis=0)
    centred = pts - centroid

    # PCA via SVD
    _, _, Vt = np.linalg.svd(centred, full_matrices=False)
    R = Vt.T  # columns are principal axes (sorted by variance, descending)

    # Ensure right-handed coordinate system
    if np.linalg.det(R) < 0:
        R[:, 2] = -R[:, 2]

    # Project onto principal axes
    local = centred @ R                 # (N, 3)
    lo = local.min(axis=0)
    hi = local.max(axis=0)
    lwh = hi - lo

    # Centre in PCA frame
    local_centre = (lo + hi) / 2.0
    t = centroid + R @ local_centre

    # Residual: mean distance of each point from the box surface
    local_centred = local - local_centre
    half_extents = lwh / 2.0
    overshoot = np.maximum(np.abs(local_centred) - half_extents, 0.0)
    residual = float(np.sqrt((overshoot ** 2).sum(axis=1)).mean())

    return lwh, R, t, residual


# ---------------------------------------------------------------------------
# Blur metric
# ---------------------------------------------------------------------------

def laplacian_variance(image: np.ndarray) -> float:
    """Compute the variance of the Laplacian of a grayscale (or colour) image.

    A low value indicates a blurry image.

    Parameters
    ----------
    image : np.ndarray (H, W) or (H, W, C)

    Returns
    -------
    float — variance of Laplacian
    """
    if not _HAS_CV2:
        # Fallback: simple finite differences
        if image.ndim == 3:
            gray = image.mean(axis=2)
        else:
            gray = image.astype(float)
        lap = (
            np.roll(gray, -1, axis=0) + np.roll(gray, 1, axis=0)
            + np.roll(gray, -1, axis=1) + np.roll(gray, 1, axis=1)
            - 4 * gray
        )
        return float(lap.var())

    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image

    lap = cv2.Laplacian(gray, cv2.CV_64F)
    return float(lap.var())


# ---------------------------------------------------------------------------
# Baseline computation
# ---------------------------------------------------------------------------

def compute_baseline(
    pose1_4x4: np.ndarray,
    pose2_4x4: np.ndarray,
) -> float:
    """Return the Euclidean distance between two camera centres in metres.

    Parameters
    ----------
    pose1_4x4, pose2_4x4 : array-like (4, 4)
        World-to-camera SE3 matrices  (i.e. [R | t; 0 0 0 1]).
        Camera centre in world = -R.T @ t.

    Returns
    -------
    float — baseline in the same units as the poses (metres if Objectron).
    """
    P1 = np.asarray(pose1_4x4, dtype=float)
    P2 = np.asarray(pose2_4x4, dtype=float)
    # Camera centre: C = -R^T t
    c1 = -(P1[:3, :3].T @ P1[:3, 3])
    c2 = -(P2[:3, :3].T @ P2[:3, 3])
    return float(np.linalg.norm(c2 - c1))


# ---------------------------------------------------------------------------
# Rotation from two vectors
# ---------------------------------------------------------------------------

def rotation_matrix_from_vectors(v1: np.ndarray, v2: np.ndarray) -> np.ndarray:
    """Compute a 3×3 rotation matrix that rotates *v1* onto *v2*.

    Uses the Rodrigues formula.

    Parameters
    ----------
    v1, v2 : array-like (3,)

    Returns
    -------
    R : np.ndarray (3, 3)
    """
    a = np.asarray(v1, dtype=float)
    b = np.asarray(v2, dtype=float)
    a /= np.linalg.norm(a) + 1e-12
    b /= np.linalg.norm(b) + 1e-12

    cross = np.cross(a, b)
    sin_angle = np.linalg.norm(cross)
    cos_angle = float(np.dot(a, b))

    if sin_angle < 1e-10:
        # Parallel or anti-parallel
        if cos_angle > 0:
            return np.eye(3, dtype=float)
        # 180-degree rotation: find perpendicular axis
        perp = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        axis = np.cross(a, perp)
        axis /= np.linalg.norm(axis)
        K = np.array(
            [[0, -axis[2], axis[1]],
             [axis[2], 0, -axis[0]],
             [-axis[1], axis[0], 0]], dtype=float)
        return np.eye(3) + 2 * K @ K

    axis = cross / sin_angle
    K = np.array(
        [[0, -axis[2], axis[1]],
         [axis[2], 0, -axis[0]],
         [-axis[1], axis[0], 0]], dtype=float)
    R = np.eye(3) + sin_angle * K + (1 - cos_angle) * (K @ K)
    return R


# ---------------------------------------------------------------------------
# Homography decomposition
# ---------------------------------------------------------------------------

def decompose_homography(
    H: np.ndarray,
    K: np.ndarray,
) -> list[dict]:
    """Decompose a homography into 4 candidate (R, t, n) triples.

    Parameters
    ----------
    H : array-like (3, 3)   — homography matrix (unnormalised)
    K : array-like (3, 3)   — camera intrinsic matrix

    Returns
    -------
    list[dict], each with keys:
        R : np.ndarray (3, 3)  — rotation
        t : np.ndarray (3,)    — translation (up to scale)
        n : np.ndarray (3,)    — plane normal in camera frame
    """
    H_ = np.asarray(H, dtype=float)
    K_ = np.asarray(K, dtype=float)

    if _HAS_CV2:
        num, Rs, Ts, Ns = cv2.decomposeHomographyMat(H_, K_)
        candidates = []
        for i in range(num):
            candidates.append({
                "R": np.asarray(Rs[i], dtype=float),
                "t": np.asarray(Ts[i], dtype=float).ravel(),
                "n": np.asarray(Ns[i], dtype=float).ravel(),
            })
        return candidates

    # Fallback: Faugeras' analytical decomposition (simplified)
    A = np.linalg.inv(K_) @ H_ @ K_
    U, S, Vt = np.linalg.svd(A)
    s1, s2, s3 = S

    # Normalise so that s2 = 1
    A = A / s2

    nu = np.sqrt(s1**2 - s2**2)
    nv = np.sqrt(s2**2 - s3**2)

    # Two solutions
    candidates = []
    for sign in [1, -1]:
        u1 = (s1 * Vt[0] + sign * nv * Vt[2]) / np.sqrt(s1**2 - s3**2 + 1e-12)
        u2 = (s3 * Vt[2] - sign * nv * Vt[0]) / np.sqrt(s1**2 - s3**2 + 1e-12)
        U1 = np.column_stack([u1, Vt[1], np.cross(u1, Vt[1])])
        W1 = np.column_stack([A @ u1, Vt[1], np.cross(A @ u1, Vt[1])])
        R_ = W1 @ U1.T
        t_ = (s1 - s3) * u1
        n_ = np.cross(u1, Vt[1])
        candidates.append({"R": R_, "t": t_, "n": n_})
        candidates.append({"R": R_, "t": -t_, "n": -n_})
    return candidates


# ---------------------------------------------------------------------------
# 2-D oriented bounding box from mask
# ---------------------------------------------------------------------------

def oriented_bbox_from_mask(mask: np.ndarray) -> np.ndarray:
    """Return the 4 corners of the 2-D oriented bounding box of a binary mask.

    Parameters
    ----------
    mask : np.ndarray (H, W) — binary (uint8 or bool)

    Returns
    -------
    corners : np.ndarray (4, 2) — corner pixels of the OBB (float32)
    """
    if not _HAS_CV2:
        raise RuntimeError("opencv-python required for oriented_bbox_from_mask.")

    mask_u8 = (mask > 0).astype(np.uint8) * 255
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return np.zeros((4, 2), dtype=float)

    # Largest contour
    cnt = max(contours, key=cv2.contourArea)
    rect = cv2.minAreaRect(cnt)                # (centre, (w,h), angle)
    box = cv2.boxPoints(rect)                  # (4, 2)
    return box.astype(float)


# ---------------------------------------------------------------------------
# 3-D box corners
# ---------------------------------------------------------------------------

def corners_8_from_center_lwh(
    center: np.ndarray,
    lwh: np.ndarray,
    R: np.ndarray,
) -> np.ndarray:
    """Compute 8 corner 3-D positions of an oriented box.

    Parameters
    ----------
    center : array-like (3,)   — box centre in world frame
    lwh    : array-like (3,)   — Length, Width, Height (same units as center)
    R      : array-like (3, 3) — rotation from box frame to world frame

    Returns
    -------
    corners : np.ndarray (8, 3)
    """
    c = np.asarray(center, dtype=float)
    h = np.asarray(lwh, dtype=float) / 2.0
    R_ = np.asarray(R, dtype=float)

    l, w, h_ = h
    local = np.array([
        [-l, -w, -h_],
        [ l, -w, -h_],
        [ l,  w, -h_],
        [-l,  w, -h_],
        [-l, -w,  h_],
        [ l, -w,  h_],
        [ l,  w,  h_],
        [-l,  w,  h_],
    ], dtype=float)

    return (R_ @ local.T).T + c
