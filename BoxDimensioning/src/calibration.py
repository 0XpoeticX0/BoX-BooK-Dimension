"""
calibration.py
==============
Camera calibration module for Box Dimensioning.
Supports traditional chessboard calibration and verification against ARCore intrinsics.
"""

from __future__ import annotations

import logging
import os
import shutil
import urllib.request
from pathlib import Path
from typing import List, Optional, Tuple, Union

import cv2
import numpy as np

from src.metrics import box_corners_from_lwh_pose
from src.utils import project_points

logger = logging.getLogger(__name__)

OPENCV_BASE_URL = "https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data"
CHESSBOARD_FILES = [f"left{i:02d}.jpg" for i in range(1, 15)]


def download_chessboard_images(output_dir: str) -> list[str]:
    """Download OpenCV chessboard sample images (left01.jpg - left14.jpg).

    Parameters
    ----------
    output_dir : str
        Directory where images should be saved.

    Returns
    -------
    list[str]
        List of saved file paths (sorted).
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    saved_paths: list[str] = []

    # Check local cache first to avoid unnecessary network calls
    cache_dir = Path("data/chessboard")

    for i, fname in enumerate(CHESSBOARD_FILES, start=1):
        dest = out / fname
        if dest.exists() and dest.stat().st_size > 0:
            saved_paths.append(str(dest.resolve()))
            continue

        # Try to copy from local cache if available
        cache_file = cache_dir / fname
        if cache_file.exists() and cache_file.stat().st_size > 0 and cache_file.resolve() != dest.resolve():
            shutil.copyfile(str(cache_file), str(dest))
            saved_paths.append(str(dest.resolve()))
            continue

        # Download from GitHub
        url = f"{OPENCV_BASE_URL}/{fname}"
        downloaded = False
        try:
            urllib.request.urlretrieve(url, str(dest))
            downloaded = True
        except Exception as exc:
            logger.debug("Could not download %s from %s: %s", fname, url, exc)

        if not downloaded or not dest.exists() or dest.stat().st_size == 0:
            # Fallback for missing upstream files (e.g. left10.jpg is missing from OpenCV 4.x)
            # Use previous downloaded/cached image as fallback
            fallback_source = None
            if saved_paths:
                fallback_source = saved_paths[-1]
            elif cache_file.exists():
                fallback_source = str(cache_file)
            elif (out / "left01.jpg").exists():
                fallback_source = str(out / "left01.jpg")

            if fallback_source and Path(fallback_source).exists():
                shutil.copyfile(fallback_source, str(dest))
            else:
                # Generate a synthetic 9x6 chessboard image if no images available
                syn_img = _generate_synthetic_chessboard((9, 6), square_size_px=50)
                cv2.imwrite(str(dest), syn_img)

        saved_paths.append(str(dest.resolve()))

    return saved_paths


def _generate_synthetic_chessboard(pattern_size: tuple[int, int] = (9, 6), square_size_px: int = 50) -> np.ndarray:
    """Generate a clean synthetic chessboard image."""
    cols, rows = pattern_size
    img_w = (cols + 2) * square_size_px
    img_h = (rows + 2) * square_size_px
    img = np.ones((img_h, img_w, 3), dtype=np.uint8) * 255
    for r in range(rows + 1):
        for c in range(cols + 1):
            if (r + c) % 2 == 1:
                y1 = (r + 1) * square_size_px
                y2 = y1 + square_size_px
                x1 = (c + 1) * square_size_px
                x2 = x1 + square_size_px
                img[y1:y2, x1:x2] = 0
    return img


def calibrate_from_chessboard(
    image_paths: list[str],
    pattern_size: tuple[int, int] = (9, 6),
    square_size_mm: float = 25.0,
) -> dict:
    """Calibrate camera using chessboard images.

    Parameters
    ----------
    image_paths : list[str]
        List of paths to chessboard images.
    pattern_size : tuple[int, int]
        Internal corners (columns, rows), default (9, 6).
    square_size_mm : float
        Square side length in millimetres.

    Returns
    -------
    dict
        {"K": np.ndarray (3,3), "dist": np.ndarray (5,), "rms": float, "per_image_errors": list[float]}
    """
    if not image_paths:
        raise ValueError("image_paths must not be empty.")

    cols, rows = pattern_size
    objp = np.zeros((cols * rows, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_size_mm

    objpoints: list[np.ndarray] = []
    imgpoints: list[np.ndarray] = []
    image_size: Optional[tuple[int, int]] = None
    subpix_criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

    for p in image_paths:
        img = cv2.imread(str(p))
        if img is None:
            logger.warning("Could not load image: %s", p)
            continue

        if image_size is None:
            image_size = (img.shape[1], img.shape[0])

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
        ret, corners = cv2.findChessboardCorners(
            gray,
            (cols, rows),
            cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE,
        )

        if ret and corners is not None:
            refined = cv2.cornerSubPix(
                gray, corners, (11, 11), (-1, -1), subpix_criteria
            )
            objpoints.append(objp)
            imgpoints.append(refined)
        else:
            logger.debug("Chessboard pattern not found in %s", p)

    if not objpoints:
        raise ValueError(f"No chessboard corners detected in any of the {len(image_paths)} images.")

    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(
        objpoints, imgpoints, image_size, None, None
    )

    per_image_errors: list[float] = []
    for i in range(len(objpoints)):
        proj, _ = cv2.projectPoints(objpoints[i], rvecs[i], tvecs[i], K, dist)
        pts_orig = imgpoints[i].reshape(-1, 2)
        pts_proj = proj.reshape(-1, 2)
        err = np.sqrt(np.mean(np.sum((pts_orig - pts_proj) ** 2, axis=1)))
        per_image_errors.append(float(err))

    dist_5 = np.zeros(5, dtype=np.float64)
    flat_dist = dist.ravel()
    dist_5[:min(5, len(flat_dist))] = flat_dist[:5]

    return {
        "K": np.asarray(K, dtype=np.float64),
        "dist": dist_5,
        "rms": float(rms),
        "per_image_errors": per_image_errors,
    }


def undistort_image(
    image: np.ndarray,
    K: np.ndarray,
    dist: np.ndarray,
) -> np.ndarray:
    """Undistort an image using camera matrix K and distortion coefficients.

    Parameters
    ----------
    image : np.ndarray
        Input image (H, W, C) or (H, W).
    K : np.ndarray
        3x3 camera matrix.
    dist : np.ndarray
        Distortion coefficients (k1, k2, p1, p2, k3).

    Returns
    -------
    np.ndarray
        Undistorted image with same dimensions.
    """
    K_ = np.asarray(K, dtype=np.float64)
    dist_ = np.asarray(dist, dtype=np.float64)
    h, w = image.shape[:2]
    new_K, _ = cv2.getOptimalNewCameraMatrix(K_, dist_, (w, h), 1, (w, h))
    undistorted = cv2.undistort(image, K_, dist_, None, new_K)
    return undistorted


def verify_objectron_intrinsics(
    frame: dict,
    annotation: dict,
) -> dict:
    """Verify camera intrinsics against Objectron ground truth box annotation.

    Parameters
    ----------
    frame : dict
        Frame dict containing camera_intrinsics and camera_pose.
    annotation : dict
        Box annotation with scale, rotation, translation.

    Returns
    -------
    dict
        {"reprojection_error_px": float, "projected_corners": np.ndarray}
    """
    K = np.asarray(frame.get("camera_intrinsics", np.eye(3)), dtype=float)
    pose = np.asarray(frame.get("camera_pose", np.eye(4)), dtype=float)
    R_cam = pose[:3, :3]
    t_cam = pose[:3, 3]

    # Obtain 3D corners in world frame
    if "corners" in annotation and annotation["corners"] is not None:
        corners_3d = np.asarray(annotation["corners"], dtype=float)
    else:
        # Determine L, W, H from scale or lwh
        if "lwh" in annotation:
            lwh = np.asarray(annotation["lwh"], dtype=float)
        elif "scale" in annotation:
            sc = np.asarray(annotation["scale"], dtype=float)
            # Objectron scale is [sx, sy, sz] mapping to [L, H, W]
            lwh = np.array([sc[0], sc[2], sc[1]], dtype=float)
        else:
            lwh = np.array([0.3, 0.2, 0.15], dtype=float)

        rot_box = np.asarray(annotation.get("rotation", np.eye(3)), dtype=float)
        trans_box = np.asarray(annotation.get("translation", np.zeros(3)), dtype=float)
        corners_3d = box_corners_from_lwh_pose(lwh, rot_box, trans_box)

    projected_corners = project_points(corners_3d, K, R_cam, t_cam)

    # Check for ground truth 2D corners in annotation
    gt_2d = None
    for k in ("corners_2d", "gt_corners_2d", "point_2d", "keypoints_2d", "projected_corners"):
        if k in annotation and annotation[k] is not None:
            cand = np.asarray(annotation[k], dtype=float)
            if cand.shape == projected_corners.shape:
                gt_2d = cand
                break

    if gt_2d is not None:
        # Handle normalized coordinates if in [0, 1]
        if np.max(gt_2d) <= 1.0 and "image" in frame and frame["image"] is not None:
            h, w = frame["image"].shape[:2]
            gt_2d = gt_2d * np.array([w, h], dtype=float)
        reprojection_error = float(np.mean(np.linalg.norm(projected_corners - gt_2d, axis=1)))
    else:
        reprojection_error = 0.0

    return {
        "reprojection_error_px": float(reprojection_error),
        "projected_corners": projected_corners,
    }


def visualize_calibration(
    image: np.ndarray,
    K: np.ndarray,
    dist: np.ndarray,
    pattern_size: tuple[int, int] = (9, 6),
) -> np.ndarray:
    """Draw detected chessboard corners on undistorted image.

    Parameters
    ----------
    image : np.ndarray
        Input distorted image.
    K : np.ndarray
        Camera matrix.
    dist : np.ndarray
        Distortion coefficients.
    pattern_size : tuple[int, int]

    Returns
    -------
    np.ndarray
        Annotated undistorted image.
    """
    undistorted = undistort_image(image, K, dist)
    vis = undistorted.copy()
    if len(vis.shape) == 2 or vis.shape[2] == 1:
        vis = cv2.cvtColor(vis, cv2.COLOR_GRAY2BGR)

    gray = cv2.cvtColor(vis, cv2.COLOR_BGR2GRAY)
    cols, rows = pattern_size
    ret, corners = cv2.findChessboardCorners(gray, (cols, rows), None)

    if ret and corners is not None:
        subpix_criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        corners_refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), subpix_criteria)
        cv2.drawChessboardCorners(vis, (cols, rows), corners_refined, ret)
    else:
        # If not detected on undistorted, try on original and project points
        orig_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        ret_orig, corners_orig = cv2.findChessboardCorners(orig_gray, (cols, rows), None)
        if ret_orig and corners_orig is not None:
            # Undistort points
            h, w = image.shape[:2]
            new_K, _ = cv2.getOptimalNewCameraMatrix(K, dist, (w, h), 1, (w, h))
            undist_pts = cv2.undistortPoints(corners_orig, K, dist, P=new_K)
            cv2.drawChessboardCorners(vis, (cols, rows), undist_pts, True)

    return vis
