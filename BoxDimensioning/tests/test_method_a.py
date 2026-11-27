"""
tests/test_method_a.py
======================
Unit tests for Method A multi-view geometric reconstruction.
"""

from __future__ import annotations

import math
import os
import sys

import cv2
import numpy as np
import pytest

# Ensure src is importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import src.method_a as ma
from src.method_a import (
    estimate_essential_matrix,
    match_features,
    measure_box_multiview,
    recover_relative_pose,
    scale_from_ar_points,
    select_frame_pairs,
    triangulate_box_points,
)
from src.utils import project_points


# ---------------------------------------------------------------------------
# Module import smoke test
# ---------------------------------------------------------------------------

def test_method_a_module_imports():
    """Smoke test to verify method_a exports."""
    assert hasattr(ma, "select_frame_pairs")
    assert hasattr(ma, "match_features")
    assert hasattr(ma, "estimate_essential_matrix")
    assert hasattr(ma, "triangulate_box_points")
    assert hasattr(ma, "measure_box_multiview")
    assert hasattr(ma, "scale_from_ar_points")


# ---------------------------------------------------------------------------
# 1. test_select_frame_pairs_baseline
# ---------------------------------------------------------------------------

def test_select_frame_pairs_baseline():
    """Create 5 synthetic frames with known poses, verify correct pairs selected."""
    # Camera translations along x: 0.0, 0.02, 0.06, 0.12, 0.20
    # Baselines:
    # (0, 1): 0.02 (below 0.05)
    # (0, 2): 0.06 (>= 0.05)
    # (0, 3): 0.12 (>= 0.05)
    # (0, 4): 0.20 (>= 0.05)
    # Largest baseline is (0, 4) with 0.20
    x_positions = [0.0, 0.02, 0.06, 0.12, 0.20]
    frames = []
    for x in x_positions:
        pose = np.eye(4, dtype=float)
        pose[0, 3] = x
        frames.append({"camera_pose": pose})

    pairs = select_frame_pairs(frames, min_baseline_m=0.05)

    assert len(pairs) > 0
    # First pair must have the maximum baseline (0.20), which is between index 0 and 4
    assert pairs[0] == (0, 4)

    # Verify all selected pairs have baseline >= 0.05
    for i, j in pairs:
        dist = abs(x_positions[j] - x_positions[i])
        assert dist >= 0.05, f"Pair ({i},{j}) baseline {dist} < 0.05"

    # Verify sorting: descending by baseline
    baselines = [abs(x_positions[j] - x_positions[i]) for i, j in pairs]
    assert baselines == sorted(baselines, reverse=True)


# ---------------------------------------------------------------------------
# 2. test_match_features_smoke
# ---------------------------------------------------------------------------

def test_match_features_smoke():
    """Create two slightly shifted identical synthetic images, verify matches found."""
    # Synthesise rich textured pattern
    img1 = np.zeros((480, 640, 3), dtype=np.uint8)
    for i in range(20, 400, 30):
        for j in range(20, 600, 40):
            cv2.rectangle(img1, (j, i), (j + 20, i + 15), (int(i % 255), int(j % 255), 200), -1)
            cv2.circle(img1, (j + 10, i + 8), 4, (255, 255, 0), -1)
    cv2.putText(img1, "Objectron Box Benchmark", (50, 450), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)

    # Shift image by 4 pixels horizontally and 3 pixels vertically
    M = np.float32([[1, 0, 4], [0, 1, 3]])
    img2 = cv2.warpAffine(img1, M, (640, 480))

    frame1 = {"image": img1}
    frame2 = {"image": img2}

    pts1, pts2 = match_features(frame1, frame2, detector="SIFT")

    assert len(pts1) >= 10, f"Expected >= 10 matches, got {len(pts1)}"
    assert len(pts2) == len(pts1)

    # Shift between matched points should be close to (4, 3)
    shifts = pts2 - pts1
    median_dx = np.median(shifts[:, 0])
    median_dy = np.median(shifts[:, 1])
    assert math.isclose(median_dx, 4.0, abs_tol=1.5), f"Expected dx~4, got {median_dx}"
    assert math.isclose(median_dy, 3.0, abs_tol=1.5), f"Expected dy~3, got {median_dy}"


def test_match_features_orb():
    """Verify ORB detector works as well."""
    img1 = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.rectangle(img1, (50, 50), (250, 250), (200, 200, 200), -1)
    cv2.circle(img1, (150, 150), 30, (50, 50, 50), -1)

    M = np.float32([[1, 0, 2], [0, 1, 2]])
    img2 = cv2.warpAffine(img1, M, (640, 480))

    pts1, pts2 = match_features({"image": img1}, {"image": img2}, detector="ORB")
    assert isinstance(pts1, np.ndarray)
    assert isinstance(pts2, np.ndarray)


def test_match_features_empty():
    """Verify graceful handling when no images or blank images are passed."""
    pts1, pts2 = match_features({"image": None}, {"image": None})
    assert len(pts1) == 0 and len(pts2) == 0

    blank = np.zeros((100, 100, 3), dtype=np.uint8)
    pts1, pts2 = match_features({"image": blank}, {"image": blank})
    assert len(pts1) == 0 and len(pts2) == 0


# ---------------------------------------------------------------------------
# 3. test_estimate_essential_matrix
# ---------------------------------------------------------------------------

def test_estimate_essential_matrix():
    """Verify essential matrix estimation on valid correspondences."""
    K = np.array([[800.0, 0.0, 320.0], [0.0, 800.0, 240.0], [0.0, 0.0, 1.0]], dtype=float)
    R1 = np.eye(3, dtype=float)
    t1 = np.zeros(3, dtype=float)
    R2 = np.eye(3, dtype=float)
    t2 = np.array([0.15, 0.0, 0.0], dtype=float)

    rng = np.random.default_rng(123)
    pts3d = rng.uniform(-0.3, 0.3, (30, 3))
    pts3d[:, 2] += 2.0  # depth in front of cameras

    pts1 = project_points(pts3d, K, R1, t1)
    pts2 = project_points(pts3d, K, R2, t2)

    E, mask = estimate_essential_matrix(pts1, pts2, K)
    assert E.shape == (3, 3)
    assert len(mask) == len(pts1)
    assert np.count_nonzero(mask) > 10

    R_rel, t_rel = recover_relative_pose(E, pts1[mask], pts2[mask], K)
    assert R_rel.shape == (3, 3)
    assert t_rel.shape in [(3, 1), (3,)]


# ---------------------------------------------------------------------------
# 4. test_triangulate_known_points
# ---------------------------------------------------------------------------

def test_triangulate_known_points():
    """Triangulate 10 known 3D points from two synthetic views, check reprojection error < 0.5 px."""
    K = np.array([[1200.0, 0.0, 400.0], [0.0, 1200.0, 300.0], [0.0, 0.0, 1.0]], dtype=float)
    R1 = np.eye(3, dtype=float)
    t1 = np.zeros(3, dtype=float)
    R2 = np.eye(3, dtype=float)
    t2 = np.array([0.10, 0.0, 0.0], dtype=float)

    rng = np.random.default_rng(42)
    pts3d_gt = rng.uniform(-0.25, 0.25, (10, 3))
    pts3d_gt[:, 2] += 2.5  # depth ~2.5m

    pts1 = project_points(pts3d_gt, K, R1, t1)
    pts2 = project_points(pts3d_gt, K, R2, t2)

    pts3d_est = triangulate_box_points(pts1, pts2, K, R1, t1, R2, t2)

    assert len(pts3d_est) == 10

    # Re-project to both views and check error
    reproj1 = project_points(pts3d_est, K, R1, t1)
    reproj2 = project_points(pts3d_est, K, R2, t2)

    err1 = np.linalg.norm(reproj1 - pts1, axis=1)
    err2 = np.linalg.norm(reproj2 - pts2, axis=1)

    assert np.max(err1) < 0.5, f"Max reprojection error view 1: {np.max(err1):.4f} px >= 0.5 px"
    assert np.max(err2) < 0.5, f"Max reprojection error view 2: {np.max(err2):.4f} px >= 0.5 px"

    # Also verify 3D reconstruction accuracy
    max_3d_err = np.max(np.linalg.norm(pts3d_est - pts3d_gt, axis=1))
    assert max_3d_err < 1e-4, f"Max 3D error: {max_3d_err} >= 1e-4 m"


# ---------------------------------------------------------------------------
# 5. test_scale_from_ar_points_identity
# ---------------------------------------------------------------------------

def test_scale_from_ar_points_identity():
    """When triangulated == AR points, scale should be ~1.0."""
    rng = np.random.default_rng(99)
    pts = rng.uniform(-0.5, 0.5, (25, 3))
    pts[:, 2] += 2.0

    scale = scale_from_ar_points(pts, pts.copy())
    assert math.isclose(scale, 1.0, abs_tol=1e-3), f"Expected scale ~1.0, got {scale}"


def test_scale_from_ar_points_scaled():
    """When triangulated points are scaled by factor 2.5, scale recovered should be ~2.5."""
    rng = np.random.default_rng(101)
    ar_pts = rng.uniform(-0.3, 0.3, (20, 3))
    ar_pts[:, 2] += 2.0
    true_scale = 2.5
    tri_pts = ar_pts / true_scale

    scale = scale_from_ar_points(tri_pts, ar_pts)
    assert math.isclose(scale, true_scale, rel_tol=0.05), f"Expected scale ~{true_scale}, got {scale}"


# ---------------------------------------------------------------------------
# 6. test_measure_box_multiview_smoke
# ---------------------------------------------------------------------------

def test_measure_box_multiview_smoke(synthetic_camera_K, synthetic_box):
    """Use mock ObjectronSequence with 5 frames, verify output dict has all required keys."""
    # Build 5 mock frames with increasing camera baseline
    frames = []
    box_lwh = synthetic_box["lwh"]  # [0.30, 0.20, 0.15]

    for idx, x_trans in enumerate([0.0, 0.04, 0.08, 0.12, 0.16]):
        pose = np.eye(4, dtype=float)
        pose[0, 3] = x_trans

        # Synthetic image with texture
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        img[:, :] = (40, 40, 40)
        cv2.rectangle(img, (200 + int(x_trans * 100), 150), (440 + int(x_trans * 100), 330), (180, 120, 60), -1)

        frame = {
            "image": img,
            "camera_intrinsics": synthetic_camera_K,
            "camera_pose": pose,
            "plane_normal": np.array([0.0, 1.0, 0.0], dtype=float),
            "plane_offset": 0.0,
            "sparse_points": synthetic_box["corners"],
            "box_annotations": [
                {
                    "scale": [float(box_lwh[0]), float(box_lwh[2]), float(box_lwh[1])],
                    "rotation": synthetic_box["rotation"],
                    "translation": synthetic_box["translation"],
                    "label": "cereal_box",
                }
            ],
        }
        frames.append(frame)

    config = {
        "method_a": {"feature_detector": "SIFT", "min_frames": 2},
        "quality_gate": {"baseline_min_m": 0.05},
        "volumetric": {"divisor": 5000},
    }

    result = measure_box_multiview(frames, config)

    # Check all required keys exist
    required_keys = [
        "L_cm",
        "W_cm",
        "H_cm",
        "volumetric_weight_kg",
        "method",
        "corners_3d",
        "residual",
        "frame_pair_indices",
        "quality_flags",
    ]
    for key in required_keys:
        assert key in result, f"Missing required key: {key}"

    assert result["method"] == "A"
    assert isinstance(result["L_cm"], float)
    assert isinstance(result["W_cm"], float)
    assert isinstance(result["H_cm"], float)
    assert isinstance(result["volumetric_weight_kg"], float)
    assert isinstance(result["quality_flags"], dict)

    # Dimensions should be reasonable positive numbers
    assert result["L_cm"] > 0
    assert result["W_cm"] > 0
    assert result["H_cm"] > 0
    assert result["volumetric_weight_kg"] > 0


def test_measure_box_multiview_fewer_than_2_frames():
    """Verify handling when sequence has fewer than 2 frames."""
    result = measure_box_multiview([], {})
    assert result["quality_flags"]["enough_frames"] is False
    assert result["L_cm"] == 0.0
