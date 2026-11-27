"""
tests/test_tracking_metrology.py
================================
Unit and verification tests for persistent memory tracking,
forward-backward optical flow, Extended Kalman Filter (EKF),
descriptor re-association, and 360-degree distance metrology.
"""

from __future__ import annotations

import math
import os
import sys

import cv2
import numpy as np
import pytest

# Ensure project root is in sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.tracking import (
    CornerEKF,
    DescriptorMemoryBank,
    ForwardBackwardOpticalFlow,
    ObjectMemoryTracker,
    calculate_distance_z,
    compute_out_of_frame_ratio,
    pixel_to_cm,
    update_360_running_average,
)
from src.method_a import calculate_distance_multiview


# ---------------------------------------------------------------------------
# 1. Metrology and pinhole tests
# ---------------------------------------------------------------------------

def test_calculate_distance_z():
    """Verify pinhole distance calculation: Z = (f * L_real) / L_pixel."""
    focal = 1000.0  # px
    real_dim_cm = 30.0  # cm
    pixel_length = 200.0  # px

    # Z = (1000 * 30) / 200 = 150 cm
    z_cm = calculate_distance_z(focal, real_dim_cm, pixel_length)
    assert math.isclose(z_cm, 150.0, abs_tol=1e-3)


def test_pixel_to_cm():
    """Verify conversion of pixel length to cm: L_cm = (pixel_length * Z_cm) / f."""
    focal = 1000.0
    Z_cm = 150.0
    pixel_length = 200.0

    # L_cm = (200 * 150) / 1000 = 30 cm
    l_cm = pixel_to_cm(pixel_length, Z_cm, focal)
    assert math.isclose(l_cm, 30.0, abs_tol=1e-3)


def test_calculate_distance_multiview():
    """Verify distance calculation from camera pose and 3D corners."""
    corners = np.array([
        [-0.15, -0.10, 1.70],
        [ 0.15, -0.10, 1.70],
        [ 0.15,  0.10, 1.70],
        [-0.15,  0.10, 1.70],
        [-0.15, -0.10, 1.90],
        [ 0.15, -0.10, 1.90],
        [ 0.15,  0.10, 1.90],
        [-0.15,  0.10, 1.90],
    ], dtype=float)

    pose = np.eye(4, dtype=float)  # Camera at origin
    z_cm = calculate_distance_multiview(corners, pose)
    assert math.isclose(z_cm, 180.0, abs_tol=1e-2)


def test_update_360_running_average():
    """Verify weighted average convergence across multi-view observations."""
    initial = (30.0, 20.0, 15.0)
    measured = (32.0, 21.0, 14.5)

    updated = update_360_running_average(initial, measured, viewing_angle_deg=45.0, alpha=0.5)
    assert math.isclose(updated[0], 31.0, abs_tol=1e-2)
    assert math.isclose(updated[1], 20.5, abs_tol=1e-2)
    assert math.isclose(updated[2], 14.75, abs_tol=1e-2)


# ---------------------------------------------------------------------------
# 2. Out-of-frame ratio test (>85% rule)
# ---------------------------------------------------------------------------

def test_compute_out_of_frame_ratio():
    """Check out-of-frame ratio: within frame vs mostly out of frame."""
    shape = (480, 640)

    # Fully inside
    inside_corners = np.array([
        [100, 100], [300, 100], [300, 300], [100, 300],
        [100, 100], [300, 100], [300, 300], [100, 300],
    ], dtype=float)
    ratio_inside = compute_out_of_frame_ratio(inside_corners, shape)
    assert ratio_inside < 0.10

    # >85% outside (shifted far to the right)
    outside_corners = np.array([
        [630, 100], [900, 100], [900, 300], [630, 300],
        [630, 100], [900, 100], [900, 300], [630, 300],
    ], dtype=float)
    ratio_outside = compute_out_of_frame_ratio(outside_corners, shape)
    assert ratio_outside > 0.85


# ---------------------------------------------------------------------------
# 3. Optical flow and Forward-Backward Error tests
# ---------------------------------------------------------------------------

def test_forward_backward_optical_flow():
    """Verify Lucas-Kanade forward-backward error check."""
    img1 = np.zeros((480, 640), dtype=np.uint8)
    for i in range(50, 400, 30):
        cv2.circle(img1, (i, i), 15, 255, -1)
        cv2.rectangle(img1, (i, i + 10), (i + 40, i + 30), 180, -1)

    M = np.float32([[1, 0, 4], [0, 1, 2]])
    img2 = cv2.warpAffine(img1, M, (640, 480))

    pts1 = np.array([
        [80, 80], [110, 110], [140, 140], [170, 170],
        [200, 200], [230, 230], [260, 260], [290, 290],
    ], dtype=np.float32)

    flow = ForwardBackwardOpticalFlow(fb_threshold=1.5)
    tracked_pts, valid_mask, fb_errs = flow.track(img1, img2, pts1)

    assert len(tracked_pts) == 8
    assert np.sum(valid_mask) >= 6
    assert np.mean(fb_errs[valid_mask]) < 0.5

    displacements = tracked_pts[valid_mask] - pts1[valid_mask]
    assert np.allclose(np.median(displacements, axis=0), [4.0, 2.0], atol=1.0)


# ---------------------------------------------------------------------------
# 4. Extended Kalman Filter (EKF) tests
# ---------------------------------------------------------------------------

def test_corner_ekf_prediction_and_update():
    """Verify EKF constant-velocity prediction during occlusion and update when visible."""
    ekf = CornerEKF(num_corners=8)
    initial_corners = np.array([
        [100, 100], [200, 100], [200, 200], [100, 200],
        [120, 80], [220, 80], [220, 180], [120, 180],
    ], dtype=float)

    ekf.initialize(initial_corners)

    # Step 1: Feed uniform motion (+5 px per frame along x)
    for frame in range(1, 10):
        meas = initial_corners + np.array([frame * 5.0, 0.0])
        ekf.predict(dt=1.0 / 30.0)
        ekf.update(meas, confidence=1.0)

    # Step 2: Simulate occlusion (no measurements, predict only for 3 frames)
    pred1 = ekf.predict(dt=1.0 / 30.0)
    pred2 = ekf.predict(dt=1.0 / 30.0)
    pred3 = ekf.predict(dt=1.0 / 30.0)

    expected_x = initial_corners[0, 0] + (9 + 3) * 5.0  # frame 9 + 3 frames = ~160 px
    assert math.isclose(pred3[0, 0], expected_x, abs_tol=3.0)


# ---------------------------------------------------------------------------
# 5. Full ObjectMemoryTracker test
# ---------------------------------------------------------------------------

def test_object_memory_tracker_lifecycle():
    """Verify full tracking lifecycle: lock, track, occlude (EKF predict), re-acquire."""
    tracker = ObjectMemoryTracker(detector_type="ORB", focal_length_px=1000.0, initial_lwh_cm=(30.0, 20.0, 15.0))

    img0 = np.zeros((480, 640, 3), dtype=np.uint8)
    for i in range(50, 350, 25):
        cv2.circle(img0, (i + 50, i + 30), 12, (200, 150, 50), -1)
    corners_init = np.array([
        [150, 150], [350, 150], [350, 300], [150, 300],
        [180, 120], [380, 120], [380, 270], [180, 270],
    ], dtype=float)

    init_res = tracker.initialize(img0, corners_init)
    assert init_res["status"] == "LOCKED"
    assert init_res["distance_cm"] > 0
    assert "dimensions_cm" in init_res

    # Frame 1: Shift by 3 px
    M = np.float32([[1, 0, 3], [0, 1, 1]])
    img1 = cv2.warpAffine(img0, M, (640, 480))
    res1 = tracker.process_frame(img1)
    assert res1["status"] in ["TRACKING", "REACQUIRED", "PREDICTING"]
    assert res1["distance_cm"] > 0

    # Frame 2: Simulated heavy blur / occlusion (blank gray frame)
    img_blur = np.full((480, 640, 3), 128, dtype=np.uint8)
    res_blur = tracker.process_frame(img_blur)
    assert res_blur["status"] == "PREDICTING"
    assert res_blur["out_of_frame_ratio"] <= 0.85

    # Frame 3: Target returns (re-acquire from memory bank or flow)
    res_return = tracker.process_frame(img0)
    assert res_return["status"] in ["TRACKING", "REACQUIRED", "PREDICTING"]
    assert res_return["distance_cm"] > 0


def test_object_memory_tracker_out_of_frame_drop():
    """Verify tracker drops only when target leaves frame by >85%."""
    tracker = ObjectMemoryTracker(focal_length_px=1000.0)
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    corners_init = np.array([
        [100, 100], [200, 100], [200, 200], [100, 200],
        [110, 90], [210, 90], [210, 190], [110, 190],
    ], dtype=float)
    tracker.initialize(img, corners_init)

    # Force tracker corners far out of frame (>85% outside)
    tracker.current_corners_2d = np.array([
        [1000, 1000], [1200, 1000], [1200, 1200], [1000, 1200],
        [1000, 1000], [1200, 1000], [1200, 1200], [1000, 1200],
    ], dtype=float)

    res = tracker.process_frame(img)
    assert res["status"] == "LOST"
    assert res["reason"] == "TARGET_LEFT_FRAME"


# ---------------------------------------------------------------------------
# 6. Free AI 3D Box Tracker (SAM + Depth Anything V2 + Open3D OBB)
# ---------------------------------------------------------------------------

def test_free_ai_3d_box_tracker():
    """Verify FreeAI3DBoxTracker fits 6-DoF 3D bounding box and tracks 8 corners."""
    from src.ai_3d_tracker import FreeAI3DBoxTracker

    tracker = FreeAI3DBoxTracker(fx=600.0, fy=600.0, cx=320.0, cy=240.0)

    # Synthetic image with rectangular box target
    img = np.full((480, 640, 3), 60, dtype=np.uint8)
    cv2.rectangle(img, (200, 150), (440, 330), (220, 180, 120), -1)
    cv2.rectangle(img, (200, 150), (440, 330), (255, 255, 255), 2)

    ok = tracker.fit_free_3d_box_from_ai(img, (320, 240))
    assert ok is True
    assert tracker.tracking_active is True
    assert tracker.tracked_2d_corners is not None
    assert len(tracker.tracked_2d_corners) == 8
    assert tracker.distance_cm > 10.0

    res = tracker.get_result_dict()
    assert res["success"] is True
    assert res["dimensions"]["length_cm"] > 0
    assert res["dimensions"]["width_cm"] > 0
    assert res["dimensions"]["height_cm"] > 0
    assert res["volumetric_weight_kg"] > 0
    assert len(res["corners_2d"]) == 8

    # Frame-to-frame update with slight translation
    M = np.float32([[1, 0, 2], [0, 1, 1]])
    img2 = cv2.warpAffine(img, M, (640, 480))
    annotated = tracker.update(img2)
    assert annotated.shape == (480, 640, 3)
    assert tracker.tracking_active is True

