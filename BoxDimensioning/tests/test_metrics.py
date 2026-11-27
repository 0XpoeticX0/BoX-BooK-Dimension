"""
tests/test_metrics.py
=====================
Unit tests for src/metrics.py covering all A1-A6 metric functions.
"""
from __future__ import annotations

import sys
import os
import math

import numpy as np
import pytest

# Ensure src is importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.metrics import (
    iou_3d,
    mae_dimensions,
    volumetric_weight,
    volumetric_weight_error_pct,
    evaluate_test_set,
    box_corners_from_lwh_pose,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _unit_box_corners() -> np.ndarray:
    """Return corners of an axis-aligned unit cube centred at origin."""
    return box_corners_from_lwh_pose(
        lwh_m=np.array([1.0, 1.0, 1.0]),
        rotation_3x3=np.eye(3),
        translation_3=np.zeros(3),
    )


def _box_corners_at(cx: float, cy: float, cz: float, l: float, w: float, h: float) -> np.ndarray:
    """Axis-aligned box with given centre and dimensions."""
    return box_corners_from_lwh_pose(
        lwh_m=np.array([l, w, h]),
        rotation_3x3=np.eye(3),
        translation_3=np.array([cx, cy, cz]),
    )


# ---------------------------------------------------------------------------
# test_iou_3d_identical
# ---------------------------------------------------------------------------

def test_iou_3d_identical():
    """Same box → IoU must equal 1.0."""
    corners = _unit_box_corners()
    result = iou_3d(corners, corners.copy())
    assert math.isclose(result, 1.0, abs_tol=1e-6), f"Expected 1.0, got {result}"


# ---------------------------------------------------------------------------
# test_iou_3d_no_overlap
# ---------------------------------------------------------------------------

def test_iou_3d_no_overlap():
    """Boxes far apart → IoU must equal 0.0."""
    box1 = _box_corners_at(0.0, 0.0, 0.0, 1.0, 1.0, 1.0)
    box2 = _box_corners_at(10.0, 10.0, 10.0, 1.0, 1.0, 1.0)
    result = iou_3d(box1, box2)
    assert math.isclose(result, 0.0, abs_tol=1e-6), f"Expected 0.0, got {result}"


# ---------------------------------------------------------------------------
# test_iou_3d_half_overlap
# ---------------------------------------------------------------------------

def test_iou_3d_half_overlap():
    """Two unit boxes overlapping by half along x-axis.

    box1 occupies x ∈ [-0.5, 0.5]
    box2 occupies x ∈ [ 0.0, 1.0]  (shifted by 0.5)
    Intersection volume = 0.5 * 1 * 1 = 0.5
    Union volume = 1.0 + 1.0 - 0.5 = 1.5
    IoU = 0.5 / 1.5 = 0.333...
    """
    box1 = _unit_box_corners()
    box2 = _box_corners_at(0.5, 0.0, 0.0, 1.0, 1.0, 1.0)
    result = iou_3d(box1, box2)
    expected = 1.0 / 3.0  # ≈ 0.333
    assert math.isclose(result, expected, rel_tol=0.05), (
        f"Expected ≈{expected:.4f}, got {result:.4f}"
    )


# ---------------------------------------------------------------------------
# test_mae_dimensions_zero_error
# ---------------------------------------------------------------------------

def test_mae_dimensions_zero_error():
    """When pred == gt, all per-axis MAEs must be 0."""
    lwh = np.array([30.0, 20.0, 10.0])
    result = mae_dimensions(lwh, lwh)
    assert math.isclose(result["mae_L"], 0.0, abs_tol=1e-9), result
    assert math.isclose(result["mae_W"], 0.0, abs_tol=1e-9), result
    assert math.isclose(result["mae_H"], 0.0, abs_tol=1e-9), result


def test_mae_dimensions_known_error():
    """Check a simple known absolute error per axis."""
    pred = np.array([32.0, 21.0, 11.0])
    gt   = np.array([30.0, 20.0, 10.0])
    result = mae_dimensions(pred, gt)
    assert math.isclose(result["mae_L"], 2.0, abs_tol=1e-9), result
    assert math.isclose(result["mae_W"], 1.0, abs_tol=1e-9), result
    assert math.isclose(result["mae_H"], 1.0, abs_tol=1e-9), result


# ---------------------------------------------------------------------------
# test_volumetric_weight_known
# ---------------------------------------------------------------------------

def test_volumetric_weight_known():
    """30×20×10 cm → 30*20*10/5000 = 1.2 kg."""
    result = volumetric_weight(30.0, 20.0, 10.0, divisor=5000)
    assert math.isclose(result, 1.2, rel_tol=1e-9), f"Expected 1.2, got {result}"


def test_volumetric_weight_default_divisor():
    """Default divisor=5000 should work."""
    result = volumetric_weight(30.0, 20.0, 10.0)
    assert math.isclose(result, 1.2, rel_tol=1e-9), f"Expected 1.2, got {result}"


# ---------------------------------------------------------------------------
# test_evaluate_test_set_smoke
# ---------------------------------------------------------------------------

def test_evaluate_test_set_smoke():
    """5 synthetic results → all required metric keys must be present."""
    results = []
    for i in range(5):
        results.append({
            "L_cm": 30.0 + i,
            "W_cm": 20.0 + i,
            "H_cm": 10.0 + i,
            "gt_L_cm": 30.0,
            "gt_W_cm": 20.0,
            "gt_H_cm": 10.0,
            "method": "A",
            "accepted": True,
            "gt_accepted": True,   # these were genuine good frames
        })

    metrics = evaluate_test_set(results)

    required_keys = {
        "mae_L", "mae_W", "mae_H",
        "vol_weight_within_15pct",
        "mean_iou_3d",
        "reject_rate",
        "false_reject_rate",
    }
    missing = required_keys - set(metrics.keys())
    assert not missing, f"Missing metric keys: {missing}"


# ---------------------------------------------------------------------------
# test_box_corners_from_lwh_pose
# ---------------------------------------------------------------------------

def test_box_corners_from_lwh_pose_unit_identity():
    """Unit box, identity R, t=0 → corners at ±0.5 on each axis."""
    corners = box_corners_from_lwh_pose(
        lwh_m=np.array([1.0, 1.0, 1.0]),
        rotation_3x3=np.eye(3),
        translation_3=np.zeros(3),
    )
    assert corners.shape == (8, 3), f"Expected (8, 3), got {corners.shape}"

    expected_vals = {-0.5, 0.5}
    for axis in range(3):
        unique_vals = set(np.round(corners[:, axis], 6))
        assert unique_vals == expected_vals, (
            f"Axis {axis}: expected {{-0.5, 0.5}}, got {unique_vals}"
        )


def test_box_corners_from_lwh_pose_translation():
    """Box with known translation → corners should be shifted accordingly."""
    t = np.array([1.0, 2.0, 3.0])
    corners = box_corners_from_lwh_pose(
        lwh_m=np.array([2.0, 2.0, 2.0]),
        rotation_3x3=np.eye(3),
        translation_3=t,
    )
    # Each corner should be t ± 1.0 on each axis
    for axis in range(3):
        unique_vals = set(np.round(corners[:, axis], 6))
        expected = {t[axis] - 1.0, t[axis] + 1.0}
        assert unique_vals == expected, (
            f"Axis {axis}: expected {expected}, got {unique_vals}"
        )


def test_box_corners_volume():
    """Convex hull of corners should have correct volume (L*W*H)."""
    try:
        from scipy.spatial import ConvexHull
    except ImportError:
        pytest.skip("scipy not available")

    lwh = np.array([0.3, 0.2, 0.1])
    corners = box_corners_from_lwh_pose(lwh, np.eye(3), np.zeros(3))
    vol = ConvexHull(corners).volume
    expected_vol = 0.3 * 0.2 * 0.1
    assert math.isclose(vol, expected_vol, rel_tol=1e-6), (
        f"Expected {expected_vol}, got {vol}"
    )


# ---------------------------------------------------------------------------
# test_volumetric_weight_error_pct
# ---------------------------------------------------------------------------

def test_volumetric_weight_error_pct_zero():
    """Perfect prediction → 0% error."""
    pred = np.array([30.0, 20.0, 10.0])
    gt   = np.array([30.0, 20.0, 10.0])
    err = volumetric_weight_error_pct(pred, gt)
    assert math.isclose(err, 0.0, abs_tol=1e-9), f"Expected 0.0, got {err}"


def test_volumetric_weight_error_pct_known():
    """Check a known percentage error."""
    # gt vol weight = 1.2 kg, pred vol weight = 1.44 kg → 20% error
    pred = np.array([36.0, 20.0, 10.0])   # 36*20*10/5000 = 1.44
    gt   = np.array([30.0, 20.0, 10.0])   # 30*20*10/5000 = 1.20
    err = volumetric_weight_error_pct(pred, gt)
    assert math.isclose(err, 20.0, rel_tol=0.01), f"Expected 20.0%, got {err}"
