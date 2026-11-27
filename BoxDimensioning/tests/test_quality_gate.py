"""
test_quality_gate.py
====================
Tests for src/quality_gate.py.
Verifies frame rejection criteria, blur detection, truncation detection,
baseline checking, and acceptance metric A6 calculations.
"""

from __future__ import annotations

import os
import sys
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import src.quality_gate as qg


def test_quality_gate_module_imports():
    """Verify quality_gate module exports all required functions and classes."""
    assert hasattr(qg, "QualityReport")
    assert hasattr(qg, "check_blur")
    assert hasattr(qg, "check_truncation")
    assert hasattr(qg, "check_baseline")
    assert hasattr(qg, "check_fit_residual")
    assert hasattr(qg, "evaluate_frame")
    assert hasattr(qg, "evaluate_rejection_accuracy")
    assert hasattr(qg, "filter_blurry_frames")
    assert hasattr(qg, "filter_static_pairs")
    assert hasattr(qg, "filter_poor_fit")
    assert hasattr(qg, "filter_truncated_boxes")
    assert hasattr(qg, "quality_gate_sequence")


def test_quality_report_dataclass():
    """Verify QualityReport calculations."""
    report = qg.QualityReport(total_frames=10, passed_frames=8)
    assert report.total_frames == 10
    assert report.passed_frames == 8
    assert report.pass_rate == 0.8


def test_check_blur_passes():
    """Sharp checkerboard pattern should pass the blur check."""
    # Create sharp checkerboard pattern
    img = np.zeros((200, 200), dtype=np.uint8)
    img[::10, :] = 255
    img[:, ::10] = 255
    result = qg.check_blur(img, threshold=100.0)
    assert result["passed"] is True
    assert result["reason"] == ""
    assert result["score"] >= 100.0


def test_check_blur_fails():
    """Uniform gray image should fail blur check with score ~0."""
    img = np.ones((200, 200), dtype=np.uint8) * 128
    result = qg.check_blur(img, threshold=100.0)
    assert result["passed"] is False
    assert result["reason"] == "BLUR_TOO_HIGH"
    assert result["score"] < 1.0


def test_check_truncation_passes():
    """Corners well inside 640x480 image boundary should pass."""
    corners = np.array([
        [100.0, 100.0],
        [300.0, 100.0],
        [300.0, 300.0],
        [100.0, 300.0],
        [120.0, 120.0],
        [280.0, 120.0],
        [280.0, 280.0],
        [120.0, 280.0],
    ])
    result = qg.check_truncation(corners, image_shape=(480, 640), margin_px=5)
    assert result["passed"] is True
    assert result["reason"] == ""
    assert len(result["truncated_corners"]) == 0


def test_check_truncation_fails():
    """Corners touching or outside border should fail with BOX_TRUNCATED."""
    # Corner 0 is at (2, 100) which is < margin_px=5
    corners = np.array([
        [2.0, 100.0],
        [300.0, 100.0],
        [300.0, 300.0],
        [100.0, 300.0],
    ])
    result = qg.check_truncation(corners, image_shape=(480, 640), margin_px=5)
    assert result["passed"] is False
    assert result["reason"] == "BOX_TRUNCATED"
    assert 0 in result["truncated_corners"]

    # Corner outside image boundary
    corners_outside = np.array([
        [100.0, 100.0],
        [650.0, 100.0],  # 650 > 640
    ])
    result2 = qg.check_truncation(corners_outside, image_shape=(480, 640), margin_px=5)
    assert result2["passed"] is False
    assert result2["reason"] == "BOX_TRUNCATED"
    assert 1 in result2["truncated_corners"]


def test_check_baseline_passes():
    """Two camera poses 10cm apart should pass the 5cm threshold."""
    pose1 = np.eye(4, dtype=float)
    pose2 = np.eye(4, dtype=float)
    # Camera centre C = -R^T t. With R=I, t = [0.10, 0, 0] gives baseline 10cm = 0.10m
    pose2[:3, 3] = np.array([0.10, 0.0, 0.0])

    result = qg.check_baseline(pose1, pose2, min_baseline_m=0.05)
    assert result["passed"] is True
    assert result["reason"] == ""
    assert pytest.approx(result["baseline_m"], abs=1e-4) == 0.10


def test_check_baseline_fails():
    """Two identical poses (baseline = 0) should fail."""
    pose1 = np.eye(4, dtype=float)
    pose2 = np.eye(4, dtype=float)

    result = qg.check_baseline(pose1, pose2, min_baseline_m=0.05)
    assert result["passed"] is False
    assert result["reason"] == "BASELINE_TOO_SMALL"
    assert pytest.approx(result["baseline_m"], abs=1e-4) == 0.0


def test_check_fit_residual():
    """Verify cuboid fitting residual thresholds."""
    pass_res = qg.check_fit_residual(0.015, threshold=0.03)
    assert pass_res["passed"] is True
    assert pass_res["reason"] == ""

    fail_res = qg.check_fit_residual(0.045, threshold=0.03)
    assert fail_res["passed"] is False
    assert fail_res["reason"] == "FIT_RESIDUAL_TOO_HIGH"


def test_evaluate_frame():
    """Verify aggregated evaluate_frame checks."""
    img = np.zeros((100, 100), dtype=np.uint8)
    img[::5, :] = 255  # sharp
    corners = np.array([[50, 50], [60, 50], [60, 60], [50, 60]], dtype=float)
    pose1 = np.eye(4)
    pose2 = np.eye(4)
    pose2[0, 3] = 0.1

    # All checks passing
    res = qg.evaluate_frame(
        image=img,
        corners_2d=corners,
        pose1=pose1,
        pose2=pose2,
        residual=0.01,
    )
    assert res["accepted"] is True
    assert len(res["reason_codes"]) == 0
    assert "blur" in res["checks"]
    assert "truncation" in res["checks"]
    assert "baseline" in res["checks"]
    assert "fit_residual" in res["checks"]

    # Blurry frame failing
    blur_img = np.ones((100, 100), dtype=np.uint8) * 50
    res_fail = qg.evaluate_frame(
        image=blur_img,
        corners_2d=corners,
        residual=0.05,
    )
    assert res_fail["accepted"] is False
    assert "BLUR_TOO_HIGH" in res_fail["reason_codes"]
    assert "FIT_RESIDUAL_TOO_HIGH" in res_fail["reason_codes"]


def test_evaluate_rejection_accuracy():
    """Verify A6 metrics: true rejection rate and false rejection rate."""
    # 10 frames:
    # 5 truncated (gt=True): 4 rejected (accepted=False), 1 accepted (accepted=True)
    # -> True Rejection Rate = 4/5 = 80% (0.80)
    # 5 clean (gt=False): 5 accepted (accepted=True), 0 rejected
    # -> False Rejection Rate = 0/5 = 0.0% (0.00)
    results = [
        {"accepted": False},
        {"accepted": False},
        {"accepted": False},
        {"accepted": False},
        {"accepted": True},
        {"accepted": True},
        {"accepted": True},
        {"accepted": True},
        {"accepted": True},
        {"accepted": True},
    ]
    gt_truncated = [True, True, True, True, True, False, False, False, False, False]

    acc = qg.evaluate_rejection_accuracy(results, gt_truncated)
    assert pytest.approx(acc["true_rejection_rate"], abs=1e-3) == 0.80
    assert pytest.approx(acc["false_rejection_rate"], abs=1e-3) == 0.00
    assert acc["confusion_matrix"]["true_rejections"] == 4
    assert acc["confusion_matrix"]["false_acceptances"] == 1
    assert acc["confusion_matrix"]["false_rejections"] == 0
    assert acc["confusion_matrix"]["true_acceptances"] == 5


def test_filter_blurry_and_static_helpers():
    """Verify filter_blurry_frames, filter_static_pairs, and quality_gate_sequence."""
    sharp_img = np.zeros((100, 100), dtype=np.uint8)
    sharp_img[::5, :] = 255
    blur_img = np.ones((100, 100), dtype=np.uint8) * 100

    frames = [
        {"image": sharp_img, "camera_pose": np.eye(4), "corners_2d": np.array([[50, 50]])},
        {"image": blur_img, "camera_pose": np.eye(4), "corners_2d": np.array([[50, 50]])},
    ]

    kept, idxs = qg.filter_blurry_frames(frames, threshold=50.0)
    assert len(kept) == 1
    assert idxs == [0]

    # Static pairs
    pose_a = np.eye(4)
    pose_b = np.eye(4)
    pose_b[0, 3] = 0.10
    frame_pair = [
        {"camera_pose": pose_a},
        {"camera_pose": pose_b},
    ]
    valid_pairs = qg.filter_static_pairs([(0, 1), (0, 0)], frame_pair, min_baseline_m=0.05)
    assert valid_pairs == [(0, 1)]

    # Quality gate sequence
    passed_frames, report = qg.quality_gate_sequence(frames)
    assert report.total_frames == 2
    assert report.passed_frames == 1
    assert report.rejected_blurry == 1
