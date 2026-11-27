"""
test_calibration.py
===================
Tests for src/calibration.py.
"""

from __future__ import annotations

import os
import sys
import numpy as np
import pytest
import cv2

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import src.calibration as calib


def test_calibration_module_imports():
    """Smoke test to ensure calibration module and functions exist."""
    assert hasattr(calib, "calibrate_from_chessboard")
    assert hasattr(calib, "undistort_image")
    assert hasattr(calib, "verify_objectron_intrinsics")
    assert hasattr(calib, "download_chessboard_images")
    assert hasattr(calib, "visualize_calibration")


def test_chessboard_pattern_fixture(chessboard_pattern):
    """Smoke test verifying chessboard fixture."""
    pattern, square_size = chessboard_pattern
    assert pattern == (9, 6)
    assert square_size == 25.0


def test_download_chessboard(tmp_path):
    """Downloads images, checks 14 files exist."""
    dest_dir = str(tmp_path / "chessboard")
    paths = calib.download_chessboard_images(dest_dir)
    assert len(paths) == 14
    for p in paths:
        assert os.path.isfile(p), f"File {p} does not exist"
        assert os.path.getsize(p) > 0, f"File {p} is empty"


def test_calibrate_rms_below_threshold():
    """Calibrate from downloaded images, assert RMS <= 0.6 px (A1 criterion)."""
    image_paths = calib.download_chessboard_images("data/chessboard")
    assert len(image_paths) == 14

    result = calib.calibrate_from_chessboard(
        image_paths,
        pattern_size=(9, 6),
        square_size_mm=25.0,
    )

    assert "K" in result
    assert "dist" in result
    assert "rms" in result
    assert "per_image_errors" in result

    assert result["K"].shape == (3, 3)
    assert result["dist"].shape == (5,)
    assert isinstance(result["rms"], float)
    assert len(result["per_image_errors"]) > 0

    # Acceptance criterion: RMS <= 0.6 px
    assert result["rms"] <= 0.6, f"Calibration RMS {result['rms']:.4f} exceeds 0.6 px threshold"


def test_undistort_shape_preserved():
    """Undistorted image must have the exact same shape as input image."""
    K = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]], dtype=float)
    dist = np.array([-0.1, 0.01, 0.0, 0.0, 0.0], dtype=float)

    # Test 3-channel colour image
    img_color = np.zeros((480, 640, 3), dtype=np.uint8)
    undist_color = calib.undistort_image(img_color, K, dist)
    assert undist_color.shape == img_color.shape

    # Test 1-channel grayscale image
    img_gray = np.zeros((480, 640), dtype=np.uint8)
    undist_gray = calib.undistort_image(img_gray, K, dist)
    assert undist_gray.shape == img_gray.shape


def test_verify_objectron_intrinsics_smoke(synthetic_objectron_frame):
    """Uses conftest synthetic_objectron_frame and checks returned dict keys."""
    frame = synthetic_objectron_frame
    annotation = frame["box_annotations"][0]

    result = calib.verify_objectron_intrinsics(frame, annotation)

    assert isinstance(result, dict)
    assert "reprojection_error_px" in result
    assert "projected_corners" in result
    assert isinstance(result["reprojection_error_px"], float)
    assert isinstance(result["projected_corners"], np.ndarray)
    assert result["projected_corners"].shape == (8, 2)


def test_visualize_calibration():
    """Verify visualize_calibration draws corners and preserves image shape."""
    image_paths = calib.download_chessboard_images("data/chessboard")
    img = cv2.imread(image_paths[0])
    assert img is not None

    K = np.array([[532.7, 0, 342.5], [0, 532.9, 233.9], [0, 0, 1]], dtype=float)
    dist = np.array([-0.29, 0.08, 0.001, -0.001, 0.0], dtype=float)

    annotated = calib.visualize_calibration(img, K, dist, pattern_size=(9, 6))
    assert annotated.shape == img.shape
    assert annotated.dtype == img.dtype
