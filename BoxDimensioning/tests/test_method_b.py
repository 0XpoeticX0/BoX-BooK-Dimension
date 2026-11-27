"""
test_method_b.py
================
Unit tests for Method B: Single-view metrology and monocular depth pipeline.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.method_b import (
    compute_homography_to_ground,
    extract_ground_plane,
    fit_box_from_depth,
    fit_box_from_depth_cloud,
    homography_from_plane,
    measure_box_single_view,
    measure_box_singleview,
    midas_depth_estimation,
    run_midas_depth,
    scale_depth_map,
    scale_depth_with_ar_points,
    single_view_metrology,
)


def test_homography_from_plane_identity(synthetic_camera_K: np.ndarray) -> None:
    """Check H with known plane and identity camera returns identity mapping."""
    n = np.array([0.0, 0.0, 1.0])
    d = 1.0
    R = np.eye(3)
    t = np.zeros(3)

    H = homography_from_plane(n, d, synthetic_camera_K, R, t)

    assert isinstance(H, np.ndarray)
    assert H.shape == (3, 3)
    assert np.allclose(H, np.eye(3), atol=1e-5)

    # Test mapping of a pixel coordinate
    px = np.array([960.0, 540.0, 1.0])
    mapped_px = H @ px
    mapped_px /= mapped_px[2]
    assert np.allclose(mapped_px, px, atol=1e-5)

    # Also test alias
    H_alias = compute_homography_to_ground(synthetic_camera_K, R, t, n, d)
    assert np.allclose(H_alias, np.eye(3), atol=1e-5)


def test_extract_ground_plane(synthetic_objectron_frame: dict) -> None:
    """Check extracting ground plane normal and offset."""
    n, d = extract_ground_plane(synthetic_objectron_frame)
    assert isinstance(n, np.ndarray)
    assert n.shape == (3,)
    assert np.isclose(np.linalg.norm(n), 1.0)
    assert isinstance(d, float)


def test_single_view_metrology_smoke(synthetic_objectron_frame: dict) -> None:
    """Synthetic frame with known plane; verify dimensions in ballpark."""
    res = single_view_metrology(synthetic_objectron_frame)

    assert isinstance(res, dict)
    assert "L_cm" in res
    assert "W_cm" in res
    assert "H_cm" in res
    assert "volumetric_weight_kg" in res
    assert "method" in res
    assert "corners_3d" in res
    assert "quality_flags" in res

    assert res["method"] == "B"
    assert res["corners_3d"].shape == (8, 3)

    # Synthetic box has dimensions: 30cm x 20cm x 15cm (vol wt = 1.8 kg)
    # Check dimensions in ballpark (tolerance ±5cm)
    assert 25.0 <= res["L_cm"] <= 35.0
    assert 15.0 <= res["W_cm"] <= 25.0
    assert 10.0 <= res["H_cm"] <= 20.0
    assert 1.4 <= res["volumetric_weight_kg"] <= 2.2
    assert res["quality_flags"]["metrology_ok"] is True


def test_midas_depth_smoke() -> None:
    """Test MiDaS depth inference on synthetic 480x640 image (skip if torch unavailable)."""
    try:
        import torch  # noqa: F401
    except ImportError:
        pytest.skip("PyTorch not installed; skipping MiDaS test.")

    img = np.full((480, 640, 3), 128, dtype=np.uint8)
    # Add simple gradient pattern
    for r in range(480):
        img[r, :, 0] = np.uint8(r * 255 / 480)

    depth = midas_depth_estimation(img, model_type="MiDaS_small")

    assert isinstance(depth, np.ndarray)
    assert depth.shape == (480, 640)
    assert depth.dtype == np.float32
    assert not np.isnan(depth).any()
    assert depth.min() >= 0.0
    assert depth.max() <= 1.0

    # Test alias
    depth_alias = run_midas_depth(img, model_type="MiDaS_small")
    assert depth_alias.shape == (480, 640)


def test_scale_depth_with_ar_points(synthetic_camera_K: np.ndarray) -> None:
    """Synthetic depth map + 10 known AR points; verify scale ~ 1.0."""
    H, W = 480, 640
    # True metric depth = 2.0 metres everywhere
    depth_map = np.full((H, W), 2.0, dtype=np.float32)

    # 10 3D points at depth Z = 2.0 inside camera view
    pts_3d = np.array([
        [ 0.1,  0.1, 2.0],
        [-0.1,  0.1, 2.0],
        [ 0.2, -0.1, 2.0],
        [-0.2, -0.1, 2.0],
        [ 0.0,  0.0, 2.0],
        [ 0.15,  0.05, 2.0],
        [-0.15, -0.05, 2.0],
        [ 0.05,  0.15, 2.0],
        [-0.05, -0.15, 2.0],
        [ 0.0,   0.2,  2.0],
    ], dtype=float)

    pose = np.eye(4, dtype=float)
    scaled_depth, scale_factor = scale_depth_with_ar_points(
        depth_map, pts_3d, synthetic_camera_K, pose
    )

    assert abs(scale_factor - 1.0) < 0.05
    assert np.allclose(scaled_depth, 2.0, atol=0.1)

    # Test scale_depth_map alias
    scaled_alias = scale_depth_map(depth_map, pts_3d, synthetic_camera_K, pose)
    assert np.allclose(scaled_alias, 2.0, atol=0.1)


def test_fit_box_from_depth(synthetic_camera_K: np.ndarray) -> None:
    """Test fitting 3D box from metric depth map and 2D bounding box."""
    H, W = 480, 640
    depth_scaled = np.full((H, W), 1.5, dtype=np.float32)
    image = np.zeros((H, W, 3), dtype=np.uint8)

    corners_2d = np.array([
        [220, 180],
        [420, 180],
        [420, 300],
        [220, 300],
    ], dtype=float)

    res = fit_box_from_depth(image, depth_scaled, corners_2d, synthetic_camera_K)

    assert isinstance(res, dict)
    assert "L_cm" in res
    assert "W_cm" in res
    assert "H_cm" in res
    assert "corners_3d" in res
    assert res["corners_3d"].shape == (8, 3)
    assert res["L_cm"] > 0
    assert res["W_cm"] > 0

    # Test fit_box_from_depth_cloud alias
    mask = np.zeros((H, W), dtype=np.uint8)
    mask[180:300, 220:420] = 255
    lwh, R, t, residual = fit_box_from_depth_cloud(depth_scaled, mask, synthetic_camera_K)
    assert len(lwh) == 3
    assert R.shape == (3, 3)
    assert len(t) == 3


def test_measure_box_singleview_smoke(synthetic_objectron_frame: dict) -> None:
    """Mock sequence; verify dict has correct keys and valid measurements."""
    mock_seq = [synthetic_objectron_frame]

    result = measure_box_singleview(mock_seq, frame_index=0)

    assert isinstance(result, dict)
    for key in ["L_cm", "W_cm", "H_cm", "volumetric_weight_kg", "method", "corners_3d"]:
        assert key in result, f"Missing key: {key}"

    assert result["method"] == "B"
    assert result["L_cm"] > 0.0
    assert result["W_cm"] > 0.0
    assert result["H_cm"] > 0.0
    assert result["volumetric_weight_kg"] > 0.0
    assert result["corners_3d"].shape == (8, 3)

    # Also test measure_box_single_view alias
    res_alias = measure_box_single_view(synthetic_objectron_frame)
    assert res_alias["method"] == "B"
    assert res_alias["L_cm"] > 0.0
