"""
tests/test_segmentation.py
==========================
Unit and smoke tests for src/segmentation.py.
"""

from __future__ import annotations

import os
import sys
import numpy as np
import pytest
import cv2

# Ensure project root is in sys.path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.segmentation import (
    detect_edges,
    find_box_contours,
    find_vanishing_points,
    localize_corners_classical,
    localize_corners_sam,
    select_best_box_corners,
    refine_corners,
)


def test_detect_edges_smoke():
    """Create synthetic gradient image, call detect_edges, check output is binary."""
    gradient = np.tile(np.linspace(0, 255, 200, dtype=np.uint8), (200, 1))

    # Test Canny
    edges_canny = detect_edges(gradient, method="canny", low_thresh=50, high_thresh=150)
    assert edges_canny.shape == gradient.shape
    assert edges_canny.dtype == np.uint8
    unique_vals = set(np.unique(edges_canny))
    assert unique_vals.issubset({0, 255}), f"Canny edges not binary: {unique_vals}"

    # Test Sobel
    edges_sobel = detect_edges(gradient, method="sobel", low_thresh=50, high_thresh=150)
    assert edges_sobel.shape == gradient.shape
    assert edges_sobel.dtype == np.uint8
    unique_vals_sobel = set(np.unique(edges_sobel))
    assert unique_vals_sobel.issubset({0, 255}), f"Sobel edges not binary: {unique_vals_sobel}"


def test_detect_edges_invalid():
    """Check detect_edges error handling for invalid input or method."""
    with pytest.raises(ValueError):
        detect_edges(None)
    with pytest.raises(ValueError):
        detect_edges(np.zeros((10, 10), dtype=np.uint8), method="invalid_method")


def test_find_box_contours_smoke():
    """Create image with drawn rectangle, verify contour found."""
    img = np.zeros((300, 300), dtype=np.uint8)
    cv2.rectangle(img, (50, 50), (200, 200), 255, -1)

    edges = cv2.Canny(img, 50, 150)
    contours = find_box_contours(edges, min_area=1000.0)
    assert len(contours) > 0, "No box contours found for drawn rectangle"

    best_cnt = contours[0]
    assert 4 <= len(best_cnt) <= 8, f"Expected 4-8 vertices, got {len(best_cnt)}"
    area = cv2.contourArea(best_cnt)
    assert area > 1000.0, f"Expected area > 1000, got {area}"


def test_vanishing_points_smoke():
    """Create lines converging to a point, check VP is near that point."""
    target_vp = np.array([200.0, 150.0])

    lines = np.array([
        [0.0, 0.0, target_vp[0], target_vp[1]],
        [400.0, 0.0, target_vp[0], target_vp[1]],
        [0.0, 300.0, target_vp[0], target_vp[1]],
    ])

    vps = find_vanishing_points(lines)
    assert len(vps) > 0, "No vanishing points detected"

    min_dist = min(np.linalg.norm(vp - target_vp) for vp in vps)
    assert min_dist < 5.0, f"Expected VP near {target_vp}, closest found was dist={min_dist}"


def test_vanishing_points_edge_cases():
    """Test find_vanishing_points with empty, single, and parallel lines."""
    assert find_vanishing_points(None) == []
    assert find_vanishing_points(np.zeros((0, 4))) == []
    assert find_vanishing_points(np.array([[0, 0, 10, 10]])) == []

    # Parallel lines (never intersect in standard affine coordinates)
    parallel_lines = np.array([
        [0.0, 0.0, 100.0, 0.0],
        [0.0, 50.0, 100.0, 50.0],
    ])
    vps = find_vanishing_points(parallel_lines)
    assert isinstance(vps, list)


def test_localize_corners_classical_smoke():
    """Use a synthetic box image (draw a parallelogram on black background), check corners_2d is returned."""
    img = np.zeros((480, 640, 3), dtype=np.uint8)

    poly = np.array([
        [150, 100],
        [450, 120],
        [400, 380],
        [100, 360],
    ], dtype=np.int32)
    cv2.fillPoly(img, [poly], (255, 255, 255))

    result = localize_corners_classical(img)
    assert isinstance(result, dict)
    assert "corners_2d" in result
    assert "confidence" in result
    assert "vanishing_points" in result
    assert "contours" in result

    corners = result["corners_2d"]
    assert len(corners) >= 4, f"Expected at least 4 corners, got {len(corners)}"
    assert result["confidence"] > 0.5, f"Expected high confidence, got {result['confidence']}"


def test_localize_corners_classical_grayscale_and_blank():
    """Test localize_corners_classical on grayscale and completely blank images."""
    blank = np.zeros((200, 200), dtype=np.uint8)
    res_blank = localize_corners_classical(blank)
    assert isinstance(res_blank, dict)
    assert res_blank["confidence"] <= 0.5

    # Grayscale with box
    gray = np.zeros((300, 300), dtype=np.uint8)
    cv2.rectangle(gray, (60, 60), (220, 220), 255, -1)
    res_gray = localize_corners_classical(gray)
    assert len(res_gray["corners_2d"]) >= 4


def test_localize_corners_sam_fallback():
    """Call with model_path=None, verify it falls back gracefully."""
    img = np.zeros((200, 200, 3), dtype=np.uint8)
    cv2.rectangle(img, (40, 40), (160, 160), (255, 255, 255), -1)

    result = localize_corners_sam(img, model_path=None)
    assert isinstance(result, dict)
    assert "corners_2d" in result
    assert "confidence" in result
    assert "vanishing_points" in result
    assert "contours" in result


def test_select_best_box_corners_ordering():
    """Verify select_best_box_corners returns (4, 2) in TL, TR, BR, BL order."""
    image_shape = (480, 640)

    raw_corners = np.array([
        [450.0, 120.0],  # TR
        [100.0, 360.0],  # BL
        [150.0, 100.0],  # TL
        [400.0, 380.0],  # BR
    ])
    result = {"corners_2d": raw_corners}

    best = select_best_box_corners(result, image_shape)
    assert best.shape == (4, 2)

    tl, tr, br, bl = best
    assert tl[0] < tr[0] and tl[1] < bl[1], "Corner ordering violation: TL not top-left"
    assert tr[0] > bl[0] and tr[1] < br[1], "Corner ordering violation: TR not top-right"
    assert br[0] > bl[0] and br[1] > tr[1], "Corner ordering violation: BR not bottom-right"
    assert bl[0] < br[0] and bl[1] > tl[1], "Corner ordering violation: BL not bottom-left"


def test_select_best_box_corners_fallback():
    """Test select_best_box_corners when result has no corners."""
    image_shape = (480, 640)
    best = select_best_box_corners({}, image_shape)
    assert best.shape == (4, 2)
    # Check that corners are within image bounds
    assert np.all(best[:, 0] >= 0) and np.all(best[:, 0] <= 640)
    assert np.all(best[:, 1] >= 0) and np.all(best[:, 1] <= 480)


def test_refine_corners_smoke():
    """Verify refine_corners adjusts coordinates without crashing."""
    img = np.zeros((200, 200), dtype=np.uint8)
    cv2.rectangle(img, (50, 50), (150, 150), 255, -1)

    initial_corners = np.array([
        [50.2, 50.1],
        [149.8, 50.3],
        [149.7, 149.9],
        [50.1, 149.8],
    ], dtype=float)

    refined = refine_corners(img, initial_corners)
    assert refined.shape == initial_corners.shape
    assert not np.isnan(refined).any()


def test_segment_object_grabcut_positive_and_negative():
    """Verify GrabCut correctly segments a box and rejects uniform blank areas."""
    from src.edge_segmenter import segment_object_grabcut

    # Positive case: box in image
    img = np.full((480, 640, 3), 128, dtype=np.uint8)
    cv2.rectangle(img, (150, 100), (450, 350), (200, 160, 100), -1)
    mask, is_valid = segment_object_grabcut(img, 300, 220)
    assert is_valid is True
    assert mask.shape == (480, 640)
    assert np.count_nonzero(mask) > 1000

    # Negative case: completely uniform blank image
    blank = np.full((480, 640, 3), 128, dtype=np.uint8)
    mask_b, is_valid_b = segment_object_grabcut(blank, 320, 240)
    assert is_valid_b is False


def test_extract_boundary_and_vertices():
    """Verify 6-8 hull vertices and dominant edges extraction."""
    from src.edge_segmenter import extract_boundary_and_vertices

    # Create hexagonal projected box mask
    mask = np.zeros((480, 640), dtype=np.uint8)
    pts_hex = np.array([
        [250, 100],
        [400, 140],
        [450, 260],
        [380, 370],
        [220, 330],
        [180, 200],
    ], dtype=np.int32)
    cv2.fillPoly(mask, [pts_hex], 255)

    img = np.full((480, 640, 3), 128, dtype=np.uint8)
    cv2.fillPoly(img, [pts_hex], (200, 180, 140))

    res = extract_boundary_and_vertices(mask, img=img, tap_pt=(300, 220))
    assert res["found"] is True
    assert len(res["vertices"]) in [4, 5, 6, 7, 8]
    assert len(res["c_front"]) == 4


def test_align_cuboid_pnp():
    """Verify solvePnP cuboid alignment projects 8 corners with zero reprojection error on planar front face."""
    from src.edge_segmenter import align_cuboid_pnp, DEFAULT_K

    c_front = np.array([
        [150.0, 100.0],
        [450.0, 100.0],
        [450.0, 350.0],
        [150.0, 350.0],
    ], dtype=np.float32)

    res = align_cuboid_pnp(c_front, K=DEFAULT_K)
    assert res["success"] is True
    assert res["pts_2d_8"].shape == (8, 2)
    assert res["distance_m"] > 0.0
    assert res["L_cm"] > 0.0
    assert res["reprojection_error"] < 1.0


def test_lock_object_at_tap_full():
    """Verify end-to-end locking pipeline on object and empty scene."""
    from src.edge_segmenter import lock_object_at_tap

    img = np.full((480, 640, 3), 128, dtype=np.uint8)
    cv2.rectangle(img, (150, 100), (450, 350), (200, 150, 100), -1)

    # Tap on box
    res = lock_object_at_tap(img, 300, 220)
    assert res["success"] is True
    assert res["pts_2d_8"].shape == (8, 2)
    assert res["L_cm"] > 0.0

    # Tap on blank image
    blank = np.full((480, 640, 3), 128, dtype=np.uint8)
    res_blank = lock_object_at_tap(blank, 320, 240)
    assert res_blank["success"] is False
    assert res_blank["reason"] == "NO_PACKAGE_DETECTED"

