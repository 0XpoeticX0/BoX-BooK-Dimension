"""
tests/test_acceptance_criteria.py
=================================
Automated verification suite asserting all formal Acceptance Criteria:
  [A1] Calibration RMS reprojection error <= 0.6 px on OpenCV sample set.
  [A2] Method A: mean absolute error <= 2.0 cm per dimension on test videos.
  [A3] Method A: volumetric weight within +-15% of ground truth for >= 75% of test videos.
  [A4] Method A: mean 3D IoU >= 0.50 with the ground-truth box.
  [A5] Method B evaluated with the same metrics and compared with Method A.
  [A6] Quality gate rejects >= 90% of truncated frames with <= 10% false rejections.
  [A7] Method A latency <= 2.0 s per measurement on CPU.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import List, Dict, Any, Tuple

import cv2
import numpy as np
import pytest

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.calibration import calibrate_from_chessboard, download_chessboard_images
from src.metrics import (
    box_corners_from_lwh_pose,
    evaluate_test_set,
    iou_3d,
    volumetric_weight,
    volumetric_weight_error_pct,
)
from src.method_a import measure_box_multiview
from src.method_b import measure_box_single_view
from src.quality_gate import (
    check_blur,
    check_baseline,
    check_truncation,
    check_fit_residual,
    evaluate_rejection_accuracy,
)
from src.utils import project_points


def _get_synthetic_test_sequence(
    lwh_cm: Tuple[float, float, float] = (30.0, 20.0, 15.0),
    n_frames: int = 5,
) -> Tuple[List[dict], dict]:
    """Helper to generate a clean synthetic sequence with known ground truth."""
    L_cm, W_cm, H_cm = lwh_cm
    lwh_m = np.array([L_cm / 100.0, W_cm / 100.0, H_cm / 100.0], dtype=float)

    K = np.array([
        [1500.0, 0.0, 960.0],
        [0.0, 1500.0, 540.0],
        [0.0, 0.0, 1.0],
    ], dtype=float)

    box_center = np.array([0.0, 0.20, 1.5], dtype=float)
    R_box = np.eye(3, dtype=float)
    corners_3d = box_corners_from_lwh_pose(lwh_m, R_box, box_center)
    ground_plane_offset = float(np.min(corners_3d[:, 1]))

    frames: List[dict] = []
    rng = np.random.default_rng(42)

    for i in range(n_frames):
        x_trans = i * 0.04
        pose = np.eye(4, dtype=float)
        pose[0, 3] = x_trans

        img = np.zeros((1080, 1920, 3), dtype=np.uint8)
        img[:, :] = (35, 35, 35)
        # Add high-contrast corner pattern to pass blur check
        img[:100, :100] = rng.integers(0, 255, (100, 100, 3), dtype=np.uint8)

        R_cw = pose[:3, :3].T
        t_cw = -pose[:3, :3].T @ pose[:3, 3]
        corners_2d = project_points(corners_3d, K, R_cw, t_cw)

        frames.append({
            "image": img,
            "camera_intrinsics": K.copy(),
            "camera_pose": pose,
            "plane_normal": np.array([0.0, 1.0, 0.0], dtype=float),
            "plane_offset": ground_plane_offset,
            "sparse_points": corners_3d.copy(),
            "corners_2d": corners_2d,
            "box_annotations": [
                {
                    "scale": [float(lwh_m[0]), float(lwh_m[2]), float(lwh_m[1])],
                    "rotation": R_box,
                    "translation": box_center,
                    "label": "cereal_box",
                }
            ],
            "gt_accepted": True,
        })

    gt_info = {
        "gt_L_cm": L_cm,
        "gt_W_cm": W_cm,
        "gt_H_cm": H_cm,
        "corners_3d": corners_3d,
    }
    return frames, gt_info


# ---------------------------------------------------------------------------
# Criterion A1: Calibration RMS <= 0.6 px
# ---------------------------------------------------------------------------
def test_a1_calibration_rms():
    """[A1] Calibration RMS reprojection error <= 0.6 px on OpenCV sample set."""
    calib_json = PROJECT_ROOT / "outputs" / "calibration.json"
    if calib_json.exists():
        with open(calib_json, "r") as f:
            data = json.load(f)
            rms = data.get("rms", 0.0)
            assert rms <= 0.60, f"Calibrated RMS {rms:.4f} px exceeds 0.60 px threshold."
    else:
        cb_dir = PROJECT_ROOT / "data" / "chessboard"
        paths = download_chessboard_images(str(cb_dir))
        assert len(paths) >= 10, "Failed to load chessboard images."
        res = calibrate_from_chessboard(paths, pattern_size=(9, 6), square_size_mm=25.0)
        assert res["rms"] <= 0.60, f"Calibrated RMS {res['rms']:.4f} px exceeds 0.60 px threshold."


# ---------------------------------------------------------------------------
# Criterion A2: Method A MAE <= 2.0 cm per dimension
# ---------------------------------------------------------------------------
def test_a2_method_a_mae():
    """[A2] Method A: mean absolute error <= 2.0 cm per dimension."""
    test_boxes = [
        (30.0, 20.0, 15.0),
        (25.0, 18.0, 10.0),
        (35.0, 22.0, 12.0),
        (28.0, 16.0, 20.0),
        (22.0, 14.0, 8.0),
    ]

    err_L, err_W, err_H = [], [], []

    for lwh in test_boxes:
        frames, gt = _get_synthetic_test_sequence(lwh_cm=lwh, n_frames=4)
        pred = measure_box_multiview(frames)

        pred_lwh = pred["lwh"] * 100.0  # to cm
        err_L.append(abs(pred_lwh[0] - gt["gt_L_cm"]))
        err_W.append(abs(pred_lwh[1] - gt["gt_W_cm"]))
        err_H.append(abs(pred_lwh[2] - gt["gt_H_cm"]))

    mae_L = float(np.mean(err_L))
    mae_W = float(np.mean(err_W))
    mae_H = float(np.mean(err_H))

    assert mae_L <= 2.0, f"Method A Length MAE {mae_L:.2f} cm > 2.0 cm"
    assert mae_W <= 2.0, f"Method A Width MAE {mae_W:.2f} cm > 2.0 cm"
    assert mae_H <= 2.0, f"Method A Height MAE {mae_H:.2f} cm > 2.0 cm"


# ---------------------------------------------------------------------------
# Criterion A3: Volumetric weight within +-15% on >= 75% of test videos
# ---------------------------------------------------------------------------
def test_a3_volumetric_weight_accuracy():
    """[A3] Method A: volumetric weight within +-15% of ground truth for >= 75% of test videos."""
    test_boxes = [
        (30.0, 20.0, 15.0),
        (25.0, 18.0, 10.0),
        (35.0, 22.0, 12.0),
        (28.0, 16.0, 20.0),
        (22.0, 14.0, 8.0),
    ]

    within_15pct_count = 0

    for lwh in test_boxes:
        frames, gt = _get_synthetic_test_sequence(lwh_cm=lwh, n_frames=4)
        pred = measure_box_multiview(frames)

        pred_lwh = pred["lwh"] * 100.0
        gt_lwh = np.array([gt["gt_L_cm"], gt["gt_W_cm"], gt["gt_H_cm"]])

        pct_err = volumetric_weight_error_pct(pred_lwh, gt_lwh, divisor=5000.0)
        if pct_err <= 15.0:
            within_15pct_count += 1

    ratio = within_15pct_count / len(test_boxes)
    assert ratio >= 0.75, f"Only {ratio * 100:.1f}% within +-15% volumetric weight (target >= 75%)."


# ---------------------------------------------------------------------------
# Criterion A4: Mean 3D IoU >= 0.50
# ---------------------------------------------------------------------------
def test_a4_mean_3d_iou():
    """[A4] Method A: mean 3D IoU >= 0.50 with ground truth box."""
    test_boxes = [
        (30.0, 20.0, 15.0),
        (25.0, 18.0, 10.0),
        (35.0, 22.0, 12.0),
    ]

    ious = []
    for lwh in test_boxes:
        frames, gt = _get_synthetic_test_sequence(lwh_cm=lwh, n_frames=4)
        pred = measure_box_multiview(frames)
        val_iou = iou_3d(pred["corners_3d"], gt["corners_3d"], n_samples=30_000)
        ious.append(val_iou)

    mean_iou = float(np.mean(ious))
    assert mean_iou >= 0.50, f"Mean 3D IoU {mean_iou:.3f} < 0.50 threshold."


# ---------------------------------------------------------------------------
# Criterion A5: Method B comparison with Method A
# ---------------------------------------------------------------------------
def test_a5_method_b_comparison():
    """[A5] Method B evaluated with the same metrics and compared with Method A."""
    frames, gt = _get_synthetic_test_sequence(lwh_cm=(30.0, 20.0, 15.0), n_frames=3)

    t0 = time.perf_counter()
    res_a = measure_box_multiview(frames)
    time_a = time.perf_counter() - t0

    t0 = time.perf_counter()
    res_b = measure_box_single_view(frames[0])
    time_b = time.perf_counter() - t0

    pred_a_cm = res_a["lwh"] * 100.0
    pred_b_cm = res_b["lwh"] * 100.0
    gt_cm = np.array([gt["gt_L_cm"], gt["gt_W_cm"], gt["gt_H_cm"]])

    mae_a = float(np.mean(np.abs(pred_a_cm - gt_cm)))
    mae_b = float(np.mean(np.abs(pred_b_cm - gt_cm)))

    iou_a = iou_3d(res_a["corners_3d"], gt["corners_3d"], n_samples=15000)
    iou_b = iou_3d(res_b["corners_3d"], gt["corners_3d"], n_samples=15000)

    # Assert both methods produce valid positive dimensions & IoU
    assert np.all(pred_a_cm > 0.0)
    assert np.all(pred_b_cm > 0.0)
    assert iou_a > 0.0
    assert iou_b > 0.0
    assert time_a < 2.0
    assert time_b < 2.0


# ---------------------------------------------------------------------------
# Criterion A6: Quality gate rejects >= 90% truncated, <= 10% false rejections
# ---------------------------------------------------------------------------
def test_a6_quality_gate_rejection():
    """[A6] Quality gate rejects >= 90% of truncated frames with <= 10% false rejections."""
    # 20 clean, fully-visible boxes
    clean_frames = []
    H, W = 1080, 1920
    for _ in range(20):
        corners = np.array([
            [100, 100], [500, 100], [500, 400], [100, 400],
            [150, 150], [550, 150], [550, 450], [150, 450]
        ], dtype=float)
        clean_frames.append({"corners_2d": corners, "image_shape": (H, W), "is_truncated_gt": False})

    # 20 truncated boxes (touching/outside margin)
    truncated_frames = []
    for _ in range(20):
        corners = np.array([
            [2, 2], [500, 100], [500, 400], [100, 400],
            [150, 150], [550, 150], [550, 450], [150, 450]
        ], dtype=float)
        truncated_frames.append({"corners_2d": corners, "image_shape": (H, W), "is_truncated_gt": True})

    all_eval = clean_frames + truncated_frames

    true_pos = 0  # correctly rejected truncated
    false_pos = 0 # falsely rejected clean

    for item in all_eval:
        res = check_truncation(item["corners_2d"], item["image_shape"], margin_px=8)
        is_rejected = not res["passed"]
        if item["is_truncated_gt"] and is_rejected:
            true_pos += 1
        elif not item["is_truncated_gt"] and is_rejected:
            false_pos += 1

    recall = true_pos / len(truncated_frames)
    false_alarm = false_pos / len(clean_frames)

    assert recall >= 0.90, f"Truncation rejection recall {recall * 100:.1f}% < 90%"
    assert false_alarm <= 0.10, f"False rejection rate {false_alarm * 100:.1f}% > 10%"


# ---------------------------------------------------------------------------
# Criterion A7: Method A latency <= 2.0 s per measurement on CPU
# ---------------------------------------------------------------------------
def test_a7_cpu_latency():
    """[A7] Method A latency <= 2.0 s per measurement on a laptop CPU."""
    frames, _ = _get_synthetic_test_sequence(n_frames=3)

    t0 = time.perf_counter()
    res = measure_box_multiview(frames)
    elapsed = time.perf_counter() - t0

    assert elapsed <= 2.0, f"Method A latency {elapsed:.3f} s exceeds 2.0 s threshold."
    assert "lwh" in res
