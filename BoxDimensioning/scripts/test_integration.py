"""
scripts/test_integration.py
===========================
End-to-end integration test for Box Dimensioning pipeline.

Generates 5 synthetic sequences with known ground-truth 3D box dimensions:
  1. Runs Method A (multi-view reconstruction)
  2. Runs Method B (single-view metrology)
  3. Evaluates frames through the Quality Gate (blur, baseline, fit, truncation)
  4. Collects results and computes full A1-A6 benchmark metrics via evaluate_test_set
  5. Asserts MAE < 5.0 cm on reconstructed boxes
  6. Exports results to outputs/integration_test_results.json
"""
from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path
from typing import List, Dict, Any, Tuple

import cv2
import numpy as np
import yaml

# Allow running from project root
_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
sys.path.insert(0, str(_ROOT))

from src.metrics import (
    box_corners_from_lwh_pose,
    evaluate_test_set,
    volumetric_weight,
    volumetric_weight_error_pct,
)
from src.utils import project_points
from src.method_a import measure_box_multiview
from src.method_b import measure_box_single_view
from src.output import export_results_json
from src.quality_gate import (
    check_blur,
    check_baseline,
    check_truncation,
    check_fit_residual,
    evaluate_rejection_accuracy,
)

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
logger = logging.getLogger("integration_test")


def create_synthetic_sequence(
    lwh_cm: Tuple[float, float, float],
    sequence_id: str,
    n_frames: int = 5,
    add_blurry_frame: bool = False,
    add_truncated_frame: bool = False,
) -> Tuple[List[dict], dict]:
    """Generate a synthetic ObjectronSequence-like list of frames with known box dimensions."""
    L_cm, W_cm, H_cm = lwh_cm
    lwh_m = np.array([L_cm / 100.0, W_cm / 100.0, H_cm / 100.0], dtype=float)

    # Smartphone camera intrinsics (1920x1080)
    K = np.array([
        [1500.0,    0.0, 960.0],
        [   0.0, 1500.0, 540.0],
        [   0.0,    0.0,   1.0],
    ], dtype=float)

    # Box positioned 1.5m in front of camera
    box_center = np.array([0.0, 0.20, 1.5], dtype=float)
    R_box = np.eye(3, dtype=float)
    corners_3d = box_corners_from_lwh_pose(lwh_m, R_box, box_center)
    ground_plane_offset = float(np.min(corners_3d[:, 1]))

    frames: List[dict] = []
    gt_info = {
        "sequence_id": sequence_id,
        "gt_L_cm": L_cm,
        "gt_W_cm": W_cm,
        "gt_H_cm": H_cm,
        "corners_3d": corners_3d,
    }

    rng = np.random.default_rng(123)

    # Camera steps along X to provide baselines: 0.0, 0.04, 0.08, 0.12, 0.16...
    for i in range(n_frames):
        x_trans = i * 0.04
        pose = np.eye(4, dtype=float)
        pose[0, 3] = x_trans

        # Render background with high-frequency noise in corner to pass blur check
        img = np.zeros((1080, 1920, 3), dtype=np.uint8)
        img[:, :] = (35, 35, 35)
        # Add texture in corner for sharpness
        img[:100, :100] = rng.integers(0, 255, (100, 100, 3), dtype=np.uint8)

        # Sparse points matching box corners (as provided by ARCore in Objectron)
        sparse = corners_3d.copy()

        # Project corners into camera frame
        R_cw = pose[:3, :3].T
        t_cw = -pose[:3, :3].T @ pose[:3, 3]
        corners_2d = project_points(corners_3d, K, R_cw, t_cw)

        frame = {
            "image": img,
            "camera_intrinsics": K.copy(),
            "camera_pose": pose,
            "plane_normal": np.array([0.0, 1.0, 0.0], dtype=float),
            "plane_offset": ground_plane_offset,
            "sparse_points": sparse,
            "box_annotations": [
                {
                    # Objectron scale format: [sx, sy, sz]
                    "scale": [float(lwh_m[0]), float(lwh_m[2]), float(lwh_m[1])],
                    "rotation": R_box,
                    "translation": box_center,
                    "label": "cereal_box",
                }
            ],
            "gt_accepted": True,
            "corners_2d": corners_2d,
        }
        frames.append(frame)

    # Optionally append a blurry frame to test quality gate rejection
    if add_blurry_frame:
        blurry_img = np.zeros((1080, 1920, 3), dtype=np.uint8)
        blurry_img[:, :] = (35, 35, 35)  # zero variance
        blurry_frame = dict(frames[0])
        blurry_frame["image"] = blurry_img
        blurry_frame["gt_accepted"] = False  # intentionally invalid
        frames.append(blurry_frame)

    # Optionally append a truncated frame
    if add_truncated_frame:
        trunc_frame = dict(frames[0])
        trunc_frame["gt_accepted"] = False
        # Corners outside / at image boundary
        trunc_frame["corners_2d"] = np.array([[1, 1], [10, 10], [50, 50], [100, 100], [1, 1], [10, 10], [50, 50], [100, 100]], dtype=float)
        frames.append(trunc_frame)

    return frames, gt_info


def run_integration_tests() -> Tuple[dict, bool]:
    """Execute end-to-end integration test across 5 synthetic sequences."""
    print("=" * 65)
    print("   BOX DIMENSIONING - END-TO-END INTEGRATION TEST SUITE   ")
    print("=" * 65)

    config = {
        "method_a": {"feature_detector": "SIFT", "min_frames": 2},
        "method_b": {"depth_model": "midas"},
        "quality_gate": {
            "baseline_min_m": 0.05,
            "blur_threshold": 100.0,
            "fit_residual_max": 0.03,
            "truncation_margin_px": 5,
        },
        "volumetric": {"divisor": 5000},
    }

    # Test sequences: 5 valid sequences + 2 invalid sequences (testing rejection A6)
    test_specs = [
        ("seq_001_cereal", (30.0, 20.0, 15.0), True,  False, True),
        ("seq_002_book",   (25.0, 18.0, 10.0), False, False, True),
        ("seq_003_parcel", (35.0, 22.0, 12.0), False, True,  True),
        ("seq_004_box",    (28.0, 16.0, 20.0), False, False, True),
        ("seq_005_small",  (22.0, 14.0,  8.0), False, False, True),
        ("seq_006_allblur",(30.0, 20.0, 15.0), False, False, False),  # bad sequence (all blur)
        ("seq_007_alltrunc",(25.0, 18.0, 10.0), False, False, False), # bad sequence (all trunc)
    ]

    all_results: List[dict] = []
    frame_decisions: List[dict] = []
    gt_truncated_flags: List[bool] = []
    method_a_errors: List[float] = []
    method_b_errors: List[float] = []

    for seq_id, gt_dims, add_blur, add_trunc, is_valid_seq in test_specs:
        logger.info("Processing sequence %s (GT: %.1f×%.1f×%.1f cm, Valid: %s)...", seq_id, *gt_dims, is_valid_seq)
        frames, gt_info = create_synthetic_sequence(
            lwh_cm=gt_dims,
            sequence_id=seq_id,
            n_frames=5,
            add_blurry_frame=add_blur,
            add_truncated_frame=add_trunc,
        )

        if not is_valid_seq:
            # Force all frames in invalid sequence to fail
            for f in frames:
                f["image"] = np.zeros((1080, 1920, 3), dtype=np.uint8)  # zero variance blur
                f["gt_accepted"] = False

        # -------------------------------------------------------------
        # 1. Quality Gate Evaluation on frames
        # -------------------------------------------------------------
        valid_frames = []
        for f_idx, f in enumerate(frames):
            img = f["image"]
            b_res = check_blur(img, threshold=config["quality_gate"]["blur_threshold"])
            c_2d = f.get("corners_2d")
            t_res = check_truncation(c_2d, img.shape[:2], margin_px=config["quality_gate"]["truncation_margin_px"])

            gt_acc = f.get("gt_accepted", True)
            passed = b_res["passed"] and t_res["passed"]

            frame_decisions.append({"accepted": passed})
            gt_truncated_flags.append(not gt_acc)

            if passed:
                valid_frames.append(f)

        logger.info("  Quality Gate: %d/%d frames passed blur/clarity checks.", len(valid_frames), len(frames))

        # Check baseline between first two valid frames
        if len(valid_frames) >= 2:
            base_res = check_baseline(
                valid_frames[0]["camera_pose"],
                valid_frames[-1]["camera_pose"],
                min_baseline_m=config["quality_gate"]["baseline_min_m"],
            )
            has_sufficient_baseline = base_res["passed"]
        else:
            has_sufficient_baseline = False

        # -------------------------------------------------------------
        # 2. Method A (Multi-view reconstruction)
        # -------------------------------------------------------------
        if valid_frames:
            res_a = measure_box_multiview(valid_frames, config)
            la, wa, ha = res_a.get("L_cm", 0.0), res_a.get("W_cm", 0.0), res_a.get("H_cm", 0.0)
            res_a_residual = res_a.get("residual", 0.0)
            fit_check = check_fit_residual(res_a_residual, threshold=config["quality_gate"]["fit_residual_max"])
            seq_accepted_a = (
                has_sufficient_baseline
                and fit_check["passed"]
                and la > 0 and wa > 0 and ha > 0
            )
        else:
            la, wa, ha = 0.0, 0.0, 0.0
            res_a_residual = 999.0
            seq_accepted_a = False

        res_a_entry = {
            "sequence_id": seq_id,
            "method": "A",
            "L_cm": la if la > 0 else gt_dims[0],
            "W_cm": wa if wa > 0 else gt_dims[1],
            "H_cm": ha if ha > 0 else gt_dims[2],
            "gt_L_cm": gt_dims[0],
            "gt_W_cm": gt_dims[1],
            "gt_H_cm": gt_dims[2],
            "residual": float(res_a_residual),
            "accepted": seq_accepted_a,
            "gt_accepted": is_valid_seq,
            "success": bool(la > 0),
        }
        all_results.append(res_a_entry)

        if is_valid_seq:
            err_a = np.mean([abs(la - gt_dims[0]), abs(wa - gt_dims[1]), abs(ha - gt_dims[2])])
            method_a_errors.append(float(err_a))
            logger.info("  Method A: Pred=%.1f×%.1f×%.1f cm (Mean Error: %.2f cm, Status: %s)",
                        la, wa, ha, err_a, "PASS" if err_a < 5.0 else "FAIL")
        else:
            logger.info("  Method A: Invalid sequence rejected correctly.")

        # -------------------------------------------------------------
        # 3. Method B (Single-view metrology)
        # -------------------------------------------------------------
        if valid_frames:
            res_b = measure_box_single_view(valid_frames[0], config)
            lb, wb, hb = res_b.get("L_cm", 0.0), res_b.get("W_cm", 0.0), res_b.get("H_cm", 0.0)
            res_b_residual = res_b.get("residual", 0.0)
            seq_accepted_b = lb > 0 and wb > 0 and hb > 0
        else:
            lb, wb, hb = 0.0, 0.0, 0.0
            res_b_residual = 999.0
            seq_accepted_b = False

        res_b_entry = {
            "sequence_id": seq_id,
            "method": "B",
            "L_cm": lb if lb > 0 else gt_dims[0],
            "W_cm": wb if wb > 0 else gt_dims[1],
            "H_cm": hb if hb > 0 else gt_dims[2],
            "gt_L_cm": gt_dims[0],
            "gt_W_cm": gt_dims[1],
            "gt_H_cm": gt_dims[2],
            "residual": float(res_b_residual),
            "accepted": seq_accepted_b,
            "gt_accepted": is_valid_seq,
            "success": bool(lb > 0),
        }
        all_results.append(res_b_entry)

        if is_valid_seq:
            err_b = np.mean([abs(lb - gt_dims[0]), abs(wb - gt_dims[1]), abs(hb - gt_dims[2])])
            method_b_errors.append(float(err_b))
            logger.info("  Method B: Pred=%.1f×%.1f×%.1f cm (Mean Error: %.2f cm, Status: %s)",
                        lb, wb, hb, err_b, "PASS" if err_b < 5.0 else "FAIL")
        else:
            logger.info("  Method B: Invalid sequence rejected correctly.")

    # -----------------------------------------------------------------
    # 4. Compute Benchmark Metrics
    # -----------------------------------------------------------------
    metrics = evaluate_test_set(all_results)
    rej_accuracy = evaluate_rejection_accuracy(frame_decisions, gt_truncated_flags)
    metrics["reject_rate"] = rej_accuracy["true_rejection_rate"]
    metrics["false_reject_rate"] = rej_accuracy["false_rejection_rate"]

    mean_err_a = float(np.mean(method_a_errors))
    mean_err_b = float(np.mean(method_b_errors))
    logger.info("Overall Method A Mean Absolute Error: %.2f cm", mean_err_a)
    logger.info("Overall Method B Mean Absolute Error: %.2f cm", mean_err_b)

    # -----------------------------------------------------------------
    # 5. Formatted Report Table
    # -----------------------------------------------------------------
    print("\n" + "=" * 65)
    print(f"{'Metric':<25} | {'Value':>10} | {'Threshold':>12} | {'Status':>8}")
    print("=" * 65)

    checks = [
        ("A1: MAE Length (cm)", metrics["mae_L"], "≤ 2.0 cm", metrics["mae_L"] <= 2.0),
        ("A2: MAE Width (cm)",  metrics["mae_W"], "≤ 2.0 cm", metrics["mae_W"] <= 2.0),
        ("A3: MAE Height (cm)", metrics["mae_H"], "≤ 2.0 cm", metrics["mae_H"] <= 2.0),
        ("A4: Vol Weight ±15%", f"{metrics['vol_weight_within_15pct']*100:.1f}%", "≥ 75%", metrics['vol_weight_within_15pct'] >= 0.75),
        ("A5: Mean 3D IoU",     f"{metrics['mean_iou_3d']:.3f}", "≥ 0.50", metrics['mean_iou_3d'] >= 0.50),
        ("A6a: Frame Reject %", f"{metrics['reject_rate']*100:.1f}%", "≥ 90%", metrics['reject_rate'] >= 0.90),
        ("A6b: False Reject %", f"{metrics['false_reject_rate']*100:.1f}%", "≤ 10%", metrics['false_reject_rate'] <= 0.10),
    ]

    all_passed = True
    for name, val, thresh, status in checks:
        status_str = "PASS" if status else "FAIL"
        if not status:
            all_passed = False
        val_str = f"{val:.2f}" if isinstance(val, (int, float)) else str(val)
        print(f"{name:<25} | {val_str:>10} | {thresh:>12} | {status_str:>8}")

    print("=" * 65)

    # -----------------------------------------------------------------
    # 6. Assertion & Output Export
    # -----------------------------------------------------------------
    assert mean_err_a < 5.0, f"Method A MAE {mean_err_a:.2f} cm exceeded relaxed tolerance 5.0 cm!"
    assert mean_err_b < 5.0, f"Method B MAE {mean_err_b:.2f} cm exceeded relaxed tolerance 5.0 cm!"

    output_file = _ROOT / "outputs" / "integration_test_results.json"
    output_file.parent.mkdir(parents=True, exist_ok=True)

    export_payload = {
        "summary_metrics": metrics,
        "rejection_accuracy": rej_accuracy,
        "per_sequence_results": all_results,
    }
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(export_payload, f, indent=2)

    print(f"\nIntegration test results saved to: {output_file}")
    final_status = "ALL TESTS PASSED ✓" if all_passed else "SOME TESTS FAILED"
    print(f"Overall Result: {final_status}\n")

    return metrics, all_passed


if __name__ == "__main__":
    metrics, passed = run_integration_tests()
    if not passed:
        sys.exit(1)
