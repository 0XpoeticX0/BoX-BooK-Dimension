"""
test_output.py
==============
Tests for src/output.py.
Verifies wireframe projection and drawing, standard JSON formatting, file saving,
comparison image generation, CSV/JSON exports, and markdown summary rendering.
"""

from __future__ import annotations

import json
import os
import sys
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import src.output as out
from src.metrics import box_corners_from_lwh_pose


def test_output_cuboid_edges():
    """Verify that CUBOID_EDGES defines exactly 12 edges across 8 vertices."""
    assert len(out.CUBOID_EDGES) == 12
    all_vertices = set()
    for u, v in out.CUBOID_EDGES:
        all_vertices.add(u)
        all_vertices.add(v)
    assert all_vertices == set(range(8))


def test_draw_wireframe(synthetic_camera_K, synthetic_box):
    """Verify draw_wireframe renders 3D box projection with L, W, H labels."""
    # synthetic_camera_K has cx=960, cy=540 (1920x1080 resolution)
    img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    R = np.eye(3, dtype=float)
    t = np.array([0.0, 0.0, 0.0], dtype=float)

    # Place a synthetic box 1.5m in front of camera
    corners_3d = synthetic_box["corners"]
    annotated = out.draw_wireframe(img, corners_3d, synthetic_camera_K, R, t)

    assert annotated.shape == img.shape
    # Non-zero pixels should exist where wireframe and text were drawn
    assert np.count_nonzero(annotated) > 0


def test_draw_box_wireframe():
    """Verify draw_box_wireframe directly draws 2D corners."""
    img = np.zeros((200, 200, 3), dtype=np.uint8)
    corners_2d = np.array([
        [20, 20], [80, 20], [80, 80], [20, 80],
        [30, 30], [90, 30], [90, 90], [30, 90],
    ], dtype=float)

    annotated = out.draw_box_wireframe(img, corners_2d, dimensions_text="30x20x15cm")
    assert annotated.shape == img.shape
    assert np.count_nonzero(annotated) > 0


def test_create_result_json():
    """Verify create_result_json standard structure and validation."""
    measurement = {
        "L_cm": 30.0,
        "W_cm": 20.0,
        "H_cm": 10.0,
        "volumetric_weight_kg": 1.2,
        "method": "Method_A",
        "quality_flags": {"blur_passed": True},
    }

    result = out.create_result_json(measurement, sequence_name="cereal_box/seq_1", frame_index=42)
    assert result["sequence"] == "cereal_box/seq_1"
    assert result["frame_index"] == 42
    assert result["L_cm"] == 30.0
    assert result["W_cm"] == 20.0
    assert result["H_cm"] == 10.0
    assert result["volumetric_weight_kg"] == 1.2
    assert result["method"] == "Method_A"
    assert "timestamp" in result


def test_create_result_json_derives_from_lwh():
    """Verify that lwh in metres correctly converts to cm and calculates vol weight."""
    measurement = {
        "lwh": np.array([0.30, 0.20, 0.10]),  # 30 x 20 x 10 cm -> 1.2 kg
    }
    result = out.create_result_json(measurement, sequence_name="test_seq", frame_index=0)
    assert result["L_cm"] == 30.0
    assert result["W_cm"] == 20.0
    assert result["H_cm"] == 10.0
    assert pytest.approx(result["volumetric_weight_kg"], abs=1e-3) == 1.2


def test_create_result_json_missing_dimensions_raises():
    """Missing dimension information must raise ValueError."""
    with pytest.raises(ValueError):
        out.create_result_json({}, sequence_name="test_seq", frame_index=0)


def test_save_result(tmp_path):
    """Verify save_result writes annotated image and JSON to disk."""
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    res_json = {
        "sequence": "seq_test",
        "frame_index": 5,
        "L_cm": 25.0,
        "W_cm": 15.0,
        "H_cm": 10.0,
        "volumetric_weight_kg": 0.75,
        "method": "Method_A",
        "quality_flags": {},
        "timestamp": "2026-11-15T00:00:00Z",
    }
    out_dir = str(tmp_path / "test_out")
    paths = out.save_result(img, res_json, out_dir, filename_stem="frame_0005")

    assert os.path.exists(paths["image_path"])
    assert os.path.exists(paths["json_path"])

    with open(paths["json_path"], "r", encoding="utf-8") as f:
        loaded = json.load(f)
    assert loaded["L_cm"] == 25.0


def test_create_comparison_image(synthetic_camera_K, synthetic_box):
    """Verify create_comparison_image stitches Method A, Method B and GT banner."""
    img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    R = np.eye(3, dtype=float)
    t = np.array([0.0, 0.0, 0.0], dtype=float)

    meas_a = {
        "corners_3d": synthetic_box["corners"],
        "L_cm": 30.0, "W_cm": 20.0, "H_cm": 15.0,
        "volumetric_weight_kg": 1.8,
    }
    meas_b = {
        "corners_3d": synthetic_box["corners"],
        "L_cm": 31.0, "W_cm": 19.5, "H_cm": 15.2,
        "volumetric_weight_kg": 1.83,
    }
    gt = {
        "L_cm": 30.0, "W_cm": 20.0, "H_cm": 15.0,
        "volumetric_weight_kg": 1.8,
    }

    comp_img = out.create_comparison_image(img, meas_a, meas_b, gt, synthetic_camera_K, R, t)
    # Left and right side-by-side -> width should be 1920 * 2 = 3840
    # Plus bottom banner (60px) -> height should be 1080 + 60 = 1140
    assert comp_img.shape[1] == 3840
    assert comp_img.shape[0] >= 1080
    assert np.count_nonzero(comp_img) > 0


def test_export_results_json_and_csv(tmp_path):
    """Verify export_results_json and export_results_csv."""
    results = [
        {"seq": "s1", "L_cm": 10.0, "W_cm": 20.0, "H_cm": 30.0},
        {"seq": "s2", "L_cm": 15.0, "W_cm": 25.0, "H_cm": 35.0},
    ]
    json_path = str(tmp_path / "res.json")
    csv_path = str(tmp_path / "res.csv")

    out.export_results_json(results, json_path)
    out.export_results_csv(results, csv_path)

    assert os.path.exists(json_path)
    assert os.path.exists(csv_path)

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    assert len(data) == 2


def test_render_result_summary(tmp_path):
    """Verify markdown summary generation."""
    metrics = {
        "mae_L": 1.5,
        "mae_W": 1.8,
        "mae_H": 1.2,
        "iou_3d_mean": 0.65,
        "vol_weight_within_15pct_rate": 0.85,
        "true_rejection_rate": 0.95,
        "false_rejection_rate": 0.05,
    }
    summary_path = str(tmp_path / "summary.md")
    md = out.render_result_summary(metrics, summary_path)

    assert "A1: MAE Length" in md
    assert "PASS" in md
    assert os.path.exists(summary_path)
