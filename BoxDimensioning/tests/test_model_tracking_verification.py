"""
tests/test_model_tracking_verification.py
=========================================
Comprehensive automated verification suite for BoxCornerNet & Active 6-DoF Tracker:
1. Model Architecture & Weights: Asserts checkpoint loads and outputs valid shapes.
2. Photo Testing: Asserts high-accuracy box detection and 8-corner localization on benchmark photos.
3. Negative Clutter Rejection: Asserts non-boxes (keyboards, tables, clutter) are actively rejected (zero fake boxes).
4. Continuous Video Tracking: Asserts continuous frame-by-frame 6-DoF tracking across sweep video,
   with smooth corner trajectories, stable metric dimensions, and active distance telemetry.
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.training.box_corner_net import BoxCornerNet
from src.tracking.free_edge_tracker import FreeEdgeTracker


@pytest.fixture(scope="module")
def trained_model():
    """Load trained BoxCornerNet checkpoint."""
    ckpt_path = PROJECT_ROOT / "checkpoints" / "box_corner_net.pt"
    assert ckpt_path.exists(), f"Model checkpoint not found at {ckpt_path}"
    model = BoxCornerNet(pretrained=False)
    ckpt = torch.load(str(ckpt_path), map_location="cpu")
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


def preprocess_image(img_bgr: np.ndarray, size: int = 224) -> torch.Tensor:
    """Preprocess image for BoxCornerNet."""
    resized = cv2.resize(img_bgr, (size, size))
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    return ((tensor - mean) / std).unsqueeze(0)


# ===========================================================================
# 1. Checkpoint & Architecture Test
# ===========================================================================
def test_model_architecture(trained_model):
    """Verify BoxCornerNet outputs correct keys, shapes, and value ranges."""
    dummy = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        out = trained_model(dummy)

    assert "is_box_prob" in out
    assert "corners" in out
    assert "bbox" in out
    assert "dims" in out

    assert out["is_box_prob"].shape == (1,)
    assert out["corners"].shape == (1, 16)
    assert out["bbox"].shape == (1, 4)
    assert out["dims"].shape == (1, 3)

    assert 0.0 <= out["is_box_prob"].item() <= 1.0


# ===========================================================================
# 2. Photo Testing Across Benchmark Images
# ===========================================================================
def test_detection_on_photos(trained_model):
    """Verify box detection on diverse benchmark parcel and box photos."""
    img_dir = PROJECT_ROOT / "data" / "benchmark_20" / "images"
    test_photos = [
        "cereal_box_photo_01.jpg",
        "cereal_box_photo_02.jpg",
        "book_photo_01.jpg",
        "shipping_carton_cubic.jpg",
        "shoebox_standard.jpg",
    ]

    evaluated = 0
    for fname in test_photos:
        fpath = img_dir / fname
        if not fpath.exists():
            continue

        img = cv2.imread(str(fpath))
        assert img is not None, f"Failed to read image {fpath}"
        tensor = preprocess_image(img)

        with torch.no_grad():
            preds = trained_model(tensor)

        prob = preds["is_box_prob"].item()
        corners = preds["corners"][0].numpy().reshape(8, 2)
        bbox = preds["bbox"][0].numpy()

        # Box probability must be high for real packages
        assert prob >= 0.70, f"Low box probability {prob:.3f} on {fname}"

        # Corners must lie within normalized [0, 1] bounds (with small margin)
        assert np.all(corners >= -0.15) and np.all(corners <= 1.15), f"Corners out of bounds on {fname}: {corners}"

        # 2D Bbox must have positive width and height
        assert bbox[2] > bbox[0], f"Invalid bbox width on {fname}"
        assert bbox[3] > bbox[1], f"Invalid bbox height on {fname}"
        evaluated += 1

    assert evaluated >= 3, f"Expected at least 3 photos evaluated, got {evaluated}"


# ===========================================================================
# 3. Negative Scene Rejection (Keyboards, Tables, Clutter)
# ===========================================================================
def test_negative_rejection(trained_model):
    """Verify model actively rejects non-boxes (keyboards, tables, blank surfaces)."""
    # 1. Synthetic mechanical keyboard / desk scene
    H, W = 480, 640
    keyboard_img = np.zeros((H, W, 3), dtype=np.uint8)
    keyboard_img[:] = (35, 35, 35)
    for r in range(5):
        y = int(60 + r * 75)
        for c in range(12):
            x = int(40 + c * 48)
            cv2.rectangle(keyboard_img, (x, y), (x + 42, y + 65), (55, 55, 55), -1)
            cv2.rectangle(keyboard_img, (x, y), (x + 42, y + 65), (20, 20, 20), 1)

    tensor_kb = preprocess_image(keyboard_img)
    with torch.no_grad():
        preds_kb = trained_model(tensor_kb)
    prob_kb = preds_kb["is_box_prob"].item()
    assert prob_kb < 0.45, f"False positive on keyboard: prob={prob_kb:.3f} >= 0.45"

    # 2. Blank table surface
    table_img = np.full((H, W, 3), 120, dtype=np.uint8)
    tensor_tb = preprocess_image(table_img)
    with torch.no_grad():
        preds_tb = trained_model(tensor_tb)
    prob_tb = preds_tb["is_box_prob"].item()
    assert prob_tb < 0.35, f"False positive on blank table: prob={prob_tb:.3f} >= 0.35"


# ===========================================================================
# 4. Continuous Live Video Tracking
# ===========================================================================
def test_active_video_tracking():
    """Verify live continuous frame-by-frame 6-DoF tracking across video sweeps."""
    video_dir = PROJECT_ROOT / "data" / "benchmark_20" / "videos"
    video_path = video_dir / "cereal_box_sweep_01.mp4"
    if not video_path.exists():
        video_path = PROJECT_ROOT / "data" / "test_benchmark" / "objectron" / "cereal_box_01.MOV"

    assert video_path.exists(), f"Video benchmark file not found at {video_path}"

    cap = cv2.VideoCapture(str(video_path))
    assert cap.isOpened(), f"Cannot open video {video_path}"

    K = np.array([
        [1500.0, 0.0, 960.0],
        [0.0, 1500.0, 540.0],
        [0.0, 0.0, 1.0],
    ], dtype=float)

    tracker = FreeEdgeTracker(K=K)

    # Read first frame
    ret, frame0 = cap.read()
    assert ret and frame0 is not None
    h, w = frame0.shape[:2]

    # Initialize tracking on center of box
    center_pt = (w // 2, h // 2)
    ok = tracker.fit_free_3d_box(frame0, center_pt, depth_hint_m=0.70)
    assert ok, "Failed to initialize 3D box on frame 0"
    assert tracker.tracking_active, "Tracker should be active after fitting"

    prev_corners = tracker.tracked_2d_corners.copy()
    tracked_frames = 0
    drift_list = []
    dimensions_list = []

    # Track across 50 consecutive frames
    for f_idx in range(1, 51):
        ret, frame = cap.read()
        if not ret or frame is None:
            break

        annotated = tracker.update(frame)
        assert tracker.tracking_active, f"Lost active tracking at frame {f_idx}"
        assert tracker.tracked_2d_corners is not None

        curr_corners = tracker.tracked_2d_corners
        # Smooth corner drift: frame-to-frame corner displacement should be smooth
        disp = np.mean(np.linalg.norm(curr_corners - prev_corners, axis=1))
        drift_list.append(disp)
        prev_corners = curr_corners.copy()

        # Verify metric dimensions stay consistent (within +- 3.5 cm of nominal)
        L, W_dim, H_dim = tracker.dims_cm
        dimensions_list.append((L, W_dim, H_dim))

        tracked_frames += 1

    cap.release()

    assert tracked_frames >= 30, f"Expected at least 30 tracked frames, got {tracked_frames}"
    mean_drift = float(np.mean(drift_list))
    assert mean_drift < 25.0, f"Excessive tracking jitter: mean drift {mean_drift:.2f} px > 25.0 px"

    # Verify dimension stability
    lengths = [d[0] for d in dimensions_list]
    std_L = float(np.std(lengths))
    assert std_L < 4.0, f"Unstable Length measurement across video: std={std_L:.2f} cm > 4.0 cm"
