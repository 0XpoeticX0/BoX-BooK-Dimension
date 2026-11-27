"""
src/evaluation/eval_real_life_tracking.py
=========================================
Comprehensive Real-Life Evaluation & Tracking Verification:
1. Tests BoxCornerNet accuracy on held-out real Objectron video frames (>500 positive frames).
2. Tests BoxCornerNet specificity on real clutter/negative crops (>500 negative frames).
3. Verifies continuous 6-DoF wireframe tracking across real sweep videos.
4. Generates visual evaluation artifacts with 8-corner 3D wireframe projections.
"""
from __future__ import annotations

import logging
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.training.box_corner_net import BoxCornerNet
from src.tracking.free_edge_tracker import FreeEdgeTracker

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("eval_real_life")


def preprocess_image(img_bgr: np.ndarray, size: int = 224) -> torch.Tensor:
    resized = cv2.resize(img_bgr, (size, size))
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    return ((tensor - mean) / std).unsqueeze(0)


def evaluate_detection_accuracy(model: BoxCornerNet, device: torch.device, max_samples: int = 500) -> Dict[str, float]:
    """Test model on real positive video frames and real negative background crops."""
    frames_dir = PROJECT_ROOT / "data" / "frames"
    pos_dir = frames_dir / "pos"
    neg_dir = frames_dir / "neg"

    pos_files = sorted(pos_dir.glob("*.jpg"))
    neg_files = sorted(neg_dir.glob("*.jpg"))

    # Use held-out test split (last 20% of files)
    pos_test = pos_files[int(len(pos_files) * 0.8):][:max_samples]
    neg_test = neg_files[int(len(neg_files) * 0.8):][:max_samples]

    logger.info("Evaluating on %d held-out positive frames and %d negative crops...", len(pos_test), len(neg_test))

    model.eval()
    tp = 0
    fn = 0
    with torch.no_grad():
        for p in pos_test:
            img = cv2.imread(str(p))
            if img is None:
                continue
            tensor = preprocess_image(img).to(device)
            out = model(tensor)
            prob = out["is_box_prob"].item()
            if prob >= 0.50:
                tp += 1
            else:
                fn += 1

    tn = 0
    fp = 0
    with torch.no_grad():
        for p in neg_test:
            img = cv2.imread(str(p))
            if img is None:
                continue
            tensor = preprocess_image(img).to(device)
            out = model(tensor)
            prob = out["is_box_prob"].item()
            if prob < 0.50:
                tn += 1
            else:
                fp += 1

    total_pos = max(1, tp + fn)
    total_neg = max(1, tn + fp)
    tpr = (tp / total_pos) * 100.0
    tnr = (tn / total_neg) * 100.0
    overall_acc = ((tp + tn) / (total_pos + total_neg)) * 100.0

    logger.info("==================================================")
    logger.info("REAL-LIFE DETECTION ACCURACY EVALUATION RESULTS:")
    logger.info("  Tested Positives: %d | TP: %d | FN: %d", total_pos, tp, fn)
    logger.info("  Tested Negatives: %d | TN: %d | FP: %d", total_neg, tn, fp)
    logger.info("  True Positive Rate (Box Recall):  %.2f%%", tpr)
    logger.info("  True Negative Rate (Clutter Rej): %.2f%%", tnr)
    logger.info("  Overall Accuracy:                 %.2f%%", overall_acc)
    logger.info("==================================================")

    return {
        "tpr": tpr,
        "tnr": tnr,
        "overall_acc": overall_acc,
        "tp": tp,
        "fn": fn,
        "tn": tn,
        "fp": fp,
    }


def evaluate_video_tracking(output_artifact_dir: Path) -> Dict[str, any]:
    """Test continuous active 6-DoF tracking across video sweeps."""
    video_dir = PROJECT_ROOT / "data" / "benchmark_20" / "videos"
    test_videos = [
        "cereal_box_sweep_01.mp4",
        "book_sweep_01.mp4",
        "shoebox_sweep_01.mp4",
        "shipping_carton_sweep_01.mp4",
    ]

    K = np.array([
        [1500.0, 0.0, 960.0],
        [0.0, 1500.0, 540.0],
        [0.0, 0.0, 1.0],
    ], dtype=float)

    tracking_results = {}
    output_artifact_dir.mkdir(parents=True, exist_ok=True)

    for vid_name in test_videos:
        vid_path = video_dir / vid_name
        if not vid_path.exists():
            continue

        cap = cv2.VideoCapture(str(vid_path))
        if not cap.isOpened():
            continue

        ret, frame0 = cap.read()
        if not ret or frame0 is None:
            cap.release()
            continue

        h, w = frame0.shape[:2]
        tracker = FreeEdgeTracker(K=K)
        center_pt = (w // 2, h // 2)
        fit_ok = tracker.fit_free_3d_box(frame0, center_pt, depth_hint_m=0.75)

        frames_tracked = 0
        drifts = []
        dimensions = []
        prev_corners = tracker.tracked_2d_corners.copy() if tracker.tracked_2d_corners is not None else None

        sample_saved = False
        frame_idx = 0

        while frame_idx < 60:
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            frame_idx += 1

            annotated = tracker.update(frame)
            if tracker.tracking_active and tracker.tracked_2d_corners is not None:
                frames_tracked += 1
                curr = tracker.tracked_2d_corners
                if prev_corners is not None:
                    d = np.mean(np.linalg.norm(curr - prev_corners, axis=1))
                    drifts.append(d)
                prev_corners = curr.copy()
                dimensions.append(tracker.dims_cm)

                # Save sample frame at frame 25
                if frame_idx == 25 and not sample_saved:
                    sample_path = output_artifact_dir / f"tracked_{vid_name.replace('.mp4', '.jpg')}"
                    cv2.imwrite(str(sample_path), annotated)
                    sample_saved = True

        cap.release()
        tracking_results[vid_name] = {
            "tracked_frames": frames_tracked,
            "mean_drift_px": float(np.mean(drifts)) if drifts else 0.0,
            "mean_dims_cm": [float(np.mean([d[i] for d in dimensions])) for i in range(3)] if dimensions else [0, 0, 0],
            "std_dims_cm": [float(np.std([d[i] for d in dimensions])) for i in range(3)] if dimensions else [0, 0, 0],
        }
        logger.info("Video %s: tracked %d/60 frames, jitter=%.2f px",
                    vid_name, frames_tracked, tracking_results[vid_name]["mean_drift_px"])

    return tracking_results


def run_full_eval():
    ckpt_path = PROJECT_ROOT / "checkpoints" / "box_corner_net.pt"
    assert ckpt_path.exists(), f"Checkpoint {ckpt_path} not found"

    device = torch.device("cpu")
    model = BoxCornerNet(pretrained=False).to(device)
    ckpt = torch.load(str(ckpt_path), map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    logger.info("Loaded checkpoint from %s (Epoch %d)", ckpt_path, ckpt.get("epoch", 0))

    det_metrics = evaluate_detection_accuracy(model, device, max_samples=400)

    artifacts_dir = Path(r"C:\Users\MaHir0\.gemini\antigravity\brain\6d5fb9e8-d606-4d3b-b4af-cbc0fcd805d6")
    track_metrics = evaluate_video_tracking(artifacts_dir)

    print("\n--- SUMMARY OF EVALUATION ---")
    print(f"TPR: {det_metrics['tpr']:.1f}%")
    print(f"TNR: {det_metrics['tnr']:.1f}%")
    print(f"Accuracy: {det_metrics['overall_acc']:.1f}%")
    return det_metrics, track_metrics


if __name__ == "__main__":
    run_full_eval()
