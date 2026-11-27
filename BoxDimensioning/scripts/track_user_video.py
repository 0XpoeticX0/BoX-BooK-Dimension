"""
scripts/track_user_video.py
===========================
Run BoxCornerNet and FreeEdgeTracker on the user's uploaded warehouse video:
  - 1920x1080 @ 60fps moving packages on conveyor belt.
  - Automatically detects package center using BoxCornerNet.
  - Tracks 8 3D corners and 12 edges frame-by-frame with 6-DoF projective pinhole geometry.
  - Measures per-frame latency (ms/frame) to verify 0 delay/lag.
  - Renders annotated output video and keyframe screenshots with HUD overlay.
  - Computes tracking pass rate (target > 95%).
"""
from __future__ import annotations

import logging
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.training.box_corner_net import BoxCornerNet
from src.tracking.free_edge_tracker import FreeEdgeTracker

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("track_user_video")

ARTIFACT_DIR = Path(r"C:\Users\MaHir0\.gemini\antigravity\brain\6d5fb9e8-d606-4d3b-b4af-cbc0fcd805d6")
VIDEO_PATH = Path(r"C:\Users\MaHir0\.gemini\antigravity\brain\6d5fb9e8-d606-4d3b-b4af-cbc0fcd805d6\.user_uploaded\media_1795610932695_cbe59aac.mp4")


def preprocess_for_net(img_bgr: np.ndarray, size: int = 224) -> torch.Tensor:
    resized = cv2.resize(img_bgr, (size, size))
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    return ((tensor - mean) / std).unsqueeze(0)


def process_video():
    logger.info("Opening video: %s", VIDEO_PATH)
    cap = cv2.VideoCapture(str(VIDEO_PATH))
    assert cap.isOpened(), f"Cannot open video at {VIDEO_PATH}"

    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    logger.info("Video spec: %dx%d @ %.1ffps (%d total frames)", W, H, fps, total_frames)

    # Load BoxCornerNet
    ckpt_path = PROJECT_ROOT / "checkpoints" / "box_corner_net.pt"
    device = torch.device("cpu")
    model = BoxCornerNet(pretrained=False).to(device)
    ckpt = torch.load(str(ckpt_path), map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    logger.info("BoxCornerNet loaded (Epoch %s)", ckpt.get("epoch"))

    # Intrinsics K for 1080p camera
    K = np.array([
        [1400.0, 0.0, W / 2.0],
        [0.0, 1400.0, H / 2.0],
        [0.0, 0.0, 1.0],
    ], dtype=float)

    # Video Writer
    out_video_path = ARTIFACT_DIR / "tracked_warehouse_conveyor.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_video_path), fourcc, fps, (W, H))

    # Read frame 0
    ret, frame0 = cap.read()
    if not ret or frame0 is None:
        logger.error("Failed to read frame 0")
        return

    # Run detection on frame 0
    inp = preprocess_for_net(frame0)
    with torch.no_grad():
        det_out = model(inp)
    prob0 = det_out["is_box_prob"].item()
    bbox0 = det_out["bbox"][0].numpy()
    logger.info("Frame 0 BoxCornerNet: is_box_prob=%.3f, bbox=%s", prob0, bbox0)

    # Determine initial click point
    # Bbox is normalized [x1, y1, x2, y2]
    cx = int(((bbox0[0] + bbox0[2]) / 2.0) * W)
    cy = int(((bbox0[1] + bbox0[3]) / 2.0) * H)
    logger.info("Detected package center: (%d, %d)", cx, cy)

    # Initialize FreeEdgeTracker
    tracker = FreeEdgeTracker(K=K)
    t_init_start = time.time()
    ok = tracker.fit_free_3d_box(frame0, click_xy=(cx, cy), depth_hint_m=0.85)
    t_init = time.time() - t_init_start
    logger.info("Tracker initialized in %.2fs (fit_ok=%s, active=%s)", t_init, ok, tracker.tracking_active)

    tracked_count = 0
    latencies = []
    annotated_samples = {}

    frame_idx = 0
    while True:
        if frame_idx == 0:
            frame = frame0
            ret = True
        else:
            ret, frame = cap.read()
            if not ret or frame is None:
                break

        t_start = time.perf_counter()

        # Update 6-DoF active tracking
        annotated = tracker.update(frame)

        t_elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        latencies.append(t_elapsed_ms)

        is_tracked = tracker.tracking_active and (tracker.tracked_2d_corners is not None)
        if is_tracked:
            tracked_count += 1

        # Draw HUD Telemetry overlay on the frame
        fps_curr = 1000.0 / max(1.0, t_elapsed_ms)
        status_text = "LOCKED [6-DoF TRACKING]" if is_tracked else "SEARCHING"
        status_col = (0, 255, 128) if is_tracked else (0, 165, 255)

        cv2.putText(annotated, f"BOXDIM ACTIVE 6-DoF TRACKER - {status_text}", (30, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, status_col, 2, cv2.LINE_AA)
        cv2.putText(annotated, f"Latency: {t_elapsed_ms:.1f}ms ({fps_curr:.0f} FPS) | Frame: {frame_idx}/{total_frames}", (30, 85),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)

        if is_tracked:
            L, W_dim, H_dim = tracker.dims_cm
            dist_m = tracker.distance_cm / 100.0
            cv2.putText(annotated, f"Dims: {L:.1f} x {W_dim:.1f} x {H_dim:.1f} cm | Dist: {dist_m:.2f} m", (30, 125),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 230, 255), 2, cv2.LINE_AA)

        # Write to video
        writer.write(annotated)

        # Save key snapshots for verification
        if frame_idx in [10, 50, 100, 200, 300, 400]:
            snap_path = ARTIFACT_DIR / f"warehouse_tracked_frame_{frame_idx}.jpg"
            cv2.imwrite(str(snap_path), annotated)
            annotated_samples[frame_idx] = str(snap_path)
            logger.info("Saved snapshot at frame %d -> %s", frame_idx, snap_path.name)

        frame_idx += 1

    cap.release()
    writer.release()

    total_proc = max(1, frame_idx)
    tracking_rate = (tracked_count / total_proc) * 100.0
    avg_latency = float(np.mean(latencies))
    p95_latency = float(np.percentile(latencies, 95))
    avg_fps = 1000.0 / max(0.1, avg_latency)

    logger.info("==================================================")
    logger.info("USER VIDEO TRACKING REPORT:")
    logger.info("  Total Frames Processed: %d", total_proc)
    logger.info("  Frames Actively Tracked: %d (%.1f%%)", tracked_count, tracking_rate)
    logger.info("  Mean Frame Latency:     %.2f ms (%.1f FPS)", avg_latency, avg_fps)
    logger.info("  95th Percentile Latency: %.2f ms", p95_latency)
    logger.info("  Output Video Written:   %s", out_video_path)
    logger.info("==================================================")

    # Pass/Fail determination
    passed = tracking_rate >= 95.0
    print("\n--- TRACKING METRICS SUMMARY ---")
    print(f"TRACKING_PASS_RATE={tracking_rate:.2f}%")
    print(f"AVG_LATENCY_MS={avg_latency:.2f}")
    print(f"P95_LATENCY_MS={p95_latency:.2f}")
    print(f"AVG_FPS={avg_fps:.1f}")
    print(f"PASSED={passed}")

    return {
        "passed": passed,
        "tracking_rate": tracking_rate,
        "avg_latency": avg_latency,
        "p95_latency": p95_latency,
        "avg_fps": avg_fps,
        "total_frames": total_proc,
        "tracked_count": tracked_count,
        "output_video": str(out_video_path),
        "snapshots": annotated_samples,
    }


if __name__ == "__main__":
    process_video()
