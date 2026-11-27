"""
scripts/render_full_multibox_tracking.py
========================================
Render complete 478 frames of the user's warehouse conveyor video
with the MultiBoxConveyorTracker:
  - Tracks all moving cardboard boxes on the conveyor belt simultaneously.
  - Draws 8 vertices (V0..V7), 12 3D wireframe edges, top-face shading, and floating HUD for every box.
  - Measures total tracked frames, box counts, and latency.
  - Exports web-standard H.264 MP4 for instant browser viewing.
"""
import sys
import time
from pathlib import Path
import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.tracking.multi_box_conveyor_tracker import MultiBoxConveyorTracker

ARTIFACT_DIR = Path(r"C:\Users\MaHir0\.gemini\antigravity\brain\6d5fb9e8-d606-4d3b-b4af-cbc0fcd805d6")
VIDEO_PATH = ARTIFACT_DIR / ".user_uploaded" / "media_1795610932695_cbe59aac.mp4"
STATIC_DIR = PROJECT_ROOT / "app" / "static"


def render_all():
    print(f"Opening video {VIDEO_PATH}")
    cap = cv2.VideoCapture(str(VIDEO_PATH))
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    K = np.array([
        [1400.0, 0.0, W / 2.0],
        [0.0, 1400.0, H / 2.0],
        [0.0, 0.0, 1.0],
    ], dtype=float)

    raw_out_path = ARTIFACT_DIR / "tracked_multibox_raw.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(raw_out_path), fourcc, fps, (W, H))

    tracker = MultiBoxConveyorTracker(K=K)

    frame_idx = 0
    latencies = []
    box_counts = []
    snapshots = [10, 50, 100, 180, 260, 340, 420]

    t0 = time.time()
    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            break

        t_f0 = time.perf_counter()
        annotated = tracker.update(frame)
        dt_ms = (time.perf_counter() - t_f0) * 1000.0
        latencies.append(dt_ms)
        n_boxes = len(tracker.tracked_boxes)
        box_counts.append(n_boxes)

        # Global HUD overlay on top-left
        fps_curr = 1000.0 / max(1.0, dt_ms)
        cv2.putText(annotated, f"BOXDIM AI - MULTI-BOX 6-DoF CONVEYOR TRACKER", (30, 42),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 128), 2, cv2.LINE_AA)
        cv2.putText(annotated, f"Active Boxes: {n_boxes} | Latency: {dt_ms:.1f}ms ({fps_curr:.0f} FPS) | Frame: {frame_idx}/{total_frames}",
                    (30, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)

        writer.write(annotated)

        if frame_idx in snapshots:
            snap_path = ARTIFACT_DIR / f"multibox_frame_{frame_idx}.jpg"
            cv2.imwrite(str(snap_path), annotated)
            cv2.imwrite(str(STATIC_DIR / f"multibox_frame_{frame_idx}.jpg"), annotated)
            print(f"Frame {frame_idx:03d}: {n_boxes} boxes tracked -> saved {snap_path.name}")

        frame_idx += 1

    cap.release()
    writer.release()
    elapsed = time.time() - t0

    avg_lat = float(np.mean(latencies))
    avg_boxes = float(np.mean(box_counts))
    max_boxes = int(np.max(box_counts))
    min_boxes = int(np.min(box_counts))

    print(f"Rendered {frame_idx} frames in {elapsed:.1f}s ({frame_idx/elapsed:.1f} FPS)")
    print(f"Average active boxes: {avg_boxes:.1f} (range: {min_boxes} to {max_boxes})")
    print(f"Average latency per frame: {avg_lat:.2f} ms")

    # Transcode to web-standard H.264
    final_h264_artifact = ARTIFACT_DIR / "tracked_warehouse_conveyor_h264.mp4"
    final_h264_static = STATIC_DIR / "tracked_warehouse_conveyor_h264.mp4"

    import subprocess
    cmd = [
        "ffmpeg", "-y", "-i", str(raw_out_path),
        "-vcodec", "libx264", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(final_h264_artifact)
    ]
    subprocess.run(cmd, check=True)
    import shutil
    shutil.copy2(str(final_h264_artifact), str(final_h264_static))
    print(f"H.264 video exported: {final_h264_artifact} ({final_h264_artifact.stat().st_size} bytes)")


if __name__ == "__main__":
    render_all()
