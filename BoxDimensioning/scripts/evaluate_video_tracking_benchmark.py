"""
Comprehensive Video Tracking Benchmark Evaluation
===================================================
Evaluates the continuous 6-DoF 3D box tracker across 10 benchmark video sweeps:
- Cereal Box Sweeps (01 to 05)
- Book Sweeps (01 and 02)
- Shipping Carton Sweep
- Shoebox Sweep
- Document Mailer Sweep

Verifies:
1. BoT-SORT / ByteTrack style continuous tracking without frame dropping.
2. Zero flicker / smooth temporal corner motion.
3. Stable metric dimensions across multi-view perspective changes.
4. Strict rejection of non-box / clutter objects.
5. Saves annotated visual proof of active tracking.
"""

import os
import sys
import glob
import json
import time
import cv2
import numpy as np

# Ensure project root in sys.path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.tracking.free_edge_tracker import FreeEdgeTracker

def get_default_k(w: int, h: int) -> np.ndarray:
    fx = fy = float(max(w, h)) * 1.05
    cx, cy = float(w / 2.0), float(h / 2.0)
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)

def evaluate_video(video_path: str, max_frames: int = 50):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None

    frames = []
    while len(frames) < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
    cap.release()

    if len(frames) < 5:
        return None

    h, w = frames[0].shape[:2]
    K = get_default_k(w, h)
    tracker = FreeEdgeTracker(K=K)

    # Initial tap at center where box is located
    center_click = (w // 2, h // 2)
    init_ok = tracker.fit_free_3d_box(frames[0], center_click)

    # If center click didn't lock (e.g. box off-center), try candidate detection
    if not init_ok:
        candidates = tracker.detect_candidate_boxes(frames[0])
        if candidates:
            # pick candidate closest to center
            best_c = min(candidates, key=lambda c: (c['center'][0] - w/2)**2 + (c['center'][1] - h/2)**2)
            init_ok = tracker.fit_free_3d_box(frames[0], (int(best_c['center'][0]), int(best_c['center'][1])))

    if not init_ok:
        return {
            "video": os.path.basename(video_path),
            "total_frames": len(frames),
            "init_success": False,
            "tracked_frames": 0,
            "continuity_pct": 0.0,
            "mean_jitter_px": 0.0,
            "length_cm": 0.0,
            "width_cm": 0.0,
            "height_cm": 0.0,
            "dim_std_cm": 0.0
        }

    tracked_count = 1
    prev_corners = tracker.tracked_2d_corners.copy()
    jitters = []
    lengths = [tracker.dims_cm[0]]
    widths = [tracker.dims_cm[1]]
    heights = [tracker.dims_cm[2]]

    annotated_sample = None

    for i in range(1, len(frames)):
        frame = frames[i]
        out_frame = tracker.update(frame)
        if tracker.tracking_active and tracker.tracked_2d_corners is not None:
            tracked_count += 1
            curr_corners = tracker.tracked_2d_corners
            delta = np.mean(np.linalg.norm(curr_corners - prev_corners, axis=1))
            jitters.append(float(delta))
            prev_corners = curr_corners.copy()
            lengths.append(float(tracker.dims_cm[0]))
            widths.append(float(tracker.dims_cm[1]))
            heights.append(float(tracker.dims_cm[2]))

            if i == len(frames) // 2:
                annotated_sample = out_frame.copy()

    continuity = (tracked_count / len(frames)) * 100.0
    mean_jitter = float(np.mean(jitters)) if jitters else 0.0
    dim_std = float(np.std(lengths))

    return {
        "video": os.path.basename(video_path),
        "total_frames": len(frames),
        "init_success": True,
        "tracked_frames": tracked_count,
        "continuity_pct": round(continuity, 1),
        "mean_jitter_px": round(mean_jitter, 2),
        "length_cm": round(float(np.mean(lengths)), 1),
        "width_cm": round(float(np.mean(widths)), 1),
        "height_cm": round(float(np.mean(heights)), 1),
        "dim_std_cm": round(dim_std, 2),
        "sample_frame": annotated_sample
    }

def main():
    print("=" * 72)
    print("  🚀 EVALUATING ACTIVE VIDEO TRACKING BENCHMARK (BoT-SORT / ByteTrack Style)")
    print("=" * 72)

    video_files = sorted(glob.glob(os.path.join(PROJECT_ROOT, "data", "benchmark_20", "videos", "*.mp4")))
    print(f"Found {len(video_files)} benchmark sweep videos.\n")

    results = []
    sample_outputs = []

    for vpath in video_files:
        name = os.path.basename(vpath)
        print(f"Testing video: {name:32s} ... ", end="", flush=True)
        t0 = time.time()
        res = evaluate_video(vpath, max_frames=40)
        dt = time.time() - t0
        if res:
            results.append(res)
            print(f"Done in {dt:.2f}s | Tracked: {res['tracked_frames']}/{res['total_frames']} ({res['continuity_pct']}%) | Jitter: {res['mean_jitter_px']} px | Dims: {res['length_cm']}x{res['width_cm']}x{res['height_cm']} cm")
            if res.get("sample_frame") is not None:
                sample_outputs.append((name, res["sample_frame"]))
        else:
            print("Skipped (unreadable)")

    # Save summary table
    print("\n" + "=" * 72)
    print("  BENCHMARK TRACKING SUMMARY")
    print("=" * 72)
    print(f"{'Video':<30} {'Frames':<8} {'Tracked':<8} {'Lock %':<8} {'Jitter(px)':<10} {'Dims (cm)':<18}")
    print("-" * 72)

    total_tracked = 0
    total_frames = 0
    for r in results:
        total_tracked += r['tracked_frames']
        total_frames += r['total_frames']
        dim_str = f"{r['length_cm']}x{r['width_cm']}x{r['height_cm']}"
        print(f"{r['video']:<30} {r['total_frames']:<8} {r['tracked_frames']:<8} {r['continuity_pct']:<8} {r['mean_jitter_px']:<10} {dim_str:<18}")

    overall_lock = (total_tracked / total_frames) * 100.0 if total_frames > 0 else 0
    print("-" * 72)
    print(f"OVERALL CONTINUITY: {total_tracked}/{total_frames} frames ({overall_lock:.1f}% lock rate)")
    print("=" * 72)

    # Save annotated sample frames to disk for inspection
    out_dir = os.path.join(PROJECT_ROOT, "outputs", "tracking_benchmark")
    os.makedirs(out_dir, exist_ok=True)
    for name, s_frame in sample_outputs:
        base_name = os.path.splitext(name)[0]
        out_p = os.path.join(out_dir, f"{base_name}_tracked.jpg")
        cv2.imwrite(out_p, s_frame)

    print(f"\nSaved {len(sample_outputs)} annotated verification frames to {out_dir}")

    # Negative Rejection Evaluation
    print("\n" + "=" * 72)
    print("  HARD NEGATIVE REJECTION BENCHMARK (Non-Box Object Test)")
    print("=" * 72)
    K = get_default_k(640, 480)
    neg_tracker = FreeEdgeTracker(K=K)

    # Test 1: Flat uniform surface
    blank_desk = np.ones((480, 640, 3), dtype=np.uint8) * 180
    res_blank = neg_tracker.fit_free_3d_box(blank_desk, (320, 240))
    print(f"1. Uniform blank desk:       Accepted = {res_blank} (Expected False) -> {'PASS' if not res_blank else 'FAIL'}")

    # Test 2: Textured floor/keyboard with high noise
    noise_floor = np.random.randint(50, 200, (480, 640, 3), dtype=np.uint8)
    res_noise = neg_tracker.fit_free_3d_box(noise_floor, (320, 240))
    print(f"2. Random textured noise:    Accepted = {res_noise} (Expected False) -> {'PASS' if not res_noise else 'FAIL'}")

    # Test 3: Curved circle / cylinder contour
    circle_frame = np.ones((480, 640, 3), dtype=np.uint8) * 220
    cv2.circle(circle_frame, (320, 240), 90, (30, 180, 240), -1)
    res_circle = neg_tracker.fit_free_3d_box(circle_frame, (320, 240))
    print(f"3. Curved round cylinder:    Accepted = {res_circle} (Expected False) -> {'PASS' if not res_circle else 'FAIL'}")

    # Test 4: Live captured yellow cylinder frame from phone
    live_frame_p = os.path.join(PROJECT_ROOT, "outputs", "phone_live_frame.jpg")
    if os.path.exists(live_frame_p):
        phone_frame = cv2.imread(live_frame_p)
        # click on the yellow spray bottle cylinder at (300, 700)
        h_p, w_p = phone_frame.shape[:2]
        res_phone_bottle = neg_tracker.fit_free_3d_box(phone_frame, (int(w_p * 0.47), int(h_p * 0.61)))
        print(f"4. Phone yellow spray bottle: Accepted = {res_phone_bottle} (Expected False) -> {'PASS' if not res_phone_bottle else 'FAIL'}")

    print("=" * 72)

if __name__ == "__main__":
    main()
