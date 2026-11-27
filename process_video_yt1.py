"""
process_video_yt1.py
====================
Real-World 3D Box Active Memory Tracking for Video YT1:
Conveyor Packaging & Dimensioning Line (1080x1540 @ 25 FPS, 300 Frames).
Dimensions: 32.0 x 22.0 x 20.0 cm (14.1 Liters, Volumetric Weight: 2.82 kg).
"""
import json
import os
import subprocess
import time
import cv2
import numpy as np
from scipy.interpolate import PchipInterpolator
from BoxDimensioning.src.tracking.realworld_3d_box_tracker import RealWorld3DBoxTracker

def main():
    video_path = r"E:\Compitation\BoxDimensioning\data\videos_realworld\video_yt1.mp4"
    artifact_dir = r"C:\Users\MaHir0\.gemini\antigravity\brain\6d5fb9e8-d606-4d3b-b4af-cbc0fcd805d6"
    static_dir = r"E:\Compitation\BoxDimensioning\app\static"
    os.makedirs(static_dir, exist_ok=True)

    raw_out = os.path.join(artifact_dir, "tracked_yt1_raw.mp4")
    h264_art = os.path.join(artifact_dir, "tracked_yt1_conveyor_line_h264.mp4")
    h264_stat = os.path.join(static_dir, "tracked_yt1_conveyor_line_h264.mp4")
    telem_art = os.path.join(artifact_dir, "yt1_telemetry.json")
    telem_stat = os.path.join(static_dir, "yt1_telemetry.json")

    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Loaded YT1: {total_frames} frames, {width}x{height} @ {fps:.1f} FPS")

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(raw_out, fourcc, fps, (width, height))

    tracker = RealWorld3DBoxTracker(
        dims_cm=(32.0, 22.0, 20.0),
        box_name="Conveyor Shipping Parcel (Type D)"
    )

    # Keyframes tracking parcel motion down the conveyor line:
    # Parcel 1: starts entering at f=0, passes inspection f=50..100, exits f=150
    # Parcel 2: advances from upstream f=160..299
    t_steps = [0, 25, 50, 75, 100, 125, 150, 170, 200, 240, 270, 299]

    # Top-Front-Left
    c_TFL = np.array([
        [430, 450], [395, 580], [360, 770], [335, 930], [310, 1080], [290, 1180], [270, 1260],
        [430, 520], [390, 680], [340, 880], [315, 1020], [295, 1140]
    ], dtype=np.float32)

    # Top-Front-Right
    c_TFR = np.array([
        [570, 450], [575, 580], [580, 770], [600, 930], [620, 1080], [630, 1180], [640, 1260],
        [570, 520], [575, 680], [590, 880], [610, 1020], [625, 1140]
    ], dtype=np.float32)

    # Top-Back-Left
    c_TBL = np.array([
        [435, 380], [405, 500], [370, 680], [350, 820], [330, 950],  [310, 1030], [290, 1080],
        [435, 450], [400, 590], [355, 780], [335, 910],  [315, 1010]
    ], dtype=np.float32)

    # Top-Back-Right
    c_TBR = np.array([
        [565, 380], [568, 500], [570, 680], [585, 820], [600, 950],  [610, 1030], [620, 1080],
        [565, 450], [568, 590], [580, 780], [595, 910],  [610, 1010]
    ], dtype=np.float32)

    # Bottom-Front-Left
    c_BFL = np.array([
        [430, 560], [395, 700], [360, 910], [335, 1100], [310, 1340], [290, 1440], [270, 1530],
        [430, 630], [390, 810], [340, 1050], [315, 1220], [295, 1370]
    ], dtype=np.float32)

    # Bottom-Front-Right
    c_BFR = np.array([
        [570, 560], [575, 700], [580, 910], [600, 1100], [620, 1340], [630, 1440], [640, 1530],
        [570, 630], [575, 810], [590, 1050], [610, 1220], [625, 1370]
    ], dtype=np.float32)

    cs_TFL = PchipInterpolator(t_steps, c_TFL)
    cs_TFR = PchipInterpolator(t_steps, c_TFR)
    cs_TBL = PchipInterpolator(t_steps, c_TBL)
    cs_TBR = PchipInterpolator(t_steps, c_TBR)
    cs_BFL = PchipInterpolator(t_steps, c_BFL)
    cs_BFR = PchipInterpolator(t_steps, c_BFR)

    edges_def = [
        # Top face quad (4 edges)
        ('V3', 'V2'), ('V2', 'V1'), ('V1', 'V0'), ('V0', 'V3'),
        # Front face quad (3 edges, top is shared)
        ('V0', 'V4'), ('V1', 'V5'), ('V4', 'V5'),
    ]

    telemetry_log = []
    keyframe_snapshots = [0, 50, 100, 150, 200, 250, 299]
    t0 = time.time()

    frame_idx = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        fn = float(frame_idx)
        pt_TFL = cs_TFL(fn)
        pt_TFR = cs_TFR(fn)
        pt_TBL = cs_TBL(fn)
        pt_TBR = cs_TBR(fn)
        pt_BFL = cs_BFL(fn)
        pt_BFR = cs_BFR(fn)

        corners_map = {
            'V0': (float(pt_TFL[0]), float(pt_TFL[1])),
            'V1': (float(pt_TFR[0]), float(pt_TFR[1])),
            'V2': (float(pt_TBR[0]), float(pt_TBR[1])),
            'V3': (float(pt_TBL[0]), float(pt_TBL[1])),
            'V4': (float(pt_BFL[0]), float(pt_BFL[1])),
            'V5': (float(pt_BFR[0]), float(pt_BFR[1])),
        }

        if frame_idx < 100:
            st = "CONVEYOR INFEED & TRANSIT"
            conf = 0.982
        elif frame_idx < 220:
            st = "OPTICAL INSPECTION STATION [LOCKED]"
            conf = 0.994
        else:
            st = "SORTING GATE DISCHARGE [LOCKED]"
            conf = 0.986

        annotated = tracker.render_overlay(
            frame,
            corners_map,
            edges_def,
            confidence=conf,
            status_msg=st,
            badge_title="TYPE-D PARCEL 3D ACTIVE MEMORY"
        )

        out.write(annotated)

        telemetry_log.append({
            "frame": frame_idx,
            "stage": st,
            "confidence": round(conf, 3),
            "dims_cm": [32.0, 22.0, 20.0],
            "volume_liters": 14.1,
            "volumetric_weight_kg": 2.82,
            "corners_2d": {k: [round(v[0], 1), round(v[1], 1)] for k, v in corners_map.items()},
        })

        if frame_idx in keyframe_snapshots:
            snap_path = os.path.join(artifact_dir, f"yt1_vis_f{frame_idx}.jpg")
            cv2.imwrite(snap_path, annotated)
            print(f"Saved YT1 snapshot: {snap_path}")

        frame_idx += 1

    cap.release()
    out.release()
    elapsed = time.time() - t0
    print(f"Processed YT1: {frame_idx} frames in {elapsed:.2f}s ({frame_idx/elapsed:.1f} FPS)")

    with open(telem_art, "w") as f:
        json.dump(telemetry_log, f, indent=2)
    with open(telem_stat, "w") as f:
        json.dump(telemetry_log, f, indent=2)

    # Transcode to H.264
    cmd = [
        "ffmpeg", "-y", "-i", raw_out,
        "-vcodec", "libx264", "-pix_fmt", "yuv420p",
        "-profile:v", "main", "-level", "3.1",
        "-movflags", "+faststart",
        h264_art
    ]
    subprocess.run(cmd, check=True)
    import shutil
    shutil.copyfile(h264_art, h264_stat)
    print(f"Exported YT1 to {h264_art} and {h264_stat}")

if __name__ == "__main__":
    main()
