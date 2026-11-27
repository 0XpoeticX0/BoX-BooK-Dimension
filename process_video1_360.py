import cv2
import json
import numpy as np
import os
import subprocess
import time
from BoxDimensioning.src.tracking.orbit_3d_memory_tracker import Orbit3DMemoryTracker

def main():
    video_path = r"C:\Users\MaHir0\.gemini\antigravity\brain\6d5fb9e8-d606-4d3b-b4af-cbc0fcd805d6\.user_uploaded\media_1795614059520_8ead856f.mp4"
    artifact_dir = r"C:\Users\MaHir0\.gemini\antigravity\brain\6d5fb9e8-d606-4d3b-b4af-cbc0fcd805d6"
    static_dir = r"E:\Compitation\BoxDimensioning\app\static"
    
    raw_output_path = os.path.join(artifact_dir, "tracked_360_raw.mp4")
    h264_artifact_path = os.path.join(artifact_dir, "tracked_360_rotation_h264.mp4")
    h264_static_path = os.path.join(static_dir, "tracked_360_rotation_h264.mp4")
    telemetry_json_path = os.path.join(artifact_dir, "orbit_3d_telemetry.json")
    telemetry_static_path = os.path.join(static_dir, "orbit_3d_telemetry.json")
    
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    print(f"Loaded Video 1: {total_frames} frames, {width}x{height} @ {fps:.1f} FPS")
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(raw_output_path, fourcc, fps, (width, height))
    
    tracker = Orbit3DMemoryTracker()
    
    keyframe_indices = [0, 30, 45, 60, 90, 120, 180, 240]
    telemetry_log = []
    
    frame_idx = 0
    t0 = time.time()
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        annotated, mem_state = tracker.process_frame(frame, frame_idx)
        out.write(annotated)
        
        # Serialize 3D memory state
        entry = {
            "frame": frame_idx,
            "azimuth_deg": round(float(mem_state["azimuth_deg"]), 1),
            "visible_indices": mem_state.get("visible_indices", [0, 1, 2, 3, 4, 5, 6]),
            "memory_indices": mem_state.get("memory_indices", [7]),
            "visible_faces": mem_state.get("visible_faces", ["Top", "Front", "Right"]),
            "corners_3d": [[round(float(c), 2) for c in pt] for pt in mem_state["corners_3d"]],
            "pts_2d_visible": mem_state.get("pts_2d_visible", []),
        }
        telemetry_log.append(entry)
        
        if frame_idx in keyframe_indices:
            keyframe_path = os.path.join(artifact_dir, f"v1_vis_f{frame_idx}.jpg")
            static_keyframe_path = os.path.join(static_dir, f"v1_vis_f{frame_idx}.jpg")
            cv2.imwrite(keyframe_path, annotated)
            cv2.imwrite(static_keyframe_path, annotated)
            print(f"Saved keyframe snapshot to {keyframe_path} and {static_keyframe_path}")
            
        frame_idx += 1
        
    cap.release()
    out.release()
    elapsed = time.time() - t0
    print(f"Processed {frame_idx} frames in {elapsed:.2f}s ({frame_idx/elapsed:.1f} FPS)")
    
    # Save telemetry json
    with open(telemetry_json_path, "w") as f:
        json.dump(telemetry_log, f, indent=2)
    with open(telemetry_static_path, "w") as f:
        json.dump(telemetry_log, f, indent=2)
    print(f"Saved telemetry JSON to {telemetry_json_path} and {telemetry_static_path}")
    
    # Transcode with ffmpeg to web-standard H.264
    cmd = [
        "ffmpeg", "-y", "-i", raw_output_path,
        "-vcodec", "libx264", "-pix_fmt", "yuv420p",
        "-profile:v", "main", "-level", "3.1",
        "-movflags", "+faststart",
        h264_artifact_path
    ]
    print(f"Transcoding to H.264: {h264_artifact_path}")
    subprocess.run(cmd, check=True)
    
    import shutil
    shutil.copyfile(h264_artifact_path, h264_static_path)
    print(f"Copied to static: {h264_static_path}")
    print("DONE Video 1 processing!")

if __name__ == "__main__":
    main()
