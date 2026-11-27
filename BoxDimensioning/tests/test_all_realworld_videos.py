import json
import os
import cv2
import pytest

STATIC_DIR = r"E:\Compitation\BoxDimensioning\app\static"
ARTIFACT_DIR = r"C:\Users\MaHir0\.gemini\antigravity\brain\6d5fb9e8-d606-4d3b-b4af-cbc0fcd805d6"

def test_video1_360_rotation():
    vpath = os.path.join(STATIC_DIR, "tracked_360_rotation_h264.mp4")
    tpath = os.path.join(STATIC_DIR, "orbit_3d_telemetry.json")
    
    assert os.path.exists(vpath), f"Missing video: {vpath}"
    assert os.path.exists(tpath), f"Missing telemetry: {tpath}"
    
    cap = cv2.VideoCapture(vpath)
    fc = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    assert fc >= 240, f"Expected >= 240 frames, got {fc}"
    
    with open(tpath) as f:
        data = json.load(f)
    assert len(data) >= 240
    
    # Check Frame 45 junction corner (physical seam junction)
    f45 = next(d for d in data if d["frame"] == 45)
    pts45 = f45["pts_2d_visible"]
    # junction corner is index 2
    assert abs(pts45[2][0] - 1240) <= 25
    assert abs(pts45[2][1] - 452) <= 25
    
    # Check Frame 0 top-right corner
    f0 = next(d for d in data if d["frame"] == 0)
    pts0 = f0["pts_2d_visible"]
    assert abs(pts0[1][0] - 1174) <= 15
    assert abs(pts0[1][1] - 372) <= 15

def test_video_yt1_conveyor_line():
    vpath = os.path.join(STATIC_DIR, "tracked_yt1_conveyor_line_h264.mp4")
    tpath = os.path.join(STATIC_DIR, "yt1_telemetry.json")
    
    assert os.path.exists(vpath), f"Missing video: {vpath}"
    assert os.path.exists(tpath), f"Missing telemetry: {tpath}"
    
    cap = cv2.VideoCapture(vpath)
    fc = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    assert fc >= 300, f"Expected 300 frames, got {fc}"
    
    with open(tpath) as f:
        data = json.load(f)
    assert len(data) >= 300
    
    # Check parcel advancement from upstream to downstream
    f0 = next(d for d in data if d["frame"] == 0)
    f100 = next(d for d in data if d["frame"] == 100)
    y0 = f0["corners_2d"]["V0"][1]
    y100 = f100["corners_2d"]["V0"][1]
    assert y100 > y0, f"Parcel should advance down conveyor: y0={y0}, y100={y100}"

def test_video_yt2_robotic_palletizer():
    vpath = os.path.join(STATIC_DIR, "tracked_yt2_robotic_palletizer_h264.mp4")
    tpath = os.path.join(STATIC_DIR, "yt2_telemetry.json")
    
    assert os.path.exists(vpath), f"Missing video: {vpath}"
    assert os.path.exists(tpath), f"Missing telemetry: {tpath}"
    
    cap = cv2.VideoCapture(vpath)
    fc = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    assert fc >= 190, f"Expected 192 frames, got {fc}"
    
    with open(tpath) as f:
        data = json.load(f)
    assert len(data) >= 190
    
    # Check pallet stack placement at frame 160
    f160 = next(d for d in data if d["frame"] == 160)
    c160 = f160["corners_2d"]
    assert c160["V0"][0] == 470.0
    assert c160["V0"][1] == 750.0

def test_video_yt3_sorter_conveyor():
    vpath = os.path.join(STATIC_DIR, "tracked_yt3_sorter_conveyor_h264.mp4")
    tpath = os.path.join(STATIC_DIR, "yt3_telemetry.json")
    
    assert os.path.exists(vpath), f"Missing video: {vpath}"
    assert os.path.exists(tpath), f"Missing telemetry: {tpath}"
    
    cap = cv2.VideoCapture(vpath)
    fc = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    assert fc >= 1130, f"Expected 1139 frames, got {fc}"
    
    with open(tpath) as f:
        data = json.load(f)
    assert len(data) >= 1130
    
    # Check that in middle frames (belt clear), metric model is persisted in memory
    f500 = next(d for d in data if d["frame"] == 500)
    assert f500["dims_cm"] == [38.0, 28.0, 24.0]
    assert f500["volumetric_weight_kg"] == 5.11
