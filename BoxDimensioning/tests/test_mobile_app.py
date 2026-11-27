"""
Unit & Integration tests for Box Dimensioning Mobile Web & PWA App.
"""

import io
import pytest
import numpy as np
import cv2
from fastapi.testclient import TestClient
from app.main import app

@pytest.fixture
def client():
    return TestClient(app)

def test_homepage(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "BoxDim" in response.text

def test_viva_dashboard(client):
    response = client.get("/viva")
    assert response.status_code == 200
    assert "Live Viva" in response.text
    response_dash = client.get("/dashboard")
    assert response_dash.status_code == 200
    assert "Three.js" in response_dash.text or "threeContainer" in response_dash.text

def test_manifest_json(client):
    response = client.get("/manifest.json")
    assert response.status_code == 200
    data = response.json()
    assert data["short_name"] == "BoxDim AI"
    assert data["display"] == "standalone"

def test_service_worker(client):
    response = client.get("/service-worker.js")
    assert response.status_code == 200
    assert "boxdim-pwa" in response.text

def test_api_status(client):
    response = client.get("/api/status")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "online"
    assert "local_ip" in data

def test_api_sample(client):
    response = client.get("/api/sample")
    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert "dimensions" in data
    assert data["dimensions"]["length_cm"] > 0
    assert data["volumetric_weight_kg"] > 0
    assert data["wireframe_image"].startswith("data:image/jpeg;base64,")

def test_api_dimension_single(client):
    # Create synthetic test package image
    img = np.full((480, 640, 3), 128, dtype=np.uint8)
    cv2.rectangle(img, (150, 100), (450, 350), (200, 150, 100), -1)
    
    # Encode as JPEG
    _, buf = cv2.imencode(".jpg", img)
    files = {"image": ("test.jpg", buf.tobytes(), "image/jpeg")}
    data = {"actual_weight_kg": "1.5"}

    response = client.post("/api/dimension/single", files=files, data=data)
    assert response.status_code == 200
    result = response.json()
    assert result["success"] is True
    assert "dimensions" in result
    assert result["volumetric_weight_kg"] > 0
    assert result["billable_weight_kg"] > 0
    assert "wireframe_image" in result

def test_api_dimension_multiview(client):
    # Create two synthetic frames
    img1 = np.full((480, 640, 3), 120, dtype=np.uint8)
    cv2.rectangle(img1, (160, 100), (440, 360), (220, 160, 110), -1)
    _, buf1 = cv2.imencode(".jpg", img1)

    img2 = np.full((480, 640, 3), 120, dtype=np.uint8)
    cv2.rectangle(img2, (140, 100), (420, 360), (220, 160, 110), -1)
    _, buf2 = cv2.imencode(".jpg", img2)

    files = {
        "frame1": ("f1.jpg", buf1.tobytes(), "image/jpeg"),
        "frame2": ("f2.jpg", buf2.tobytes(), "image/jpeg"),
    }
    data = {"actual_weight_kg": "2.0", "baseline_cm": "15.0"}

    response = client.post("/api/dimension/multiview", files=files, data=data)
    assert response.status_code == 200
    result = response.json()
    assert result["success"] is True
    assert "dimensions" in result
    assert result["dimensions"]["length_cm"] > 0
    assert "wireframe_image" in result


def test_api_dimension_video(client, tmp_path):
    # Create a synthetic MP4 video
    video_file = tmp_path / "test_sweep.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(video_file), fourcc, 10.0, (640, 480))
    for i in range(15):
        frame = np.full((480, 640, 3), 100, dtype=np.uint8)
        # Moving box to simulate sweep
        shift = i * 2
        cv2.rectangle(frame, (160 + shift, 100), (440 + shift, 360), (200, 150, 100), -1)
        out.write(frame)
    out.release()

    with open(video_file, "rb") as f:
        files = {"video": ("sweep.mp4", f.read(), "video/mp4")}

    response = client.post("/api/dimension/video", files=files, data={"actual_weight_kg": "1.5"})
    assert response.status_code == 200
    res = response.json()
    assert res["success"] is True
    assert "dimensions" in res
    assert res["dimensions"]["length_cm"] > 0
    assert "object_identification" in res
    assert res["volumetric_weight_kg"] > 0
    assert "wireframe_image" in res


def test_api_detect_objects(client):
    img = np.full((480, 640, 3), 128, dtype=np.uint8)
    # Draw two distinct package boxes
    cv2.rectangle(img, (80, 100), (280, 350), (220, 160, 110), -1)
    cv2.rectangle(img, (360, 120), (580, 370), (180, 130, 90), -1)

    _, buf = cv2.imencode(".jpg", img)
    files = {"image": ("scene.jpg", buf.tobytes(), "image/jpeg")}

    response = client.post("/api/detect/objects", files=files)
    assert response.status_code == 200
    res = response.json()
    assert res["success"] is True
    assert "objects" in res
    assert len(res["objects"]) >= 1
    assert "distance_m" in res["objects"][0]
    assert "norm_x" in res["objects"][0]


def test_api_track_object(client):
    img = np.full((480, 640, 3), 128, dtype=np.uint8)
    cv2.rectangle(img, (150, 100), (450, 350), (200, 150, 100), -1)

    _, buf = cv2.imencode(".jpg", img)
    files = {"image": ("target.jpg", buf.tobytes(), "image/jpeg")}
    data = {"tap_x": "0.45", "tap_y": "0.50", "actual_weight_kg": "1.2"}

    response = client.post("/api/track/object", files=files, data=data)
    assert response.status_code == 200
    res = response.json()
    assert res["success"] is True
    assert "dimensions" in res
    assert res["dimensions"]["length_cm"] > 0
    assert "target" in res
    assert res["target"]["tracking_status"] == "LOCKED"
    assert "wireframe_image" in res
    assert "point_cloud" in res


def test_api_track_object_no_box(client):
    # Completely uniform blank wall / floor with no box
    img = np.full((480, 640, 3), 128, dtype=np.uint8)

    _, buf = cv2.imencode(".jpg", img)
    files = {"image": ("blank.jpg", buf.tobytes(), "image/jpeg")}
    data = {"tap_x": "0.50", "tap_y": "0.50"}

    response = client.post("/api/track/object", files=files, data=data)
    assert response.status_code == 200
    res = response.json()
    assert res["success"] is False
    assert res["accepted"] is False
    assert "NO_PACKAGE_DETECTED" in res["reason_codes"]
    assert res["target"]["tracking_status"] == "NO_OBJECT_FOUND"



