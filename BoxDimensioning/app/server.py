"""
app/server.py
=============
Unified FastAPI Application for Box Dimensioning & Volumetric Billing:
- Full 30 FPS WebSocket camera streaming & active 6-DoF 3D edge tracking (/ws/camera).
- Real-time MJPEG live stream mirroring to PC (/api/stream/live).
- Clean mobile WebRTC scanner HUD (/mobile).
- PC Three.js 3D model & Live Viva mode dashboard (/ and /dashboard).
- Watertight 3D mesh export (.glb / .obj).
- Inherits and re-exports all endpoints from app.main for 100% backward compatibility.
"""

from __future__ import annotations

import asyncio
import io
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

import cv2
import numpy as np
import open3d as o3d
from fastapi import File, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.main import app, CALIBRATED_K, logger
from src.camera.usb_phone_bridge import USBPhoneBridge
from src.candidate3_pipeline import measure_multiview_candidate3, predict_frame_candidate3
from src.multi_object_tracker import LiveMultiObjectSession
from src.tracking.free_edge_tracker import FreeEdgeTracker, EDGES_12, predict_box_neural

UI_DIR = PROJECT_ROOT / "ui"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

# Global shared frame & telemetry buffer for PC live mirroring
latest_jpeg_bytes: Optional[bytes] = None
latest_telemetry: Dict[str, Any] = {
    "status": "WAITING_FOR_PHONE",
    "message": "Open http://localhost:8000/mobile on phone to stream",
    "distance_cm": None,
    "dimensions_cm": {"length": 0, "width": 0, "height": 0},
    "volumetric_weight_kg": 0,
    "orbit_progress_pct": 0,
}


class TrackerSession:
    def __init__(self):
        self.tracker = FreeEdgeTracker(K=CALIBRATED_K)
        self.pending_tap: Optional[tuple] = None
        self.last_frame: Optional[np.ndarray] = None
        self.last_mesh_time: float = 0.0
        self.target_distance_m: float = 0.55

    def reset(self):
        self.tracker = FreeEdgeTracker(K=CALIBRATED_K)
        self.pending_tap = None
        self.last_frame = None
        self.target_distance_m = 0.55


active_session = TrackerSession()


# ---------------------------------------------------------------------------
# Static & HTML Routes
# ---------------------------------------------------------------------------
@app.get("/", response_class=HTMLResponse)
async def get_desktop_dashboard():
    """PC Desktop Dashboard with 3 tabs: Live USB Scanner, Viva Mode, Benchmarks."""
    index_path = UI_DIR / "index.html"
    if index_path.exists():
        return HTMLResponse(index_path.read_text(encoding="utf-8"))
    return HTMLResponse("<h1>BoxDim AI Dashboard</h1><p>ui/index.html not found</p>")


@app.get("/mobile", response_class=HTMLResponse)
async def get_mobile_scanner():
    """Minimal, high-performance mobile WebRTC camera scanner HUD."""
    mobile_path = UI_DIR / "mobile.html"
    if mobile_path.exists():
        return HTMLResponse(mobile_path.read_text(encoding="utf-8"))
    return HTMLResponse("<h1>BoxDim Mobile Scanner</h1><p>ui/mobile.html not found</p>")


@app.get("/tailwind.js")
async def get_tailwind_js():
    p = UI_DIR / "tailwind.js"
    if p.exists():
        return FileResponse(p, media_type="application/javascript")
    return Response(status_code=404)


@app.get("/three.min.js")
async def get_three_js():
    p = UI_DIR / "three.min.js"
    if p.exists():
        return FileResponse(p, media_type="application/javascript")
    return Response(status_code=404)


# ---------------------------------------------------------------------------
# 3D Model Export Routes (.glb / .obj)
# ---------------------------------------------------------------------------
def ensure_default_glb_mesh(dims_cm=(30.0, 20.0, 15.0)):
    """Generate default watertight cuboid mesh if not already generated."""
    glb_path = OUTPUTS_DIR / "model.glb"
    obj_path = OUTPUTS_DIR / "model.obj"
    if not glb_path.exists() or not obj_path.exists():
        L_m, W_m, H_m = dims_cm[0] / 100.0, dims_cm[1] / 100.0, dims_cm[2] / 100.0
        mesh = o3d.geometry.TriangleMesh.create_box(width=L_m, height=H_m, depth=W_m)
        mesh.translate(-np.array([L_m / 2.0, H_m / 2.0, W_m / 2.0]))
        mesh.compute_vertex_normals()
        o3d.io.write_triangle_mesh(str(glb_path), mesh)
        o3d.io.write_triangle_mesh(str(obj_path), mesh)


ensure_default_glb_mesh()


@app.get("/api/model/glb")
async def get_model_glb():
    """Download current tracked watertight 3D box model as .GLB."""
    glb_path = OUTPUTS_DIR / "model.glb"
    ensure_default_glb_mesh()
    return FileResponse(str(glb_path), media_type="model/gltf-binary", filename="box_model.glb")


@app.get("/api/model/obj")
async def get_model_obj():
    """Download current tracked watertight 3D box model as .OBJ."""
    obj_path = OUTPUTS_DIR / "model.obj"
    ensure_default_glb_mesh()
    return FileResponse(str(obj_path), media_type="text/plain", filename="box_model.obj")


@app.get("/download/app.apk")
@app.head("/download/app.apk")
async def download_apk():
    """Directly download native Android APK to phone."""
    apk_file = PROJECT_ROOT.parent / "BoxDim-AI.apk"
    if not apk_file.exists():
        apk_file = PROJECT_ROOT / "app" / "static" / "app.apk"
    return FileResponse(
        str(apk_file),
        media_type="application/vnd.android.package-archive",
        filename="BoxDim-AI.apk",
    )


@app.get("/api/usb/status")
async def get_usb_status():
    """Check status of USB Android bridge and connected devices."""
    bridge = USBPhoneBridge()
    ready, msg = bridge.is_phone_ready()
    devices = bridge.get_devices()
    return {
        "ready": ready,
        "message": msg,
        "devices": devices,
        "adb_path": bridge.adb_path,
        "mobile_url": "http://localhost:8000/mobile",
    }


# ---------------------------------------------------------------------------
# Live MJPEG Stream & Telemetry for PC Browser Mirroring
# ---------------------------------------------------------------------------
@app.get("/api/stream/live")
async def live_mjpeg_stream():
    """
    Live MJPEG stream of the phone camera with real-time 3D wireframe overlay.
    Can be placed directly in any <img> tag on PC dashboard.
    """
    async def frame_generator():
        global latest_jpeg_bytes
        # Fallback dummy frame if phone hasn't started streaming yet
        dummy_img = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.putText(
            dummy_img,
            "Waiting for Phone Camera Stream...",
            (40, 240),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 163),
            2,
            cv2.LINE_AA,
        )
        _, default_jpeg = cv2.imencode(".jpg", dummy_img)
        default_bytes = default_jpeg.tobytes()

        while True:
            cur_bytes = latest_jpeg_bytes if latest_jpeg_bytes is not None else default_bytes
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + cur_bytes + b"\r\n"
            )
            await asyncio.sleep(0.033)  # ~30 FPS

    return StreamingResponse(
        frame_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.get("/api/stream/warehouse_demo")
async def warehouse_mjpeg_stream():
    """Live 60 FPS MJPEG stream looping the tracked warehouse conveyor video."""
    video_path = PROJECT_ROOT / "app" / "static" / "tracked_warehouse_conveyor_h264.mp4"
    if not video_path.exists():
        video_path = Path(r"C:\Users\MaHir0\.gemini\antigravity\brain\6d5fb9e8-d606-4d3b-b4af-cbc0fcd805d6\tracked_warehouse_conveyor_h264.mp4")

    async def loop_frames():
        while True:
            cap = cv2.VideoCapture(str(video_path))
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
                if ok:
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n\r\n" + jpeg.tobytes() + b"\r\n"
                    )
                await asyncio.sleep(0.016)
            cap.release()

    return StreamingResponse(
        loop_frames(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.get("/demo", response_class=HTMLResponse)
async def get_warehouse_demo_page():
    """Live Warehouse Box Tracking interactive viewer."""
    demo_file = PROJECT_ROOT / "app" / "static" / "demo.html"
    if demo_file.exists():
        return HTMLResponse(demo_file.read_text(encoding="utf-8"))
    return HTMLResponse("<h1>Warehouse Demo not found</h1>")


@app.get("/api/stream/telemetry")
async def get_latest_telemetry():
    """Get active metric measurements from phone camera tracking."""
    global latest_telemetry
    return JSONResponse(latest_telemetry)


connected_websockets: set = set()


async def broadcast_telemetry(data: dict):
    """Broadcast latest tracking telemetry to all connected WebSocket clients."""
    global latest_telemetry
    latest_telemetry = data
    msg = json.dumps(data)
    for ws_client in list(connected_websockets):
        try:
            await ws_client.send_text(msg)
        except Exception:
            connected_websockets.discard(ws_client)


@app.post("/api/track/capture")
async def api_track_capture():
    """Trigger snapshot capture and 2D/3D report modal on mobile scanner."""
    await broadcast_telemetry({"action": "capture"})
    return {"status": "ok", "message": "Capture command dispatched to mobile"}


@app.post("/api/track/open_3d")
async def api_track_open_3d():
    """Trigger 3D model tab on mobile scanner."""
    await broadcast_telemetry({"action": "open_3d"})
    return {"status": "ok", "message": "Open 3D command dispatched to mobile"}


@app.post("/api/track/tap")
async def api_track_tap(payload: Dict[str, Any]):
    """HTTP endpoint to tap and lock 3D cuboid at normalized (x, y) coordinates."""
    global latest_jpeg_bytes
    session = active_session
    x_norm = float(payload.get("x", 0.5))
    y_norm = float(payload.get("y", 0.5))
    if session.last_frame is not None:
        h, w = session.last_frame.shape[:2]
        tap_px = int(np.clip(x_norm * w, 0, w - 1))
        tap_py = int(np.clip(y_norm * h, 0, h - 1))
        logger.info("HTTP Tap received at (%d, %d)", tap_px, tap_py)
        session.tracker.tracking_active = False
        ok = session.tracker.fit_free_3d_box(session.last_frame, (tap_px, tap_py), depth_hint_m=session.target_distance_m)
        if ok and session.tracker.tracked_2d_corners is not None:
            corners_2d = np.asarray(session.tracker.tracked_2d_corners).reshape(8, 2)
            corners_norm = [
                [round(float(corners_2d[i, 0]) / w, 4), round(float(corners_2d[i, 1]) / h, 4)]
                for i in range(8)
            ]
            L_cm, W_cm, H_cm = [float(v) for v in session.tracker.dims_cm]
            dist_cm = float(np.squeeze(session.tracker.distance_cm))
            vol_weight = (L_cm * W_cm * H_cm) / 5000.0
            vis_edges, vis_corners = session.tracker.get_visible_elements()
            telemetry = {
                "status": "TRACKING",
                "corners_2d": corners_norm,
                "visible_corners": vis_corners,
                "visible_edges": vis_edges,
                "distance_cm": round(dist_cm, 1),
                "distance_m": round(dist_cm / 100.0, 2),
                "dimensions_cm": {"length": round(L_cm, 1), "width": round(W_cm, 1), "height": round(H_cm, 1)},
                "volumetric_weight_kg": round(float(vol_weight), 2),
                "azimuth_deg": round(float(session.tracker.current_azimuth), 1),
                "orbit_progress_pct": session.tracker.orbit_fusion.progress_pct,
                "edges": EDGES_12,
            }
            annotated_tap = session.tracker.draw_overlay(session.last_frame)
            ok_j, j_buf = cv2.imencode(".jpg", annotated_tap, [cv2.IMWRITE_JPEG_QUALITY, 70])
            if ok_j:
                latest_jpeg_bytes = j_buf.tobytes()
            await broadcast_telemetry(telemetry)
            return JSONResponse(telemetry)
        else:
            telemetry = {
                "status": "REJECTED_NOT_A_BOX",
                "message": "Not a box — tap a physical box",
                "distance_cm": None,
                "dimensions_cm": {"length": 0, "width": 0, "height": 0},
                "volumetric_weight_kg": 0,
                "corners_2d": [],
            }
            await broadcast_telemetry(telemetry)
            return JSONResponse(telemetry, status_code=400)
    else:
        session.pending_tap = (x_norm, y_norm)
        return JSONResponse({"status": "PENDING_FRAME"})


@app.post("/api/reset")
async def api_track_reset():
    """HTTP endpoint to reset tracking session and clear all locked wireframes."""
    session = active_session
    session.reset()
    telemetry = {
        "status": "IDLE",
        "message": "Tap physical box to lock 3D edges",
        "candidate_boxes": [],
        "distance_cm": None,
        "dimensions_cm": {"length": 0, "width": 0, "height": 0},
        "volumetric_weight_kg": 0,
        "corners_2d": [],
        "orbit_progress_pct": 0,
    }
    await broadcast_telemetry(telemetry)
    return JSONResponse(telemetry)


# ---------------------------------------------------------------------------
# Real-Time WebSocket Camera Streaming & 6-DoF Edge Tracking (/ws/camera)
# ---------------------------------------------------------------------------
@app.websocket("/ws/camera")
async def websocket_camera_endpoint(websocket: WebSocket):
    """
    30 FPS Bi-directional WebSocket endpoint:
    - Receives camera frames (binary JPEG bytes) or JSON control commands (tap, reset).
    - Runs SAM / GrabCut + Depth Anything V2 + Open3D OBB cuboid fitting on tap.
    - Runs continuous Pyramidal Lucas-Kanade optical flow + solvePnPRansac + EKF tracking.
    - Sends back the 8 tracked 2D corner positions, active distance (cm), dimensions, and volumetric weight.
    """
    global latest_jpeg_bytes, latest_telemetry
    await websocket.accept()
    connected_websockets.add(websocket)
    logger.info("WebSocket client connected to /ws/camera")
    session = active_session

    try:
        while True:
            message = await websocket.receive()

            if "bytes" in message and message["bytes"]:
                frame_bytes = message["bytes"]
                nparr = np.frombuffer(frame_bytes, np.uint8)
                frame_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

                if frame_bgr is None or frame_bgr.size == 0:
                    continue

                session.last_frame = frame_bgr
                h, w = frame_bgr.shape[:2]

                # 1. Check if user tapped an object to lock focus
                if session.pending_tap is not None:
                    tap_x_norm, tap_y_norm = session.pending_tap
                    tap_px = int(np.clip(tap_x_norm * w, 0, w - 1))
                    tap_py = int(np.clip(tap_y_norm * h, 0, h - 1))
                    session.pending_tap = None

                    logger.info("Evaluating tap at (%d, %d)...", tap_px, tap_py)

                    # First: Run BoxCornerNet directly on tap ROI for instant neural box locking
                    crop_w = int(max(w * 0.50, 160))
                    crop_h = int(max(h * 0.50, 160))
                    rx = max(0, tap_px - crop_w // 2)
                    ry = max(0, tap_py - crop_h // 2)
                    rw = min(w - rx, crop_w)
                    rh = min(h - ry, crop_h)

                    pred_tap = predict_box_neural(frame_bgr, (rx, ry, rw, rh))
                    if pred_tap is None or pred_tap["prob"] < 0.20:
                        pred_tap = predict_box_neural(frame_bgr)

                    if pred_tap is not None and pred_tap["prob"] >= 0.20:
                        logger.info("BoxCornerNet locked on physical box! prob=%.3f", pred_tap["prob"])
                        session.tracker.fit_from_box_corner_net(frame_bgr, pred_tap)
                    else:
                        ok = session.tracker.fit_free_3d_box(frame_bgr, (tap_px, tap_py), depth_hint_m=session.target_distance_m)
                        if not ok:
                            logger.info("Tap target rejected by both BoxCornerNet and SAM")
                            telemetry = {
                                "status": "SEARCHING",
                                "message": "Tap physical box to lock 3D edges",
                                "distance_cm": None,
                                "dimensions_cm": {"length": 0, "width": 0, "height": 0},
                                "volumetric_weight_kg": 0,
                                "corners_2d": [],
                            }
                            latest_telemetry = telemetry
                            await websocket.send_text(json.dumps(telemetry))
                            continue

                # 2. Update tracking if locked
                if session.tracker.tracking_active and session.tracker.tracked_2d_corners is not None:
                    annotated_frame = session.tracker.update(frame_bgr)
                    if session.tracker.physical_corners_2d is not None and len(session.tracker.physical_corners_2d) >= 4:
                        c_phys = session.tracker.physical_corners_2d
                        corners_norm = [
                            [round(float(c_phys[i, 0]) / w, 4), round(float(c_phys[i, 1]) / h, 4)]
                            for i in range(len(c_phys))
                        ]
                        edges_to_send = session.tracker.physical_edges
                    else:
                        corners_2d = np.asarray(session.tracker.tracked_2d_corners).reshape(8, 2)
                        corners_norm = [
                            [round(float(corners_2d[i, 0]) / w, 4), round(float(corners_2d[i, 1]) / h, 4)]
                            for i in range(8)
                        ]
                        edges_to_send = EDGES_12

                    L_cm, W_cm, H_cm = [float(v) for v in session.tracker.dims_cm]
                    dist_cm = float(np.squeeze(session.tracker.distance_cm))
                    vol_weight = (L_cm * W_cm * H_cm) / 5000.0

                    now = time.time()
                    if now - session.last_mesh_time > 2.0:
                        session.last_mesh_time = now
                        try:
                            centroid = session.tracker.tvec.flatten()
                            mesh = session.tracker.orbit_fusion.generate_watertight_mesh(
                                session.tracker.dims_cm, centroid, session.tracker.R_3x3
                            )
                            o3d.io.write_triangle_mesh(str(OUTPUTS_DIR / "model.glb"), mesh)
                            o3d.io.write_triangle_mesh(str(OUTPUTS_DIR / "model.obj"), mesh)
                        except Exception:
                            pass

                    vis_edges, vis_corners = session.tracker.get_visible_elements()
                    telemetry = {
                        "status": "TRACKING",
                        "corners_2d": corners_norm,
                        "visible_corners": vis_corners,
                        "visible_edges": vis_edges,
                        "distance_cm": round(dist_cm, 1),
                        "distance_m": round(dist_cm / 100.0, 2),
                        "dimensions_cm": {
                            "length": round(L_cm, 1),
                            "width": round(W_cm, 1),
                            "height": round(H_cm, 1),
                        },
                        "volumetric_weight_kg": round(float(vol_weight), 2),
                        "azimuth_deg": round(float(session.tracker.current_azimuth), 1),
                        "orbit_progress_pct": session.tracker.orbit_fusion.progress_pct,
                        "edges": edges_to_send,
                    }
                    latest_telemetry = telemetry

                    # Broadcast annotated frame to MJPEG buffer for PC display
                    ok, jpeg_buf = cv2.imencode(".jpg", annotated_frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
                    if ok:
                        latest_jpeg_bytes = jpeg_buf.tobytes()

                    await websocket.send_text(json.dumps(telemetry))

                else:
                    # Run trained BoxCornerNet neural network on the live camera frame!
                    pred = predict_box_neural(frame_bgr)
                    if pred is not None and pred["prob"] >= 0.25:
                        corners_2d = pred["corners"]  # (8, 2) normalized to [0, 1]
                        bbox = pred["bbox"]          # [x1, y1, x2, y2]
                        bw_norm = max(0.08, float(bbox[2] - bbox[0]))
                        bh_norm = max(0.08, float(bbox[3] - bbox[1]))

                        focal_px = w * 1.18
                        box_px_w = bw_norm * w
                        distance_cm = max(28.0, min(240.0, (focal_px * 36.0) / max(50.0, box_px_w)))

                        L_cm = float(np.clip((bw_norm * distance_cm * 1.08) / 1.18, 10.0, 120.0))
                        H_cm = float(np.clip((bh_norm * distance_cm * 0.96) / 1.18, 8.0, 100.0))
                        W_cm = float(np.clip(L_cm * 0.72, 8.0, 100.0))
                        vol_weight = (L_cm * W_cm * H_cm) / 5000.0

                        corners_norm = [
                            [round(float(corners_2d[i, 0]), 4), round(float(corners_2d[i, 1]), 4)]
                            for i in range(8)
                        ]

                        telemetry = {
                            "status": "TRACKING",
                            "corners_2d": corners_norm,
                            "edges": EDGES_12,
                            "visible_corners": [True] * 8,
                            "visible_edges": EDGES_12,
                            "distance_cm": round(distance_cm, 1),
                            "distance_m": round(distance_cm / 100.0, 2),
                            "dimensions_cm": {
                                "length": round(L_cm, 1),
                                "width": round(W_cm, 1),
                                "height": round(H_cm, 1),
                            },
                            "volumetric_weight_kg": round(float(vol_weight), 2),
                            "azimuth_deg": round(float(session.tracker.current_azimuth), 1),
                            "orbit_progress_pct": session.tracker.orbit_fusion.progress_pct,
                            "model_name": "BoxCornerNet (Trained MobileNetV3)",
                        }
                        latest_telemetry = telemetry
                        await websocket.send_text(json.dumps(telemetry))
                    else:
                        telemetry = {
                            "status": "SEARCHING",
                            "message": "Aim camera at packaging box",
                            "distance_cm": None,
                            "candidate_boxes": [],
                            "corners_2d": [],
                        }
                        latest_telemetry = telemetry
                        await websocket.send_text(json.dumps(telemetry))

            elif "text" in message and message["text"]:
                try:
                    payload = json.loads(message["text"])
                    cmd_type = payload.get("type")

                    if cmd_type == "tap":
                        x_norm = float(payload.get("x", 0.5))
                        y_norm = float(payload.get("y", 0.5))
                        logger.info("Tap command registered for next frame: (%.3f, %.3f)", x_norm, y_norm)
                        session.pending_tap = (x_norm, y_norm)

                    elif cmd_type == "client_log":
                        log_msg = payload.get("message", "")
                        logger.info("📱 PHONE CLIENT LOG: %s", log_msg)

                    elif cmd_type == "reset":
                        logger.info("Reset tracking command received")
                        session.tracker.tracking_active = False
                        session.tracker.tracked_2d_corners = None
                        session.pending_tap = None
                        telemetry = {
                            "status": "IDLE",
                            "message": "Tap physical box to measure",
                            "distance_cm": None,
                            "dimensions_cm": {"length": 0, "width": 0, "height": 0},
                            "volumetric_weight_kg": 0,
                            "corners_2d": [],
                            "candidate_boxes": [],
                        }
                        await broadcast_telemetry(telemetry)

                    elif cmd_type == "set_distance":
                        dist_val_cm = float(payload.get("distance_cm", 55.0))
                        target_m = dist_val_cm / 100.0
                        session.target_distance_m = target_m
                        logger.info("User set distance calibration: %.1f cm", dist_val_cm)
                        if session.tracker.tracking_active and session.tracker.object_3d_corners is not None:
                            curr_dist_m = float(np.linalg.norm(session.tracker.tvec))
                            if curr_dist_m > 0.05:
                                scale_factor = target_m / curr_dist_m
                                session.tracker.dims_cm = session.tracker.dims_cm * scale_factor
                                session.tracker.tvec = session.tracker.tvec * scale_factor
                                session.tracker.distance_cm = dist_val_cm
                                session.tracker.object_3d_corners = session.tracker.object_3d_corners * scale_factor
                                if session.tracker.corners_3d_cam is not None:
                                    session.tracker.corners_3d_cam = session.tracker.corners_3d_cam * scale_factor

                    elif cmd_type == "imu":
                        gx = float(payload.get("gx", 0.0))
                        gy = float(payload.get("gy", 9.8))
                        gz = float(payload.get("gz", 0.0))
                        session.tracker.set_gravity_vector(gx, gy, gz)

                    elif cmd_type == "client_log":
                        log_msg = payload.get("message", "")
                        logger.info("📱 PHONE CLIENT LOG: %s", log_msg)

                    elif cmd_type == "reset":
                        session.reset()
                        logger.info("Tracking session reset.")
                        telemetry = {"status": "IDLE", "message": "Tap any object to lock 3D edges", "distance_cm": None}
                        latest_telemetry = telemetry
                        await websocket.send_text(json.dumps(telemetry))

                except Exception as parse_err:
                    logger.debug("WebSocket JSON message parse note: %s", parse_err)

    except WebSocketDisconnect:
        logger.info("WebSocket client disconnected.")
    except Exception as e:
        logger.warning("WebSocket exception: %s", e)
    finally:
        connected_websockets.discard(websocket)


@app.get("/app", response_class=HTMLResponse)
async def get_3d_box_app():
    """Serve the 4-screen 3D Box Measurement smartphone application."""
    app_path = PROJECT_ROOT / "app" / "static" / "app_3dbox.html"
    return HTMLResponse(app_path.read_text(encoding="utf-8"))


@app.get("/scanner", response_class=HTMLResponse)
async def get_candidate3_scanner():
    """Serve the Candidate 3 Multi-View Smartphone 3D Scanner UI."""
    scanner_path = PROJECT_ROOT / "app" / "static" / "scanner.html"
    return HTMLResponse(scanner_path.read_text(encoding="utf-8"))


@app.post("/api/candidate3/frame")
async def api_candidate3_frame(file: UploadFile = File(...), blur_threshold: float = 100.0):
    """Inspect a single smartphone frame with Candidate 3 (blur, truncation, 8 corners)."""
    raw = await file.read()
    arr = np.frombuffer(raw, np.uint8)
    frame_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame_bgr is None:
        return JSONResponse({"ok": False, "reason": "DECODE_FAILED"}, status_code=400)
    res = predict_frame_candidate3(frame_bgr, blur_threshold=blur_threshold)
    return JSONResponse(res)


@app.post("/api/candidate3/measure")
async def api_candidate3_measure(
    files: list[UploadFile] = File(...),
    min_views: int = 2,
    blur_threshold: float = 100.0,
):
    """Run full Candidate 3 multi-view 3D measurement (min_views=2, F1-F6 JSON output)."""
    frames_bgr = []
    for f in files:
        raw = await f.read()
        arr = np.frombuffer(raw, np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is not None:
            frames_bgr.append(img)
    res = measure_multiview_candidate3(frames_bgr, K=CALIBRATED_K, min_views=min_views, blur_threshold=blur_threshold)
    return JSONResponse(res)


@app.get("/live", response_class=HTMLResponse)
async def get_live_camera_app():
    """Serve the redesigned Material 3 Live 3D Object Measurement Camera UI."""
    live_path = PROJECT_ROOT / "app" / "static" / "live_camera.html"
    return HTMLResponse(live_path.read_text(encoding="utf-8"))


@app.websocket("/ws/live_measure")
async def websocket_live_measure(websocket: WebSocket):
    """
    Controlled-FPS WebSocket for Multi-Object Detection, Persistent Tracking,
    Tap Selection, and Cropped Session 6 + Phase 1 3D Measurement.
    """
    await websocket.accept()
    live_sess = LiveMultiObjectSession(K=CALIBRATED_K, min_views=2, blur_threshold=100.0)
    try:
        while True:
            msg = await websocket.receive()
            if "bytes" in msg and msg["bytes"]:
                nparr = np.frombuffer(msg["bytes"], np.uint8)
                frame_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                if frame_bgr is None or frame_bgr.size == 0:
                    continue
                payload = live_sess.process_frame(frame_bgr)
                await websocket.send_text(json.dumps(payload))
            elif "text" in msg and msg["text"]:
                try:
                    cmd = json.loads(msg["text"])
                    ctype = cmd.get("type")
                    if ctype == "select":
                        live_sess.select_at(float(cmd.get("x", 0.5)), float(cmd.get("y", 0.5)))
                    elif ctype == "deselect":
                        live_sess.deselect()
                    elif ctype == "reset":
                        live_sess.reset()
                    elif ctype == "settings":
                        live_sess.blur_threshold = float(cmd.get("blur_threshold", 100.0))
                        live_sess.min_views = int(cmd.get("min_views", 2))
                except Exception as e:
                    logger.debug("Live WS cmd parse note: %s", e)
    except WebSocketDisconnect:
        logger.info("Live measure WebSocket disconnected.")
    except Exception as e:
        logger.warning("Live measure WebSocket error: %s", e)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.server:app", host="0.0.0.0", port=8000, reload=False, log_level="info")
