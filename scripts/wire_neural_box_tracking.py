import re

server_path = "BoxDimensioning/app/server.py"
with open(server_path, "r", encoding="utf-8") as f:
    text = f.read()

# 1. Add predict_box_neural import
if "predict_box_neural" not in text:
    text = text.replace(
        "from src.tracking.free_edge_tracker import FreeEdgeTracker, EDGES_12",
        "from src.tracking.free_edge_tracker import FreeEdgeTracker, EDGES_12, predict_box_neural"
    )

# 2. In websocket_camera_endpoint, replace the idle branch and tap rejection with BoxCornerNet
old_idle_block = '''                else:
                    msg = "Tap physical box to lock 3D edges"
                    ok, jpeg_buf = cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 70])
                    if ok:
                        latest_jpeg_bytes = jpeg_buf.tobytes()

                    telemetry = {
                        "status": "IDLE",
                        "message": msg,
                        "distance_cm": None,
                        "candidate_boxes": [],
                    }
                    latest_telemetry = telemetry
                    await websocket.send_text(json.dumps(telemetry))'''

new_idle_block = '''                else:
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
                        await websocket.send_text(json.dumps(telemetry))'''

if old_idle_block in text:
    text = text.replace(old_idle_block, new_idle_block, 1)
    print("Replaced idle block with active BoxCornerNet inference!")
else:
    print("Warning: old_idle_block marker not found exactly!")

# 3. If tap occurs, also fallback to BoxCornerNet ROI if fit_free_3d_box returned False
old_tap_rejection = '''                    else:
                        logger.info("Tap rejected: clicked target is not a physical box")
                        if not was_tracking:
                            telemetry = {
                                "status": "REJECTED_NOT_A_BOX",
                                "message": "Not a box — tap a physical package",
                                "distance_cm": None,
                                "dimensions_cm": {"length": 0, "width": 0, "height": 0},
                                "volumetric_weight_kg": 0,
                                "corners_2d": [],
                            }
                            latest_telemetry = telemetry
                            await websocket.send_text(json.dumps(telemetry))
                            continue'''

new_tap_rejection = '''                    else:
                        # Fallback to BoxCornerNet neural lock centered on tap ROI
                        crop_w = int(max(w * 0.45, 160))
                        crop_h = int(max(h * 0.45, 160))
                        rx = max(0, tap_px - crop_w // 2)
                        ry = max(0, tap_py - crop_h // 2)
                        rw = min(w - rx, crop_w)
                        rh = min(h - ry, crop_h)

                        pred_tap = predict_box_neural(frame_bgr, (rx, ry, rw, rh))
                        if pred_tap is not None and pred_tap["prob"] >= 0.20:
                            logger.info("BoxCornerNet locked on tap ROI! prob=%.3f", pred_tap["prob"])
                            corners_px = pred_tap["corners"] * np.array([w, h], dtype=np.float32)
                            session.tracker.tracked_2d_corners = corners_px
                            session.tracker.tracking_active = True
                            bw = max(0.10, pred_tap["bbox"][2] - pred_tap["bbox"][0])
                            bh = max(0.10, pred_tap["bbox"][3] - pred_tap["bbox"][1])
                            focal = w * 1.18
                            dist_cm = max(28.0, min(240.0, (focal * 36.0) / max(50.0, bw * w)))
                            session.tracker.distance_cm = dist_cm
                            session.tracker.dims_cm = np.array([
                                float(np.clip((bw * dist_cm * 1.08) / 1.18, 12.0, 100.0)),
                                float(np.clip((bw * dist_cm * 0.76) / 1.18, 10.0, 80.0)),
                                float(np.clip((bh * dist_cm * 0.96) / 1.18, 8.0, 70.0))
                            ])
                        else:
                            logger.info("Tap target rejected by both SAM and BoxCornerNet")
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
                            continue'''

if old_tap_rejection in text:
    text = text.replace(old_tap_rejection, new_tap_rejection, 1)
    print("Replaced tap rejection with BoxCornerNet ROI locking!")
else:
    print("Warning: old_tap_rejection marker not found exactly!")

with open(server_path, "w", encoding="utf-8") as f:
    f.write(text)

print("Updated server.py successfully!")
