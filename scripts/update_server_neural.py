with open("BoxDimensioning/app/server.py", "r", encoding="utf-8") as f:
    text = f.read()

# Replace the tap handling block
old_tap_block = '''                # 1. Check if user tapped an object to lock focus
                if session.pending_tap is not None:
                    tap_x_norm, tap_y_norm = session.pending_tap
                    tap_px = int(np.clip(tap_x_norm * w, 0, w - 1))
                    tap_py = int(np.clip(tap_y_norm * h, 0, h - 1))
                    session.pending_tap = None

                    logger.info("Evaluating tap at (%d, %d)...", tap_px, tap_py)
                    was_tracking = session.tracker.tracking_active
                    ok = session.tracker.fit_free_3d_box(frame_bgr, (tap_px, tap_py), depth_hint_m=session.target_distance_m)
                    if ok:
                        logger.info("Physical box locked successfully: %s cm", session.tracker.dims_cm)
                        try:
                            centroid = session.tracker.tvec.flatten()
                            mesh = session.tracker.orbit_fusion.generate_watertight_mesh(
                                session.tracker.dims_cm, centroid, session.tracker.R_3x3
                            )
                            o3d.io.write_triangle_mesh(str(OUTPUTS_DIR / "model.glb"), mesh)
                            o3d.io.write_triangle_mesh(str(OUTPUTS_DIR / "model.obj"), mesh)
                        except Exception as me:
                            logger.debug("Mesh export note: %s", me)
                    else:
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

new_tap_block = '''                # 1. Check if user tapped an object to lock focus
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
                            continue'''

if old_tap_block in text:
    text = text.replace(old_tap_block, new_tap_block, 1)
    print("Replaced tap block with robust BoxCornerNet priority!")
else:
    print("Warning: old_tap_block not found exactly!")

with open("BoxDimensioning/app/server.py", "w", encoding="utf-8") as f:
    f.write(text)

print("Updated BoxDimensioning/app/server.py successfully!")
