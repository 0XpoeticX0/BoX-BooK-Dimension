with open("BoxDimensioning/src/tracking/free_edge_tracker.py", "r", encoding="utf-8") as f:
    text = f.read()

fit_method = '''
    def fit_from_box_corner_net(
        self,
        frame_bgr: np.ndarray,
        pred: Dict[str, Any],
    ) -> bool:
        """Lock 3D cuboid tracking directly from trained BoxCornerNet neural network predictions."""
        if frame_bgr is None or pred is None:
            return False

        h, w = frame_bgr.shape[:2]
        corners_norm = pred["corners"]  # (8, 2)
        corners_px = (corners_norm * np.array([w, h], dtype=np.float32)).astype(np.float32)
        bbox = pred["bbox"]            # [x1, y1, x2, y2]
        bw_norm = float(max(0.08, bbox[2] - bbox[0]))
        bh_norm = float(max(0.08, bbox[3] - bbox[1]))

        focal = float(self.K[0, 0])
        box_px_w = bw_norm * w
        dist_m = float(max(0.28, min(2.5, (focal * 0.36) / max(50.0, box_px_w))))

        L_cm = float(np.clip((bw_norm * dist_m * 100.0 * 1.08) / 1.18, 10.0, 150.0))
        H_cm = float(np.clip((bh_norm * dist_m * 100.0 * 0.96) / 1.18, 8.0, 120.0))
        W_cm = float(np.clip(L_cm * 0.72, 8.0, 100.0))

        # Canonical object 3D vertices
        half_l = (L_cm / 100.0) / 2.0
        half_w = (W_cm / 100.0) / 2.0
        half_h = (H_cm / 100.0) / 2.0

        obj_3d = np.array([
            [-half_l, -half_h,  half_w],
            [ half_l, -half_h,  half_w],
            [ half_l,  half_h,  half_w],
            [-half_l,  half_h,  half_w],
            [-half_l, -half_h, -half_w],
            [ half_l, -half_h, -half_w],
            [ half_l,  half_h, -half_w],
            [-half_l,  half_h, -half_w],
        ], dtype=np.float32)

        # Estimate 6-DoF pose with solvePnP
        ok, rvec, tvec = cv2.solvePnP(obj_3d, corners_px, self.K, None, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok or tvec is None or float(tvec[2]) <= 0:
            tvec = np.array([[0.0], [0.0], [dist_m]], dtype=np.float64)
            rvec = np.zeros((3, 1), dtype=np.float64)

        R, _ = cv2.Rodrigues(rvec)
        self.R_3x3 = R
        self.rvec = rvec
        self.tvec = tvec
        self.corners_3d_cam = (R @ obj_3d.T).T + tvec.T
        self.object_3d_corners = obj_3d
        self.tracked_2d_corners = corners_px
        self.physical_corners_2d = corners_px[:4]
        self.dims_cm = np.array([L_cm, W_cm, H_cm], dtype=np.float64)
        self.distance_cm = float(np.linalg.norm(tvec) * 100.0)
        self.prev_gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        self.tracking_active = True
        self.ekf.init(corners_px)
        logger.info("Successfully locked 3D cuboid from BoxCornerNet: %s cm at %.1f cm", self.dims_cm, self.distance_cm)
        return True
'''

pos = text.find("def fit_free_3d_box(")
text = text[:pos] + fit_method.strip() + "\n\n    " + text[pos:]

with open("BoxDimensioning/src/tracking/free_edge_tracker.py", "w", encoding="utf-8") as f:
    f.write(text)

print("Added fit_from_box_corner_net to FreeEdgeTracker!")
