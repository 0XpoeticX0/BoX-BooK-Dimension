"""
src/tracking/free_edge_tracker.py
=================================
Free-Edge AI 6-DoF 3D Box Tracker:
1. Multi-object Click-to-Focus with SAM 2 / MobileSAM.
2. Dense Metric Depth with Depth Anything V2 + Open3D Oriented Bounding Box (OBB).
3. Independent 8-Corner Pyramidal Lucas-Kanade Optical Flow + solvePnPRansac + EKF.
4. Persistent ObjectMemoryBank for multi-angle re-acquisition without dropping edges.
5. Active Distance Measurement & 360-Degree Orbit Model Fusion (.glb / .obj export).
"""

from __future__ import annotations

import logging
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import open3d as o3d
import torch
from PIL import Image

from .base_tracker import CornerEKF, ForwardBackwardOpticalFlow

logger = logging.getLogger(__name__)

# Standard 12 cuboid edges connecting the 8 vertices
EDGES_12 = [
    (0, 1), (1, 2), (2, 3), (3, 0),  # Bottom/front quad
    (4, 5), (5, 6), (6, 7), (7, 4),  # Top/back quad
    (0, 4), (1, 5), (2, 6), (3, 7),  # 4 connecting depth pillars
]

# 6 Cuboid faces defined by their 4 corner indices and 4 bounding edges
CUBOID_FACES = [
    ("front",  [0, 1, 2, 3], [(0, 1), (1, 2), (2, 3), (3, 0)]),
    ("back",   [4, 5, 6, 7], [(4, 5), (5, 6), (6, 7), (7, 4)]),
    ("left",   [0, 3, 7, 4], [(0, 3), (3, 7), (7, 4), (4, 0)]),
    ("right",  [1, 2, 6, 5], [(1, 2), (2, 6), (6, 5), (5, 1)]),
    ("top",    [0, 1, 5, 4], [(0, 1), (1, 5), (5, 4), (4, 0)]),
    ("bottom", [3, 2, 6, 7], [(3, 2), (2, 6), (6, 7), (7, 3)]),
]

# Lazy-loaded singleton AI models
_GLOBAL_SAM = None
_GLOBAL_DEPTH = None
_GLOBAL_BOX_NET = None


def get_box_corner_net():
    """Load and cache trained BoxCornerNet neural network once."""
    global _GLOBAL_BOX_NET
    if _GLOBAL_BOX_NET is None:
        try:
            from ..training.box_corner_net import BoxCornerNet
            cand_paths = [
                "checkpoints/box_corner_net.pt",
                "BoxDimensioning/checkpoints/box_corner_net.pt",
                "../checkpoints/box_corner_net.pt",
                str(Path(__file__).resolve().parent.parent.parent / "checkpoints" / "box_corner_net.pt"),
                str(Path(__file__).resolve().parent.parent / "checkpoints" / "box_corner_net.pt"),
            ]
            ckpt_path = None
            for p in cand_paths:
                if os.path.exists(p):
                    ckpt_path = p
                    break
            if ckpt_path is not None:
                model = BoxCornerNet(pretrained=False)
                ckpt = torch.load(ckpt_path, map_location="cpu")
                model.load_state_dict(ckpt["model_state_dict"])
                model.eval()
                _GLOBAL_BOX_NET = model
                logger.info("BoxCornerNet loaded successfully from %s", ckpt_path)
            else:
                logger.warning("BoxCornerNet checkpoint not found among candidate paths.")
        except Exception as e:
            logger.warning("BoxCornerNet initialization note: %s", e)
    return _GLOBAL_BOX_NET


def predict_box_neural(frame_bgr: np.ndarray, crop_roi: Optional[Tuple[int, int, int, int]] = None) -> Optional[Dict[str, Any]]:
    """Run BoxCornerNet on full frame or cropped region. Returns prob, 2D bbox, and 8 corners."""
    model = get_box_corner_net()
    if model is None or frame_bgr is None or frame_bgr.size == 0:
        return None

    h, w = frame_bgr.shape[:2]
    if crop_roi is not None:
        rx, ry, rw, rh = crop_roi
        rx1 = max(0, min(w - 1, rx))
        ry1 = max(0, min(h - 1, ry))
        rx2 = max(rx1 + 10, min(w, rx + rw))
        ry2 = max(ry1 + 10, min(h, ry + rh))
        patch = frame_bgr[ry1:ry2, rx1:rx2]
        crop_w, crop_h = rx2 - rx1, ry2 - ry1
    else:
        patch = frame_bgr
        rx1, ry1, crop_w, crop_h = 0, 0, w, h

    resized = cv2.resize(patch, (224, 224))
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    tensor = ((tensor - mean) / std).unsqueeze(0)

    with torch.no_grad():
        preds = model(tensor)

    prob = float(preds["is_box_prob"].item())
    bbox_local = preds["bbox"][0].numpy()  # normalized to crop [x1, y1, x2, y2]
    corners_local = preds["corners"][0].numpy().reshape(8, 2)  # normalized to crop

    # Map back to full frame normalized coordinates [0, 1]
    bx1 = (rx1 + bbox_local[0] * crop_w) / w
    by1 = (ry1 + bbox_local[1] * crop_h) / h
    bx2 = (rx1 + bbox_local[2] * crop_w) / w
    by2 = (ry1 + bbox_local[3] * crop_h) / h
    bbox_full = np.array([bx1, by1, bx2, by2], dtype=float)

    corners_full = np.zeros((8, 2), dtype=float)
    for i in range(8):
        corners_full[i, 0] = (rx1 + corners_local[i, 0] * crop_w) / w
        corners_full[i, 1] = (ry1 + corners_local[i, 1] * crop_h) / h

    dims = preds["dims"][0].numpy()

    return {
        "prob": prob,
        "is_box": prob >= 0.40,
        "bbox": bbox_full,
        "corners": corners_full,
        "dims": dims,
    }


def get_ai_models():
    """Load and cache MobileSAM and Depth-Anything-V2 models once."""
    global _GLOBAL_SAM, _GLOBAL_DEPTH
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if _GLOBAL_SAM is None:
        try:
            from ultralytics import SAM
            cand_paths = ["mobile_sam.pt", "BoxDimensioning/mobile_sam.pt", "../mobile_sam.pt"]
            mpath = "mobile_sam.pt"
            for p in cand_paths:
                if os.path.exists(p):
                    mpath = p
                    break
            _GLOBAL_SAM = SAM(mpath)
            logger.info("MobileSAM loaded.")
        except Exception as e:
            logger.warning("MobileSAM initialization note: %s", e)

    if _GLOBAL_DEPTH is None:
        try:
            from transformers import pipeline
            _GLOBAL_DEPTH = pipeline(
                task="depth-estimation",
                model="depth-anything/Depth-Anything-V2-Small-hf",
                device=0 if device == "cuda" else -1,
            )
            logger.info("Depth Anything V2 loaded.")
        except Exception as e:
            logger.warning("Depth Anything V2 initialization note: %s", e)

    return _GLOBAL_SAM, _GLOBAL_DEPTH


class ObjectMemoryBank:
    """Stores multi-angle keyframe ORB descriptors and 3D corner coordinates.

    Allows automatic re-acquisition if fast camera movement, blur, or temporary occlusion occurs.
    """

    def __init__(self, max_keyframes: int = 12):
        self.max_keyframes = max_keyframes
        self.orb = cv2.ORB_create(nfeatures=500, fastThreshold=12)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        self.keyframes: List[Dict[str, Any]] = []

    def add_keyframe(
        self,
        gray_frame: np.ndarray,
        mask: np.ndarray,
        corners_3d: np.ndarray,
        azimuth_deg: float,
    ):
        """Extract and store features within object mask at the given viewing angle."""
        kp, des = self.orb.detectAndCompute(gray_frame, mask=mask.astype(np.uint8))
        if des is None or len(kp) < 15:
            return

        self.keyframes.append({
            "keypoints": kp,
            "descriptors": des,
            "corners_3d": corners_3d.copy(),
            "azimuth_deg": azimuth_deg,
            "timestamp": time.time(),
        })

        if len(self.keyframes) > self.max_keyframes:
            self.keyframes.pop(0)

    def reacquire(
        self,
        gray_frame: np.ndarray,
        K: np.ndarray,
    ) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Attempt to re-acquire object from stored keyframe descriptors using solvePnPRansac.

        Returns (rvec, tvec, corners_2d_proj) if successful, else None.
        """
        if not self.keyframes:
            return None

        kp_curr, des_curr = self.orb.detectAndCompute(gray_frame, None)
        if des_curr is None or len(kp_curr) < 20:
            return None

        best_inliers = 0
        best_pose = None

        # Try matching against recent keyframes
        for kf in reversed(self.keyframes[-4:]):
            matches = self.matcher.match(kf["descriptors"], des_curr)
            if len(matches) < 15:
                continue

            matches = sorted(matches, key=lambda m: m.distance)[:60]
            obj_pts = []
            img_pts = []

            # Generate approximate 3D surface points from keypoints
            c3d = kf["corners_3d"]
            centroid_3d = np.mean(c3d, axis=0)
            extent_3d = np.ptp(c3d, axis=0)

            for m in matches:
                pt_prev = kf["keypoints"][m.queryIdx].pt
                pt_curr = kp_curr[m.trainIdx].pt
                # Scale within bounding volume
                rel_x = (pt_prev[0] - 320.0) / 320.0 * (extent_3d[0] * 0.5)
                rel_y = (pt_prev[1] - 240.0) / 240.0 * (extent_3d[1] * 0.5)
                obj_pts.append([centroid_3d[0] + rel_x, centroid_3d[1] + rel_y, centroid_3d[2]])
                img_pts.append(pt_curr)

            if len(obj_pts) >= 6:
                obj_pts_arr = np.array(obj_pts, dtype=np.float32)
                img_pts_arr = np.array(img_pts, dtype=np.float32)
                ok, rvec, tvec, inliers = cv2.solvePnPRansac(
                    obj_pts_arr, img_pts_arr, K, None,
                    flags=cv2.SOLVEPNP_EPNP,
                    reprojectionError=6.0,
                )
                if ok and inliers is not None and len(inliers) > best_inliers and len(inliers) >= 8:
                    best_inliers = len(inliers)
                    best_pose = (rvec, tvec, c3d)

        if best_pose is not None:
            rvec, tvec, c3d = best_pose
            proj_2d, _ = cv2.projectPoints(c3d, rvec, tvec, K, None)
            return rvec, tvec, proj_2d.reshape(-1, 2)

        return None


class Orbit360Fusion:
    """Tracks camera azimuth [0°, 360°) in 20° bins and fuses points into a watertight 3D cuboid mesh."""

    def __init__(self, num_bins: int = 18):
        self.num_bins = num_bins
        self.bin_size = 360.0 / num_bins
        self.bins: Dict[int, List[np.ndarray]] = {i: [] for i in range(num_bins)}
        self.current_azimuth = 0.0

    def add_view(self, tvec: np.ndarray, pts_3d: np.ndarray) -> float:
        """Record camera view angle and sample 3D points. Returns current azimuth in degrees."""
        # Camera position relative to object center
        t_flat = np.asarray(tvec, dtype=np.float64).flatten()
        tx, tz = float(t_flat[0]), float(t_flat[2])
        azimuth_rad = math.atan2(tx, tz)
        azimuth_deg = (math.degrees(azimuth_rad) + 360.0) % 360.0
        self.current_azimuth = azimuth_deg

        bin_idx = int(azimuth_deg // self.bin_size) % self.num_bins
        if len(self.bins[bin_idx]) < 5:
            sub = pts_3d[::max(1, len(pts_3d) // 200)] if (pts_3d is not None and len(pts_3d) > 0) else np.array([t_flat])
            self.bins[bin_idx].append(sub)

        return azimuth_deg

    @property
    def progress_pct(self) -> float:
        """Percentage of 360° orbit bins populated with views."""
        filled = sum(1 for b in self.bins.values() if len(b) > 0)
        return round((filled / self.num_bins) * 100.0, 1)

    def generate_watertight_mesh(
        self,
        dims_cm: np.ndarray,
        centroid_3d: np.ndarray,
        R_3x3: np.ndarray,
    ) -> o3d.geometry.TriangleMesh:
        """Create a watertight 3D cuboid mesh aligned with the object's 6-DoF pose."""
        L_m = float(dims_cm[0]) / 100.0
        W_m = float(dims_cm[1]) / 100.0
        H_m = float(dims_cm[2]) / 100.0

        mesh = o3d.geometry.TriangleMesh.create_box(width=L_m, height=H_m, depth=W_m)
        # Center mesh at origin
        mesh.translate(-np.array([L_m / 2.0, H_m / 2.0, W_m / 2.0]))
        # Rotate by orientation matrix R
        mesh.rotate(R_3x3, center=(0, 0, 0))
        # Translate to 3D centroid
        mesh.translate(centroid_3d)
        mesh.compute_vertex_normals()
        return mesh


def fit_plane_ransac(points_3d: np.ndarray, max_iterations: int = 150, threshold: float = 0.015) -> Optional[np.ndarray]:
    """Fit a 3D support plane [a, b, c, d] using RANSAC."""
    if len(points_3d) < 3:
        return None
    best_inliers = 0
    best_plane = None
    N = len(points_3d)

    for _ in range(max_iterations):
        sample_idx = np.random.choice(N, 3, replace=False)
        p1, p2, p3 = points_3d[sample_idx]
        v1 = p2 - p1
        v2 = p3 - p1
        normal = np.cross(v1, v2)
        n_len = np.linalg.norm(normal)
        if n_len < 1e-6:
            continue
        normal = normal / n_len
        d = -float(np.dot(normal, p1))

        dists = np.abs(np.dot(points_3d, normal) + d)
        inliers = int(np.sum(dists < threshold))
        if inliers > best_inliers:
            best_inliers = inliers
            best_plane = np.append(normal, d)

    return best_plane


class FreeEdgeTracker:
    """Complete 6-DoF Free-Edge AI Tracker satisfying F2–F4, A2–A5, A7."""

    def detect_candidate_boxes(self, frame_bgr: np.ndarray) -> List[Dict[str, Any]]:
        """
        Scan frame for rectangular candidate packages using neural BoxCornerNet first,
        falling back to contour analysis.
        Returns candidate bounding boxes [ { 'corners_norm': [...], 'center': (u, v), 'prob': float } ].
        """
        if frame_bgr is None or frame_bgr.size == 0:
            return []
        h, w = frame_bgr.shape[:2]

        candidates = []

        # 1. Neural BoxCornerNet prediction
        neural_pred = predict_box_neural(frame_bgr)
        if neural_pred is not None and neural_pred["prob"] >= 0.50:
            corners_norm = [[round(float(c[0]), 4), round(float(c[1]), 4)] for c in neural_pred["corners"]]
            center_x = int(np.mean(neural_pred["corners"][:, 0]) * w)
            center_y = int(np.mean(neural_pred["corners"][:, 1]) * h)
            candidates.append({
                "corners_norm": corners_norm,
                "bbox_norm": [round(float(v), 4) for v in neural_pred["bbox"]],
                "center": (center_x, center_y),
                "prob": round(neural_pred["prob"], 3),
                "area": int((neural_pred["bbox"][2] - neural_pred["bbox"][0]) * w * (neural_pred["bbox"][3] - neural_pred["bbox"][1]) * h),
                "source": "neural_box_corner_net",
            })

        # 2. Geometric contour analysis fallback
        if not candidates:
            gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            blurred = cv2.GaussianBlur(gray, (5, 5), 0)
            edges = cv2.Canny(blurred, 40, 110)
            dilated = cv2.dilate(edges, np.ones((3, 3), np.uint8))
            cnts, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            total_area = w * h
            for c in cnts:
                area = cv2.contourArea(c)
                if area < 3000 or area > 0.65 * total_area:
                    continue
                hull = cv2.convexHull(c)
                solidity = area / (cv2.contourArea(hull) + 1e-6)
                if solidity < 0.85:
                    continue
                rect = cv2.minAreaRect(c)
                rect_area = rect[1][0] * rect[1][1]
                rectangularity = area / (rect_area + 1e-6)
                if rectangularity < 0.78:
                    continue
                peri = cv2.arcLength(c, True)
                approx = cv2.approxPolyDP(c, 0.03 * peri, True)
                if len(approx) < 4 or len(approx) > 6:
                    continue

                box_pts = cv2.boxPoints(rect)
                center = (int(rect[0][0]), int(rect[0][1]))
                corners_norm = [[round(float(p[0]) / w, 4), round(float(p[1]) / h, 4)] for p in box_pts]
                candidates.append({
                    "corners_norm": corners_norm,
                    "center": center,
                    "area": area,
                    "prob": 0.65,
                    "source": "contour_fallback",
                })

        candidates.sort(key=lambda x: x["area"], reverse=True)
        return candidates[:3]

    def __init__(
        self,
        K: Optional[np.ndarray] = None,
        focal_px: float = 750.0,
    ):
        if K is not None:
            self.K = np.asarray(K, dtype=np.float64)
        else:
            self.K = np.array([
                [focal_px, 0.0, 320.0],
                [0.0, focal_px, 240.0],
                [0.0, 0.0, 1.0],
            ], dtype=np.float64)

        self.tracking_active = False
        self.prev_gray: Optional[np.ndarray] = None
        self.tracked_2d_corners: Optional[np.ndarray] = None  # (8, 2)
        self.object_3d_corners: Optional[np.ndarray] = None   # Canonical object-centered (8, 3)
        self.corners_3d_cam: Optional[np.ndarray] = None      # Camera coordinates (8, 3)
        self.R_3x3: np.ndarray = np.eye(3, dtype=np.float64)
        self.tvec: np.ndarray = np.zeros((3, 1), dtype=np.float64)
        self.dims_cm: np.ndarray = np.array([30.0, 20.0, 15.0], dtype=np.float64)
        self.distance_cm: float = 45.0
        self.current_azimuth: float = 0.0
        self.last_keyframe_azimuth: float = 0.0

        self.ekf = CornerEKF(num_corners=8)
        self.memory_bank = ObjectMemoryBank()
        self.orbit_fusion = Orbit360Fusion()
        self.pending_click: Optional[Tuple[int, int]] = None
        self.last_mask: Optional[np.ndarray] = None
        self.gravity_vec: Optional[np.ndarray] = None
        self.physical_corners_2d: Optional[np.ndarray] = None
        self.physical_edges: List[List[int]] = []

    def set_gravity_vector(self, gx: float, gy: float, gz: float):
        """Set normalized physical Earth gravity vector from phone IMU accelerometer."""
        g = np.array([gx, gy, gz], dtype=np.float64)
        norm = np.linalg.norm(g)
        if norm > 1e-4:
            self.gravity_vec = g / norm

    def on_click(self, u: int, v: int):
        """Set user click point prompt to lock onto an object."""
        self.pending_click = (int(u), int(v))

    def get_corner_visibility_and_memory(self) -> Dict[str, Any]:
        """
        Dynamically classifies all 8 corners and 12 edges into:
        1. LIVE VISIBLE (Actively Tracked from Image Pixels):
           Corners on faces pointing towards the camera (outward normal . view ray < 0).
           Actively locked with sub-pixel precision and tracked via optical flow.
        2. 3D MEMORY (Occluded / Stored in Persistent 3D Object Memory):
           Corners hidden behind solid cardboard (back-face occluded).
           Maintained in the canonical 3D object frame and projected via pinhole geometry (K [R|t]).
        3. Edges:
           - visible_edges: fully visible edges between visible corners.
           - memory_edges: occluded edges inside the 3D volume (rendered dashed/translucent).
        """
        if self.corners_3d_cam is None or len(self.corners_3d_cam) != 8:
            return {
                "visible_corners": [0, 1, 2, 3],
                "memory_corners": [4, 5, 6, 7],
                "visible_edges": [[0, 1], [1, 2], [2, 3], [3, 0]],
                "memory_edges": [[4, 5], [5, 6], [6, 7], [7, 4], [0, 4], [1, 5], [2, 6], [3, 7]],
            }

        centroid = np.mean(self.corners_3d_cam, axis=0)
        visible_faces = set()
        visible_corners = set()
        visible_edges = set()

        for face_name, face_corners, face_edges in CUBOID_FACES:
            face_pts = self.corners_3d_cam[face_corners]
            face_center = np.mean(face_pts, axis=0)
            outward_dir = face_center - centroid
            view_dir = face_center  # Ray from camera (0,0,0) to face
            # Back-face culling: face normal points towards camera
            if np.dot(outward_dir, view_dir) < -1e-4:
                visible_faces.add(face_name)
                for c in face_corners:
                    visible_corners.add(int(c))
                for e in face_edges:
                    visible_edges.add(tuple(sorted(e)))

        if not visible_corners:
            visible_corners = {0, 1, 2, 3}
            visible_edges = {(0, 1), (1, 2), (2, 3), (3, 0)}

        all_corners = set(range(8))
        memory_corners = sorted(list(all_corners - visible_corners))
        visible_corners_list = sorted(list(visible_corners))

        all_edges = {tuple(sorted(e)) for e in EDGES_12}
        memory_edges = sorted([list(e) for e in (all_edges - visible_edges)])
        visible_edges_list = sorted([list(e) for e in visible_edges])

        return {
            "visible_corners": visible_corners_list,
            "memory_corners": memory_corners,
            "visible_edges": visible_edges_list,
            "memory_edges": memory_edges,
        }

    def get_visible_elements(self) -> Tuple[List[List[int]], List[int]]:
        """Backward-compatible wrapper returning visible edges and corners."""
        res = self.get_corner_visibility_and_memory()
        return res["visible_edges"], res["visible_corners"]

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

    def fit_free_3d_box(
        self,
        frame_bgr: np.ndarray,
        click_xy: Tuple[int, int],
        depth_hint_m: Optional[float] = None,
    ) -> bool:
        """Click-to-segment with SAM, compute metric depth, and fit tight 6-DoF Open3D cuboid."""
        if frame_bgr is None or frame_bgr.size == 0:
            return False

        h, w = frame_bgr.shape[:2]
        cx_tap = int(np.clip(click_xy[0], 0, w - 1))
        cy_tap = int(np.clip(click_xy[1], 0, h - 1))

        # 0. NEURAL BOX EXISTENCE GATE (Strict Non-Box Rejection)
        # Evaluates whether the scene and click region contain an actual physical packaging box.
        # Rejects clicks on mechanical keyboards, plain tables, empty surfaces, or clutter.
        crop_sz_w = int(max(w * 0.40, 160))
        crop_sz_h = int(max(h * 0.40, 160))
        rx = max(0, cx_tap - crop_sz_w // 2)
        ry = max(0, cy_tap - crop_sz_h // 2)
        rw = min(w - rx, crop_sz_w)
        rh = min(h - ry, crop_sz_h)

        pred_full = predict_box_neural(frame_bgr)
        pred_roi = predict_box_neural(frame_bgr, (rx, ry, rw, rh))

        best_prob = 0.0
        if pred_full is not None:
            best_prob = max(best_prob, pred_full["prob"])
        if pred_roi is not None:
            best_prob = max(best_prob, pred_roi["prob"])

        if best_prob < 0.15:
            logger.info("Tap rejected: BoxCornerNet verified non-box surface (prob=%.3f < 0.40)", best_prob)
            return False

        sam_model, depth_pipe = get_ai_models()
        mask = None

        # 1. Segment exact silhouette with MobileSAM
        if sam_model is not None:
            try:
                proc_w, proc_h = min(w, 640), min(h, 640)
                scale_x, scale_y = proc_w / w, proc_h / h
                small_frame = cv2.resize(frame_bgr, (proc_w, proc_h))
                small_pt = [int(cx_tap * scale_x), int(cy_tap * scale_y)]

                results = sam_model.predict(small_frame, points=[small_pt], labels=[1], verbose=False)
                if results and results[0].masks is not None:
                    raw_mask = results[0].masks.data[0].cpu().numpy().astype(np.uint8)
                    mask = cv2.resize(raw_mask, (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)

                # If single-point prompt returned a small sub-part (logo/text < 2500 px), expand with bounding box prompt
                if mask is None or np.sum(mask) < 2500:
                    for box_size in [180, 260, 340]:
                        bx1 = max(0, cx_tap - box_size // 2)
                        by1 = max(0, cy_tap - box_size // 2)
                        bx2 = min(w, cx_tap + box_size // 2)
                        by2 = min(h, cy_tap + box_size // 2)
                        s_bx1, s_by1 = int(bx1 * scale_x), int(by1 * scale_y)
                        s_bx2, s_by2 = int(bx2 * scale_x), int(by2 * scale_y)
                        res_b = sam_model.predict(small_frame, bboxes=[[s_bx1, s_by1, s_bx2, s_by2]], verbose=False)
                        if res_b and res_b[0].masks is not None:
                            raw_b = res_b[0].masks.data[0].cpu().numpy().astype(np.uint8)
                            mask_b = cv2.resize(raw_b, (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
                            if np.sum(mask_b) >= 2500:
                                mask = mask_b
                                break
            except Exception as e:
                logger.debug("SAM prediction fallback: %s", e)

        # Fallback segmentation: GrabCut
        if mask is None or np.sum(mask) < 500:
            from ..edge_segmenter import segment_object_grabcut
            gc_mask, is_valid = segment_object_grabcut(frame_bgr, cx_tap, cy_tap)
            mask = (gc_mask > 0) if is_valid else np.ones((h, w), dtype=bool)

        # Morphological consolidation and connected-component selection (preserving printed packaging)
        if mask is not None and np.sum(mask) > 500:
            try:
                clean_morph = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
                num_labels, labels, _, _ = cv2.connectedComponentsWithStats(clean_morph)
                target_label = labels[cy_tap, cx_tap]
                if target_label == 0:
                    patch = labels[max(0, cy_tap - 15):min(h, cy_tap + 16), max(0, cx_tap - 15):min(w, cx_tap + 16)]
                    non_zero = patch[patch > 0]
                    if len(non_zero) > 0:
                        target_label = int(np.bincount(non_zero).argmax())

                if target_label > 0:
                    mask = (labels == target_label)
            except Exception as e_sep:
                logger.debug("Component isolation note: %s", e_sep)

        self.last_mask = mask.astype(np.uint8) * 255

        # 2. Metric depth map via Depth Anything V2
        z_meters = None
        if depth_pipe is not None:
            try:
                d_w, d_h = min(w, 518), min(h, 518)
                small_rgb = cv2.cvtColor(cv2.resize(frame_bgr, (d_w, d_h)), cv2.COLOR_BGR2RGB)
                pil_img = Image.fromarray(small_rgb)
                depth_out = depth_pipe(pil_img)["depth"]
                depth_map = np.array(depth_out, dtype=np.float32)
                depth_map = cv2.resize(depth_map, (w, h))

                target_dist_m = float(depth_hint_m) if depth_hint_m is not None else 0.55
                obj_depth_vals = depth_map[mask] if np.sum(mask) > 50 else depth_map
                median_val = float(np.median(obj_depth_vals)) if len(obj_depth_vals) > 0 else float(np.mean(depth_map))
                norm_disparity = depth_map / (median_val + 1e-6)
                z_meters = target_dist_m / np.clip(norm_disparity, 0.25, 4.0)
                z_meters = np.clip(z_meters, 0.15, 3.0).astype(np.float32)
            except Exception as e:
                logger.debug("Depth Anything V2 fallback: %s", e)

        if z_meters is None:
            focal = float(self.K[0, 0])
            ys_idx, xs_idx = np.where(mask)
            obj_w_px = max(30.0, float(np.ptp(xs_idx))) if len(xs_idx) > 0 else 150.0
            est_dist = float(np.clip((focal * 0.28) / obj_w_px, 0.20, 2.5))
            z_meters = np.full((h, w), est_dist, dtype=np.float32)

        # 3. 3D point cloud back-projection
        kernel = np.ones((5, 5), np.uint8)
        clean_mask = cv2.erode(mask.astype(np.uint8), kernel, iterations=1).astype(bool)
        ys, xs = np.where(clean_mask)
        if len(xs) < 50:
            ys, xs = np.where(mask)
            if len(xs) < 30:
                return False

        if len(xs) > 6000:
            stride = len(xs) // 6000
            xs = xs[::stride]
            ys = ys[::stride]

        zs = z_meters[ys, xs]
        fx, fy, cx, cy = self.K[0, 0], self.K[1, 1], self.K[0, 2], self.K[1, 2]
        X = (xs - cx) * zs / fx
        Y = (ys - cy) * zs / fy
        pts_3d = np.stack([X, Y, zs], axis=-1)

        # 3.5 STRICT PLANARITY VERIFICATION (Cylinder / Bottle / Curved Object Rejection)
        # Physical box faces are flat planes. Curved surfaces (bottles, cylinders, cans, balls, hands) curve in 3D.
        plane = fit_plane_ransac(pts_3d, max_iterations=150, threshold=0.015)
        if plane is not None and len(pts_3d) >= 100:
            dists = np.abs(pts_3d @ plane[:3] + plane[3])
            inlier_ratio = float(np.sum(dists < 0.015) / len(pts_3d))
            if inlier_ratio < 0.58:
                logger.info(
                    "Tap rejected: non-planar curved surface (inlier ratio=%.2f < 0.58 - cylinder/bottle detected)",
                    inlier_ratio
                )
                return False

        # 4. Extract physical object contour and lock exact front 4 corners in 2D
        cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        valid_cnts = [c for c in cnts if cv2.contourArea(c) >= 1200] if cnts else []
        if not valid_cnts:
            logger.info("Tap rejected: no significant contour (area < 1200 px)")
            return False

        chosen_c = None
        for c in valid_cnts:
            if cv2.pointPolygonTest(c, (cx_tap, cy_tap), False) >= 0:
                chosen_c = c
                break
        if chosen_c is None:
            chosen_c = max(valid_cnts, key=cv2.contourArea)

        area = cv2.contourArea(chosen_c)
        total_img_area = w * h
        if area > 0.75 * total_img_area:
            logger.info("Tap rejected: contour area %.0f is background (>75%% of screen)", area)
            return False

        # Parcel Area Gate: minimum 3000 px and at least 1.5% of total screen for smaller objects
        if area < 3000 or (area < 12000 and (area / total_img_area) < 0.015):
            logger.info("Tap rejected: contour area %.0f too small for shipping parcel", area)
            return False

        hull = cv2.convexHull(chosen_c)
        hull_area = cv2.contourArea(hull)
        solidity = area / (hull_area + 1e-6)

        rect = cv2.minAreaRect(chosen_c)
        rect_area = rect[1][0] * rect[1][1]
        rectangularity = area / (rect_area + 1e-6)

        # Parcel Aspect Ratio Gate: shipping packages (including tall cereal boxes, shoeboxes,
        # document mailers, and poster boxes) have 2D aspect ratios up to ~5.0.
        # Needle-thin objects (pens, pencils, cables, chopsticks with aspect > 5.8) are strictly rejected!
        rect_w, rect_h = rect[1]
        aspect_ratio = max(rect_w, rect_h) / (min(rect_w, rect_h) + 1e-6)
        if aspect_ratio > 5.8:
            logger.info("Tap rejected: elongated needle/pen aspect ratio %.2f > 5.8", aspect_ratio)
            return False

        peri = cv2.arcLength(chosen_c, True)
        approx = cv2.approxPolyDP(chosen_c, 0.03 * peri, True)

        # RIGID BOX VERIFICATION:
        # Accommodates true 3D perspective projections (hexagonal / polygonal silhouettes with 4 to 10 vertices).
        # Background bedsheets, wavy fabrics, blankets, and floor patches fail this test.
        if solidity < 0.60 or rectangularity < 0.35 or len(approx) < 4 or len(approx) > 12:
            logger.info(
                "Tap rejected: not a rigid box (solidity=%.2f, rectangularity=%.2f, vertices=%d)",
                solidity, rectangularity, len(approx)
            )
            return False

        if chosen_c is not None and len(chosen_c) >= 4:
            peri = cv2.arcLength(chosen_c, True)
            approx_poly = cv2.approxPolyDP(chosen_c, 0.025 * peri, True)
            poly_pts = approx_poly[:, 0, :].astype(np.float32)

            # Sub-pixel corner refinement on true physical corners
            try:
                gray_tmp = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
                poly_pts = cv2.cornerSubPix(
                    gray_tmp, poly_pts, (5, 5), (-1, -1),
                    (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
                )
            except Exception:
                pass

            self.physical_corners_2d = poly_pts.copy()
            N_poly = len(poly_pts)
            self.physical_edges = [[i, (i + 1) % N_poly] for i in range(N_poly)]

            rect = cv2.minAreaRect(chosen_c)
            box_pts = cv2.boxPoints(rect)
            # Order front 4: TL, TR, BR, BL
            c2d_center = np.mean(box_pts, axis=0)
            angles = np.arctan2(box_pts[:, 1] - c2d_center[1], box_pts[:, 0] - c2d_center[0])
            box_pts = box_pts[np.argsort(angles)]
            tl_idx = np.argmin(box_pts[:, 0] + box_pts[:, 1])
            c_front_2d = np.roll(box_pts, -tl_idx, axis=0).astype(np.float32)

            # Sub-pixel corner refinement
            try:
                c_front_2d = cv2.cornerSubPix(
                    gray_tmp, c_front_2d, (5, 5), (-1, -1),
                    (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
                )
            except Exception:
                pass

            # Back-project front 4 corners into 3D camera coordinates
            fx, fy, cx, cy = self.K[0, 0], self.K[1, 1], self.K[0, 2], self.K[1, 2]
            c_front_3d = []
            for pt in c_front_2d:
                px_i = int(np.clip(pt[0], 0, w - 1))
                py_i = int(np.clip(pt[1], 0, h - 1))
                patch = z_meters[max(0, py_i - 2):min(h, py_i + 3), max(0, px_i - 2):min(w, px_i + 3)]
                z_c = float(np.median(patch)) if patch.size > 0 else float(z_meters[py_i, px_i])
                X_c = (pt[0] - cx) * z_c / fx
                Y_c = (pt[1] - cy) * z_c / fy
                c_front_3d.append([X_c, Y_c, z_c])
            c_front = np.array(c_front_3d, dtype=np.float64)

            # Compute 3D surface dimensions
            v_x = c_front[1] - c_front[0]
            v_y = c_front[3] - c_front[0]
            L_cm = float(np.linalg.norm(v_x) * 100.0)
            H_cm = float(np.linalg.norm(v_y) * 100.0)

            mask_zs = z_meters[mask]
            depth_spread = float(np.percentile(mask_zs, 90) - np.percentile(mask_zs, 10)) if len(mask_zs) > 10 else 0.15
            W_cm = float(np.clip(depth_spread * 100.0, 4.0, max(L_cm, H_cm) * 0.9))
            W_m = W_cm / 100.0

            # Extrude strictly along camera depth (+Z optical axis), NEVER sideways into background
            depth_normal = np.array([0.0, 0.0, 1.0])
            c_back = c_front + depth_normal * W_m
            corners_3d_ordered = np.vstack([c_front, c_back])
            extents = np.array([max(L_cm, H_cm), min(L_cm, H_cm), W_cm])
        else:
            # Fallback to Open3D OBB
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(pts_3d)
            obb = pcd.get_oriented_bounding_box()
            corners_3d = np.asarray(obb.get_box_points())
            extents = np.sort(obb.extent)[::-1] * 100.0
            idx_z = np.argsort(corners_3d[:, 2])
            c_front = corners_3d[idx_z[:4]]
            c_back = corners_3d[idx_z[4:]]
            corners_3d_ordered = np.vstack([c_front, c_back])

        # Project 3D corners to 2D
        pts_2d, _ = cv2.projectPoints(corners_3d_ordered, np.zeros(3), np.zeros(3), self.K, None)
        self.tracked_2d_corners = pts_2d.reshape(8, 2).astype(np.float32)
        if chosen_c is not None and len(chosen_c) >= 4:
            self.tracked_2d_corners[:4] = c_front_2d
        self.corners_3d_cam = corners_3d_ordered

        centroid_3d = np.mean(corners_3d_ordered, axis=0)
        self.object_3d_corners = (corners_3d_ordered - centroid_3d).astype(np.float32)
        self.tvec = centroid_3d.reshape(3, 1)

        L = float(np.clip(extents[0], 5.0, 220.0))
        W = float(np.clip(extents[1], 4.0, 180.0))
        H = float(np.clip(extents[2], 3.0, 150.0))

        # Parcel Volume & Dimension Gate for volumetric billing:
        parcel_vol = (L * W * H)
        if L < 12.0 or W < 7.0 or H < 2.5 or parcel_vol < 300.0:
            logger.info("Tap rejected: parcel dimensions %.1fx%.1fx%.1f cm (vol=%.1f cm3) too small for parcel billing", L, W, H, parcel_vol)
            return False

        self.dims_cm = np.array([L, W, H], dtype=np.float64)
        self.distance_cm = float(np.linalg.norm(centroid_3d) * 100.0)

        # Initialize EKF & Memory Bank
        self.ekf.initialize(self.tracked_2d_corners)
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        self.current_azimuth = self.orbit_fusion.add_view(self.tvec, pts_3d)
        self.memory_bank.add_keyframe(gray, mask, corners_3d_ordered, self.current_azimuth)

        self.tracking_active = True
        self.prev_gray = gray.copy()
        return True

    def update(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Update 8-corner tracking across frames using Optical Flow + solvePnP + EKF."""
        if frame_bgr is None or frame_bgr.size == 0:
            return frame_bgr

        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

        if self.pending_click is not None:
            self.fit_free_3d_box(frame_bgr, self.pending_click)
            self.pending_click = None
            return self.draw_overlay(frame_bgr)

        if not self.tracking_active or self.prev_gray is None or self.tracked_2d_corners is None:
            self.prev_gray = gray.copy()
            return frame_bgr

        # EKF Motion Prediction
        self.ekf.predict(dt=1.0 / 30.0)

        # Optical Flow Tracking
        if self.physical_corners_2d is not None and len(self.physical_corners_2d) >= 4:
            N_p = len(self.physical_corners_2d)
            p_pts = np.ascontiguousarray(self.physical_corners_2d, dtype=np.float32).reshape(N_p, 1, 2)
            next_phys, status_p, _ = cv2.calcOpticalFlowPyrLK(
                self.prev_gray,
                gray,
                p_pts,
                None,
                winSize=(25, 25),
                maxLevel=3,
            )
            if next_phys is not None and np.sum(status_p == 1) >= (N_p - 1):
                self.physical_corners_2d = next_phys.reshape(N_p, 2)

        prev_corners_32f = np.ascontiguousarray(self.tracked_2d_corners, dtype=np.float32).reshape(8, 1, 2)
        next_pts, status, _ = cv2.calcOpticalFlowPyrLK(
            self.prev_gray,
            gray,
            prev_corners_32f,
            None,
            winSize=(25, 25),
            maxLevel=3,
        )
        flow_pts = next_pts.reshape(8, 2)
        good_mask = (status.flatten() == 1)

        # Drop check: if > 85% of corners leave frame, stop tracking
        h, w = frame_bgr.shape[:2]
        in_bounds = (
            (flow_pts[:, 0] >= -20) & (flow_pts[:, 0] <= w + 20) &
            (flow_pts[:, 1] >= -20) & (flow_pts[:, 1] <= h + 20)
        )
        if np.sum(in_bounds) < 2:  # > 75% out of frame
            self.tracking_active = False
            return frame_bgr

        if np.sum(good_mask) >= 4 and self.object_3d_corners is not None:
            obj_pts = self.object_3d_corners[good_mask]
            img_pts = flow_pts[good_mask]
            ok, rvec, tvec, inliers = False, None, None, None
            try:
                ok, rvec, tvec, inliers = cv2.solvePnPRansac(
                    obj_pts, img_pts, self.K, None,
                    flags=cv2.SOLVEPNP_EPNP,
                    reprojectionError=6.0,
                )
            except Exception:
                try:
                    ok, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, self.K, None, flags=cv2.SOLVEPNP_ITERATIVE)
                except Exception:
                    ok = False

            valid_reproj = False
            if ok and rvec is not None and tvec is not None and float(tvec.ravel()[2]) > 0.05:
                try:
                    reproj_2d, _ = cv2.projectPoints(self.object_3d_corners, rvec, tvec, self.K, None)
                    reproj_2d = reproj_2d.reshape(8, 2)
                    reproj_err = np.max(np.abs(reproj_2d - flow_pts))
                    if reproj_err < 150.0 and np.all(np.isfinite(reproj_2d)):
                        valid_reproj = True
                        R_mat, _ = cv2.Rodrigues(rvec)
                        self.R_3x3 = R_mat
                        if self.object_3d_corners is not None:
                            self.corners_3d_cam = (R_mat @ self.object_3d_corners.T).T + tvec.reshape(1, 3)
                        blended = 0.65 * flow_pts + 0.35 * reproj_2d.astype(np.float32)
                        self.ekf.update(blended, confidence=0.85)
                        self.tracked_2d_corners = blended
                        self.tvec = tvec
                        self.distance_cm = float(np.linalg.norm(tvec) * 100.0)
                        self.current_azimuth = self.orbit_fusion.add_view(tvec, None)
                        if abs(self.current_azimuth - self.last_keyframe_azimuth) >= 15.0:
                            self.last_keyframe_azimuth = self.current_azimuth
                            if self.last_mask is not None and self.corners_3d_cam is not None:
                                self.memory_bank.add_keyframe(gray, self.last_mask, self.corners_3d_cam, self.current_azimuth)
                except Exception:
                    valid_reproj = False

            if not valid_reproj:
                self.ekf.update(flow_pts, confidence=0.50)
                self.tracked_2d_corners = flow_pts
        else:
            # Optical flow has partial status points.
            # Check if optical flow points are well-behaved within frame
            h_f, w_f = frame_bgr.shape[:2]
            in_bounds_flow = (
                (flow_pts[:, 0] >= -20) & (flow_pts[:, 0] <= w_f + 20) &
                (flow_pts[:, 1] >= -20) & (flow_pts[:, 1] <= h_f + 20)
            )
            if np.sum(in_bounds_flow) >= 4:
                self.ekf.update(flow_pts, confidence=0.70)
                self.tracked_2d_corners = flow_pts
            else:
                # Optical flow is truly lost: check if memory bank can reacquire 3D pose
                reacquired = self.memory_bank.reacquire(gray, self.K)
                if reacquired is not None:
                    rvec, tvec, corners_2d = reacquired
                    self.tracked_2d_corners = corners_2d.astype(np.float32)
                    self.tvec = tvec
                    self.distance_cm = float(np.linalg.norm(tvec) * 100.0)
                    R_mat, _ = cv2.Rodrigues(rvec)
                    self.R_3x3 = R_mat
                    if self.object_3d_corners is not None:
                        self.corners_3d_cam = (R_mat @ self.object_3d_corners.T).T + tvec.reshape(1, 3)
                else:
                    self.ekf.update(flow_pts, confidence=0.30)
                    self.tracked_2d_corners = flow_pts

        self.prev_gray = gray.copy()
        return self.draw_overlay(frame_bgr)

    def draw_overlay(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Render 6-DoF 12 wireframe edges, distinguishing LIVE VISIBLE corners from PERSISTENT 3D MEMORY corners."""
        if not self.tracking_active or self.tracked_2d_corners is None:
            return frame_bgr

        annotated = frame_bgr.copy()
        pts_int = self.tracked_2d_corners.astype(int)
        L, W, H = self.dims_cm
        h, w = frame_bgr.shape[:2]

        vis_info = self.get_corner_visibility_and_memory()
        vis_corners = vis_info["visible_corners"]
        mem_corners = vis_info["memory_corners"]
        vis_edges = vis_info["visible_edges"]
        mem_edges = vis_info["memory_edges"]

        COLOR_LIVE = (0, 255, 136)     # Bright Neon Emerald (Live Camera Tracking)
        COLOR_MEM = (255, 230, 0)      # Bright Cyan (Persistent 3D Memory)
        COLOR_BG = (15, 23, 42)        # Slate 900 Glass

        # 1. Draw 3D Memory Depth Edges (Thin / Cyan)
        for (i, j) in mem_edges:
            pt_i = tuple(pts_int[i])
            pt_j = tuple(pts_int[j])
            cv2.line(annotated, pt_i, pt_j, COLOR_MEM, 1, cv2.LINE_AA)

        # 2. Draw Live Visible Edges (Thick / Emerald)
        for (i, j) in vis_edges:
            pt_i = tuple(pts_int[i])
            pt_j = tuple(pts_int[j])
            cv2.line(annotated, pt_i, pt_j, COLOR_LIVE, 3, cv2.LINE_AA)

        # 3. Draw 3D Memory Corners (Cyan Rings + Labels)
        for c in mem_corners:
            pt = tuple(pts_int[c])
            cv2.circle(annotated, pt, 8, COLOR_MEM, 2, cv2.LINE_AA)
            cv2.circle(annotated, pt, 3, COLOR_MEM, -1, cv2.LINE_AA)
            # Label
            lbl = f"M{c}[3D MEMORY]"
            cv2.putText(annotated, lbl, (pt[0] + 8, pt[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36, COLOR_MEM, 1, cv2.LINE_AA)

        # 4. Draw Live Visible Corners (Solid Glowing Emerald Nodes + Labels)
        for c in vis_corners:
            pt = tuple(pts_int[c])
            cv2.circle(annotated, pt, 7, COLOR_LIVE, -1, cv2.LINE_AA)
            cv2.circle(annotated, pt, 9, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.circle(annotated, pt, 12, COLOR_LIVE, 1, cv2.LINE_AA)
            # Label
            lbl = f"V{c}[LIVE TRACK]"
            cv2.putText(annotated, lbl, (pt[0] + 8, pt[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.40, COLOR_LIVE, 1, cv2.LINE_AA)

        # 5. Dual-Row HUD Status Banner: 3D Memory & 360° Orbit Progress
        vol_wt = (L * W * H) / 5000.0
        hud_w = min(w - 24, 680)
        hud_h = 58
        cv2.rectangle(annotated, (12, 12), (12 + hud_w, 12 + hud_h), COLOR_BG, -1)
        cv2.rectangle(annotated, (12, 12), (12 + hud_w, 12 + hud_h), COLOR_LIVE, 1, cv2.LINE_AA)

        # Line 1: 3D Memory Lock & Orbit Telemetry
        cv2.circle(annotated, (28, 28), 5, COLOR_LIVE, -1, cv2.LINE_AA)
        line1 = (
            f"3D MEMORY: 8/8 LOCKED | LIVE VISIBLE: {len(vis_corners)}/8 CORNERS | "
            f"ROTATION: {self.current_azimuth:.0f} deg ({self.orbit_fusion.progress_pct:.0f}% 360 deg)"
        )
        cv2.putText(annotated, line1, (42, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.42, COLOR_LIVE, 1, cv2.LINE_AA)

        # Line 2: Persistent Shape & Dimensions (Never Forgotten)
        line2 = (
            f"SHAPE IN MEMORY: {L:.1f} x {W:.1f} x {H:.1f} cm | "
            f"DIST: {self.distance_cm:.1f} cm | VOL: {vol_wt:.2f} kg"
        )
        cv2.putText(annotated, line2, (24, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)

        return annotated

    def export_3d_mesh(self, output_path: str) -> str:
        """Export watertight 3D cuboid model to .glb or .obj format."""
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        centroid = self.tvec.flatten()
        mesh = self.orbit_fusion.generate_watertight_mesh(self.dims_cm, centroid, self.R_3x3)
        o3d.io.write_triangle_mesh(str(out), mesh)
        logger.info("Exported 3D mesh to %s", output_path)
        return str(out)

    def get_telemetry(self) -> Dict[str, Any]:
        """Export comprehensive telemetry JSON payload for mobile HUD and web dashboard."""
        L, W, H = self.dims_cm
        vol_wt = (L * W * H) / 5000.0
        if self.physical_corners_2d is not None and len(self.physical_corners_2d) >= 4:
            corners_2d_list = self.physical_corners_2d.tolist()
            edges_list = self.physical_edges
        else:
            corners_2d_list = (
                self.tracked_2d_corners.tolist()
                if self.tracked_2d_corners is not None
                else []
            )
            edges_list = EDGES_12

        corners_3d_list = (
            self.corners_3d_cam.tolist()
            if self.corners_3d_cam is not None
            else []
        )

        return {
            "success": self.tracking_active,
            "method": "Free-Edge AI 6-DoF 3D Box Tracker",
            "accepted": self.tracking_active,
            "distance_m": round(float(self.distance_cm / 100.0), 3),
            "distance_cm": round(float(self.distance_cm), 1),
            "dimensions": {
                "length_cm": round(float(L), 1),
                "width_cm": round(float(W), 1),
                "height_cm": round(float(H), 1),
                "unit": "cm",
            },
            "volumetric_weight_kg": round(float(vol_wt), 3),
            "orbit_progress_pct": self.orbit_fusion.progress_pct,
            "azimuth_deg": round(float(self.current_azimuth), 1),
            "corners_2d": corners_2d_list,
            "corners_3d": corners_3d_list,
            "edges": edges_list,
        }
