"""
tracking.py
===========
Persistent memory bank, optical flow, Extended Kalman Filter (EKF),
and 360-degree distance metrology for real-time 3D box dimensioning.

Features
--------
1. ObjectMemoryTracker:
   - Persistent descriptor memory bank (ORB/SIFT) storing keyframe descriptors
     and 3D corner coordinates in world space.
   - Dense pyramidal Lucas-Kanade optical flow (cv2.calcOpticalFlowPyrLK) with
     forward-backward error checking.
   - Extended Kalman Filter (EKF) predicting corner positions during occlusion or blur.
   - Re-association from descriptor memory bank if briefly occluded.
   - Bounding box drop condition: only drops target if >85% leaves frame.
2. Distance Metrology:
   - Real-time distance Z (cm) from camera to object center using pinhole metrology
     and multi-view geometry.
3. 360-Degree Dimension Updating:
   - Converts pixel edge lengths to real centimeters:
     L_cm = (pixel_length * Z_cm) / focal_length_px
   - Updates 3D model dimensions (L, W, H) via running weighted average as user orbits 360°.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 1. Distance and Dimension Metrology Helpers
# ---------------------------------------------------------------------------

def calculate_distance_z(
    focal_length_px: float,
    real_dimension_cm: float,
    pixel_length: float,
) -> float:
    """Calculate distance Z (cm) from camera to object using pinhole metrology.

    Z = (focal_length_px * real_dimension_cm) / pixel_length

    Args:
        focal_length_px: Camera focal length in pixels (fx or fy).
        real_dimension_cm: Known or estimated physical dimension in cm.
        pixel_length: Apparent length of that edge/dimension in pixels.

    Returns:
        Distance Z in centimeters. Returns 0.0 if pixel_length <= 0.
    """
    if pixel_length <= 1e-4 or focal_length_px <= 1e-4:
        return 0.0
    return float((focal_length_px * real_dimension_cm) / pixel_length)


def pixel_to_cm(
    pixel_length: float,
    Z_cm: float,
    focal_length_px: float,
) -> float:
    """Convert apparent pixel length to real centimeters.

    L_cm = (pixel_length * Z_cm) / focal_length_px

    Args:
        pixel_length: Edge length in pixels.
        Z_cm: Distance from camera to object in centimeters.
        focal_length_px: Camera focal length in pixels.

    Returns:
        Physical length in centimeters.
    """
    if focal_length_px <= 1e-4:
        return 0.0
    return float((pixel_length * Z_cm) / focal_length_px)


def update_360_running_average(
    current_lwh: Tuple[float, float, float],
    new_measurement: Tuple[float, float, float],
    viewing_angle_deg: float = 0.0,
    confidence: float = 1.0,
    alpha: float = 0.20,
) -> Tuple[float, float, float]:
    """Update box dimensions (L, W, H) via running weighted average across 360° views.

    Args:
        current_lwh: Current (L, W, H) in cm.
        new_measurement: Newly observed (L, W, H) in cm.
        viewing_angle_deg: Viewing angle in degrees (0 to 360).
        confidence: Measurement confidence score in [0.0, 1.0].
        alpha: Base learning rate / blend weight.

    Returns:
        Updated (L_cm, W_cm, H_cm) tuple.
    """
    curr = np.asarray(current_lwh, dtype=float)
    new_m = np.asarray(new_measurement, dtype=float)

    if np.all(curr <= 1e-4):
        return (float(new_m[0]), float(new_m[1]), float(new_m[2]))

    if np.any(new_m <= 1e-4):
        return (float(curr[0]), float(curr[1]), float(curr[2]))

    effective_weight = np.clip(alpha * confidence, 0.01, 0.95)
    updated = (1.0 - effective_weight) * curr + effective_weight * new_m
    return (float(updated[0]), float(updated[1]), float(updated[2]))


def compute_out_of_frame_ratio(
    corners_2d: np.ndarray,
    image_shape: Tuple[int, int],
) -> float:
    """Calculate the ratio of the bounding box that lies outside the image frame.

    Args:
        corners_2d: (N, 2) array of corner coordinates (u, v).
        image_shape: (H, W) or (H, W, C) of the camera frame.

    Returns:
        Float in [0.0, 1.0] representing fraction outside the frame.
    """
    if len(corners_2d) == 0:
        return 1.0

    H, W = image_shape[:2]
    pts = np.asarray(corners_2d, dtype=float).reshape(-1, 2)

    min_u = float(np.min(pts[:, 0]))
    max_u = float(np.max(pts[:, 0]))
    min_v = float(np.min(pts[:, 1]))
    max_v = float(np.max(pts[:, 1]))

    box_w = max_u - min_u
    box_h = max_v - min_v
    total_area = max(box_w * box_h, 1.0)

    # Intersection with image rectangle [0, W] x [0, H]
    inter_min_u = max(min_u, 0.0)
    inter_max_u = min(max_u, float(W))
    inter_min_v = max(min_v, 0.0)
    inter_max_v = min(max_v, float(H))

    if inter_max_u > inter_min_u and inter_max_v > inter_min_v:
        inter_area = (inter_max_u - inter_min_u) * (inter_max_v - inter_min_v)
    else:
        inter_area = 0.0

    inside_ratio = inter_area / total_area
    out_ratio = 1.0 - max(0.0, min(1.0, inside_ratio))
    return float(out_ratio)


# ---------------------------------------------------------------------------
# 2. Extended Kalman Filter for Corner Tracking
# ---------------------------------------------------------------------------

class CornerEKF:
    """Extended Kalman Filter predicting and filtering 2D corner positions.

    Maintains a 4K-dimensional state vector for K corners:
      x = [u_0, v_0, u_1, v_1, ..., u_{K-1}, v_{K-1},
           vu_0, vv_0, vu_1, vv_1, ..., vu_{K-1}, vv_{K-1}]^T
    under a constant velocity motion model.
    """

    def __init__(
        self,
        num_corners: int = 8,
        process_noise_std: float = 1.0,
        measurement_noise_std: float = 1.0,
    ) -> None:
        self.num_corners = num_corners
        self.state_dim = num_corners * 4
        self.meas_dim = num_corners * 2

        self.x = np.zeros(self.state_dim, dtype=float)
        self.P = np.eye(self.state_dim, dtype=float) * 10.0
        self.P[self.meas_dim :, self.meas_dim :] = 500.0  # bounded initial velocity variance

        self.q_pos = process_noise_std ** 2
        self.q_vel = 200.0  # bounded adaptation to velocity in px/s
        self.r_meas = measurement_noise_std ** 2

        self.is_initialized = False

    def initialize(self, initial_corners: np.ndarray) -> None:
        """Initialize filter with known corner positions (K, 2)."""
        pts = np.asarray(initial_corners, dtype=float).reshape(-1, 2)
        k = min(len(pts), self.num_corners)

        self.x = np.zeros(self.state_dim, dtype=float)
        self.x[: k * 2] = pts[:k].flatten()
        self.P = np.eye(self.state_dim, dtype=float) * 10.0
        self.P[self.meas_dim :, self.meas_dim :] = 500.0
        self.is_initialized = True

    def predict(self, dt: float = 1.0 / 30.0) -> np.ndarray:
        """Propagate state forward using constant velocity model."""
        if not self.is_initialized:
            return np.zeros((self.num_corners, 2), dtype=float)

        dt = max(dt, 1e-4)

        # Damp velocities and clamp to prevent numerical explosion during tracking occlusions
        self.x[self.meas_dim :] *= 0.90
        self.x[self.meas_dim :] = np.clip(self.x[self.meas_dim :], -300.0, 300.0)

        F = np.eye(self.state_dim, dtype=float)
        for i in range(self.meas_dim):
            F[i, self.meas_dim + i] = dt

        Q = np.zeros((self.state_dim, self.state_dim), dtype=float)
        for i in range(self.meas_dim):
            Q[i, i] = self.q_pos * dt
            Q[self.meas_dim + i, self.meas_dim + i] = self.q_vel * dt

        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q

        return self.get_corners()

    def update(
        self,
        measured_corners: np.ndarray,
        valid_mask: Optional[np.ndarray] = None,
        confidence: float = 1.0,
    ) -> np.ndarray:
        """Update filter with new observed corner coordinates."""
        if not self.is_initialized:
            self.initialize(measured_corners)
            return self.get_corners()

        pts = np.asarray(measured_corners, dtype=float).reshape(-1, 2)
        z = pts[: self.num_corners].flatten()

        H = np.zeros((self.meas_dim, self.state_dim), dtype=float)
        H[: self.meas_dim, : self.meas_dim] = np.eye(self.meas_dim)

        conf = max(float(confidence), 0.05)
        R = np.eye(self.meas_dim, dtype=float) * (self.r_meas / conf)

        if valid_mask is not None:
            mask_flat = np.repeat(valid_mask[: self.num_corners], 2)
            for idx, valid in enumerate(mask_flat):
                if not valid:
                    R[idx, idx] *= 1000.0

        y = z - H @ self.x
        S = H @ self.P @ H.T + R
        K_gain = self.P @ H.T @ np.linalg.pinv(S)

        self.x = self.x + K_gain @ y
        I = np.eye(self.state_dim, dtype=float)
        self.P = (I - K_gain @ H) @ self.P

        return self.get_corners()

    def get_corners(self) -> np.ndarray:
        """Return current estimated 2D corner positions as (K, 2)."""
        return self.x[: self.meas_dim].reshape(self.num_corners, 2)

    def get_velocities(self) -> np.ndarray:
        """Return current estimated velocities as (K, 2)."""
        return self.x[self.meas_dim :].reshape(self.num_corners, 2)


# ---------------------------------------------------------------------------
# 3. Dense Pyramidal Lucas-Kanade Optical Flow with Forward-Backward Error
# ---------------------------------------------------------------------------

class ForwardBackwardOpticalFlow:
    """Lucas-Kanade optical flow with forward-backward error verification."""

    def __init__(
        self,
        win_size: Tuple[int, int] = (21, 21),
        max_level: int = 3,
        fb_threshold: float = 1.5,
    ) -> None:
        self.win_size = win_size
        self.max_level = max_level
        self.fb_threshold = fb_threshold
        self.criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01)

    def track(
        self,
        prev_gray: np.ndarray,
        curr_gray: np.ndarray,
        pts: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Track points from prev_gray to curr_gray with forward-backward validation."""
        pts_in = np.asarray(pts, dtype=np.float32).reshape(-1, 1, 2)
        n = len(pts_in)

        if n == 0 or prev_gray is None or curr_gray is None:
            return np.empty((0, 2), dtype=np.float32), np.zeros(n, dtype=bool), np.zeros(n)

        # 1. Forward flow: prev -> curr
        p_next, st_fwd, _ = cv2.calcOpticalFlowPyrLK(
            prev_gray,
            curr_gray,
            pts_in,
            None,
            winSize=self.win_size,
            maxLevel=self.max_level,
            criteria=self.criteria,
        )

        # 2. Backward flow: curr -> prev
        p_back, st_bwd, _ = cv2.calcOpticalFlowPyrLK(
            curr_gray,
            prev_gray,
            p_next,
            None,
            winSize=self.win_size,
            maxLevel=self.max_level,
            criteria=self.criteria,
        )

        st_fwd = st_fwd.ravel().astype(bool)
        st_bwd = st_bwd.ravel().astype(bool)

        diff = pts_in.reshape(-1, 2) - p_back.reshape(-1, 2)
        fb_errors = np.linalg.norm(diff, axis=1)

        valid_mask = st_fwd & st_bwd & (fb_errors <= self.fb_threshold)
        tracked_pts = p_next.reshape(-1, 2)

        return tracked_pts, valid_mask, fb_errors


# ---------------------------------------------------------------------------
# 4. Persistent Keyframe Memory Bank
# ---------------------------------------------------------------------------

@dataclass
class MemoryKeyframe:
    """Stored keyframe entry for descriptor re-association."""
    frame_id: int
    descriptors: np.ndarray
    keypoints: List[Tuple[float, float]]
    corners_2d: np.ndarray
    corners_3d: np.ndarray
    distance_cm: float
    viewing_angle_deg: float
    confidence: float
    pose: Optional[np.ndarray] = None


class DescriptorMemoryBank:
    """Stores high-confidence keyframe ORB/SIFT descriptors and 3D world corners."""

    def __init__(
        self,
        detector_type: str = "ORB",
        max_keyframes: int = 40,
    ) -> None:
        self.detector_type = detector_type.upper()
        self.max_keyframes = max_keyframes
        self.keyframes: List[MemoryKeyframe] = []

        if self.detector_type == "SIFT":
            self.detector = cv2.SIFT_create(nfeatures=1000)
            self.matcher = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
        else:
            self.detector = cv2.ORB_create(nfeatures=1500)
            self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

    def extract_features(
        self,
        image_gray: np.ndarray,
        mask: Optional[np.ndarray] = None,
    ) -> Tuple[List[cv2.KeyPoint], Optional[np.ndarray]]:
        """Extract keypoints and descriptors from image within mask."""
        return self.detector.detectAndCompute(image_gray, mask)

    def add_keyframe(
        self,
        frame_id: int,
        image_gray: np.ndarray,
        corners_2d: np.ndarray,
        corners_3d: np.ndarray,
        distance_cm: float,
        viewing_angle_deg: float = 0.0,
        confidence: float = 1.0,
        pose: Optional[np.ndarray] = None,
    ) -> bool:
        """Add a high-confidence keyframe to the memory bank."""
        H, W = image_gray.shape[:2]

        mask = np.zeros((H, W), dtype=np.uint8)
        hull = cv2.convexHull(corners_2d.astype(np.int32))
        cv2.fillConvexPoly(mask, hull, 255)

        kp, desc = self.extract_features(image_gray, mask=mask)
        if desc is None or len(kp) < 6:
            return False

        if self.keyframes:
            min_angle_diff = min(
                abs((kf.viewing_angle_deg - viewing_angle_deg + 180) % 360 - 180)
                for kf in self.keyframes
            )
            if min_angle_diff < 12.0 and len(self.keyframes) >= 10:
                return False

        kf = MemoryKeyframe(
            frame_id=frame_id,
            descriptors=desc,
            keypoints=[k.pt for k in kp],
            corners_2d=np.copy(corners_2d),
            corners_3d=np.copy(corners_3d),
            distance_cm=float(distance_cm),
            viewing_angle_deg=float(viewing_angle_deg),
            confidence=float(confidence),
            pose=np.copy(pose) if pose is not None else None,
        )

        if len(self.keyframes) >= self.max_keyframes:
            self.keyframes.pop(0)

        self.keyframes.append(kf)
        return True

    def reassociate(
        self,
        curr_gray: np.ndarray,
        K: Optional[np.ndarray] = None,
        min_inliers: int = 6,
    ) -> Tuple[Optional[np.ndarray], float, Optional[MemoryKeyframe]]:
        """Attempt to re-associate object using stored keyframes."""
        if not self.keyframes:
            return None, 0.0, None

        kp_curr, desc_curr = self.extract_features(curr_gray)
        if desc_curr is None or len(kp_curr) < 6:
            return None, 0.0, None

        best_inliers = 0
        best_corners = None
        best_kf = None
        best_conf = 0.0

        for kf in reversed(self.keyframes):
            try:
                matches = self.matcher.knnMatch(kf.descriptors, desc_curr, k=2)
            except Exception:
                continue

            good = []
            for pair in matches:
                if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance:
                    good.append(pair[0])

            if len(good) < min_inliers:
                continue

            src_pts = np.float32([kf.keypoints[m.queryIdx] for m in good]).reshape(-1, 1, 2)
            dst_pts = np.float32([kp_curr[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

            H_mat, inlier_mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 4.0)
            if H_mat is None or inlier_mask is None:
                continue

            num_inliers = int(np.sum(inlier_mask))
            if num_inliers > best_inliers:
                src_corners = kf.corners_2d.reshape(-1, 1, 2).astype(np.float32)
                transformed = cv2.perspectiveTransform(src_corners, H_mat).reshape(-1, 2)

                best_inliers = num_inliers
                best_corners = transformed
                best_kf = kf
                best_conf = min(1.0, float(num_inliers) / 20.0)

        if best_corners is not None and best_inliers >= min_inliers:
            return best_corners, best_conf, best_kf

        return None, 0.0, None


# ---------------------------------------------------------------------------
# 5. Full ObjectMemoryTracker
# ---------------------------------------------------------------------------

class ObjectMemoryTracker:
    """Unified Persistent Memory Tracker with EKF, Optical Flow, and 360° Metrology.

    Lifecycle:
        1. Initialize on object lock with (image, corners_2d, corners_3d).
        2. Frame-to-frame tracking via forward-backward optical flow.
        3. EKF prediction during occlusion, blur, or erratic motion.
        4. Memory bank re-association if tracking is lost.
        5. Drops tracking only if >85% of target leaves frame.
        6. Real-time pinhole distance metrology Z (cm).
        7. 360° running weighted average dimension updating.
    """

    def __init__(
        self,
        detector_type: str = "ORB",
        focal_length_px: float = 1500.0,
        initial_lwh_cm: Tuple[float, float, float] = (30.0, 20.0, 15.0),
    ) -> None:
        self.focal_length_px = float(focal_length_px)
        self.lwh_cm = tuple(float(x) for x in initial_lwh_cm)
        self.detector_type = detector_type

        self.ekf = CornerEKF(num_corners=8)
        self.flow = ForwardBackwardOpticalFlow(fb_threshold=1.5)
        self.memory_bank = DescriptorMemoryBank(detector_type=detector_type)

        self.prev_gray: Optional[np.ndarray] = None
        self.current_corners_2d: Optional[np.ndarray] = None
        self.current_corners_3d: Optional[np.ndarray] = None
        self.current_distance_cm: float = 150.0
        self.frame_count: int = 0
        self.status: str = "IDLE"  # LOCKED, TRACKING, PREDICTING, REACQUIRED, LOST
        self.viewing_angle_deg: float = 0.0
        self.out_of_frame_ratio: float = 0.0

    def initialize(
        self,
        image: np.ndarray,
        corners_2d: np.ndarray,
        corners_3d: Optional[np.ndarray] = None,
        K: Optional[np.ndarray] = None,
        initial_lwh_cm: Optional[Tuple[float, float, float]] = None,
        pose: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """Lock on target and initialize all filters and memory bank."""
        if initial_lwh_cm is not None:
            self.lwh_cm = tuple(float(x) for x in initial_lwh_cm)
        if K is not None:
            self.focal_length_px = float(K[0, 0])

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if (image.ndim == 3 and image.shape[2] == 3) else image
        self.prev_gray = np.copy(gray)
        self.current_corners_2d = np.asarray(corners_2d, dtype=float).reshape(-1, 2)

        if corners_3d is not None:
            self.current_corners_3d = np.asarray(corners_3d, dtype=float).reshape(-1, 3)
        else:
            l_m, w_m, h_m = [dim / 100.0 for dim in self.lwh_cm]
            self.current_corners_3d = np.array([
                [-l_m/2, -w_m/2, -h_m/2],
                [ l_m/2, -w_m/2, -h_m/2],
                [ l_m/2,  w_m/2, -h_m/2],
                [-l_m/2,  w_m/2, -h_m/2],
                [-l_m/2, -w_m/2,  h_m/2],
                [ l_m/2, -w_m/2,  h_m/2],
                [ l_m/2,  w_m/2,  h_m/2],
                [-l_m/2,  w_m/2,  h_m/2],
            ], dtype=float)

        self.ekf.initialize(self.current_corners_2d)
        self.frame_count = 0
        self.status = "LOCKED"

        self.current_distance_cm = self._estimate_distance(self.current_corners_2d)

        self.memory_bank.add_keyframe(
            frame_id=0,
            image_gray=self.prev_gray,
            corners_2d=self.current_corners_2d,
            corners_3d=self.current_corners_3d,
            distance_cm=self.current_distance_cm,
            viewing_angle_deg=0.0,
            confidence=1.0,
            pose=pose,
        )

        return self._make_result_dict(confidence=1.0, is_reacquired=False)

    def process_frame(
        self,
        image: np.ndarray,
        K: Optional[np.ndarray] = None,
        pose: Optional[np.ndarray] = None,
        viewing_angle_deg: Optional[float] = None,
        dt: float = 1.0 / 30.0,
    ) -> Dict[str, Any]:
        """Process consecutive video frame: optical flow, EKF, re-association, and metrology."""
        if self.status == "IDLE" or self.current_corners_2d is None:
            return {"status": "LOST", "message": "Tracker not initialized."}

        curr_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if (image.ndim == 3 and image.shape[2] == 3) else image
        H, W = curr_gray.shape[:2]

        # Check if target was already forced out of frame
        if compute_out_of_frame_ratio(self.current_corners_2d, (H, W)) > 0.85:
            self.status = "LOST"
            return {
                "status": "LOST",
                "reason": "TARGET_LEFT_FRAME",
                "out_of_frame_ratio": 1.0,
                "distance_cm": round(self.current_distance_cm, 1),
                "dimensions_cm": {
                    "L": round(self.lwh_cm[0], 2),
                    "W": round(self.lwh_cm[1], 2),
                    "H": round(self.lwh_cm[2], 2),
                },
            }

        self.frame_count += 1
        if K is not None:
            self.focal_length_px = float(K[0, 0])
        if viewing_angle_deg is not None:
            self.viewing_angle_deg = float(viewing_angle_deg)

        # Step 1: EKF state prediction
        predicted_corners = self.ekf.predict(dt=dt)

        # Step 2: Optical flow with forward-backward validation
        tracked_corners, valid_mask, fb_errs = self.flow.track(
            self.prev_gray, curr_gray, self.current_corners_2d
        )
        valid_count = int(np.sum(valid_mask))
        flow_success = valid_count >= 5

        is_reacquired = False
        confidence = 0.0

        if flow_success:
            confidence = float(valid_count) / float(len(valid_mask))
            updated_corners = self.ekf.update(
                tracked_corners, valid_mask=valid_mask, confidence=confidence
            )
            self.current_corners_2d = updated_corners
            self.status = "TRACKING"
        else:
            # Step 3: Attempt re-association via descriptor memory bank
            reacquired_pts, re_conf, matched_kf = self.memory_bank.reassociate(curr_gray, K=K)
            if reacquired_pts is not None and re_conf >= 0.30:
                updated_corners = self.ekf.update(reacquired_pts, confidence=re_conf)
                self.current_corners_2d = updated_corners
                self.status = "REACQUIRED"
                is_reacquired = True
                confidence = re_conf
            else:
                self.current_corners_2d = predicted_corners
                self.status = "PREDICTING"
                confidence = 0.45

        # Step 4: Out-of-frame check (>85% leaves frame rule)
        self.out_of_frame_ratio = compute_out_of_frame_ratio(self.current_corners_2d, (H, W))
        if self.out_of_frame_ratio > 0.85:
            self.status = "LOST"
            return {
                "status": "LOST",
                "reason": "TARGET_LEFT_FRAME",
                "out_of_frame_ratio": round(self.out_of_frame_ratio, 3),
                "distance_cm": round(self.current_distance_cm, 1),
                "dimensions_cm": {
                    "L": round(self.lwh_cm[0], 2),
                    "W": round(self.lwh_cm[1], 2),
                    "H": round(self.lwh_cm[2], 2),
                },
            }

        # Step 5: Update real-time distance Z
        self.current_distance_cm = self._estimate_distance(self.current_corners_2d)

        # Step 6: 360-degree dimension running average update
        self._update_dimensions_360(confidence)

        # Step 7: Add high-confidence keyframe to memory bank periodically
        if confidence >= 0.80 and (self.frame_count % 10 == 0 or is_reacquired):
            self.memory_bank.add_keyframe(
                frame_id=self.frame_count,
                image_gray=curr_gray,
                corners_2d=self.current_corners_2d,
                corners_3d=self.current_corners_3d,
                distance_cm=self.current_distance_cm,
                viewing_angle_deg=self.viewing_angle_deg,
                confidence=confidence,
                pose=pose,
            )

        self.prev_gray = np.copy(curr_gray)
        return self._make_result_dict(confidence=confidence, is_reacquired=is_reacquired)

    def _estimate_distance(self, corners_2d: np.ndarray) -> float:
        """Estimate distance Z (cm) from camera to box center using pinhole metrology."""
        pts = np.asarray(corners_2d, dtype=float)
        min_u, max_u = np.min(pts[:, 0]), np.max(pts[:, 0])
        min_v, max_v = np.min(pts[:, 1]), np.max(pts[:, 1])

        px_width = max(max_u - min_u, 1.0)
        px_height = max(max_v - min_v, 1.0)

        real_w = max(self.lwh_cm[0], self.lwh_cm[1])
        real_h = self.lwh_cm[2]

        z_w = calculate_distance_z(self.focal_length_px, real_w, px_width)
        z_h = calculate_distance_z(self.focal_length_px, real_h, px_height)

        valid_z = [z for z in [z_w, z_h] if 10.0 <= z <= 500.0]
        if valid_z:
            return float(np.median(valid_z))
        return self.current_distance_cm

    def _update_dimensions_360(self, confidence: float) -> None:
        """Update L, W, H dimensions using pixel-to-cm metrology and running weighted average."""
        if self.current_corners_2d is None or len(self.current_corners_2d) < 8:
            return

        pts = self.current_corners_2d
        edge_01_px = float(np.linalg.norm(pts[1] - pts[0]))
        edge_12_px = float(np.linalg.norm(pts[2] - pts[1]))
        edge_04_px = float(np.linalg.norm(pts[4] - pts[0]))

        meas_L = pixel_to_cm(edge_01_px, self.current_distance_cm, self.focal_length_px)
        meas_W = pixel_to_cm(edge_12_px, self.current_distance_cm, self.focal_length_px)
        meas_H = pixel_to_cm(edge_04_px, self.current_distance_cm, self.focal_length_px)

        if 5.0 <= meas_L <= 150.0 and 5.0 <= meas_W <= 150.0 and 3.0 <= meas_H <= 150.0:
            self.lwh_cm = update_360_running_average(
                self.lwh_cm,
                (meas_L, meas_W, meas_H),
                viewing_angle_deg=self.viewing_angle_deg,
                confidence=confidence,
                alpha=0.15,
            )

    def _make_result_dict(self, confidence: float, is_reacquired: bool) -> Dict[str, Any]:
        """Construct full standardized tracking result payload."""
        L_cm, W_cm, H_cm = self.lwh_cm
        vol_weight = (L_cm * W_cm * H_cm) / 5000.0

        return {
            "status": self.status,
            "corners_2d": self.current_corners_2d.tolist() if self.current_corners_2d is not None else [],
            "corners_3d": self.current_corners_3d.tolist() if self.current_corners_3d is not None else [],
            "distance_cm": round(float(self.current_distance_cm), 1),
            "distance_m": round(float(self.current_distance_cm) / 100.0, 3),
            "dimensions_cm": {
                "L": round(float(L_cm), 2),
                "W": round(float(W_cm), 2),
                "H": round(float(H_cm), 2),
            },
            "volumetric_weight_kg": round(float(vol_weight), 4),
            "confidence": round(float(confidence), 3),
            "is_reacquired": is_reacquired,
            "out_of_frame_ratio": round(float(self.out_of_frame_ratio), 3),
            "frame_count": self.frame_count,
            "memory_bank_size": len(self.memory_bank.keyframes),
        }
