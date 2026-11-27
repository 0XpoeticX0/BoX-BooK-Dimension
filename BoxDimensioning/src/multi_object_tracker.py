"""
src/multi_object_tracker.py
===========================
Two-stage Multi-Object Detection, Persistent Tracking, and Cropped Candidate 3
3D Measurement Pipeline:
  Stage 1: Multi-object box proposals (YOLO11n 'book' + salient rectangular contour proposals, NMS-merged).
  Stage 2: Session 6 Spatial DSNT + prob_head + cat_head verification on each crop,
           transforming crop-local 8 corners back into original full-frame coordinates
           so original calibrated camera intrinsics K remain exact.
  Stage 3: Persistent IoU + Centroid Multi-Object Tracker with locked selected_track_id,
           occlusion/loss handling ('Object lost - tap to select again'),
           and Phase 1 Method A multi-view reconstruction (min_views=2) with
           three honest states: SCANNING -> MEASURING -> LOCKED.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image

from .candidate3_pipeline import (
    _estimate_relative_poses_pnp,
    get_candidate3_models,
)
import phase1_candidate as p1  # noqa: E402
import sequential_core as core  # noqa: E402

try:
    from ultralytics import YOLO
except Exception:
    YOLO = None

_YOLO_MODEL = None


def _get_yolo():
    global _YOLO_MODEL
    if _YOLO_MODEL is None and YOLO is not None:
        yp = r"E:\Compitation\yolo11n.pt"
        try:
            _YOLO_MODEL = YOLO(yp)
        except Exception:
            _YOLO_MODEL = False
    return _YOLO_MODEL if _YOLO_MODEL else None


def _iou_xyxy(a: np.ndarray, b: np.ndarray) -> float:
    x1 = max(float(a[0]), float(b[0]))
    y1 = max(float(a[1]), float(b[1]))
    x2 = min(float(a[2]), float(b[2]))
    y2 = min(float(a[3]), float(b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, float(a[2] - a[0])) * max(0.0, float(a[3] - a[1]))
    area_b = max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))
    return inter / max(1e-6, area_a + area_b - inter)


def _nms_boxes(boxes: List[np.ndarray], scores: List[float], iou_thr: float = 0.45) -> List[int]:
    order = sorted(range(len(boxes)), key=lambda i: scores[i], reverse=True)
    keep: List[int] = []
    for idx in order:
        if all(_iou_xyxy(boxes[idx], boxes[k]) < iou_thr for k in keep):
            keep.append(idx)
    return keep


def propose_object_boxes(frame_bgr: np.ndarray, max_proposals: int = 8) -> List[Tuple[np.ndarray, float]]:
    """
    Generate multi-object normalized [x1, y1, x2, y2] proposals using:
      1. YOLO11n (book / rectangular object detections)
      2. Multi-threshold Canny + adaptive contour rectangular proposals (catches cereal boxes & books).
    """
    h, w = frame_bgr.shape[:2]
    proposals: List[np.ndarray] = []
    scores: List[float] = []

    ym = _get_yolo()
    if ym is not None:
        res = ym.predict(frame_bgr, imgsz=320, conf=0.18, verbose=False)[0]
        for box, cls_id, conf in zip(res.boxes.xyxyn.cpu().numpy(), res.boxes.cls.cpu().numpy(), res.boxes.conf.cpu().numpy()):
            name = ym.names.get(int(cls_id), "")
            if name in ("book", "suitcase", "handbag", "backpack", "laptop", "tv", "refrigerator", "microwave", "oven"):
                bw, bh = box[2] - box[0], box[3] - box[1]
                if 0.04 <= bw * bh <= 0.85:
                    proposals.append(np.clip(box, 0.0, 1.0))
                    scores.append(float(conf) + 0.35)

    # Salient contour proposals (RETR_TREE + morphological gradient) for boxes on busy backgrounds
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 45, 130)
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7)))
    contours, _ = cv2.findContours(closed, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    img_area = float(w * h)
    for cnt in sorted(contours, key=cv2.contourArea, reverse=True)[:40]:
        x, y, bw, bh = cv2.boundingRect(cnt)
        rect_area = float(bw * bh)
        area_frac = rect_area / img_area
        if area_frac < 0.03 or area_frac > 0.72:
            continue
        aspect = bw / max(1.0, float(bh))
        if aspect < 0.25 or aspect > 4.0:
            continue
        extent = cv2.contourArea(cnt) / max(1.0, rect_area)
        if extent < 0.35:
            continue
        b = np.array([x / w, y / h, (x + bw) / w, (y + bh) / h], dtype=np.float32)
        proposals.append(b)
        scores.append(0.45 + min(0.35, extent * 0.4))

    if not proposals:
        return []
    keep = _nms_boxes(proposals, scores, iou_thr=0.45)[:max_proposals]
    return [(proposals[i], scores[i]) for i in keep]


@torch.no_grad()
def predict_session6_on_crop(frame_bgr: np.ndarray, box_norm: np.ndarray, pad: float = 0.12) -> Dict[str, Any]:
    """
    Crop the detected object with padding, run Session 6 Spatial DSNT + cat_head + prob_head,
    and transform crop-normalized 8 corners back to original full-frame normalized coordinates.
    """
    h, w = frame_bgr.shape[:2]
    bw = float(box_norm[2] - box_norm[0])
    bh = float(box_norm[3] - box_norm[1])
    x1 = max(0, int((box_norm[0] - pad * bw) * w))
    y1 = max(0, int((box_norm[1] - pad * bh) * h))
    x2 = min(w, int((box_norm[2] + pad * bw) * w))
    y2 = min(h, int((box_norm[3] + pad * bh) * h))
    cw, ch = max(16, x2 - x1), max(16, y2 - y1)

    crop_bgr = frame_bgr[y1:y1 + ch, x1:x1 + cw]
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb).resize((224, 224), Image.BILINEAR)
    t_in = TF.normalize(TF.to_tensor(pil_img), core.IMAGENET_MEAN, core.IMAGENET_STD).unsqueeze(0)

    s5_model, s6_model, _ = get_candidate3_models()
    f_map = s5_model.features(t_in)
    f_glb = s5_model.avgpool(f_map).flatten(1)
    cat_logits = s5_model.cat_head(f_glb)
    box_prob = float(s5_model.prob_head(f_glb).item())
    category = "cereal_box" if int(cat_logits.argmax(dim=-1).item()) == 1 else "book"

    if s6_model is not None:
        coords, vis_logits, _, _, _ = s6_model.forward_from_features(f_map)
        kp_crop = coords[0].numpy().reshape(8, 2)
        vis = torch.sigmoid(vis_logits[0]).numpy()
    else:
        kp_crop = s5_model.head(f_glb).sigmoid()[0].numpy().reshape(8, 2)
        vis = s5_model.conf_head(f_glb)[0].numpy()

    # Exact crop -> full-frame coordinate transform
    kp_full = np.zeros((8, 2), dtype=float)
    kp_full[:, 0] = (x1 + kp_crop[:, 0] * cw) / float(w)
    kp_full[:, 1] = (y1 + kp_crop[:, 1] * ch) / float(h)

    return {
        "box_prob": box_prob,
        "category": category,
        "corners_full": kp_full,
        "vis": vis,
        "is_border_truncated": bool(np.any((kp_full < 0.015) | (kp_full > 0.985))),
    }


@dataclass
class TrackedObject:
    track_id: int
    box_norm: np.ndarray
    category: str
    box_prob: float
    corners_full: np.ndarray
    vis: np.ndarray
    last_seen_ts: float
    missed_frames: int = 0
    views: List[Tuple[np.ndarray, np.ndarray]] = field(default_factory=list)  # (kp_full, vis)
    dims_ema: Optional[np.ndarray] = None
    locked_dims: Optional[np.ndarray] = None
    state: str = "IDLE"  # IDLE -> SCANNING -> MEASURING -> LOCKED


class LiveMultiObjectSession:
    """
    Maintains persistent track IDs across camera frames, locks onto user-selected track_id,
    collects multi-view Candidate 3 observations for ONLY the selected object,
    and smoothly transitions SCANNING -> MEASURING -> LOCKED.
    """

    def __init__(self, K: np.ndarray, min_views: int = 2, blur_threshold: float = 100.0):
        self.K = K
        self.min_views = min_views
        self.blur_threshold = blur_threshold
        self.next_id = 1
        self.tracks: Dict[int, TrackedObject] = {}
        self.selected_id: Optional[int] = None
        self.lost_message: Optional[str] = None
        self.last_measure_ts: float = 0.0

    def reset(self):
        self.tracks.clear()
        self.selected_id = None
        self.lost_message = None

    def select_at(self, tap_x: float, tap_y: float) -> Optional[int]:
        """Select the object containing (tap_x, tap_y) or nearest to it; tap selected again to deselect."""
        self.lost_message = None
        best_id = None
        best_dist = 1e9
        for tid, tr in self.tracks.items():
            b = tr.box_norm
            inside = (b[0] <= tap_x <= b[2]) and (b[1] <= tap_y <= b[3])
            cx, cy = 0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])
            dist = float(np.hypot(tap_x - cx, tap_y - cy))
            if inside and dist < best_dist:
                best_dist = dist
                best_id = tid
        if best_id is None:
            # Fallback nearest center within 0.20 normalized radius
            for tid, tr in self.tracks.items():
                b = tr.box_norm
                cx, cy = 0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])
                dist = float(np.hypot(tap_x - cx, tap_y - cy))
                if dist < 0.20 and dist < best_dist:
                    best_dist = dist
                    best_id = tid

        if best_id is not None and best_id == self.selected_id:
            self.deselect()
            return None
        if best_id is not None:
            self.selected_id = best_id
            tr = self.tracks[best_id]
            tr.views.clear()
            tr.dims_ema = None
            tr.locked_dims = None
            tr.state = "SCANNING"
        return self.selected_id

    def deselect(self):
        if self.selected_id is not None and self.selected_id in self.tracks:
            self.tracks[self.selected_id].state = "IDLE"
        self.selected_id = None
        self.lost_message = None

    def process_frame(self, frame_bgr: np.ndarray) -> Dict[str, Any]:
        t0 = time.perf_counter()
        now = time.time()
        h, w = frame_bgr.shape[:2]
        blur_var = float(cv2.Laplacian(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
        is_blurry = blur_var < self.blur_threshold

        raw_props = propose_object_boxes(frame_bgr)
        verified_dets: List[Tuple[np.ndarray, Dict[str, Any]]] = []
        for box_norm, _ in raw_props:
            pred = predict_session6_on_crop(frame_bgr, box_norm)
            if pred["box_prob"] >= 0.25:
                verified_dets.append((box_norm, pred))

        # IoU + centroid association (never silently switch selected_id to a different object)
        matched_tracks = set()
        matched_dets = set()
        pairs = []
        for tid, tr in self.tracks.items():
            for di, (d_box, _) in enumerate(verified_dets):
                iou = _iou_xyxy(tr.box_norm, d_box)
                if iou >= 0.25:
                    pairs.append((iou, tid, di))
        pairs.sort(reverse=True)
        for iou, tid, di in pairs:
            if tid in matched_tracks or di in matched_dets:
                continue
            matched_tracks.add(tid)
            matched_dets.add(di)
            d_box, pred = verified_dets[di]
            tr = self.tracks[tid]
            tr.box_norm = 0.65 * d_box + 0.35 * tr.box_norm
            tr.category = pred["category"]
            tr.box_prob = pred["box_prob"]
            tr.corners_full = pred["corners_full"]
            tr.vis = pred["vis"]
            tr.last_seen_ts = now
            tr.missed_frames = 0

        # Mark unmatched tracks
        to_delete = []
        for tid, tr in self.tracks.items():
            if tid not in matched_tracks:
                tr.missed_frames += 1
                if tid == self.selected_id and tr.missed_frames >= 10:
                    self.lost_message = "Object lost — tap to select again"
                    self.selected_id = None
                    to_delete.append(tid)
                elif tid != self.selected_id and tr.missed_frames >= 4:
                    to_delete.append(tid)
        for tid in to_delete:
            del self.tracks[tid]

        # Spawn new tracks for unmatched detections
        for di, (d_box, pred) in enumerate(verified_dets):
            if di in matched_dets:
                continue
            tid = self.next_id
            self.next_id += 1
            self.tracks[tid] = TrackedObject(
                track_id=tid,
                box_norm=d_box,
                category=pred["category"],
                box_prob=pred["box_prob"],
                corners_full=pred["corners_full"],
                vis=pred["vis"],
                last_seen_ts=now,
            )

        # Update selected object multi-view measurement (ONLY selected object!)
        selected_payload = None
        if self.selected_id is not None and self.selected_id in self.tracks:
            tr = self.tracks[self.selected_id]
            is_trunc = bool(np.any((tr.corners_full < 0.015) | (tr.corners_full > 0.985)))
            if not is_blurry and not is_trunc and tr.missed_frames == 0:
                # Require viewpoint change before adding new view
                should_add = len(tr.views) == 0
                if not should_add:
                    prev_kp = tr.views[-1][0]
                    disp = float(np.mean(np.linalg.norm(tr.corners_full - prev_kp, axis=-1)))
                    if disp >= 0.015:
                        should_add = True
                if should_add:
                    tr.views.append((tr.corners_full.copy(), tr.vis.copy()))
                    if len(tr.views) > 8:
                        tr.views = tr.views[-8:]

            if len(tr.views) >= self.min_views and (now - self.last_measure_ts) >= 0.35:
                self.last_measure_ts = now
                kps = [v[0] for v in tr.views]
                cfs = [v[1] for v in tr.views]
                aes, max_base = _estimate_relative_poses_pnp(kps, w, h, self.K)
                if max_base >= 0.04:
                    dims_m, _, _ = p1.fit_and_refine_cuboid_joint(aes, kps, cfs, ndc_swap=False)
                    dims_cm = np.sort(dims_m * 100.0)[::-1]
                    if tr.dims_ema is None:
                        tr.dims_ema = dims_cm
                    else:
                        # Reject sudden jumps > 40%
                        rel = np.max(np.abs(dims_cm - tr.dims_ema) / np.maximum(tr.dims_ema, 1.0))
                        if rel < 0.40:
                            tr.dims_ema = 0.65 * tr.dims_ema + 0.35 * dims_cm
                    if len(tr.views) >= 4:
                        tr.state = "LOCKED"
                        tr.locked_dims = tr.dims_ema.copy()
                    else:
                        tr.state = "MEASURING"
                else:
                    tr.state = "SCANNING"
            elif len(tr.views) < self.min_views:
                tr.state = "SCANNING"

            active_dims = tr.locked_dims if tr.locked_dims is not None else tr.dims_ema
            dims_dict = None
            vol_kg = None
            if active_dims is not None:
                L, W, H = float(active_dims[0]), float(active_dims[1]), float(active_dims[2])
                dims_dict = {"length": round(L, 1), "width": round(W, 1), "height": round(H, 1)}
                vol_kg = round((L * W * H) / 5000.0, 3)

            selected_payload = {
                "track_id": tr.track_id,
                "category": tr.category,
                "state": tr.state,
                "views_collected": len(tr.views),
                "min_views": self.min_views,
                "corners_2d": np.round(tr.corners_full, 4).tolist(),
                "dimensions_cm": dims_dict,
                "volumetric_weight_kg": vol_kg,
                "instruction": "Move your phone around the object" if tr.state == "SCANNING" else None,
            }

        objects_out = [
            {
                "track_id": tid,
                "box_norm": np.round(tr.box_norm, 4).tolist(),
                "category": tr.category,
                "box_prob": round(tr.box_prob, 2),
                "selected": tid == self.selected_id,
                "missed": tr.missed_frames > 0,
            }
            for tid, tr in self.tracks.items()
        ]

        return {
            "objects": objects_out,
            "selected": selected_payload,
            "lost_message": self.lost_message,
            "blur_var": round(blur_var, 1),
            "is_blurry": is_blurry,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }
