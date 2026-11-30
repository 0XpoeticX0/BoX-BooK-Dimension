"""
Comprehensive Validation-Only Geometry Accuracy Evaluation for Preserved Baseline:
  - Pipeline A: DSNT with ground-truth object crops
  - Pipeline B: YOLO11n predicted bounding box -> DSNT predicted corners
  - Evaluates ONLY parcel_val_manifest.json (has_3d_corners=True). NEVER touches test.
  - Generates JSON report, CSV predictions, >=100 visual overlays + worst-case overlays.
"""
from __future__ import annotations

import csv
import json
import math
import random
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision.transforms import functional as TF

from universal_pipeline.config import load_config
from universal_pipeline.models import UniversalBoxCornerNet
from universal_pipeline.validator import ALL_12_EDGES, H_PAIRS, L_PAIRS, W_PAIRS

# 6 faces as 4-vertex cycles in canonical 8-corner topology
CUBOID_FACES = [
    (0, 1, 3, 2),  # back/left
    (4, 5, 7, 6),  # front/right
    (0, 1, 5, 4),
    (2, 3, 7, 6),
    (0, 2, 6, 4),
    (1, 3, 7, 5),
]

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def _seg_intersect_2d(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, p4: np.ndarray) -> bool:
    """Return True if open segments (p1,p2) and (p3,p4) properly intersect in 2D."""
    def ccw(a, b, c):
        return (c[1] - a[1]) * (b[0] - a[0]) > (b[1] - a[1]) * (c[0] - a[0])
    return (ccw(p1, p3, p4) != ccw(p2, p3, p4)) and (ccw(p1, p2, p3) != ccw(p1, p2, p4))


def _check_topology(corners: np.ndarray) -> Tuple[bool, int]:
    """
    Check for crossed edges on any of the 6 cuboid faces and flipped opposite edges.
    Returns (is_invalid, crossed_face_count).
    """
    crossed_faces = 0
    for a, b, c, d in CUBOID_FACES:
        # Opposite edges of quad (a,b,c,d): (a,b) vs (c,d) and (b,c) vs (d,a)
        if _seg_intersect_2d(corners[a], corners[b], corners[c], corners[d]) or _seg_intersect_2d(
            corners[b], corners[c], corners[d], corners[a]
        ):
            crossed_faces += 1

    # Also check if any axis family has strongly opposing edge directions (cos < -0.2)
    flipped_axis = False
    for pairs in (L_PAIRS, W_PAIRS, H_PAIRS):
        vecs = np.array([corners[b] - corners[a] for a, b in pairs], dtype=np.float32)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        if np.any(norms < 1e-4):
            flipped_axis = True
            break
        dirs = vecs / np.maximum(norms, 1e-6)
        mean_dir = dirs.mean(axis=0)
        mn = np.linalg.norm(mean_dir)
        if mn < 1e-4:
            flipped_axis = True
            break
        mean_dir /= mn
        if np.any((dirs @ mean_dir) < 0.0):
            flipped_axis = True
            break

    return (crossed_faces > 0 or flipped_axis), crossed_faces


def _iou_xyxy(a: List[float], b: List[float]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    iw = max(0.0, x2 - x1)
    ih = max(0.0, y2 - y1)
    inter = iw * ih
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 1e-6 else 0.0


def _infer_crop(
    model: torch.nn.Module,
    img_rgb: np.ndarray,
    box_xyxy: List[float],
    img_size: int = 224,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Tuple[int, int, int, int]]:
    """Run DSNT on a padded crop of img_rgb; return (pred_crop_norm, pred_img_px, cat_logits, crop_rect)."""
    ih, iw = img_rgb.shape[:2]
    bx1, by1, bx2, by2 = [float(v) for v in box_xyxy]
    bw = max(8.0, bx2 - bx1)
    bh = max(8.0, by2 - by1)
    pad = 0.18
    cx1 = max(0, int(bx1 - pad * bw))
    cy1 = max(0, int(by1 - pad * bh))
    cx2 = min(iw, int(bx2 + pad * bw))
    cy2 = min(ih, int(by2 + pad * bh))
    cw = max(8, cx2 - cx1)
    ch = max(8, cy2 - cy1)

    crop = img_rgb[cy1:cy2, cx1:cx2]
    pil_crop = Image.fromarray(crop).resize((img_size, img_size), Image.BILINEAR)
    t_img = TF.normalize(TF.to_tensor(pil_crop), MEAN, STD).unsqueeze(0)
    with torch.no_grad():
        c_p, _, cat_logits, _, _ = model(t_img)
    pred_crop = c_p[0].cpu().numpy()  # [8, 2]
    pred_px = np.stack([pred_crop[:, 0] * cw + cx1, pred_crop[:, 1] * ch + cy1], axis=-1)
    return pred_crop, pred_px, cat_logits[0].cpu().numpy(), (cx1, cy1, cw, ch)


def _viewing_angle_bin(rec: Dict[str, Any]) -> str:
    """Estimate viewing elevation/angle from 3D cuboid corners in camera space."""
    c3 = rec.get("corners_3d_cam_ordered")
    if not c3 or len(c3) != 8:
        return "unknown"
    pts = np.asarray(c3, dtype=np.float32)
    center = pts.mean(axis=0)
    # Camera looks along +Z; elevation angle = atan2(-y, z) or pitch from center
    dist = float(np.linalg.norm(center))
    if dist < 1e-4:
        return "unknown"
    # Angle between camera optical axis and object-to-camera ray, plus top-down tilt
    # Also compute height-axis (H_PAIRS) alignment with camera Z
    h_vecs = np.array([pts[b] - pts[a] for a, b in H_PAIRS], dtype=np.float32)
    h_dir = h_vecs.mean(axis=0)
    h_norm = float(np.linalg.norm(h_dir))
    if h_norm < 1e-5:
        return "unknown"
    h_dir /= h_norm
    # |dot(h_dir, [0,0,1])|: 0 = level side view, 1 = top-down/bottom-up view
    tilt_deg = math.degrees(math.asin(min(1.0, abs(float(h_dir[2])))))
    if tilt_deg < 20.0:
        return "low_angle (<20 deg)"
    if tilt_deg < 45.0:
        return "oblique (20-45 deg)"
    return "steep_top_down (>=45 deg)"


def _size_bin(rec: Dict[str, Any]) -> str:
    bx1, by1, bx2, by2 = rec["bbox_2d_xyxy"]
    iw = max(1, rec["img_w"])
    ih = max(1, rec["img_h"])
    area_frac = ((bx2 - bx1) * (by2 - by1)) / float(iw * ih)
    if area_frac < 0.08:
        return "small (<8% img)"
    if area_frac < 0.25:
        return "medium (8-25% img)"
    return "large (>=25% img)"


def _summarize_records(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not rows:
        return {"count": 0}
    norm_errs = np.array([r["norm_err"] for r in rows], dtype=np.float64)
    crop_px_errs = np.array([r["crop_px_err"] for r in rows], dtype=np.float64)
    img_px_errs = np.array([r["img_px_err"] for r in rows], dtype=np.float64)
    per_corner = np.array([r["per_corner_norm"] for r in rows], dtype=np.float64)  # [N, 8]
    edge_ep = np.array([r["edge_endpoint_norm"] for r in rows], dtype=np.float64)  # [N, 12]
    edge_ang = np.array([r["edge_angle_deg"] for r in rows], dtype=np.float64)  # [N, 12]

    all_c_errs = per_corner.reshape(-1)
    pck_crop_2 = float(np.mean(all_c_errs <= 0.02))
    pck_crop_5 = float(np.mean(all_c_errs <= 0.05))
    pck_crop_10 = float(np.mean(all_c_errs <= 0.10))

    # Also PCK relative to GT bbox diagonal
    diag_errs = np.concatenate([np.array(r["per_corner_diag_norm"]) for r in rows])
    pck_diag_2 = float(np.mean(diag_errs <= 0.02))
    pck_diag_5 = float(np.mean(diag_errs <= 0.05))
    pck_diag_10 = float(np.mean(diag_errs <= 0.10))

    invalid_topo = sum(1 for r in rows if r["invalid_topology"])
    crossed_samples = sum(1 for r in rows if r["crossed_faces"] > 0)
    total_crossed_faces = sum(r["crossed_faces"] for r in rows)

    return {
        "count": len(rows),
        "mean_corner_err_norm": round(float(norm_errs.mean()), 5),
        "median_corner_err_norm": round(float(np.median(norm_errs)), 5),
        "mean_corner_px_err_224crop": round(float(crop_px_errs.mean()), 2),
        "median_corner_px_err_224crop": round(float(np.median(crop_px_errs)), 2),
        "mean_corner_px_err_fullimg": round(float(img_px_errs.mean()), 2),
        "median_corner_px_err_fullimg": round(float(np.median(img_px_errs)), 2),
        "pck_crop": {
            "PCK@2%": round(pck_crop_2, 4),
            "PCK@5%": round(pck_crop_5, 4),
            "PCK@10%": round(pck_crop_10, 4),
        },
        "pck_bbox_diag": {
            "PCK@2%": round(pck_diag_2, 4),
            "PCK@5%": round(pck_diag_5, 4),
            "PCK@10%": round(pck_diag_10, 4),
        },
        "per_corner_mean_norm": {f"C{i}": round(float(per_corner[:, i].mean()), 5) for i in range(8)},
        "per_corner_median_norm": {f"C{i}": round(float(np.median(per_corner[:, i])), 5) for i in range(8)},
        "per_edge_endpoint_norm": {
            f"E{idx}({a}-{b})": round(float(edge_ep[:, idx].mean()), 5)
            for idx, (a, b) in enumerate(ALL_12_EDGES)
        },
        "per_edge_angle_deg": {
            f"E{idx}({a}-{b})": round(float(edge_ang[:, idx].mean()), 2)
            for idx, (a, b) in enumerate(ALL_12_EDGES)
        },
        "invalid_topology_count": invalid_topo,
        "invalid_topology_rate": round(invalid_topo / len(rows), 4),
        "crossed_edge_sample_count": crossed_samples,
        "total_crossed_faces": total_crossed_faces,
    }


def _draw_overlay(
    img_bgr: np.ndarray,
    gt_px: np.ndarray,
    pred_px: np.ndarray,
    title: str,
) -> np.ndarray:
    vis = img_bgr.copy()
    # Green = GT, Red = Pred
    for a, b in ALL_12_EDGES:
        p1 = tuple(np.round(gt_px[a]).astype(int))
        p2 = tuple(np.round(gt_px[b]).astype(int))
        cv2.line(vis, p1, p2, (0, 220, 0), 2, cv2.LINE_AA)
    for i, pt in enumerate(gt_px):
        p = tuple(np.round(pt).astype(int))
        cv2.circle(vis, p, 4, (0, 255, 0), -1)
        cv2.putText(vis, f"G{i}", (p[0] + 3, p[1] - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 0), 1)

    for a, b in ALL_12_EDGES:
        p1 = tuple(np.round(pred_px[a]).astype(int))
        p2 = tuple(np.round(pred_px[b]).astype(int))
        cv2.line(vis, p1, p2, (0, 0, 240), 2, cv2.LINE_AA)
    for i, pt in enumerate(pred_px):
        p = tuple(np.round(pt).astype(int))
        cv2.circle(vis, p, 4, (0, 0, 255), -1)
        cv2.putText(vis, f"P{i}", (p[0] + 3, p[1] + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 255), 1)

    cv2.rectangle(vis, (0, 0), (vis.shape[1], 28), (15, 15, 15), -1)
    cv2.putText(vis, title, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return vis


def main() -> None:
    cfg = load_config(r"E:\Compitation\config_20gb.yaml")
    manifests_dir = Path(cfg["paths"]["manifests_dir"])
    reports_dir = Path(cfg["paths"]["reports_dir"])
    ckpt_dir = Path(cfg["paths"]["checkpoints_dir"])

    val_samples = json.loads((manifests_dir / "parcel_val_manifest.json").read_text(encoding="utf-8"))["samples"]
    val_3d = [r for r in val_samples if r.get("has_3d_corners", False)]
    print(f"Loaded {len(val_3d)} validation 3D records (test set untouched).", flush=True)

    # Load preserved DSNT best checkpoint
    dsnt_ckpt_p = ckpt_dir / "parcel_dsnt" / "best_universal_ckpt.pt"
    dsnt_ckpt = torch.load(dsnt_ckpt_p, map_location="cpu", weights_only=False)
    dsnt_model = UniversalBoxCornerNet(num_kpts=8)
    dsnt_model.load_state_dict(dsnt_ckpt["model_state"])
    dsnt_model.eval()

    # Load preserved YOLO11n best checkpoint
    from ultralytics import YOLO
    yolo_ckpt_p = ckpt_dir / "yolo11n_parcel" / "weights" / "best.pt"
    yolo_model = YOLO(str(yolo_ckpt_p))

    # Run YOLO inference once per unique validation image
    unique_imgs = sorted(set(r["image_path"] for r in val_3d))
    yolo_preds_by_img: Dict[str, List[Tuple[List[float], float]]] = {}
    print(f"Running YOLO11n inference on {len(unique_imgs)} unique val images...", flush=True)
    for i in range(0, len(unique_imgs), 32):
        batch_paths = unique_imgs[i : i + 32]
        results = yolo_model.predict(batch_paths, imgsz=320, conf=0.25, device="cpu", verbose=False)
        for p, res in zip(batch_paths, results):
            boxes = []
            if res.boxes is not None and len(res.boxes) > 0:
                xyxy = res.boxes.xyxy.cpu().numpy()
                confs = res.boxes.conf.cpu().numpy()
                for b, cf in zip(xyxy, confs):
                    boxes.append((b.tolist(), float(cf)))
            yolo_preds_by_img[p] = boxes

    rows_a: List[Dict[str, Any]] = []
    rows_b: List[Dict[str, Any]] = []
    yolo_unmatched = 0
    yolo_ious: List[float] = []
    img_cache: Dict[str, np.ndarray] = {}

    for idx, rec in enumerate(val_3d):
        ip = rec["image_path"]
        if ip not in img_cache:
            bgr = cv2.imread(ip)
            img_cache[ip] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            if len(img_cache) > 64:
                img_cache.pop(next(iter(img_cache)))
        img_rgb = img_cache[ip]
        ih, iw = img_rgb.shape[:2]

        uv_full = np.asarray(rec["corners_2d_unclipped_norm"], dtype=np.float32)
        gt_px = np.stack([uv_full[:, 0] * iw, uv_full[:, 1] * ih], axis=-1)
        bx1, by1, bx2, by2 = [float(v) for v in rec["bbox_2d_xyxy"]]
        gt_diag = max(8.0, float(math.hypot(bx2 - bx1, by2 - by1)))

        def _eval_one(pred_px: np.ndarray, crop_rect: Tuple[int, int, int, int], cat_logits: np.ndarray, extra: Dict[str, Any]) -> Dict[str, Any]:
            cx1, cy1, cw, ch = crop_rect
            gt_crop = np.stack([(gt_px[:, 0] - cx1) / float(cw), (gt_px[:, 1] - cy1) / float(ch)], axis=-1)
            pred_crop = np.stack([(pred_px[:, 0] - cx1) / float(cw), (pred_px[:, 1] - cy1) / float(ch)], axis=-1)

            c_norm_errs = np.linalg.norm(pred_crop - gt_crop, axis=-1)
            c_img_px_errs = np.linalg.norm(pred_px - gt_px, axis=-1)
            c_crop_px_errs = c_norm_errs * 224.0
            c_diag_errs = c_img_px_errs / gt_diag

            edge_ep = []
            edge_ang = []
            for a, b in ALL_12_EDGES:
                edge_ep.append(float(0.5 * (c_norm_errs[a] + c_norm_errs[b])))
                vp = pred_crop[b] - pred_crop[a]
                vt = gt_crop[b] - gt_crop[a]
                np_v = float(np.linalg.norm(vp))
                nt_v = float(np.linalg.norm(vt))
                if np_v < 1e-6 or nt_v < 1e-6:
                    edge_ang.append(90.0)
                else:
                    cos_a = float(np.clip(np.dot(vp, vt) / (np_v * nt_v), -1.0, 1.0))
                    edge_ang.append(math.degrees(math.acos(cos_a)))

            inv_topo, crossed_faces = _check_topology(pred_crop)
            out_of_grid = int(np.sum((gt_crop < 0.0357) | (gt_crop > 0.9643)))
            return {
                "idx": idx,
                "image_id": rec.get("image_id"),
                "image_path": ip,
                "source": rec["source"],
                "category": rec.get("category"),
                "size_bin": _size_bin(rec),
                "angle_bin": _viewing_angle_bin(rec),
                "norm_err": float(c_norm_errs.mean()),
                "crop_px_err": float(c_crop_px_errs.mean()),
                "img_px_err": float(c_img_px_errs.mean()),
                "per_corner_norm": c_norm_errs.tolist(),
                "per_corner_diag_norm": c_diag_errs.tolist(),
                "edge_endpoint_norm": edge_ep,
                "edge_angle_deg": edge_ang,
                "invalid_topology": inv_topo,
                "crossed_faces": crossed_faces,
                "gt_corners_outside_dsnt_grid": out_of_grid,
                "cat_logits": cat_logits.tolist(),
                "gt_px": gt_px,
                "pred_px": pred_px,
                **extra,
            }

        # Pipeline A: GT crop
        _, pred_px_a, cat_a, rect_a = _infer_crop(dsnt_model, img_rgb, rec["bbox_2d_xyxy"])
        rows_a.append(_eval_one(pred_px_a, rect_a, cat_a, {"pipeline": "A_gt_crop", "yolo_iou": 1.0}))

        # Pipeline B: Best IoU YOLO box
        best_iou = 0.0
        best_box = None
        for yb, yconf in yolo_preds_by_img.get(ip, []):
            iou = _iou_xyxy(yb, rec["bbox_2d_xyxy"])
            if iou > best_iou:
                best_iou = iou
                best_box = yb
        yolo_ious.append(best_iou)
        if best_box is not None and best_iou >= 0.30:
            _, pred_px_b, cat_b, rect_b = _infer_crop(dsnt_model, img_rgb, best_box)
            rows_b.append(_eval_one(pred_px_b, rect_b, cat_b, {"pipeline": "B_yolo_crop", "yolo_iou": best_iou}))
        else:
            yolo_unmatched += 1

    # Aggregate breakdowns for Pipeline A
    def _group_summary(rows: List[Dict[str, Any]], key: str) -> Dict[str, Any]:
        groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for r in rows:
            groups[str(r[key])].append(r)
        return {k: _summarize_records(v) for k, v in sorted(groups.items())}

    # Generate >=100 visual overlays (120 stratified) + 20 worst cases
    overlay_dir = reports_dir / "val_overlays"
    worst_dir = reports_dir / "val_overlays_worst"
    overlay_dir.mkdir(parents=True, exist_ok=True)
    worst_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(42)
    by_cat: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows_a:
        by_cat[f"{r['source']}::{r['category']}"].append(r)
    chosen_overlays: List[Dict[str, Any]] = []
    for k, grp in sorted(by_cat.items()):
        chosen_overlays.extend(rng.sample(grp, min(8, len(grp))))  # 16 * 8 = 128 images (>100)

    for i, r in enumerate(chosen_overlays):
        bgr = cv2.imread(r["image_path"])
        vis = _draw_overlay(
            bgr, r["gt_px"], r["pred_px"],
            f"A | {r['source']}::{r['category']} | norm={r['norm_err']:.3f} | px={r['img_px_err']:.1f}"
        )
        cv2.imwrite(str(overlay_dir / f"{i:03d}_{r['source']}_{r['category']}.jpg"), vis)

    worst_rows = sorted(rows_a, key=lambda x: x["norm_err"], reverse=True)[:20]
    for i, r in enumerate(worst_rows):
        bgr = cv2.imread(r["image_path"])
        vis = _draw_overlay(
            bgr, r["gt_px"], r["pred_px"],
            f"WORST#{i+1} | {r['source']}::{r['category']} | norm={r['norm_err']:.3f} | out_grid={r['gt_corners_outside_dsnt_grid']}"
        )
        cv2.imwrite(str(worst_dir / f"worst_{i:02d}_{r['source']}_{r['category']}.jpg"), vis)

    # Save CSV of predictions (Pipeline A + B summary)
    csv_p = reports_dir / "parcel_val_predictions.csv"
    b_by_idx = {r["idx"]: r for r in rows_b}
    with csv_p.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "idx", "image_id", "source", "category", "size_bin", "angle_bin",
            "A_norm_err", "A_crop_px_err", "A_img_px_err", "A_invalid_topo", "A_crossed_faces", "gt_outside_dsnt_grid",
            "B_matched", "B_yolo_iou", "B_norm_err", "B_crop_px_err", "B_img_px_err",
        ])
        for r in rows_a:
            rb = b_by_idx.get(r["idx"])
            w.writerow([
                r["idx"], r["image_id"], r["source"], r["category"], r["size_bin"], r["angle_bin"],
                round(r["norm_err"], 5), round(r["crop_px_err"], 2), round(r["img_px_err"], 2),
                r["invalid_topology"], r["crossed_faces"], r["gt_corners_outside_dsnt_grid"],
                rb is not None, round(rb["yolo_iou"], 4) if rb else 0.0,
                round(rb["norm_err"], 5) if rb else "", round(rb["crop_px_err"], 2) if rb else "",
                round(rb["img_px_err"], 2) if rb else "",
            ])

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "split": "val_only (parcel_val_manifest.json, has_3d_corners=True)",
        "baseline_checkpoints": {
            "dsnt": str(dsnt_ckpt_p),
            "dsnt_epoch": dsnt_ckpt.get("epoch"),
            "yolo11n": str(yolo_ckpt_p),
        },
        "metric_definition": {
            "val_corner_err": "Mean Euclidean distance between predicted 8 corners and GT 8 corners in unit [0,1]^2 padded-crop space (0.18 pad on GT/YOLO bbox_2d_xyxy), averaged over the 8 corners and all val samples. 0.25636 means 25.64% of padded-crop width/height (~57.4 px in 224x224 crop).",
            "dsnt_grid_bounds": "[0.035714, 0.964286] (14x14 SpatialDSNT softmax grid centers)",
        },
        "pipeline_A_gt_crop": {
            "overall": _summarize_records(rows_a),
            "by_source": _group_summary(rows_a, "source"),
            "by_family": _group_summary(rows_a, "category"),
            "by_size": _group_summary(rows_a, "size_bin"),
            "by_viewing_angle": _group_summary(rows_a, "angle_bin"),
            "samples_with_gt_corners_outside_dsnt_grid": sum(1 for r in rows_a if r["gt_corners_outside_dsnt_grid"] > 0),
        },
        "pipeline_B_yolo_to_dsnt": {
            "total_gt_3d_objects": len(val_3d),
            "matched_objects_iou_ge_0.30": len(rows_b),
            "unmatched_missed_objects": yolo_unmatched,
            "detection_recall_iou_ge_0.50": round(sum(1 for x in yolo_ious if x >= 0.50) / max(1, len(yolo_ious)), 4),
            "mean_yolo_iou": round(float(np.mean(yolo_ious)), 4),
            "overall_matched": _summarize_records(rows_b),
            "by_source_matched": _group_summary(rows_b, "source"),
        },
        "artifacts": {
            "overlays_count": len(chosen_overlays),
            "overlays_dir": str(overlay_dir),
            "worst_overlays_dir": str(worst_dir),
            "predictions_csv": str(csv_p),
        },
    }
    rep_p = reports_dir / "parcel_val_geometry_eval.json"
    rep_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"SAVED REPORT: {rep_p}", flush=True)
    print("Pipeline A overall:", json.dumps(report["pipeline_A_gt_crop"]["overall"], indent=2), flush=True)
    print("Pipeline A by_source:", json.dumps({k: {kk: v[kk] for kk in ('count','mean_corner_err_norm','median_corner_err_norm','mean_corner_px_err_224crop','pck_crop','invalid_topology_rate')} for k,v in report["pipeline_A_gt_crop"]["by_source"].items()}, indent=2), flush=True)
    print("Pipeline B matched:", json.dumps({k: report["pipeline_B_yolo_to_dsnt"][k] for k in ('matched_objects_iou_ge_0.30','unmatched_missed_objects','detection_recall_iou_ge_0.50','mean_yolo_iou')}, indent=2), flush=True)
    print("Pipeline B overall_matched:", json.dumps(report["pipeline_B_yolo_to_dsnt"]["overall_matched"], indent=2), flush=True)


if __name__ == "__main__":
    main()
