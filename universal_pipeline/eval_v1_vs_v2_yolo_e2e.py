"""
Phase 2 End-to-End Validation Comparison:
  YOLO11n (yolo11n_parcel/weights/best.pt) -> V1 (class_agnostic_dsnt)
  vs.
  YOLO11n (yolo11n_parcel/weights/best.pt) -> V2 (v2_highres_corner)
  on identical validation records & identical YOLO-predicted crops (class_agnostic_3d_val_manifest.json).
  Never touches locked test sets or modifies checkpoints.
"""
from __future__ import annotations

import json
import math
import random
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision.transforms import functional as TF

from universal_pipeline.class_agnostic_model import (
    CUBOID_FACES,
    CUBOID_SYMMETRY_PERMS,
    ClassAgnosticBoxCornerNet,
    SymmetryAwareCuboidLoss,
)
from universal_pipeline.config import load_config
from universal_pipeline.v2_cuboid_model import V2GeometryNet
from universal_pipeline.validator import ALL_12_EDGES, H_PAIRS, L_PAIRS, W_PAIRS

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def _iou_xyxy(a: List[float], b: List[float]) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1]) + max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1]) - inter
    return inter / ua if ua > 1e-6 else 0.0


def _seg_int(p1, p2, p3, p4) -> bool:
    def ccw(a, b, c):
        return (c[1] - a[1]) * (b[0] - a[0]) > (b[1] - a[1]) * (c[0] - a[0])
    return (ccw(p1, p3, p4) != ccw(p2, p3, p4)) and (ccw(p1, p2, p3) != ccw(p1, p2, p4))


def _check_topo(pc: np.ndarray) -> Tuple[bool, bool, bool]:
    crossed = any(
        _seg_int(pc[a], pc[b], pc[c], pc[d]) or _seg_int(pc[b], pc[c], pc[d], pc[a])
        for a, b, c, d in CUBOID_FACES
    )
    inv = False
    for pairs in (L_PAIRS, W_PAIRS, H_PAIRS):
        vecs = np.array([pc[b] - pc[a] for a, b in pairs], dtype=np.float32)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        if np.any(norms < 1e-4):
            inv = True
            break
        dirs = vecs / norms
        md = dirs.mean(axis=0)
        mn = np.linalg.norm(md)
        if mn < 1e-4 or np.any((dirs @ (md / mn)) < 0.0):
            inv = True
            break
    return (not crossed and not inv), crossed, inv


def _prep_crop(img_rgb: np.ndarray, box_xyxy: List[float], img_size: int = 224) -> Tuple[torch.Tensor, Tuple[int, int, int, int]]:
    ih, iw = img_rgb.shape[:2]
    bx1, by1, bx2, by2 = [float(v) for v in box_xyxy]
    bw, bh = max(8.0, bx2 - bx1), max(8.0, by2 - by1)
    cx1, cy1 = max(0, int(bx1 - 0.18 * bw)), max(0, int(by1 - 0.18 * bh))
    cx2, cy2 = min(iw, int(bx2 + 0.18 * bw)), min(ih, int(by2 + 0.18 * bh))
    cw, ch = max(8, cx2 - cx1), max(8, cy2 - cy1)
    crop = img_rgb[cy1:cy2, cx1:cx2]
    pil_crop = Image.fromarray(crop).resize((img_size, img_size), Image.BILINEAR)
    t_img = TF.normalize(TF.to_tensor(pil_crop), MEAN, STD)
    return t_img, (cx1, cy1, cw, ch)


def main() -> None:
    cfg = load_config(r"E:\Compitation\config_20gb.yaml")
    ckpt_root = Path(cfg["paths"]["checkpoints_dir"])
    manifests_dir = Path(cfg["paths"]["manifests_dir"])
    reports_dir = Path(cfg["paths"]["reports_dir"])

    val_3d = json.loads((manifests_dir / "class_agnostic_3d" / "class_agnostic_3d_val_manifest.json").read_text(encoding="utf-8"))["samples"]

    from ultralytics import YOLO
    yolo = YOLO(str(ckpt_root / "yolo11n_parcel" / "weights" / "best.pt"))

    v1 = ClassAgnosticBoxCornerNet(num_kpts=8)
    v1.load_state_dict(torch.load(ckpt_root / "class_agnostic_dsnt" / "best_universal_ckpt.pt", map_location="cpu", weights_only=False)["model_state"])
    v1.eval()

    v2 = V2GeometryNet(variant="highres_corner", pretrained=False)
    v2.load_state_dict(torch.load(ckpt_root / "v2_highres_corner" / "best_universal_ckpt.pt", map_location="cpu", weights_only=False)["model_state"])
    v2.eval()

    crit = SymmetryAwareCuboidLoss(cfg["training"]["edge_loss_weights"])

    # Run YOLO once on all unique val images
    uniq_imgs = sorted(set(r["image_path"] for r in val_3d))
    yolo_boxes: Dict[str, List[Tuple[List[float], float]]] = {}
    for i in range(0, len(uniq_imgs), 32):
        batch_p = uniq_imgs[i : i + 32]
        res = yolo.predict(batch_p, imgsz=320, conf=0.25, device="cpu", verbose=False)
        for p, r in zip(batch_p, res):
            bxs = []
            if r.boxes is not None and len(r.boxes) > 0:
                for xy, cf in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()):
                    bxs.append((xy.tolist(), float(cf)))
            yolo_boxes[p] = bxs

    # Match each GT 3D record to best YOLO box (IoU >= 0.30)
    matched_items = []
    unmatched_by_cat = defaultdict(int)
    img_cache: Dict[str, np.ndarray] = {}
    for idx, rec in enumerate(val_3d):
        ip = rec["image_path"]
        best_iou, best_box, best_conf = 0.0, None, 0.0
        for yb, ycf in yolo_boxes.get(ip, []):
            iou = _iou_xyxy(yb, rec["bbox_2d_xyxy"])
            if iou > best_iou:
                best_iou, best_box, best_conf = iou, yb, ycf
        if best_box is None or best_iou < 0.30:
            unmatched_by_cat[f"{rec['source']}::{rec.get('category')}"] += 1
            continue
        matched_items.append((idx, rec, best_box, best_iou, best_conf))

    print(f"YOLO matched {len(matched_items)}/{len(val_3d)} val records (unmatched={len(val_3d)-len(matched_items)}).", flush=True)

    # Evaluate V1 and V2 on identical matched YOLO crops
    stats = {"V1": [], "V2": []}
    for i0 in range(0, len(matched_items), 32):
        chunk = matched_items[i0 : i0 + 32]
        imgs_t, rects, gt_crops, gt_vis_list = [], [], [], []
        for _, rec, ybox, _, _ in chunk:
            ip = rec["image_path"]
            if ip not in img_cache:
                img_cache[ip] = cv2.cvtColor(cv2.imread(ip), cv2.COLOR_BGR2RGB)
                if len(img_cache) > 64:
                    img_cache.pop(next(iter(img_cache)))
            rgb = img_cache[ip]
            t_img, rect = _prep_crop(rgb, ybox, 224)
            cx1, cy1, cw, ch = rect
            uv = np.asarray(rec["corners_2d_unclipped_norm"], dtype=np.float32)
            gc = np.stack([(uv[:, 0] * rec["img_w"] - cx1) / float(cw), (uv[:, 1] * rec["img_h"] - cy1) / float(ch)], axis=-1)
            imgs_t.append(t_img)
            rects.append(rect)
            gt_crops.append(torch.from_numpy(gc))
            gt_vis_list.append(torch.tensor([1.0 if v else 0.0 for v in rec["in_frame_vis"]], dtype=torch.float32))

        xb = torch.stack(imgs_t)
        gb = torch.stack(gt_crops)
        vb = torch.stack(gt_vis_list)

        with torch.no_grad():
            c1, vis1, _ = v1(xb)
            out2 = v2(xb)
            c2, vis2, lv2 = out2["coords"], out2["vis_prob"], out2["log_var"]
            m1, _ = crit.match_gt_symmetry(c1, gb, vb)
            m2, _ = crit.match_gt_symmetry(c2, gb, vb)

        for bi, (orig_idx, rec, ybox, yiou, yconf) in enumerate(chunk):
            for name, pred_t, sym_t, vis_t, uncert in [
                ("V1", c1[bi].numpy(), m1[bi].numpy(), vis1[bi].numpy(), float(1.0 - vis1[bi].mean())),
                ("V2", c2[bi].numpy(), m2[bi].numpy(), vis2[bi].numpy(), float(torch.exp(0.5 * lv2[bi]).mean())),
            ]:
                ord_gt = gb[bi].numpy()
                ce = np.linalg.norm(pred_t - sym_t, axis=-1)
                vt, cr, iv = _check_topo(pred_t)
                e_l2, e_rel, e_ang = [], [], []
                for a, b in ALL_12_EDGES:
                    vp, vg = pred_t[b] - pred_t[a], sym_t[b] - sym_t[a]
                    e_l2.append(float(np.linalg.norm(vp - vg)))
                    lg, lp = max(1e-3, float(np.linalg.norm(vg))), float(np.linalg.norm(vp))
                    e_rel.append(abs(lp - lg) / lg)
                    e_ang.append(float(np.degrees(np.arccos(np.clip(np.dot(vp, vg) / (lp * lg), -1.0, 1.0)))) if (lp > 1e-6 and lg > 1e-6) else 90.0)
                stats[name].append({
                    "orig_idx": orig_idx,
                    "source": rec["source"],
                    "category": rec.get("category"),
                    "image_path": rec["image_path"],
                    "rect": rects[bi],
                    "sym_err": float(ce.mean()),
                    "ord_err": float(np.linalg.norm(pred_t - ord_gt, axis=-1).mean()),
                    "pck2": float(np.mean(ce <= 0.02)),
                    "pck5": float(np.mean(ce <= 0.05)),
                    "pck10": float(np.mean(ce <= 0.10)),
                    "edge_l2": float(np.mean(e_l2)),
                    "edge_rel": float(np.mean(e_rel)),
                    "edge_ang": float(np.mean(e_ang)),
                    "valid_topo": vt,
                    "crossed": cr,
                    "inverted": iv,
                    "vis_mean": float(vis_t.mean()),
                    "uncertainty": uncert,
                    "pred_crop": pred_t,
                    "gt_sym_crop": sym_t,
                })

    def _agg(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        errs = np.array([r["sym_err"] for r in rows])
        uncs = np.array([r["uncertainty"] for r in rows])
        corr = float(np.corrcoef(errs, uncs)[0, 1]) if len(rows) > 2 and np.std(uncs) > 1e-6 else 0.0
        return {
            "count": len(rows),
            "mean_sym_err": round(float(errs.mean()), 5),
            "median_sym_err": round(float(np.median(errs)), 5),
            "mean_ord_err": round(float(np.mean([r["ord_err"] for r in rows])), 5),
            "pck_2": round(float(np.mean([r["pck2"] for r in rows])), 4),
            "pck_5": round(float(np.mean([r["pck5"] for r in rows])), 4),
            "pck_10": round(float(np.mean([r["pck10"] for r in rows])), 4),
            "edge_vec_l2": round(float(np.mean([r["edge_l2"] for r in rows])), 5),
            "edge_len_rel": round(float(np.mean([r["edge_rel"] for r in rows])), 4),
            "edge_ang_deg": round(float(np.mean([r["edge_ang"] for r in rows])), 2),
            "valid_topo_rate": round(float(np.mean([r["valid_topo"] for r in rows])), 4),
            "crossed_rate": round(float(np.mean([r["crossed"] for r in rows])), 4),
            "inverted_rate": round(float(np.mean([r["inverted"] for r in rows])), 4),
            "uncertainty_err_corr": round(corr, 4),
        }

    # Generate >=100 visual overlays (120 stratified)
    ov_dir = reports_dir / "val_overlays_v1_vs_v2_yolo"
    ov_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(42)
    by_fam = defaultdict(list)
    for idx_r, r in enumerate(stats["V1"]):
        by_fam[f"{r['source']}::{r['category']}"].append(idx_r)
    chosen = []
    for k, idxs in sorted(by_fam.items()):
        chosen.extend(rng.sample(idxs, min(8, len(idxs))))
    for oi, i in enumerate(chosen[:120]):
        r1, r2 = stats["V1"][i], stats["V2"][i]
        bgr = cv2.imread(r1["image_path"])
        cx1, cy1, cw, ch = r1["rect"]
        gt_px = np.stack([r1["gt_sym_crop"][:, 0] * cw + cx1, r1["gt_sym_crop"][:, 1] * ch + cy1], axis=-1)
        v1_px = np.stack([r1["pred_crop"][:, 0] * cw + cx1, r1["pred_crop"][:, 1] * ch + cy1], axis=-1)
        v2_px = np.stack([r2["pred_crop"][:, 0] * cw + cx1, r2["pred_crop"][:, 1] * ch + cy1], axis=-1)
        for a, b in ALL_12_EDGES:
            cv2.line(bgr, tuple(np.round(gt_px[a]).astype(int)), tuple(np.round(gt_px[b]).astype(int)), (0, 220, 0), 2, cv2.LINE_AA)
            cv2.line(bgr, tuple(np.round(v1_px[a]).astype(int)), tuple(np.round(v1_px[b]).astype(int)), (240, 140, 0), 2, cv2.LINE_AA)
            cv2.line(bgr, tuple(np.round(v2_px[a]).astype(int)), tuple(np.round(v2_px[b]).astype(int)), (0, 0, 240), 2, cv2.LINE_AA)
        cv2.rectangle(bgr, (0, 0), (bgr.shape[1], 28), (15, 15, 15), -1)
        cv2.putText(bgr, f"GT(G) V1(B)={r1['sym_err']:.3f} V2(R)={r2['sym_err']:.3f} | {r1['category']}", (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imwrite(str(ov_dir / f"cmp_{oi:03d}_{r1['source']}_{r1['category']}.jpg"), bgr)

    rep = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_val_records": len(val_3d),
        "yolo_matched_records": len(matched_items),
        "yolo_unmatched_by_cat": dict(sorted(unmatched_by_cat.items())),
        "yolo_to_V1_overall": _agg(stats["V1"]),
        "yolo_to_V2_highres_overall": _agg(stats["V2"]),
        "yolo_to_V1_parcel_only": _agg([r for r in stats["V1"] if r["category"] not in ("book", "books")]),
        "yolo_to_V2_parcel_only": _agg([r for r in stats["V2"] if r["category"] not in ("book", "books")]),
        "overlays_dir": str(ov_dir),
        "overlays_count": min(120, len(chosen)),
    }
    out_p = reports_dir / "v1_vs_v2_yolo_e2e_eval.json"
    out_p.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print("SAVED E2E COMPARISON:", out_p)
    print(json.dumps({k: rep[k] for k in ("yolo_matched_records", "yolo_to_V1_overall", "yolo_to_V2_highres_overall", "yolo_to_V1_parcel_only", "yolo_to_V2_parcel_only")}, indent=2))


if __name__ == "__main__":
    main()
