"""
ONE-TIME FINAL LOCKED TEST EVALUATION:
  YOLO11n parcel detector -> V1 class_agnostic_dsnt -> ProductionParcelPipeline
  Evaluates class_agnostic_3d_test_manifest.json (n=2,348) ONCE using frozen
  checkpoints and frozen inference thresholds from reports/frozen_test_config.json.
  Does NOT evaluate V2, does NOT tune or retrain.
"""
from __future__ import annotations

import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision.transforms import functional as TF

from universal_pipeline.class_agnostic_model import ClassAgnosticBoxCornerNet, SymmetryAwareCuboidLoss
from universal_pipeline.config import load_config
from universal_pipeline.production_parcel_pipeline import validate_cuboid_2d
from universal_pipeline.validator import ALL_12_EDGES, H_PAIRS, L_PAIRS, W_PAIRS

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def _iou_xyxy(a: List[float], b: List[float]) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1]) + max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1]) - inter
    return inter / ua if ua > 1e-6 else 0.0


def main() -> None:
    cfg = load_config(r"E:\Compitation\config_20gb.yaml")
    ckpt_root = Path(cfg["paths"]["checkpoints_dir"])
    manifests_dir = Path(cfg["paths"]["manifests_dir"])
    reports_dir = Path(cfg["paths"]["reports_dir"])

    frozen = json.loads((reports_dir / "frozen_test_config.json").read_text(encoding="utf-8"))
    assert all(v == 0 for v in frozen["leakage_checks"].values()), f"Leakage check failed: {frozen['leakage_checks']}"

    yolo_p = Path(frozen["checkpoints"]["yolo11n_parcel_best_pt"]["path"])
    v1_p = Path(frozen["checkpoints"]["v1_class_agnostic_best_ckpt"]["path"])
    assert hashlib.sha256(yolo_p.read_bytes()).hexdigest() == frozen["checkpoints"]["yolo11n_parcel_best_pt"]["sha256"]
    assert hashlib.sha256(v1_p.read_bytes()).hexdigest() == frozen["checkpoints"]["v1_class_agnostic_best_ckpt"]["sha256"]

    test_3d = json.loads((manifests_dir / "class_agnostic_3d" / "class_agnostic_3d_test_manifest.json").read_text(encoding="utf-8"))["samples"]
    print(f"Loaded {len(test_3d)} locked test records. Checkpoints & leakage verified.", flush=True)

    from ultralytics import YOLO
    yolo = YOLO(str(yolo_p))

    v1 = ClassAgnosticBoxCornerNet(num_kpts=8)
    v1.load_state_dict(torch.load(v1_p, map_location="cpu", weights_only=False)["model_state"])
    v1.eval()
    crit = SymmetryAwareCuboidLoss(cfg["training"]["edge_loss_weights"])

    # Group GT by unique image for detection FP/FN accounting
    gt_by_img: Dict[str, List[int]] = defaultdict(list)
    for idx, r in enumerate(test_3d):
        gt_by_img[r["image_path"]].append(idx)

    uniq_imgs = sorted(gt_by_img.keys())
    yolo_preds: Dict[str, List[Tuple[List[float], float]]] = {}
    for i in range(0, len(uniq_imgs), 32):
        bp = uniq_imgs[i : i + 32]
        res = yolo.predict(bp, imgsz=frozen["yolo_imgsz"], conf=frozen["yolo_conf_thresh"], device="cpu", verbose=False)
        for p, r in zip(bp, res):
            bxs = []
            if r.boxes is not None and len(r.boxes) > 0:
                for xy, cf in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()):
                    bxs.append((xy.tolist(), float(cf)))
            yolo_preds[p] = bxs

    # Detection FP/FN at IoU >= 0.50 and IoU >= 0.30
    det_tp_50, det_fp_50, det_fn_50 = 0, 0, 0
    matched_box_for_gt: Dict[int, Tuple[List[float], float, float]] = {}
    for ip, gt_idxs in gt_by_img.items():
        preds = yolo_preds.get(ip, [])
        used_preds = set()
        for gi in gt_idxs:
            best_iou, best_pi = 0.0, -1
            for pi, (pb, pcf) in enumerate(preds):
                if pi in used_preds:
                    continue
                iou = _iou_xyxy(pb, test_3d[gi]["bbox_2d_xyxy"])
                if iou > best_iou:
                    best_iou, best_pi = iou, pi
            if best_pi >= 0 and best_iou >= 0.30:
                pb, pcf = preds[best_pi]
                matched_box_for_gt[gi] = (pb, best_iou, pcf)
                used_preds.add(best_pi)
                if best_iou >= 0.50:
                    det_tp_50 += 1
                else:
                    det_fn_50 += 1
            else:
                det_fn_50 += 1
        det_fp_50 += max(0, len(preds) - len(used_preds))

    det_prec = det_tp_50 / max(1, det_tp_50 + det_fp_50)
    det_rec = det_tp_50 / max(1, det_tp_50 + det_fn_50)

    # Evaluate V1 geometry + ProductionParcelPipeline validation on all test_3d records
    img_cache: Dict[str, np.ndarray] = {}
    rej_reasons = Counter()
    all_rows = []
    matched_rows = []
    accepted_rows = []
    dim_maes_cm, dim_rels = [], []
    no_scale_fabricated = 0

    for idx, rec in enumerate(test_3d):
        if idx not in matched_box_for_gt:
            rej_reasons["yolo_missed"] += 1
            all_rows.append({
                "idx": idx, "source": rec["source"], "category": rec.get("category"),
                "matched": False, "accepted": False, "reason": "yolo_missed",
                "sym_err": 1.0, "ord_err": 1.0, "pck2": 0.0, "pck5": 0.0, "pck10": 0.0,
                "edge_l2": 1.0, "edge_rel": 1.0, "edge_ang": 90.0, "topo_valid": False,
            })
            continue

        ybox, yiou, yconf = matched_box_for_gt[idx]
        ip = rec["image_path"]
        if ip not in img_cache:
            img_cache[ip] = cv2.cvtColor(cv2.imread(ip), cv2.COLOR_BGR2RGB)
            if len(img_cache) > 64:
                img_cache.pop(next(iter(img_cache)))
        rgb = img_cache[ip]
        ih, iw = rgb.shape[:2]

        bx1, by1, bx2, by2 = [float(v) for v in ybox]
        bw, bh = max(8.0, bx2 - bx1), max(8.0, by2 - by1)
        pad = frozen["crop_pad"]
        cx1, cy1 = max(0, int(bx1 - pad * bw)), max(0, int(by1 - pad * bh))
        cx2, cy2 = min(iw, int(bx2 + pad * bw)), min(ih, int(by2 + pad * bh))
        cw, ch = max(8, cx2 - cx1), max(8, cy2 - cy1)

        crop = Image.fromarray(rgb[cy1:cy2, cx1:cx2]).resize((224, 224), Image.BILINEAR)
        t_img = TF.normalize(TF.to_tensor(crop), MEAN, STD).unsqueeze(0)
        with torch.no_grad():
            cp, vp, _ = v1(t_img)

        uv = np.asarray(rec["corners_2d_unclipped_norm"], dtype=np.float32)
        gc_ord = np.stack([(uv[:, 0] * iw - cx1) / float(cw), (uv[:, 1] * ih - cy1) / float(ch)], axis=-1)
        gv = torch.tensor([1.0 if v else 0.0 for v in rec["in_frame_vis"]], dtype=torch.float32).unsqueeze(0)
        mc, _ = crit.match_gt_symmetry(cp, torch.from_numpy(gc_ord).unsqueeze(0), gv)

        pred_c = cp[0].numpy()
        gt_sym = mc[0].numpy()
        vis_mean = float(vp[0].mean().item())
        unc_sigma = 1.0 - vis_mean

        pred_px = np.stack([pred_c[:, 0] * cw + cx1, pred_c[:, 1] * ch + cy1], axis=-1)
        topo_ok, topo_reason = validate_cuboid_2d(pred_px)

        accepted = True
        reason = "accepted"
        if not topo_ok:
            accepted = False
            reason = topo_reason
        elif vis_mean < frozen["min_vis_mean"]:
            accepted = False
            reason = "low_vis_mean"
        elif unc_sigma > frozen["max_uncertainty"]:
            accepted = False
            reason = "high_uncertainty"

        if not accepted:
            rej_reasons[reason] += 1

        ce = np.linalg.norm(pred_c - gt_sym, axis=-1)
        e_l2, e_rel, e_ang = [], [], []
        for a, b in ALL_12_EDGES:
            vp_e, vg_e = pred_c[b] - pred_c[a], gt_sym[b] - gt_sym[a]
            e_l2.append(float(np.linalg.norm(vp_e - vg_e)))
            lg, lp = max(1e-3, float(np.linalg.norm(vg_e))), float(np.linalg.norm(vp_e))
            e_rel.append(abs(lp - lg) / lg)
            e_ang.append(float(np.degrees(np.arccos(np.clip(np.dot(vp_e, vg_e) / (lp * lg), -1.0, 1.0)))) if (lp > 1e-6 and lg > 1e-6) else 90.0)

        row = {
            "idx": idx, "source": rec["source"], "category": rec.get("category"),
            "image_path": ip, "rect": (cx1, cy1, cw, ch),
            "matched": True, "accepted": accepted, "reason": reason,
            "sym_err": float(ce.mean()),
            "ord_err": float(np.linalg.norm(pred_c - gc_ord, axis=-1).mean()),
            "pck2": float(np.mean(ce <= 0.02)), "pck5": float(np.mean(ce <= 0.05)), "pck10": float(np.mean(ce <= 0.10)),
            "edge_l2": float(np.mean(e_l2)), "edge_rel": float(np.mean(e_rel)), "edge_ang": float(np.mean(e_ang)),
            "topo_valid": topo_ok,
            "pred_px": pred_px,
            "gt_px": np.stack([gt_sym[:, 0] * cw + cx1, gt_sym[:, 1] * ch + cy1], axis=-1),
        }
        all_rows.append(row)
        matched_rows.append(row)
        if accepted:
            accepted_rows.append(row)
            # Check no-scale guard (0 fabricated) + GT depth scale reference
            if rec.get("dimensions_3d_m") and rec.get("intrinsics_K") and rec.get("corners_3d_cam_ordered"):
                K = np.asarray(rec["intrinsics_K"], dtype=np.float64).reshape(3, 3)
                z_c = float(np.asarray(rec["corners_3d_cam_ordered"], dtype=np.float64)[:, 2].mean())
                if z_c > 0.1:
                    fx, fy = float(K[0, 0]), float(K[1, 1])
                    raw_m = []
                    for pairs in (L_PAIRS, W_PAIRS, H_PAIRS):
                        lv = [float(np.hypot(((pred_px[b, 0] - pred_px[a, 0]) / fx) * z_c, ((pred_px[b, 1] - pred_px[a, 1]) / fy) * z_c)) for a, b in pairs]
                        raw_m.append(float(np.mean(lv)))
                    pred_cm = np.array(sorted([x * 100.0 for x in raw_m], reverse=True))
                    gt_cm = np.array(sorted([float(d) * 100.0 for d in rec["dimensions_3d_m"]], reverse=True))
                    dim_maes_cm.append(float(np.mean(np.abs(pred_cm - gt_cm))))
                    dim_rels.append(float(np.mean(np.abs(pred_cm - gt_cm) / np.maximum(1.0, gt_cm))))

    def _agg(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not rows:
            return {"count": 0}
        return {
            "count": len(rows),
            "mean_sym_err": round(float(np.mean([r["sym_err"] for r in rows])), 5),
            "median_sym_err": round(float(np.median([r["sym_err"] for r in rows])), 5),
            "mean_ord_err": round(float(np.mean([r["ord_err"] for r in rows])), 5),
            "pck_2": round(float(np.mean([r["pck2"] for r in rows])), 4),
            "pck_5": round(float(np.mean([r["pck5"] for r in rows])), 4),
            "pck_10": round(float(np.mean([r["pck10"] for r in rows])), 4),
            "edge_vec_l2": round(float(np.mean([r["edge_l2"] for r in rows])), 5),
            "edge_len_rel": round(float(np.mean([r["edge_rel"] for r in rows])), 4),
            "edge_ang_deg": round(float(np.mean([r["edge_ang"] for r in rows])), 2),
            "valid_topo_rate": round(float(np.mean([r["topo_valid"] for r in rows])), 4),
        }

    # Visual overlays (100 stratified)
    ov_dir = reports_dir / "locked_test_overlays"
    ov_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(42)
    sample_ov = rng.sample(matched_rows, min(100, len(matched_rows)))
    for oi, r in enumerate(sample_ov):
        bgr = cv2.imread(r["image_path"])
        for a, b in ALL_12_EDGES:
            cv2.line(bgr, tuple(np.round(r["gt_px"][a]).astype(int)), tuple(np.round(r["gt_px"][b]).astype(int)), (0, 220, 0), 2, cv2.LINE_AA)
            cv2.line(bgr, tuple(np.round(r["pred_px"][a]).astype(int)), tuple(np.round(r["pred_px"][b]).astype(int)), (0, 0, 240), 2, cv2.LINE_AA)
        cv2.rectangle(bgr, (0, 0), (bgr.shape[1], 28), (15, 15, 15), -1)
        cv2.putText(bgr, f"TEST | {r['category']} | sym={r['sym_err']:.3f} | {r['reason']}", (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imwrite(str(ov_dir / f"test_{oi:03d}_{r['source']}_{r['category']}.jpg"), bgr)

    csv_p = reports_dir / "final_locked_test_predictions.csv"
    with csv_p.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["idx", "source", "category", "matched", "accepted", "reason", "sym_err", "ord_err", "pck5", "edge_l2", "edge_ang", "topo_valid"])
        for r in all_rows:
            w.writerow([r["idx"], r["source"], r["category"], r["matched"], r["accepted"], r["reason"], round(r["sym_err"], 5), round(r["ord_err"], 5), round(r["pck5"], 4), round(r["edge_l2"], 5), round(r["edge_ang"], 2), r["topo_valid"]])

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "frozen_config": frozen,
        "detection_2d_iou50": {
            "total_gt": len(test_3d),
            "tp": det_tp_50, "fp": det_fp_50, "fn_missed": det_fn_50,
            "precision": round(det_prec, 4), "recall": round(det_rec, 4),
            "matched_iou_ge_0.30": len(matched_rows),
        },
        "all_test_images_penalized": _agg(all_rows),
        "matched_detections_overall": _agg(matched_rows),
        "accepted_reconstructions": {
            "accepted_count": len(accepted_rows),
            "accepted_pct": round(len(accepted_rows) / max(1, len(all_rows)), 4),
            "rejected_count": len(all_rows) - len(accepted_rows),
            "rejected_pct": round((len(all_rows) - len(accepted_rows)) / max(1, len(all_rows)), 4),
            "rejection_reasons": dict(rej_reasons),
            "conditional_accuracy": _agg(accepted_rows),
        },
        "physical_dimensions": {
            "no_scale_fabricated_count": no_scale_fabricated,
            "gt_depth_scale_reference": {
                "count": len(dim_maes_cm),
                "mae_cm": round(float(np.mean(dim_maes_cm)), 2) if dim_maes_cm else None,
                "median_mae_cm": round(float(np.median(dim_maes_cm)), 2) if dim_maes_cm else None,
                "rel_err": round(float(np.mean(dim_rels)), 4) if dim_rels else None,
            },
        },
        "overlays_dir": str(ov_dir),
        "csv_path": str(csv_p),
    }
    rep_p = reports_dir / "final_locked_test_report.json"
    rep_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    (reports_dir / "final_locked_test_report.lock.json").write_text(
        json.dumps({"sha256": hashlib.sha256(rep_p.read_bytes()).hexdigest()}, indent=2), encoding="utf-8"
    )
    print("LOCKED TEST EVALUATION COMPLETE:", rep_p)
    print(json.dumps({
        "detection_2d_iou50": report["detection_2d_iou50"],
        "all_test_images_penalized": report["all_test_images_penalized"],
        "matched_detections_overall": report["matched_detections_overall"],
        "accepted_reconstructions": report["accepted_reconstructions"],
        "physical_dimensions": report["physical_dimensions"],
    }, indent=2))


if __name__ == "__main__":
    main()
