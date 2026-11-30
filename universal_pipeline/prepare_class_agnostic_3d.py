"""
Audit & Prepare Separate Class-Agnostic 3D Cuboid Geometry Dataset:
  - BlenderProc parcel families (from audited parcel manifests)
  - Valid Omni3D cereal-box and book annotations (corrupt/0-byte images excluded)
  - Objectron laptop annotations (included ONLY after verifying 3D cuboid orthogonality & 8-corner geometry)
  - Strictly separate from parcel_dsnt and yolo11n_parcel. Does NOT start training.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image

from universal_pipeline.config import load_config
from universal_pipeline.validator import H_PAIRS, L_PAIRS, W_PAIRS


def _seg_intersect_2d(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, p4: np.ndarray) -> bool:
    def ccw(a, b, c):
        return (c[1] - a[1]) * (b[0] - a[0]) > (b[1] - a[1]) * (c[0] - a[0])
    return (ccw(p1, p3, p4) != ccw(p2, p3, p4)) and (ccw(p1, p2, p3) != ccw(p1, p2, p4))


CUBOID_FACES = [
    (0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4),
    (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5),
]


def _verify_cuboid_3d(rec: Dict[str, Any]) -> Tuple[bool, str]:
    c2 = rec.get("corners_2d_unclipped_norm")
    vis = rec.get("in_frame_vis")
    dims = rec.get("dimensions_3d_m")
    if not c2 or len(c2) != 8 or not vis or len(vis) != 8:
        return False, "bad_shape"
    pts2 = np.asarray(c2, dtype=np.float64)
    if not np.all(np.isfinite(pts2)):
        return False, "nonfinite_2d"
    if dims and any(float(d) <= 0.0 for d in dims):
        return False, "nonpositive_dims"

    # Check 2D face non-self-intersection and non-zero edge lengths
    for a, b, c, d in CUBOID_FACES:
        if _seg_intersect_2d(pts2[a], pts2[b], pts2[c], pts2[d]) or _seg_intersect_2d(
            pts2[b], pts2[c], pts2[d], pts2[a]
        ):
            return False, "crossed_2d_face"

    for pairs in (L_PAIRS, W_PAIRS, H_PAIRS):
        vecs2 = np.array([pts2[b] - pts2[a] for a, b in pairs], dtype=np.float64)
        lens2 = np.linalg.norm(vecs2, axis=1)
        if np.any(lens2 < 1e-4):
            return False, "zero_2d_edge"

    # If 3D corners are present (Omni3D / BlenderProc), also verify 3D orthogonality
    c3 = rec.get("corners_3d_cam_ordered")
    if c3 is not None:
        if len(c3) != 8:
            return False, "bad_3d_shape"
        pts3 = np.asarray(c3, dtype=np.float64)
        if not np.all(np.isfinite(pts3)):
            return False, "nonfinite_3d"

        def _avg_axis(pairs):
            vecs = np.array([pts3[b] - pts3[a] for a, b in pairs], dtype=np.float64)
            lens = np.linalg.norm(vecs, axis=1)
            if np.any(lens < 1e-4):
                return None
            dirs = vecs / lens[:, None]
            md = dirs.mean(axis=0)
            n = np.linalg.norm(md)
            return (md / n) if n >= 0.8 else None

        dL, dW, dH = _avg_axis(L_PAIRS), _avg_axis(W_PAIRS), _avg_axis(H_PAIRS)
        if dL is None or dW is None or dH is None:
            return False, "nonparallel_or_zero_3d_edges"
        if max(abs(float(np.dot(dL, dW))), abs(float(np.dot(dL, dH))), abs(float(np.dot(dW, dH)))) > 0.25:
            return False, "non_orthogonal_3d_axes"

    ip = Path(rec["image_path"])
    if not ip.exists() or ip.stat().st_size < 128:
        return False, "missing_or_empty_image"
    try:
        with Image.open(ip) as im:
            im.verify()
    except Exception:
        return False, "corrupt_image"
    return True, "ok"


def main() -> None:
    cfg = load_config(r"E:\Compitation\config_20gb.yaml")
    manifests_dir = Path(cfg["paths"]["manifests_dir"])
    reports_dir = Path(cfg["paths"]["reports_dir"])

    # 1. Audit Objectron laptops in auxiliary_3d_cuboid_manifest.json
    # Requirement 2: Reproject 3D corners using original camera intrinsics & poses;
    # exclude samples whose 3D geometry cannot be verified.
    aux = json.loads((manifests_dir / "auxiliary_3d_cuboid_manifest.json").read_text(encoding="utf-8"))["samples"]
    laptop_stats = Counter()
    valid_laptops: List[Dict[str, Any]] = []
    for r in aux:
        if r.get("intrinsics_K") is None or r.get("corners_3d_cam_ordered") is None:
            laptop_stats["excluded_missing_intrinsics_and_3d_pose"] += 1
            continue
        ok, reason = _verify_cuboid_3d(r)
        laptop_stats[reason] += 1
        if ok:
            valid_laptops.append(r)

    # 2. Audit Omni3D books from universal_{train,val,test}_manifest.json and split by sequence_id (80/10/10)
    book_stats = Counter()
    all_valid_books: List[Dict[str, Any]] = []
    seen_book_keys = set()
    for sp in ("train", "val", "test"):
        u = json.loads((manifests_dir / f"universal_{sp}_manifest.json").read_text(encoding="utf-8"))["samples"]
        for r in u:
            if r.get("source") == "omni3d" and r.get("category") in ("book", "books") and r.get("has_3d_corners"):
                k = f"{r['image_path']}|{r.get('bbox_2d_xyxy')}"
                if k in seen_book_keys:
                    continue
                seen_book_keys.add(k)
                ok, reason = _verify_cuboid_3d(r)
                book_stats[reason] += 1
                if ok:
                    all_valid_books.append(r)

    book_seq_groups: Dict[str, List[Dict[str, Any]]] = {}
    for r in all_valid_books:
        # True Objectron video sequence is the stem prefix before the frame index (e.g., book_batch_2_17)
        stem = Path(r["image_path"]).stem
        true_seq = "_".join(stem.split("_")[:-1]) if "_" in stem else stem
        r = dict(r)
        r["sequence_id"] = f"omni3d_book::{true_seq}"
        book_seq_groups.setdefault(r["sequence_id"], []).append(r)
    book_seqs = sorted(book_seq_groups.keys())
    nb_tr = int(0.8 * len(book_seqs))
    nb_va = int(0.1 * len(book_seqs))
    valid_books_by_split: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for i, sq in enumerate(book_seqs):
        sp = "train" if i < nb_tr else ("val" if i < nb_tr + nb_va else "test")
        valid_books_by_split[sp].extend(book_seq_groups[sq])

    # 3. Load parcel 3D records (BlenderProc parcel families + Omni3D cereal box) from parcel manifests
    parcel_3d: Dict[str, List[Dict[str, Any]]] = {}
    parcel_corrupt = Counter()
    for sp in ("train", "val", "test"):
        p = json.loads((manifests_dir / f"parcel_{sp}_manifest.json").read_text(encoding="utf-8"))["samples"]
        kept = []
        for r in p:
            if not r.get("has_3d_corners"):
                continue
            ip = Path(r["image_path"])
            try:
                with Image.open(ip) as im:
                    im.verify()
                kept.append(r)
            except Exception:
                parcel_corrupt[f"{sp}::{r['source']}"] += 1
        parcel_3d[sp] = kept

    # Split valid laptops by sequence_id (80/10/10)
    seq_groups: Dict[str, List[Dict[str, Any]]] = {}
    for r in valid_laptops:
        seq_groups.setdefault(str(r.get("sequence_id") or r["image_path"]), []).append(r)
    seqs = sorted(seq_groups.keys())
    n_tr = int(0.8 * len(seqs))
    n_va = int(0.1 * len(seqs))
    laptop_splits = {"train": [], "val": [], "test": []}
    for i, sq in enumerate(seqs):
        sp = "train" if i < n_tr else ("val" if i < n_tr + n_va else "test")
        laptop_splits[sp].extend(seq_groups[sq])

    # Build separate class-agnostic 3D manifests (preserving original manifests untouched)
    exp_dir = manifests_dir / "class_agnostic_3d"
    exp_dir.mkdir(parents=True, exist_ok=True)
    summary_splits: Dict[str, Any] = {}
    split_seqs: Dict[str, set] = {}
    split_imgs: Dict[str, set] = {}
    proj_errors: Dict[str, List[float]] = {"omni3d": [], "blenderproc_synthetic": []}
    train_crop_min, train_crop_max = 1e9, -1e9

    for sp in ("train", "val", "test"):
        combined = []
        seqs_sp, imgs_sp = set(), set()
        for r in parcel_3d[sp] + valid_books_by_split[sp] + laptop_splits[sp]:
            rec_copy = dict(r)
            rec_copy["geometry_role"] = "class_agnostic_cuboid"
            # Fix missing/invalid bbox_2d_xyxy (e.g., [-1, -1, -1, -1] on omni3d::books) from projected 8 corners
            bx1, by1, bx2, by2 = [float(v) for v in rec_copy.get("bbox_2d_xyxy", [-1, -1, -1, -1])]
            if bx2 - bx1 < 12.0 or by2 - by1 < 12.0:
                uv_b = np.asarray(rec_copy["corners_2d_unclipped_norm"], dtype=np.float64)
                iw, ih = float(rec_copy["img_w"]), float(rec_copy["img_h"])
                bx1 = float(np.clip(uv_b[:, 0].min() * iw, 0.0, iw - 1.0))
                by1 = float(np.clip(uv_b[:, 1].min() * ih, 0.0, ih - 1.0))
                bx2 = float(np.clip(uv_b[:, 0].max() * iw, 1.0, iw))
                by2 = float(np.clip(uv_b[:, 1].max() * ih, 1.0, ih))
                if bx2 - bx1 < 12.0 or by2 - by1 < 12.0:
                    continue
                rec_copy["bbox_2d_xyxy"] = [round(bx1, 2), round(by1, 2), round(bx2, 2), round(by2, 2)]
            combined.append(rec_copy)
            seqs_sp.add(f"{r['source']}::{r.get('sequence_id')}")
            imgs_sp.add(r["image_path"])

            # Verify camera projection consistency on train/val (never inspect test metrics)
            if sp in ("train", "val") and r.get("corners_3d_cam_ordered") and r.get("intrinsics_K"):
                pts3 = np.asarray(r["corners_3d_cam_ordered"], dtype=np.float64)
                K = np.asarray(r["intrinsics_K"], dtype=np.float64).reshape(3, 3)
                if np.all(pts3[:, 2] > 1e-3):
                    proj = (K @ pts3.T).T
                    uv_proj = np.stack([proj[:, 0] / proj[:, 2] / r["img_w"], proj[:, 1] / proj[:, 2] / r["img_h"]], axis=-1)
                    uv_gt = np.asarray(r["corners_2d_unclipped_norm"], dtype=np.float64)
                    proj_errors.setdefault(r["source"], []).append(float(np.linalg.norm(uv_proj - uv_gt, axis=-1).mean()))

            # Compute training-only crop-normalized coordinate range
            if sp == "train":
                bx1, by1, bx2, by2 = [float(v) for v in rec_copy["bbox_2d_xyxy"]]
                bw, bh = max(8.0, bx2 - bx1), max(8.0, by2 - by1)
                pad = 0.18
                cx1, cy1 = max(0.0, bx1 - pad * bw), max(0.0, by1 - pad * bh)
                cx2, cy2 = min(float(r["img_w"]), bx2 + pad * bw), min(float(r["img_h"]), by2 + pad * bh)
                cw, ch = max(8.0, cx2 - cx1), max(8.0, cy2 - cy1)
                uv = np.asarray(r["corners_2d_unclipped_norm"], dtype=np.float64)
                cx = (uv[:, 0] * r["img_w"] - cx1) / cw
                cy = (uv[:, 1] * r["img_h"] - cy1) / ch
                train_crop_min = min(train_crop_min, float(cx.min()), float(cy.min()))
                train_crop_max = max(train_crop_max, float(cx.max()), float(cy.max()))

        split_seqs[sp] = seqs_sp
        split_imgs[sp] = imgs_sp
        out_p = exp_dir / f"class_agnostic_3d_{sp}_manifest.json"
        out_p.write_text(json.dumps({"split": sp, "count": len(combined), "samples": combined}), encoding="utf-8")
        summary_splits[sp] = {
            "total": len(combined),
            "by_source_category": dict(sorted(Counter(f"{r['source']}::{r.get('category')}" for r in combined).items())),
        }

    leakage = {
        "seq_overlap_train_val": len(split_seqs["train"] & split_seqs["val"]),
        "seq_overlap_train_test": len(split_seqs["train"] & split_seqs["test"]),
        "seq_overlap_val_test": len(split_seqs["val"] & split_seqs["test"]),
        "img_overlap_train_val": len(split_imgs["train"] & split_imgs["val"]),
        "img_overlap_train_test": len(split_imgs["train"] & split_imgs["test"]),
        "img_overlap_val_test": len(split_imgs["val"] & split_imgs["test"]),
    }

    audit = {
        "generated_at": str(Path(__file__).name),
        "laptop_cuboid_verification": dict(laptop_stats),
        "omni3d_book_verification": dict(book_stats),
        "parcel_3d_corrupt_filtered": dict(parcel_corrupt),
        "leakage_checks": leakage,
        "camera_projection_mean_norm_diff": {
            k: round(float(np.mean(v)), 6) if v else None for k, v in proj_errors.items()
        },
        "train_only_crop_coord_range": {
            "min": round(train_crop_min, 4),
            "max": round(train_crop_max, 4),
        },
        "prepared_manifests_dir": str(exp_dir),
        "splits": summary_splits,
        "training_started": False,
    }
    rep_p = reports_dir / "class_agnostic_3d_dataset_audit.json"
    rep_p.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print("SAVED CLASS-AGNOSTIC AUDIT:", rep_p, flush=True)
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()
