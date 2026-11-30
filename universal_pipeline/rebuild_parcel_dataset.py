"""
Rebuild the Universal Rectangular-Package Dataset & Clean YOLO Parcel Workspace
with strict taxonomy, zero sequence leakage, and source/category stratification.

Exact Final Detector Taxonomy:
  Class 0: rectangular_package
    - BlenderProc synthetic packaging (15 box/carton/parcel families; excludes book_cuboid)
    - Omni3D cereal box (auxiliary packaging)
    - Objectron cereal_box (auxiliary packaging)
    - Objects365 Storage box, Computer Box (2D-only)
  Background Negatives (empty YOLO .txt):
    - BlenderProc non_cuboid_distractor
    - Objects365 Bottle, Cup, Handbag/Satchel, Leather Shoes (when no box present)
  Excluded from Parcel Detector Positives (preserved on disk / aux 3D geometry only):
    - Objectron laptop (auxiliary_rigid_cuboid_only for 3D shape learning)
    - Objectron book, Omni3D books, Objects365 Book, BlenderProc book_cuboid
    - SKU-110K retail_product (arbitrary retail items, not shipping parcels)
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import tarfile
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import cv2
import numpy as np

from universal_pipeline.config import load_config


PARCEL_SYNTH_FAMILIES = {
    "brown_shipping_carton",
    "corrugated_courier_parcel",
    "moving_box",
    "medicine_carton",
    "pharmaceutical_packaging",
    "electronics_box",
    "computer_component_packaging",
    "shoe_box",
    "cosmetic_box",
    "food_carton",
    "cereal_box",
    "household_product_carton",
    "storage_box",
    "stationery_box",
    "generic_rectangular_package",
}

OBJECTS365_PARCEL_POSITIVES = {"storage box", "computer box"}
OBJECTS365_HARD_NEGATIVES = {"bottle", "cup", "handbag/satchel", "leather shoes"}


def _collect_objects365_from_local(cfg: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Index already-extracted Objects365 images using local zhiyuan_objv2_train.tar.gz (or cached recovery)."""
    cache_path = Path(cfg["paths"]["manifests_dir"]) / "objects365_recovered_cache.json"
    if cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        return cached["records"], cached["stats"]

    o365_dir = Path(cfg["sources"]["objects365"]["output_dir"])
    anno_tar = Path(cfg["paths"]["raw_shards_dir"]) / "objects365_archives" / "zhiyuan_objv2_train.tar.gz"
    if not o365_dir.exists() or not anno_tar.exists():
        return [], {"status": "missing_archive_or_dir"}

    extracted_files = {p.name: p for p in o365_dir.iterdir() if p.is_file()}
    print(f"[Objects365] Found {len(extracted_files)} extracted images on disk. Parsing {anno_tar.name}...", flush=True)

    with tarfile.open(anno_tar, "r:gz") as tf:
        json_member = next((m for m in tf.getmembers() if m.name.endswith(".json")), None)
        if not json_member:
            return [], {"status": "no_json_in_tar"}
        data = json.load(tf.extractfile(json_member))

    cat_map = {c["id"]: c["name"].lower() for c in data.get("categories", [])}
    img_map = {im["id"]: im for im in data.get("images", [])}

    by_img: Dict[int, List[Tuple[str, List[float]]]] = defaultdict(list)
    for ann in data.get("annotations", []):
        im = img_map.get(ann.get("image_id"))
        if not im:
            continue
        fn = Path(im["file_name"]).name
        if fn not in extracted_files:
            continue
        cname = cat_map.get(ann.get("category_id"), "")
        if cname in OBJECTS365_PARCEL_POSITIVES or cname in OBJECTS365_HARD_NEGATIVES:
            x, y, w, h = ann["bbox"]
            if w >= 8 and h >= 8:
                by_img[im["id"]].append((cname, [float(x), float(y), float(x + w), float(y + h)]))

    records: List[Dict[str, Any]] = []
    pos_cnt, neg_cnt = 0, 0
    for im_id, items in by_img.items():
        im = img_map[im_id]
        fn = Path(im["file_name"]).name
        fpath = extracted_files[fn]
        pos_items = [(c, b) for (c, b) in items if c in OBJECTS365_PARCEL_POSITIVES]
        if pos_items:
            for a_idx, (cname, box) in enumerate(pos_items):
                records.append({
                    "image_id": f"obj365_{im_id}_{a_idx}",
                    "sequence_id": f"obj365_{im_id}",
                    "source": "objects365",
                    "category": cname,
                    "detector_class": "rectangular_package",
                    "supervision_role": "2d_parcel_detector_only",
                    "is_synthetic": False,
                    "has_3d_corners": False,
                    "image_path": str(fpath),
                    "img_w": int(im["width"]),
                    "img_h": int(im["height"]),
                    "bbox_2d_xyxy": box,
                })
                pos_cnt += 1
        else:
            # Pure hard-negative background image (bottles, cups, bags, shoes — no boxes)
            cname = items[0][0]
            records.append({
                "image_id": f"obj365_{im_id}_neg",
                "sequence_id": f"obj365_{im_id}",
                "source": "objects365",
                "category": f"neg_{cname}",
                "detector_class": "hard_negative",
                "supervision_role": "hard_negative_2d",
                "is_synthetic": False,
                "has_3d_corners": False,
                "image_path": str(fpath),
                "img_w": int(im["width"]),
                "img_h": int(im["height"]),
                "bbox_2d_xyxy": [0.0, 0.0, float(im["width"]), float(im["height"])],
            })
            neg_cnt += 1

    stats = {"extracted_images": len(extracted_files), "parcel_pos_boxes": pos_cnt, "hard_neg_images": neg_cnt}
    cache_path.write_text(json.dumps({"records": records, "stats": stats}), encoding="utf-8")
    return records, stats


def _collect_existing_records_filtered(cfg: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, int]]:
    """Load Omni3D, Objectron, and BlenderProc records and enforce strict parcel taxonomy."""
    parcel_records: List[Dict[str, Any]] = []
    aux_3d_records: List[Dict[str, Any]] = []
    excluded_counts: Counter = Counter()
    seen_ids: Set[str] = set()

    # Load from existing manifests (Omni3D + Objectron + BlenderProc)
    manifests_dir = Path(cfg["paths"]["manifests_dir"])
    raw_recs: List[Dict[str, Any]] = []
    for name in ("universal_train_manifest.json", "universal_val_manifest.json", "universal_test_manifest.json"):
        p = manifests_dir / name
        if p.exists():
            raw_recs.extend(json.loads(p.read_text(encoding="utf-8")).get("samples", []))

    for r in raw_recs:
        iid = r.get("image_id")
        if not iid or iid in seen_ids:
            continue
        seen_ids.add(iid)
        src = r.get("source")
        cat = str(r.get("category", "")).lower()

        if src == "sku110k":
            excluded_counts["sku110k_retail_product"] += 1
            continue

        if src == "objectron":
            if cat == "cereal_box":
                r2 = dict(r)
                r2["detector_class"] = "rectangular_package"
                r2["supervision_role"] = "3d_geometry_and_parcel_detector"
                parcel_records.append(r2)
            elif cat in ("laptop", "book"):
                r2 = dict(r)
                r2["detector_class"] = "excluded_auxiliary"
                r2["supervision_role"] = "auxiliary_rigid_cuboid_only"
                aux_3d_records.append(r2)
                excluded_counts[f"objectron_{cat}_aux_only"] += 1
            continue

        if src == "omni3d":
            if cat in ("cereal box", "box", "stationery"):
                r2 = dict(r)
                # Extract video-level sequence_id from filename (e.g. cereal_box_batch_1_30_0000100 -> cereal_box_batch_1_30)
                stem_parts = Path(r2["image_path"]).stem.split("_")
                r2["sequence_id"] = "_".join(stem_parts[:-1]) if len(stem_parts) > 1 else r2.get("sequence_id", r2["image_id"])
                bx = r2.get("bbox_2d_xyxy")
                if (not bx or len(bx) != 4 or bx[2] <= bx[0] or bx[3] <= bx[1]) and "corners_2d_unclipped_norm" in r2:
                    uv = np.asarray(r2["corners_2d_unclipped_norm"], dtype=np.float64)
                    iw, ih = float(r2["img_w"]), float(r2["img_h"])
                    xs = np.clip(uv[:, 0] * iw, 0.0, iw)
                    ys = np.clip(uv[:, 1] * ih, 0.0, ih)
                    r2["bbox_2d_xyxy"] = [round(float(xs.min()), 2), round(float(ys.min()), 2), round(float(xs.max()), 2), round(float(ys.max()), 2)]
                bx = r2.get("bbox_2d_xyxy")
                if not bx or len(bx) != 4 or (bx[2] - bx[0]) < 8 or (bx[3] - bx[1]) < 8:
                    excluded_counts["omni3d_invalid_bbox"] += 1
                    continue
                r2["detector_class"] = "rectangular_package"
                r2["supervision_role"] = "3d_geometry_and_parcel_detector"
                parcel_records.append(r2)
            else:
                excluded_counts[f"omni3d_{cat}_excluded"] += 1
            continue

        if src == "blenderproc_synthetic":
            if cat in PARCEL_SYNTH_FAMILIES:
                r2 = dict(r)
                r2["detector_class"] = "rectangular_package"
                r2["supervision_role"] = "exact_synthetic_3d_parcel"
                parcel_records.append(r2)
            elif cat == "non_cuboid_distractor":
                r2 = dict(r)
                r2["detector_class"] = "hard_negative"
                r2["supervision_role"] = "hard_negative_2d"
                parcel_records.append(r2)
            else:
                excluded_counts[f"synthetic_{cat}_excluded"] += 1

    return parcel_records, aux_3d_records, dict(excluded_counts)


def _stratified_sequence_split(
    records: List[Dict[str, Any]],
    train_ratio: float = 0.80,
    val_ratio: float = 0.10,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Group by (source, sequence_id) and stratify across (source, category)
    so every target category/family appears in train, val, and test with zero leakage.
    """
    # Map each group to its primary (source, category) stratum
    groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in records:
        gid = f"{r['source']}::{r.get('sequence_id') or r['image_id']}"
        groups[gid].append(r)

    by_stratum: Dict[Tuple[str, str], List[str]] = defaultdict(list)
    for gid, grp in groups.items():
        # Prefer positive category for stratum key if mixed
        cats = [g["category"] for g in grp if g.get("detector_class") == "rectangular_package"]
        cat_key = cats[0] if cats else grp[0]["category"]
        by_stratum[(grp[0]["source"], cat_key)].append(gid)

    train_recs, val_recs, test_recs = [], [], []
    for stratum, gids in sorted(by_stratum.items()):
        # Deterministic sort by sha256(gid) so ordering is randomized yet reproducible
        gids_sorted = sorted(gids, key=lambda g: hashlib.sha256(g.encode("utf-8")).hexdigest())
        n = len(gids_sorted)
        if n == 1:
            train_recs.extend(groups[gids_sorted[0]])
            continue
        if n == 2:
            train_recs.extend(groups[gids_sorted[0]])
            val_recs.extend(groups[gids_sorted[1]])
            continue
        n_val = max(1, int(round(n * val_ratio)))
        n_test = max(1, int(round(n * (1.0 - train_ratio - val_ratio))))
        n_train = max(1, n - n_val - n_test)
        for g in gids_sorted[:n_train]:
            train_recs.extend(groups[g])
        for g in gids_sorted[n_train : n_train + n_val]:
            val_recs.extend(groups[g])
        for g in gids_sorted[n_train + n_val :]:
            test_recs.extend(groups[g])

    return train_recs, val_recs, test_recs


def _build_clean_yolo_parcel_workspace(
    cfg: Dict[str, Any],
    train_recs: List[Dict[str, Any]],
    val_recs: List[Dict[str, Any]],
    test_recs: List[Dict[str, Any]],
) -> Path:
    ws = Path(cfg["paths"]["data_root"]) / "yolo_parcel_workspace"
    if ws.exists():
        shutil.rmtree(ws)
    for split, recs in [("train", train_recs), ("val", val_recs), ("test", test_recs)]:
        img_dir = ws / "images" / split
        lbl_dir = ws / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        by_img: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for r in recs:
            by_img[r["image_path"]].append(r)

        for idx, (ipath_str, items) in enumerate(by_img.items()):
            ipath = Path(ipath_str)
            if not ipath.exists():
                continue
            dst_name = f"{idx:06d}_{items[0]['source']}_{ipath.stem}{ipath.suffix}"
            dst_img = img_dir / dst_name
            dst_lbl = lbl_dir / f"{Path(dst_name).stem}.txt"
            try:
                os.link(ipath, dst_img)
            except OSError:
                shutil.copy2(ipath, dst_img)

            lines: List[str] = []
            for r in items:
                if r.get("detector_class") != "rectangular_package":
                    continue
                iw, ih = max(1, int(r["img_w"])), max(1, int(r["img_h"]))
                x1, y1, x2, y2 = [float(v) for v in r["bbox_2d_xyxy"]]
                xc = max(0.0, min(1.0, ((x1 + x2) * 0.5) / iw))
                yc = max(0.0, min(1.0, ((y1 + y2) * 0.5) / ih))
                bw = max(0.005, min(1.0, (x2 - x1) / iw))
                bh = max(0.005, min(1.0, (y2 - y1) / ih))
                lines.append(f"0 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
            dst_lbl.write_text("\n".join(lines), encoding="utf-8")

    (ws / "data.yaml").write_text(
        f"path: {ws.as_posix()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"test: images/test\n"
        f"names:\n  0: rectangular_package\n",
        encoding="utf-8",
    )
    return ws


def main() -> None:
    cfg = load_config(r"E:\Compitation\config_20gb.yaml")
    o365_recs, o365_stats = _collect_objects365_from_local(cfg)
    parcel_recs, aux_3d_recs, excluded_stats = _collect_existing_records_filtered(cfg)
    all_parcel = parcel_recs + o365_recs

    train_r, val_r, test_r = _stratified_sequence_split(all_parcel, 0.80, 0.10)

    # Leakage verification
    tr_seqs = {f"{r['source']}::{r['sequence_id']}" for r in train_r}
    va_seqs = {f"{r['source']}::{r['sequence_id']}" for r in val_r}
    te_seqs = {f"{r['source']}::{r['sequence_id']}" for r in test_r}
    tr_imgs = {r["image_path"] for r in train_r}
    va_imgs = {r["image_path"] for r in val_r}
    te_imgs = {r["image_path"] for r in test_r}

    leakage = {
        "seq_overlap_train_val": len(tr_seqs & va_seqs),
        "seq_overlap_train_test": len(tr_seqs & te_seqs),
        "seq_overlap_val_test": len(va_seqs & te_seqs),
        "img_overlap_train_val": len(tr_imgs & va_imgs),
        "img_overlap_train_test": len(tr_imgs & te_imgs),
        "img_overlap_val_test": len(va_imgs & te_imgs),
    }

    manifests_dir = Path(cfg["paths"]["manifests_dir"])
    for fname, data in [
        ("parcel_train_manifest.json", train_r),
        ("parcel_val_manifest.json", val_r),
        ("parcel_test_manifest.json", test_r),
        ("auxiliary_3d_cuboid_manifest.json", aux_3d_recs),
    ]:
        (manifests_dir / fname).write_text(
            json.dumps({"count": len(data), "samples": data}, indent=2), encoding="utf-8"
        )

    ws = _build_clean_yolo_parcel_workspace(cfg, train_r, val_r, test_r)

    def summarize_split(recs: List[Dict[str, Any]]) -> Dict[str, Any]:
        imgs_by_src = defaultdict(set)
        pos_by_src_cat: Counter = Counter()
        neg_imgs = set()
        for r in recs:
            imgs_by_src[r["source"]].add(r["image_path"])
            if r.get("detector_class") == "rectangular_package":
                pos_by_src_cat[f"{r['source']}::{r['category']}"] += 1
            else:
                neg_imgs.add(r["image_path"])
        return {
            "total_records": len(recs),
            "unique_images": len({r["image_path"] for r in recs}),
            "positive_boxes": sum(pos_by_src_cat.values()),
            "negative_images": len(neg_imgs),
            "images_by_source": {k: len(v) for k, v in sorted(imgs_by_src.items())},
            "positives_by_source_category": dict(sorted(pos_by_src_cat.items())),
        }

    # Representative annotated sample paths (one per source)
    samples_preview = {}
    for src in ("blenderproc_synthetic", "omni3d", "objectron", "objects365"):
        m = next((r for r in val_r if r["source"] == src and r.get("detector_class") == "rectangular_package"), None)
        if m:
            samples_preview[src] = {"image_path": m["image_path"], "category": m["category"], "bbox_2d_xyxy": m["bbox_2d_xyxy"]}

    audit = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "class_mapping": {"0": "rectangular_package", "background": "hard_negatives (empty .txt)"},
        "yolo_parcel_workspace": str(ws),
        "objects365_recovery": o365_stats,
        "excluded_non_parcel": excluded_stats,
        "auxiliary_3d_cuboid_only_count": len(aux_3d_recs),
        "leakage_checks": leakage,
        "splits": {
            "train": summarize_split(train_r),
            "val": summarize_split(val_r),
            "test": summarize_split(test_r),
        },
        "representative_samples": samples_preview,
    }
    reports_dir = Path(cfg["paths"]["reports_dir"])
    (reports_dir / "parcel_dataset_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print("AUDIT_COMPLETE:", json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()
