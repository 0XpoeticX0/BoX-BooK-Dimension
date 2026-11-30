"""
V3 Complete Dataset Inventory & Task-Aware Manifest Builder:
  Inventories all local datasets (BlenderProc, Omni3D, Objects365, SKU-110K, Objectron)
  and builds strict sequence/image-isolated train/val/test manifests in
  manifests/v3_multitask/ with explicit per-sample supervision capability flags:
    - has_2d_box: bool
    - detector_role: 'parcel_positive' | 'retail_product' | 'book_object' | 'laptop_object' | 'hard_negative'
    - has_2d_corners: bool
    - has_2d_edges: bool
    - has_seg_mask: bool
    - has_3d_cuboid: bool  (strictly False for SKU-110K, Objects365, and Objectron laptops)
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List

from universal_pipeline.config import load_config
from universal_pipeline.prepare_class_agnostic_3d import _verify_cuboid_3d


def _check_file_exists(p: str | None) -> bool:
    return bool(p) and Path(p).exists() and Path(p).stat().st_size > 0


def main() -> None:
    cfg = load_config(r"E:\Compitation\config_20gb.yaml")
    manifests_dir = Path(cfg["paths"]["manifests_dir"])
    reports_dir = Path(cfg["paths"]["reports_dir"])
    ca_dir = manifests_dir / "class_agnostic_3d"
    v3_dir = manifests_dir / "v3_multitask"
    v3_dir.mkdir(parents=True, exist_ok=True)

    # 1. Inventory universal_{train,val,test}_manifest.json for SKU-110K & raw counts
    raw_inventory: Dict[str, Any] = {}
    sku_by_split: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}
    bp_book_by_split: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}

    for sp in ("train", "val", "test"):
        u = json.loads((manifests_dir / f"universal_{sp}_manifest.json").read_text(encoding="utf-8"))["samples"]
        raw_inventory[sp] = dict(Counter(f"{r['source']}::{r.get('category')}" for r in u))
        for r in u:
            if r["source"] == "sku110k":
                rec = dict(r)
                rec["detector_role"] = "retail_product"
                rec["has_2d_box"] = True
                rec["has_2d_corners"] = False
                rec["has_2d_edges"] = False
                rec["has_seg_mask"] = False
                rec["has_3d_cuboid"] = False
                sku_by_split[sp].append(rec)
            elif r["source"] == "blenderproc_synthetic" and r.get("category") == "book_cuboid":
                ok, _ = _verify_cuboid_3d(r)
                if ok:
                    rec = dict(r)
                    rec["_orig_sp"] = sp
                    rec["detector_role"] = "book_object"
                    rec["has_2d_box"] = True
                    rec["has_2d_corners"] = True
                    rec["has_2d_edges"] = True
                    rec["has_seg_mask"] = _check_file_exists(rec.get("mask_path"))
                    rec["has_3d_cuboid"] = True
                    bp_book_by_split[sp].append(rec)

    # Map every blenderproc_synthetic sequence_id to its canonical split from ca_by_split first
    bp_seq_to_split: Dict[str, str] = {}
    for sp in ("train", "val", "test"):
        ca = json.loads((ca_dir / f"class_agnostic_3d_{sp}_manifest.json").read_text(encoding="utf-8"))["samples"]
        for r in ca:
            if r["source"] == "blenderproc_synthetic" and r.get("sequence_id"):
                bp_seq_to_split[str(r["sequence_id"])] = sp

    # Re-assign bp_book_by_split to match ca_by_split's sequence_id whenever shared (0 scene leakage)
    all_bp_books = bp_book_by_split["train"] + bp_book_by_split["val"] + bp_book_by_split["test"]
    bp_book_by_split = {"train": [], "val": [], "test": []}
    for r in all_bp_books:
        sq = str(r.get("sequence_id") or "")
        target_sp = bp_seq_to_split.get(sq, r.get("_orig_sp", "train"))
        bp_book_by_split[target_sp].append(r)

    # 2. Load verified 3D parcel + Omni3D book records from class_agnostic_3d_{train,val,test}_manifest.json
    # and Objects365 (parcel_positive + hard_negative) from parcel_{train,val,test}_manifest.json
    ca_by_split: Dict[str, List[Dict[str, Any]]] = {}
    o365_by_split: Dict[str, List[Dict[str, Any]]] = {}
    for sp in ("train", "val", "test"):
        ca = json.loads((ca_dir / f"class_agnostic_3d_{sp}_manifest.json").read_text(encoding="utf-8"))["samples"]
        ca_out = []
        for r in ca:
            rec = dict(r)
            rec["detector_role"] = "book_object" if rec.get("category") in ("book", "books") else "parcel_positive"
            rec["has_2d_box"] = True
            rec["has_2d_corners"] = True
            rec["has_2d_edges"] = True
            rec["has_seg_mask"] = _check_file_exists(rec.get("mask_path"))
            rec["has_3d_cuboid"] = True
            ca_out.append(rec)
        ca_by_split[sp] = ca_out

        pm = json.loads((manifests_dir / f"parcel_{sp}_manifest.json").read_text(encoding="utf-8"))["samples"]
        o365_out = []
        for r in pm:
            if r["source"] == "objects365":
                rec = dict(r)
                rec["detector_role"] = "hard_negative" if rec.get("detector_class") == "hard_negative" else "parcel_positive"
                rec["has_2d_box"] = True
                rec["has_2d_corners"] = False
                rec["has_2d_edges"] = False
                rec["has_seg_mask"] = False
                rec["has_3d_cuboid"] = False
                o365_out.append(rec)
        o365_by_split[sp] = o365_out

    # 3. Load verified 2D Objectron laptops (strictly excluded from 3D cuboid supervision!)
    aux = json.loads((manifests_dir / "auxiliary_3d_cuboid_manifest.json").read_text(encoding="utf-8"))["samples"]
    seq_groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    laptop_rejected = 0
    for r in aux:
        ok, _ = _verify_cuboid_3d(r)
        if not ok:
            laptop_rejected += 1
            continue
        rec = dict(r)
        rec["detector_role"] = "laptop_object"
        rec["has_2d_box"] = True
        rec["has_2d_corners"] = True
        rec["has_2d_edges"] = True
        rec["has_seg_mask"] = False
        rec["has_3d_cuboid"] = False  # Strict Rule 4: no 3D supervision without verified intrinsics & pose
        seq_groups[str(rec.get("sequence_id") or rec["image_path"])].append(rec)

    seqs = sorted(seq_groups.keys())
    n_tr, n_va = int(0.8 * len(seqs)), int(0.1 * len(seqs))
    lap_by_split: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for i, sq in enumerate(seqs):
        sp = "train" if i < n_tr else ("val" if i < n_tr + n_va else "test")
        lap_by_split[sp].extend(seq_groups[sq])

    # 4. Combine & verify zero image/sequence overlap across train/val/test
    split_imgs: Dict[str, set] = {}
    split_seqs: Dict[str, set] = {}
    summary: Dict[str, Any] = {}
    for sp in ("train", "val", "test"):
        all_recs = ca_by_split[sp] + bp_book_by_split[sp] + o365_by_split[sp] + sku_by_split[sp] + lap_by_split[sp]
        split_imgs[sp] = {r["image_path"] for r in all_recs}
        split_seqs[sp] = {f"{r['source']}::{r.get('sequence_id')}" for r in all_recs if r["source"] in ("blenderproc_synthetic", "omni3d", "objectron")}

        out_p = v3_dir / f"v3_{sp}_manifest.json"
        out_p.write_text(json.dumps({"split": sp, "count": len(all_recs), "samples": all_recs}), encoding="utf-8")

        by_src = Counter(r["source"] for r in all_recs)
        by_role = Counter(r["detector_role"] for r in all_recs)
        task_counts = {
            "2d_box": sum(1 for r in all_recs if r["has_2d_box"]),
            "2d_corners": sum(1 for r in all_recs if r["has_2d_corners"]),
            "2d_edges": sum(1 for r in all_recs if r["has_2d_edges"]),
            "seg_mask": sum(1 for r in all_recs if r["has_seg_mask"]),
            "3d_cuboid": sum(1 for r in all_recs if r["has_3d_cuboid"]),
        }
        summary[sp] = {
            "total_records": len(all_recs),
            "unique_images": len(split_imgs[sp]),
            "by_source": dict(sorted(by_src.items())),
            "by_detector_role": dict(sorted(by_role.items())),
            "task_supervision_counts": task_counts,
        }

    leakage = {
        "img_overlap_train_val": len(split_imgs["train"] & split_imgs["val"]),
        "img_overlap_train_test": len(split_imgs["train"] & split_imgs["test"]),
        "img_overlap_val_test": len(split_imgs["val"] & split_imgs["test"]),
        "seq_overlap_train_val": len(split_seqs["train"] & split_seqs["val"]),
        "seq_overlap_train_test": len(split_seqs["train"] & split_seqs["test"]),
        "seq_overlap_val_test": len(split_seqs["val"] & split_seqs["test"]),
    }

    audit = {
        "v3_manifests_dir": str(v3_dir),
        "raw_universal_inventory": raw_inventory,
        "objectron_laptop_2d_rejected": laptop_rejected,
        "leakage_checks": leakage,
        "splits": summary,
    }
    rep_p = reports_dir / "v3_dataset_inventory_audit.json"
    rep_p.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print("SAVED V3 AUDIT:", rep_p)
    print(json.dumps({"leakage_checks": leakage, "splits": summary}, indent=2))


if __name__ == "__main__":
    main()
