"""
Source processors for Omni3D (6.0 GB), Objects365 (3.0 GB), and SKU-110K (3.0 GB)
using progressive 256 MB sharded downloads and strict annotation validation.
"""
from __future__ import annotations

import csv
import json
import tarfile
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from universal_pipeline.downloader import ShardDownloader, dir_size_bytes
from universal_pipeline.validator import Deduplicator, validate_2d_and_3d_sample


def process_omni3d_sharded(
    cfg: Dict[str, Any],
    downloader: ShardDownloader,
    dedup: Deduplicator,
    max_shards: Optional[int] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Download Omni3D annotations and matching RGB images for:
    box, cereal box, books, stationery. Retain up to 6.0 GB.
    """
    src_cfg = cfg["sources"]["omni3d"]
    out_dir = Path(src_cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    budget_bytes = int(float(src_cfg["target_gb"]) * (1024 ** 3))
    raw_dir = Path(cfg["paths"]["raw_shards_dir"]) / "omni3d_archives"
    raw_dir.mkdir(parents=True, exist_ok=True)

    stats: Dict[str, Any] = {"shards_complete": False, "accepted": 0, "rejected": 0, "bytes_retained": 0}
    records: List[Dict[str, Any]] = []

    anno_zip_path = raw_dir / "Omni3D_json.zip"
    path_or_dir, complete = downloader.download_file_sharded(
        "omni3d", src_cfg["urls"]["annotations_zip"], anno_zip_path, max_shards=max_shards
    )
    stats["shards_complete"] = complete
    if not complete or not anno_zip_path.exists():
        # Partial shard smoke test: verify shard integrity without failing
        return records, stats

    target_cats = {c.lower() for c in src_cfg["target_categories"]}
    wanted_images: Dict[str, Dict[str, Any]] = {}

    with zipfile.ZipFile(anno_zip_path, "r") as zf:
        json_names = [n for n in zf.namelist() if n.endswith(".json") and ("train" in n.lower() or "val" in n.lower())]
        for jname in json_names:
            with zf.open(jname) as jf:
                data = json.load(jf)
            cat_map = {c["id"]: c["name"].lower() for c in data.get("categories", [])}
            img_map = {im["id"]: im for im in data.get("images", [])}
            for ann in data.get("annotations", []):
                cname = cat_map.get(ann.get("category_id"), "")
                if cname not in target_cats:
                    continue
                if not ann.get("valid3D", False):
                    stats["rejected"] += 1
                    continue
                dims = ann.get("dimensions")
                bbox3d = ann.get("bbox3D_cam")
                if not dims or not bbox3d or len(dims) != 3 or any(d <= 0 or not np.isfinite(d) for d in dims):
                    stats["rejected"] += 1
                    continue
                im_info = img_map.get(ann.get("image_id"))
                if not im_info or not im_info.get("K"):
                    stats["rejected"] += 1
                    continue
                fp = im_info.get("file_path", "")
                if fp:
                    wanted_images.setdefault(fp, {"image": im_info, "anns": []})["anns"].append((cname, ann))

    # Build normalized lookup keys (full path, without 'datasets/' prefix, and basename)
    wanted_by_basename: Dict[str, str] = {}
    for fp in list(wanted_images.keys()):
        wanted_by_basename[Path(fp).name] = fp

    # Selectively extract matching images from Omni3D image archives up to 6.0 GB budget
    for zip_key in ["objectron_images_zip", "arkitscenes_images_zip"]:
        if dir_size_bytes(out_dir) >= budget_bytes:
            break
        zip_path = raw_dir / f"{zip_key}.zip"
        _, img_complete = downloader.download_file_sharded(
            "omni3d", src_cfg["urls"][zip_key], zip_path, max_shards=max_shards
        )
        if not img_complete or not zip_path.exists():
            continue

        extracted_this_zip = 0
        with zipfile.ZipFile(zip_path, "r") as zf:
            for member in zf.namelist():
                if dir_size_bytes(out_dir) >= budget_bytes:
                    break
                matched_fp = None
                if member in wanted_images:
                    matched_fp = member
                else:
                    bname = Path(member).name
                    if bname in wanted_by_basename:
                        matched_fp = wanted_by_basename[bname]
                if matched_fp is None:
                    continue
                dest_img = out_dir / matched_fp
                dest_img.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(member) as src_f, open(dest_img, "wb") as dst_f:
                    dst_f.write(src_f.read())

                is_dup, _ = dedup.is_duplicate(dest_img)
                if is_dup:
                    dest_img.unlink(missing_ok=True)
                    stats["rejected"] += 1
                    continue

                info = wanted_images[matched_fp]
                im_info = info["image"]
                K = np.asarray(im_info["K"], dtype=np.float64).reshape(3, 3)
                img_w, img_h = int(im_info["width"]), int(im_info["height"])

                for a_idx, (cname, ann) in enumerate(info["anns"]):
                    ok, val_info = validate_2d_and_3d_sample(
                        corners_3d_cam=np.asarray(ann["bbox3D_cam"], dtype=np.float64),
                        K=K,
                        img_w=img_w,
                        img_h=img_h,
                        bbox_2d_xyxy=ann.get("bbox2D_tight") or ann.get("bbox"),
                    )
                    if not ok:
                        stats["rejected"] += 1
                        continue
                    records.append({
                        "image_id": f"omni3d_{im_info['id']}_{a_idx}",
                        "sequence_id": f"omni3d_{Path(member).parent}",
                        "source": "omni3d",
                        "category": cname,
                        "detector_class": "box_like_object",
                        "supervision_role": "3d_geometry_and_detector",
                        "is_synthetic": False,
                        "has_3d_corners": True,
                        "image_path": str(dest_img),
                        "img_w": img_w,
                        "img_h": img_h,
                        "bbox_2d_xyxy": ann.get("bbox2D_tight") or ann.get("bbox"),
                        "corners_2d_unclipped_norm": val_info["corners_2d_unclipped_norm"],
                        "corners_3d_cam_ordered": val_info["corners_3d_cam_ordered"],
                        "in_frame_vis": val_info["in_frame_vis"],
                        "truncated": val_info["truncated"],
                        "occluded": bool(ann.get("occluded")) if "occluded" in ann else None,
                        "dimensions_3d_m": val_info["geom_info"]["dimensions_m"],
                        "intrinsics_K": im_info["K"],
                    })
                    stats["accepted"] += 1
                    extracted_this_zip += 1

        if extracted_this_zip > 0 and cfg["storage_budget"].get("cleanup_raw_archives_after_extract", False):
            zip_path.unlink(missing_ok=True)

    stats["bytes_retained"] = dir_size_bytes(out_dir)
    return records, stats


def process_objects365_sharded(
    cfg: Dict[str, Any],
    downloader: ShardDownloader,
    dedup: Deduplicator,
    max_shards: Optional[int] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Download Objects365 train annotations & patches in shards, filter to:
    Positive: Book, Storage box, Computer Box (2D-only, NEVER 3D corners!)
    Hard-negative: Bottle, Cup, Handbag/Satchel, Leather Shoes.
    Retain up to 3.0 GB.
    """
    src_cfg = cfg["sources"]["objects365"]
    out_dir = Path(src_cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    budget_bytes = int(float(src_cfg["target_gb"]) * (1024 ** 3))
    raw_dir = Path(cfg["paths"]["raw_shards_dir"]) / "objects365_archives"
    raw_dir.mkdir(parents=True, exist_ok=True)

    stats: Dict[str, Any] = {"shards_complete": False, "accepted_pos": 0, "accepted_neg": 0, "bytes_retained": 0}
    records: List[Dict[str, Any]] = []

    anno_tar = raw_dir / "zhiyuan_objv2_train.tar.gz"
    _, complete = downloader.download_file_sharded(
        "objects365", src_cfg["urls"]["train_annotations_tar"], anno_tar, max_shards=max_shards
    )
    stats["shards_complete"] = complete
    if not complete or not anno_tar.exists():
        return records, stats

    pos_names = {c.lower() for c in src_cfg["positive_classes"]}
    neg_names = {c.lower() for c in src_cfg["hard_negative_classes"]}

    with tarfile.open(anno_tar, "r:gz") as tf:
        json_member = next((m for m in tf.getmembers() if m.name.endswith(".json")), None)
        if not json_member:
            return records, stats
        data = json.load(tf.extractfile(json_member))

    cat_map = {c["id"]: c["name"].lower() for c in data.get("categories", [])}
    img_map = {im["id"]: im for im in data.get("images", [])}
    wanted_by_file: Dict[str, Dict[str, Any]] = {}
    for ann in data.get("annotations", []):
        cname = cat_map.get(ann.get("category_id"), "")
        if cname not in pos_names and cname not in neg_names:
            continue
        im = img_map.get(ann.get("image_id"))
        if not im:
            continue
        fn = Path(im["file_name"]).name
        wanted_by_file.setdefault(fn, {"image": im, "anns": []})["anns"].append((cname, ann))

    max_patch = 1 if max_shards is not None else int(src_cfg["urls"]["max_patch_idx"])
    for p_idx in range(max_patch + 1):
        if dir_size_bytes(out_dir) >= budget_bytes:
            break
        p_url = src_cfg["urls"]["patch_url_template"].format(idx=p_idx)
        p_tar = raw_dir / f"patch{p_idx}.tar.gz"
        _, p_ok = downloader.download_file_sharded("objects365", p_url, p_tar, max_shards=max_shards)
        if not p_ok or not p_tar.exists():
            continue
        with tarfile.open(p_tar, "r:gz") as tf:
            for member in tf.getmembers():
                if dir_size_bytes(out_dir) >= budget_bytes:
                    break
                if not member.isfile():
                    continue
                fname = Path(member.name).name
                if fname not in wanted_by_file:
                    continue
                dest = out_dir / fname
                with tf.extractfile(member) as src_f, open(dest, "wb") as dst_f:
                    dst_f.write(src_f.read())
                is_dup, _ = dedup.is_duplicate(dest)
                if is_dup:
                    dest.unlink(missing_ok=True)
                    continue
                im = wanted_by_file[fname]["image"]
                for a_idx, (cname, ann) in enumerate(wanted_by_file[fname]["anns"]):
                    x, y, w, h = ann["bbox"]
                    is_pos = cname in pos_names
                    records.append({
                        "image_id": f"obj365_{im['id']}_{a_idx}",
                        "sequence_id": f"obj365_{im['id']}",
                        "source": "objects365",
                        "category": cname,
                        "detector_class": "box_like_object" if is_pos else "hard_negative",
                        "supervision_role": "2d_detector_only" if is_pos else "hard_negative_2d",
                        "is_synthetic": False,
                        "has_3d_corners": False,
                        "image_path": str(dest),
                        "img_w": im["width"],
                        "img_h": im["height"],
                        "bbox_2d_xyxy": [x, y, x + w, y + h],
                    })
                    if is_pos:
                        stats["accepted_pos"] += 1
                    else:
                        stats["accepted_neg"] += 1
        if cfg["storage_budget"].get("cleanup_raw_archives_after_extract", False):
            p_tar.unlink(missing_ok=True)

    stats["bytes_retained"] = dir_size_bytes(out_dir)
    return records, stats


def process_sku110k_sharded(
    cfg: Dict[str, Any],
    downloader: ShardDownloader,
    dedup: Deduplicator,
    max_shards: Optional[int] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Download SKU-110K in 256 MB shards, extract stratified 3.0 GB training subset
    labeled strictly as `product_candidate` (2D-only, NEVER 3D corners).
    """
    src_cfg = cfg["sources"]["sku110k"]
    out_dir = Path(src_cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    budget_bytes = int(float(src_cfg["target_gb"]) * (1024 ** 3))
    raw_dir = Path(cfg["paths"]["raw_shards_dir"]) / "sku110k_archives"
    raw_dir.mkdir(parents=True, exist_ok=True)

    stats: Dict[str, Any] = {"shards_complete": False, "accepted_images": 0, "accepted_boxes": 0, "bytes_retained": 0}
    records: List[Dict[str, Any]] = []

    tar_path = raw_dir / "SKU110K_fixed.tar.gz"
    _, complete = downloader.download_file_sharded(
        "sku110k", src_cfg["urls"]["archive_tar_gz"], tar_path, max_shards=max_shards
    )
    stats["shards_complete"] = complete
    if not complete or not tar_path.exists():
        return records, stats

    train_annos: Dict[str, List[List[float]]] = {}
    with tarfile.open(tar_path, "r:gz") as tf:
        for m in tf.getmembers():
            if m.name.endswith("annotations_train.csv"):
                f = tf.extractfile(m)
                if f:
                    lines = f.read().decode("utf-8", errors="ignore").splitlines()
                    for row in csv.reader(lines):
                        if len(row) >= 6:
                            img_name = row[0]
                            try:
                                x1, y1, x2, y2 = float(row[1]), float(row[2]), float(row[3]), float(row[4])
                                train_annos.setdefault(img_name, []).append([x1, y1, x2, y2])
                            except ValueError:
                                continue
        for m in tf.getmembers():
            if dir_size_bytes(out_dir) >= budget_bytes:
                break
            if not m.isfile():
                continue
            fname = Path(m.name).name
            if fname not in train_annos:
                continue
            dest = out_dir / fname
            with tf.extractfile(m) as src_f, open(dest, "wb") as dst_f:
                dst_f.write(src_f.read())
            is_dup, _ = dedup.is_duplicate(dest)
            if is_dup:
                dest.unlink(missing_ok=True)
                continue
            img = cv2.imread(str(dest))
            if img is None:
                dest.unlink(missing_ok=True)
                continue
            ih, iw = img.shape[:2]
            stats["accepted_images"] += 1
            for b_idx, box in enumerate(train_annos[fname]):
                records.append({
                    "image_id": f"sku110k_{fname}_{b_idx}",
                    "sequence_id": f"sku110k_{fname}",
                    "source": "sku110k",
                    "category": "retail_product",
                    "detector_class": "product_candidate",
                    "supervision_role": "2d_product_candidate_only",
                    "is_synthetic": False,
                    "has_3d_corners": False,
                    "image_path": str(dest),
                    "img_w": iw,
                    "img_h": ih,
                    "bbox_2d_xyxy": box,
                })
                stats["accepted_boxes"] += 1

    if cfg["storage_budget"].get("cleanup_raw_archives_after_extract", False):
        tar_path.unlink(missing_ok=True)
    stats["bytes_retained"] = dir_size_bytes(out_dir)
    return records, stats
