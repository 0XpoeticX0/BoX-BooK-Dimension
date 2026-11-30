"""Extract all valid Omni3D images from already-downloaded local zip archives and rebuild manifests."""
from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np

from universal_pipeline.config import load_config
from universal_pipeline.downloader import dir_size_bytes
from universal_pipeline.validator import build_and_write_manifests_and_reports, validate_2d_and_3d_sample


def main() -> None:
    cfg = load_config(r"E:\Compitation\config_20gb.yaml")
    out_dir = Path(cfg["sources"]["omni3d"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = Path(cfg["paths"]["raw_shards_dir"]) / "omni3d_archives"
    anno_zip = raw_dir / "Omni3D_json.zip"
    img_zip = raw_dir / "objectron_images_zip.zip"

    target_cats = {c.lower() for c in cfg["sources"]["omni3d"]["target_categories"]}
    wanted = {}
    with zipfile.ZipFile(anno_zip, "r") as zf:
        for jname in [n for n in zf.namelist() if n.endswith(".json") and "objectron" in n.lower() and ("train" in n.lower() or "val" in n.lower())]:
            print("Loading", jname, flush=True)
            with zf.open(jname) as jf:
                data = json.load(jf)
            cat_map = {c["id"]: c["name"].lower() for c in data.get("categories", [])}
            img_map = {im["id"]: im for im in data.get("images", [])}
            for ann in data.get("annotations", []):
                cname = cat_map.get(ann.get("category_id"), "")
                if cname not in target_cats or not ann.get("valid3D", False):
                    continue
                dims = ann.get("dimensions")
                if not dims or not ann.get("bbox3D_cam") or any(d <= 0 or not np.isfinite(d) for d in dims):
                    continue
                im = img_map.get(ann.get("image_id"))
                if im and im.get("K") and im.get("file_path"):
                    wanted.setdefault(im["file_path"], {"image": im, "anns": []})["anns"].append((cname, ann))

    by_base = {Path(fp).name: fp for fp in wanted}
    print(f"Target Omni3D-Objectron images in JSON: {len(wanted)}", flush=True)

    omni_recs = []
    with zipfile.ZipFile(img_zip, "r") as zf:
        for member in zf.namelist():
            fp = member if member in wanted else by_base.get(Path(member).name)
            if not fp:
                continue
            dest = out_dir / fp
            if not dest.exists():
                dest.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(member) as sf, open(dest, "wb") as df:
                    df.write(sf.read())
            info = wanted[fp]
            im = info["image"]
            K = np.asarray(im["K"], dtype=np.float64).reshape(3, 3)
            for a_idx, (cname, ann) in enumerate(info["anns"]):
                ok, vi = validate_2d_and_3d_sample(
                    np.asarray(ann["bbox3D_cam"], dtype=np.float64),
                    K,
                    int(im["width"]),
                    int(im["height"]),
                    ann.get("bbox2D_tight") or ann.get("bbox"),
                )
                if not ok:
                    continue
                omni_recs.append({
                    "image_id": f"omni3d_{im['id']}_{a_idx}",
                    "sequence_id": f"omni3d_{Path(fp).parent}",
                    "source": "omni3d",
                    "category": cname,
                    "detector_class": "box_like_object",
                    "supervision_role": "3d_geometry_and_detector",
                    "is_synthetic": False,
                    "has_3d_corners": True,
                    "image_path": str(dest),
                    "img_w": int(im["width"]),
                    "img_h": int(im["height"]),
                    "bbox_2d_xyxy": ann.get("bbox2D_tight") or ann.get("bbox"),
                    "corners_2d_unclipped_norm": vi["corners_2d_unclipped_norm"],
                    "corners_3d_cam_ordered": vi["corners_3d_cam_ordered"],
                    "in_frame_vis": vi["in_frame_vis"],
                    "truncated": vi["truncated"],
                    "occluded": bool(ann.get("occluded")) if "occluded" in ann else None,
                    "dimensions_3d_m": vi["geom_info"]["dimensions_m"],
                    "intrinsics_K": im["K"],
                })
    print(f"Extracted & validated Omni3D samples: {len(omni_recs)}, size GB: {dir_size_bytes(out_dir)/(1024**3):.3f}", flush=True)

    all_recs = list(omni_recs)
    seen = {r["image_id"] for r in all_recs}
    for ap in Path(cfg["sources"]["objectron"]["output_dir"]).glob("*/*/annotations.json"):
        for r in json.loads(ap.read_text(encoding="utf-8")):
            if r["image_id"] not in seen:
                seen.add(r["image_id"])
                all_recs.append(r)
    for sp in Path(cfg["sources"]["blenderproc_synthetic"]["output_dir"]).glob("chunk_*/scene_*.json"):
        for r in json.loads(sp.read_text(encoding="utf-8")):
            if r["image_id"] not in seen:
                seen.add(r["image_id"])
                all_recs.append(r)

    div = build_and_write_manifests_and_reports(
        cfg, all_recs, {"omni3d_extracted": len(omni_recs)}, {"exact_duplicates_removed": 0, "near_duplicates_removed": 0}
    )
    print("FINAL_DIVERSITY:", json.dumps(div, indent=2), flush=True)


if __name__ == "__main__":
    main()
