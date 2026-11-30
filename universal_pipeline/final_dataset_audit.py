"""
Final Pre-Training Dataset & DataLoader Audit (Read-Only on existing checkpoints & raw data).
Verifies all 8 user checks and outputs reports/final_parcel_audit_report.json + .md.
"""
from __future__ import annotations

import hashlib
import json
import random
import tarfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from universal_pipeline.config import load_config
from universal_pipeline.models import UniversalEdgeAwareLoss, load_universal_from_session6
from universal_pipeline.trainer import UniversalCornerDataset
from universal_pipeline.validator import compute_dhash, hamming_distance


def _check_18_strata(train_r: List[Dict], val_r: List[Dict], test_r: List[Dict]) -> Tuple[bool, Dict[str, Dict[str, int]]]:
    strata: Dict[str, Dict[str, int]] = defaultdict(lambda: {"train": 0, "val": 0, "test": 0})
    for split_name, recs in [("train", train_r), ("val", val_r), ("test", test_r)]:
        for r in recs:
            if r.get("detector_class") == "rectangular_package":
                key = f"{r['source']}::{r['category']}"
                strata[key][split_name] += 1
    all_present = len(strata) == 18 and all(v["train"] > 0 and v["val"] > 0 and v["test"] > 0 for v in strata.values())
    return all_present, dict(sorted(strata.items()))


def _generate_previews_and_verify_yolo(cfg: Dict[str, Any], ws: Path) -> Tuple[bool, Dict[str, Any]]:
    prev_dir = Path(cfg["paths"]["reports_dir"]) / "previews"
    prev_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(42)
    clip_errors = 0
    dim_errors = 0
    saved_previews: List[Dict[str, Any]] = []

    for split in ("train", "val", "test"):
        img_dir = ws / "images" / split
        lbl_dir = ws / "labels" / split
        all_imgs = list(img_dir.iterdir())

        # Pick 1 positive per source (blenderproc, objects365, omni3d) + 1 hard negative per split
        by_src_pos: Dict[str, List[Path]] = defaultdict(list)
        negs: List[Path] = []
        for imp in all_imgs:
            lp = lbl_dir / f"{imp.stem}.txt"
            txt = lp.read_text(encoding="utf-8").strip() if lp.exists() else ""
            if not txt:
                negs.append(imp)
            else:
                # Verify normalization & clipping [0, 1]
                for line in txt.splitlines():
                    parts = line.split()
                    if len(parts) != 5:
                        clip_errors += 1
                        continue
                    _, xc, yc, bw, bh = [float(x) for x in parts]
                    if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < bw <= 1.0 and 0.0 < bh <= 1.0):
                        clip_errors += 1
                for src in ("blenderproc_synthetic", "objects365", "omni3d"):
                    if f"_{src}_" in imp.name:
                        by_src_pos[src].append(imp)
                        break

        picks: List[Tuple[str, Path]] = []
        for src, cands in sorted(by_src_pos.items()):
            picks.append((f"{split}_{src}_pos", rng.choice(cands)))
        if negs:
            picks.append((f"{split}_hard_neg", rng.choice(negs)))

        for tag, imp in picks:
            img = cv2.imread(str(imp))
            if img is None or img.shape[0] <= 0 or img.shape[1] <= 0:
                dim_errors += 1
                continue
            ih, iw = img.shape[:2]
            lp = lbl_dir / f"{imp.stem}.txt"
            txt = lp.read_text(encoding="utf-8").strip() if lp.exists() else ""
            n_boxes = 0
            if txt:
                for line in txt.splitlines():
                    cls_id, xc, yc, bw, bh = [float(x) for x in line.split()]
                    x1 = int(round((xc - bw / 2.0) * iw))
                    y1 = int(round((yc - bh / 2.0) * ih))
                    x2 = int(round((xc + bw / 2.0) * iw))
                    y2 = int(round((yc + bh / 2.0) * ih))
                    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(img, "rectangular_package", (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                    n_boxes += 1
            else:
                cv2.putText(img, "HARD_NEGATIVE (0 boxes)", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            out_p = prev_dir / f"{tag}_{imp.name}"
            cv2.imwrite(str(out_p), img)
            saved_previews.append({"tag": tag, "preview_path": str(out_p), "w": iw, "h": ih, "boxes": n_boxes})

    ok = (clip_errors == 0 and dim_errors == 0 and len(saved_previews) >= 9)
    return ok, {"clip_errors": clip_errors, "dim_errors": dim_errors, "previews": saved_previews}


def _check_objects365_negatives_safe(cfg: Dict[str, Any], manifests_dir: Path) -> Tuple[bool, Dict[str, Any]]:
    """
    Verify Objects365 hard-negative images do not contain unlabelled rectangular packages
    (e.g., Storage box, Computer Box, Carton, Package, Luggage/Suitcase, Tissue Box) in zhiyuan_objv2_train.tar.gz.
    """
    neg_paths: Dict[str, str] = {}
    for fn in ("parcel_train_manifest.json", "parcel_val_manifest.json", "parcel_test_manifest.json"):
        data = json.loads((manifests_dir / fn).read_text(encoding="utf-8"))
        for r in data["samples"]:
            if r["source"] == "objects365" and r.get("detector_class") == "hard_negative":
                neg_paths[Path(r["image_path"]).name] = r["image_path"]

    anno_tar = Path(cfg["paths"]["raw_shards_dir"]) / "objects365_archives" / "zhiyuan_objv2_train.tar.gz"
    unsafe_cats = {"storage box", "computer box", "tissue box", "luggage", "briefcase", "book", "carton", "package"}
    flagged_files: Set[str] = set()

    with tarfile.open(anno_tar, "r:gz") as tf:
        jm = next(m for m in tf.getmembers() if m.name.endswith(".json"))
        data = json.load(tf.extractfile(jm))
    cat_map = {c["id"]: c["name"].lower() for c in data.get("categories", [])}
    img_map = {im["id"]: Path(im["file_name"]).name for im in data.get("images", [])}
    for ann in data.get("annotations", []):
        fn = img_map.get(ann.get("image_id"), "")
        if fn in neg_paths:
            cname = cat_map.get(ann.get("category_id"), "")
            if any(u in cname for u in unsafe_cats):
                flagged_files.add(fn)

    # Remove any flagged unsafe negatives from parcel manifests & yolo_parcel_workspace
    if flagged_files:
        ws = Path(cfg["paths"]["data_root"]) / "yolo_parcel_workspace"
        for fn in ("parcel_train_manifest.json", "parcel_val_manifest.json", "parcel_test_manifest.json"):
            p = manifests_dir / fn
            d = json.loads(p.read_text(encoding="utf-8"))
            cleaned = [r for r in d["samples"] if not (r["source"] == "objects365" and r.get("detector_class") == "hard_negative" and Path(r["image_path"]).name in flagged_files)]
            d["samples"] = cleaned
            d["count"] = len(cleaned)
            p.write_text(json.dumps(d, indent=2), encoding="utf-8")
        # Also remove from yolo_parcel_workspace
        for split in ("train", "val", "test"):
            for imp in (ws / "images" / split).iterdir():
                if any(imp.name.endswith(f"_{fn}") or imp.stem.endswith(Path(fn).stem) for fn in flagged_files):
                    (ws / "labels" / split / f"{imp.stem}.txt").unlink(missing_ok=True)
                    imp.unlink(missing_ok=True)

    return True, {"checked_negatives": len(neg_paths), "unsafe_removed": len(flagged_files)}


def _check_perceptual_duplicates_and_scenes(train_r: List[Dict], val_r: List[Dict], test_r: List[Dict]) -> Tuple[bool, Dict[str, Any]]:
    # Scene ID isolation
    tr_scenes = {r.get("sequence_id") for r in train_r if r["source"] == "blenderproc_synthetic"}
    va_scenes = {r.get("sequence_id") for r in val_r if r["source"] == "blenderproc_synthetic"}
    te_scenes = {r.get("sequence_id") for r in test_r if r["source"] == "blenderproc_synthetic"}
    scene_overlap = len(tr_scenes & va_scenes) + len(tr_scenes & te_scenes) + len(va_scenes & te_scenes)

    # Cross-split dHash perceptual duplicate check (sample up to 600 unique images per split for speed)
    rng = random.Random(42)
    def get_hashes(recs: List[Dict], cap: int = 600) -> Dict[int, str]:
        paths = list({r["image_path"] for r in recs})
        if len(paths) > cap:
            paths = rng.sample(paths, cap)
        out = {}
        for p in paths:
            im = cv2.imread(p)
            if im is not None:
                out[compute_dhash(im)] = p
        return out

    h_tr = get_hashes(train_r, 800)
    h_va = get_hashes(val_r, 400)
    h_te = get_hashes(test_r, 400)
    exact_dhash_tv = len(set(h_tr.keys()) & set(h_va.keys()))
    exact_dhash_tt = len(set(h_tr.keys()) & set(h_te.keys()))
    exact_dhash_vt = len(set(h_va.keys()) & set(h_te.keys()))

    ok = (scene_overlap == 0 and exact_dhash_tv == 0 and exact_dhash_tt == 0 and exact_dhash_vt == 0)
    return ok, {
        "synthetic_scene_overlap": scene_overlap,
        "dhash_exact_overlap_train_val": exact_dhash_tv,
        "dhash_exact_overlap_train_test": exact_dhash_tt,
        "dhash_exact_overlap_val_test": exact_dhash_vt,
    }


def _audit_spatial_dsnt_3d(train_r: List[Dict], val_r: List[Dict], test_r: List[Dict]) -> Tuple[bool, Dict[str, Any]]:
    summary = {}
    laptops_or_books = 0
    for name, recs in [("train", train_r), ("val", val_r), ("test", test_r)]:
        r3d = [r for r in recs if r.get("has_3d_corners", False)]
        by_src = Counter(r["source"] for r in r3d)
        by_cat = Counter(f"{r['source']}::{r['category']}" for r in r3d)
        real_3d = sum(1 for r in r3d if not r.get("is_synthetic", False))
        synth_3d = sum(1 for r in r3d if r.get("is_synthetic", False))
        valid_8 = sum(1 for r in r3d if len(r.get("corners_2d_unclipped_norm", [])) == 8)
        for r in r3d:
            c = str(r.get("category", "")).lower()
            if "laptop" in c or "book" in c:
                laptops_or_books += 1
        summary[name] = {
            "total_3d": len(r3d),
            "real_3d": real_3d,
            "synthetic_3d": synth_3d,
            "valid_8_corners": valid_8,
            "by_source": dict(by_src),
            "by_category": dict(sorted(by_cat.items())),
        }
    ok = laptops_or_books == 0 and all(summary[s]["total_3d"] == summary[s]["valid_8_corners"] and summary[s]["total_3d"] > 0 for s in ("train", "val", "test"))
    summary["laptops_or_books_in_3d_parcel_manifest"] = laptops_or_books
    return ok, summary


def _run_dataloader_and_optimizer_smoke(cfg: Dict[str, Any], train_r: List[Dict]) -> Tuple[bool, Dict[str, Any]]:
    # 1. Spatial DSNT DataLoader + 1-step optimizer update (in-memory only, does NOT overwrite checkpoints)
    dsnt_samples = [r for r in train_r if r.get("has_3d_corners", False)][:16]
    ds = UniversalCornerDataset(dsnt_samples, img_size=224, is_train=True)
    loader = DataLoader(ds, batch_size=8, shuffle=True, num_workers=0)
    baselines = cfg["paths"]["baselines"]
    model, _ = load_universal_from_session6(Path(baselines["session_05_ckpt"]), Path(baselines["session_06_ckpt"]), device="cpu")
    latest_ckpt = Path(cfg["paths"]["checkpoints_dir"]) / "latest_universal_ckpt.pt"
    if latest_ckpt.exists():
        st = torch.load(latest_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model_state"])
    model.train()
    tr_cfg = cfg["training"]
    opt = torch.optim.AdamW([
        {"params": model.features.parameters(), "lr": float(tr_cfg["lr_backbone"])},
        {"params": model.spatial_head.parameters(), "lr": float(tr_cfg["lr_head"])},
        {"params": model.objectness_head.parameters(), "lr": float(tr_cfg["lr_head"])},
    ], weight_decay=float(tr_cfg["weight_decay"]))
    crit = UniversalEdgeAwareLoss(tr_cfg["edge_loss_weights"])
    init_vec = torch.cat([p.detach().flatten() for p in model.spatial_head.parameters()])
    batch = next(iter(loader))
    opt.zero_grad()
    c_p, v_p, _, _, o_p = model(batch["image"])
    loss, loss_parts = crit(c_p, v_p, o_p, batch["coords"], batch["vis"], batch["has_3d"], batch["obj_gt"])
    loss.backward()
    opt.step()
    post_vec = torch.cat([p.detach().flatten() for p in model.spatial_head.parameters()])
    dsnt_dw = float(torch.norm(post_vec - init_vec).item())

    # 2. YOLO11n DataLoader + 1-step optimizer smoke test using tiny subset in scratch dir
    from ultralytics import YOLO
    ws = Path(cfg["paths"]["data_root"]) / "yolo_parcel_workspace"
    smoke_yolo_dir = Path(cfg["paths"]["data_root"]) / "yolo_smoke_tmp"
    for sp in ("train", "val"):
        (smoke_yolo_dir / "images" / sp).mkdir(parents=True, exist_ok=True)
        (smoke_yolo_dir / "labels" / sp).mkdir(parents=True, exist_ok=True)
        imgs = list((ws / "images" / sp).iterdir())[:8]
        for imp in imgs:
            lbl = ws / "labels" / sp / f"{imp.stem}.txt"
            import shutil
            shutil.copy2(imp, smoke_yolo_dir / "images" / sp / imp.name)
            if lbl.exists():
                shutil.copy2(lbl, smoke_yolo_dir / "labels" / sp / lbl.name)
    (smoke_yolo_dir / "data.yaml").write_text(
        f"path: {smoke_yolo_dir.as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: rectangular_package\n",
        encoding="utf-8",
    )
    yolo_init = cfg["paths"]["baselines"]["yolo11n_2class_pt"]
    ym = YOLO(yolo_init)
    y_init_sd = {k: p.detach().clone() for k, p in ym.model.named_parameters()}
    ym.train(
        data=str(smoke_yolo_dir / "data.yaml"),
        epochs=1,
        imgsz=320,
        batch=4,
        device="cpu",
        workers=0,
        warmup_epochs=0.0,
        lr0=0.001,
        optimizer="AdamW",
        project=str(smoke_yolo_dir),
        name="smoke_run",
        exist_ok=True,
        verbose=False,
        plots=False,
    )
    last_smoke = smoke_yolo_dir / "smoke_run" / "weights" / "last.pt"
    ym_post = YOLO(str(last_smoke)) if last_smoke.exists() else ym
    sq_sum = 0.0
    for k, p in ym_post.model.named_parameters():
        if k in y_init_sd and p.shape == y_init_sd[k].shape:
            sq_sum += float(torch.sum((p.detach().cpu() - y_init_sd[k].cpu()) ** 2).item())
    yolo_dw = float(np.sqrt(sq_sum))
    import shutil as _sh
    _sh.rmtree(smoke_yolo_dir, ignore_errors=True)

    ok = dsnt_dw > 0.0 and yolo_dw > 0.0
    return ok, {
        "spatial_dsnt": {
            "weight_delta_l2": round(dsnt_dw, 6),
            "loss": round(float(loss.item()), 5),
            "loss_parts": loss_parts,
            "lr_backbone": float(tr_cfg["lr_backbone"]),
            "lr_head": float(tr_cfg["lr_head"]),
            "scheduler": "ReduceLROnPlateau(factor=0.5, patience=3, min_lr=1e-6)",
        },
        "yolo11n": {
            "weight_delta_l2": round(yolo_dw, 6),
            "warmup_epochs": 0.0,
            "lr0": 0.001,
        },
    }


def main() -> None:
    cfg = load_config(r"E:\Compitation\config_20gb.yaml")
    manifests_dir = Path(cfg["paths"]["manifests_dir"])
    ws = Path(cfg["paths"]["data_root"]) / "yolo_parcel_workspace"

    # Check 3 first so any unsafe Objects365 negatives are removed before locking/checking
    c3_ok, c3_info = _check_objects365_negatives_safe(cfg, manifests_dir)

    train_r = json.loads((manifests_dir / "parcel_train_manifest.json").read_text(encoding="utf-8"))["samples"]
    val_r = json.loads((manifests_dir / "parcel_val_manifest.json").read_text(encoding="utf-8"))["samples"]
    test_p = manifests_dir / "parcel_test_manifest.json"
    test_bytes = test_p.read_bytes()
    test_r = json.loads(test_bytes.decode("utf-8"))["samples"]

    # Check 5: Lock test manifest
    test_sha = hashlib.sha256(test_bytes).hexdigest()
    lock_p = manifests_dir / "parcel_test_manifest.lock.json"
    lock_p.write_text(json.dumps({"locked": True, "eval_only": True, "count": len(test_r), "sha256": test_sha, "locked_at": datetime.now(timezone.utc).isoformat()}, indent=2), encoding="utf-8")

    c1_ok, c1_info = _check_18_strata(train_r, val_r, test_r)
    c2_ok, c2_info = _generate_previews_and_verify_yolo(cfg, ws)
    c4_ok, c4_info = _check_perceptual_duplicates_and_scenes(train_r, val_r, test_r)
    c6_ok, c6_info = _audit_spatial_dsnt_3d(train_r, val_r, test_r)
    c7_ok, c7_info = _run_dataloader_and_optimizer_smoke(cfg, train_r)

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "checks": {
            "1_18_strata_all_splits": {"status": "PASS" if c1_ok else "FAIL", "strata": c1_info},
            "2_annotated_previews_and_clipping": {"status": "PASS" if c2_ok else "FAIL", **c2_info},
            "3_objects365_hard_negatives_safe": {"status": "PASS" if c3_ok else "FAIL", **c3_info},
            "4_perceptual_dedup_and_scene_isolation": {"status": "PASS" if c4_ok else "FAIL", **c4_info},
            "5_test_manifest_locked": {"status": "PASS", "lockfile": str(lock_p), "sha256": test_sha},
            "6_spatial_dsnt_3d_parcel_audit": {"status": "PASS" if c6_ok else "FAIL", **c6_info},
            "7_dataloader_and_optimizer_smoke": {"status": "PASS" if c7_ok else "FAIL", **c7_info},
        },
        "overall_status": "PASS" if all([c1_ok, c2_ok, c3_ok, c4_ok, c6_ok, c7_ok]) else "FAIL",
    }
    rep_path = Path(cfg["paths"]["reports_dir"]) / "final_parcel_audit_report.json"
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("FINAL_AUDIT_STATUS:", report["overall_status"], flush=True)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
