"""
audit_session6.py
=================
Read-only verification and optimization audit for Session 6.
Preserves Session 5 and Session 6 checkpoints untouched and NEVER accesses the test set.
"""
import json
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import phase1_candidate as p1
import sequential_core as core
import session_06_spatial as s6

ROOT = Path(r"E:\Compitation\Objectron_Project")


def main():
    assert not torch.cuda.is_available(), "Audit must run on CPU only."
    manifest = json.loads((ROOT / "dataset_manifest" / "expanded_manifest.json").read_text())
    train_entries = [v for v in manifest["videos"] if v["split"] == "train"]
    val_entries = [v for v in manifest["videos"] if v["split"] == "val"]

    frames_dir = ROOT / "processed_data" / "frames"
    anno_dir = ROOT / "processed_data" / "annotations"

    # 1. Audit all 49 excluded training videos
    train_records = json.loads((s6.CACHE_DIR / "train_records.json").read_text())
    cached_vid_ids = set(r["video_id"] for r in train_records)

    excluded = []
    for entry in train_entries:
        vid_id, cat, sp = entry["id"], entry["category"], entry["split"]
        if vid_id in cached_vid_ids:
            continue
        safe = vid_id.replace("/", "_")
        fd = frames_dir / sp / cat / safe
        ap = anno_dir / sp / cat / f"{safe}.json"
        if not ap.exists():
            reason = "MISSING_ANNOTATION_JSON"
        elif not fd.exists():
            reason = "MISSING_FRAMES_DIR"
        else:
            jpgs = sorted(fd.glob("*.jpg"))
            if not jpgs:
                reason = "NO_JPG_FRAMES"
            else:
                ad = json.loads(ap.read_text())
                n_obj = 0
                max_inframe = 0
                for jp in jpgs:
                    fi = jp.stem.split("_")[-1].lstrip("0") or "0"
                    ae = ad["frames"].get(fi)
                    if ae and ae.get("objects") and ae.get("projection_matrix") and len(ae["objects"][0].get("keypoints_2d", [])) >= 9:
                        n_obj += 1
                        kp = np.array(ae["objects"][0]["keypoints_2d"][1:9], dtype=float)
                        inf = int(np.sum((kp[:, 0] >= 0.0) & (kp[:, 0] <= 1.0) & (kp[:, 1] >= 0.0) & (kp[:, 1] <= 1.0)))
                        max_inframe = max(max_inframe, inf)
                if n_obj == 0:
                    reason = "NO_VALID_ANNOTATED_FRAMES"
                else:
                    reason = f"ALL_FRAMES_LT2_INFAME_CORNERS(max={max_inframe},n_obj={n_obj})"
        excluded.append({"id": vid_id, "category": cat, "reason": reason})

    # 2. Verify all 2,458 cached training videos & balanced sampler
    vid_cat = {r["video_id"]: r["category"] for r in train_records}
    ds = s6.CachedFeatureDataset("train")
    sampler = s6.make_balanced_sampler(ds)
    sampled_indices = list(sampler)
    sampled_cats = Counter(ds.records[i]["category"] for i in sampled_indices)
    sampled_vids = set(ds.records[i]["video_id"] for i in sampled_indices)
    sampled_vids_by_cat = Counter(vid_cat[v] for v in sampled_vids)

    # 3 & 5. Full ROC + PR sweep on cached val features
    s5_model, _ = core.load_model_strict_from_checkpoint(s6.CKPT_S5, "cpu")
    s5_model.eval()
    s6_ckpt = torch.load(s6.CKPT_S6_DIR / "best_checkpoint.pt", map_location="cpu", weights_only=False)
    s6_model = s6.SpatialBoxCornerNet(s5_model)
    s6_model.spatial_head.load_state_dict(s6_ckpt["spatial_head_state"], strict=True)
    s6_model.eval()

    val_ds = s6.CachedFeatureDataset("val")
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False)
    all_vis_prob, all_kp_s6, all_gt_kp, all_gt_inframe = [], [], [], []
    with torch.no_grad():
        for feat, gt_kp, gt_inf, _ in val_loader:
            coords, vis_logits, _, _, _ = s6_model.forward_from_features(feat)
            all_vis_prob.append(torch.sigmoid(vis_logits).numpy())
            all_kp_s6.append(coords.numpy())
            all_gt_kp.append(gt_kp.numpy())
            all_gt_inframe.append(gt_inf.numpy())

    vis_prob = np.concatenate(all_vis_prob, axis=0)      # [2425, 8]
    kp_s6 = np.concatenate(all_kp_s6, axis=0)            # [2425, 8, 2]
    gt_kp = np.concatenate(all_gt_kp, axis=0)            # [2425, 8, 2]
    gt_inf = np.concatenate(all_gt_inframe, axis=0)      # [2425, 8]

    # Frame-level ground truth truncation (matching run_phase1_validation / session_06_spatial)
    gt_frame_trunc = np.any((gt_kp < 0.01) | (gt_kp > 0.99), axis=(1, 2))
    # Also compute blur_var per val frame for exact pipeline match
    blur_vars = np.array([
        float(cv2.Laplacian(cv2.cvtColor(cv2.imread(r["jpg_path"]), cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
        for r in val_ds.records
    ])

    roc_sweep = []
    for thr in [0.30, 0.50, 0.65, 0.70, 0.75, 0.80, 0.85, 0.88, 0.90, 0.92, 0.94, 0.96, 0.98]:
        pred_t = np.any(vis_prob < thr, axis=1) | np.any((kp_s6 < 0.01) | (kp_s6 > 0.99), axis=(1, 2))
        tp = int(np.sum(gt_frame_trunc & (pred_t | (blur_vars < 100.0))))
        fn = int(np.sum(gt_frame_trunc & ~(pred_t | (blur_vars < 100.0))))
        fp = int(np.sum((~gt_frame_trunc) & pred_t))
        tn = int(np.sum((~gt_frame_trunc) & ~pred_t))
        rec = tp / max(1, tp + fn) * 100.0
        fa = fp / max(1, fp + tn) * 100.0
        prec = tp / max(1, tp + fp) * 100.0
        roc_sweep.append({
            "thr": thr,
            "frame_trunc_recall_pct": round(rec, 2),
            "frame_false_rej_pct": round(fa, 2),
            "frame_precision_pct": round(prec, 2),
        })

    # 6. Inspect MobileNetV3-Large feature blocks for partial unfreezing
    block_info = []
    for idx, blk in enumerate(s5_model.features):
        n_p = sum(p.numel() for p in blk.parameters())
        block_info.append({"idx": idx, "type": blk.__class__.__name__, "params": n_p})

    # 9. Full end-to-end CPU inference latency on 50 val videos (disk read -> resize/norm -> forward -> blur -> trunc -> Method A + Method B)
    ndc_swap = core.detect_ndc_swap(val_entries[:50], frames_dir, anno_dir)
    e2e_s5_vid_ms, e2e_s6_vid_ms = [], []
    e2e_s5_frm_ms, e2e_s6_frm_ms = [], []
    with torch.no_grad():
        for entry in val_entries[:50]:
            vid_id, cat, split = entry["id"], entry["category"], entry["split"]
            safe = vid_id.replace("/", "_")
            fd, ap = frames_dir / split / cat / safe, anno_dir / split / cat / f"{safe}.json"
            ad = json.loads(ap.read_text())
            jpgs = sorted(fd.glob("*.jpg"))
            for mode in ["s5", "s6"]:
                tv0 = time.perf_counter()
                sharp = []
                n_f = 0
                for jp in jpgs:
                    tf0 = time.perf_counter()
                    img_bgr = cv2.imread(str(jp))
                    if img_bgr is None:
                        continue
                    fi = jp.stem.split("_")[-1].lstrip("0") or "0"
                    ae = ad["frames"].get(fi)
                    if not ae or not ae.get("objects") or not ae.get("projection_matrix"):
                        continue
                    n_f += 1
                    blur_var = float(cv2.Laplacian(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
                    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
                    t_in = TF.normalize(TF.to_tensor(Image.fromarray(rgb).resize((224, 224), Image.BILINEAR)), core.IMAGENET_MEAN, core.IMAGENET_STD).unsqueeze(0)
                    if mode == "s5":
                        kp_p, cf_p, _, _ = s5_model(t_in)
                        kp = kp_p[0].numpy().reshape(8, 2)
                        cf = cf_p[0].numpy()
                        pt = bool(np.any((kp < 0.015) | (kp > 0.985)))
                    else:
                        kp_p, vis_l, _, _, _ = s6_model(t_in)
                        kp = kp_p[0].numpy().reshape(8, 2)
                        cf = torch.sigmoid(vis_l[0]).numpy()
                        pt = bool(np.any(cf < 0.70) or np.any((kp < 0.01) | (kp > 0.99)))
                    dt_f = (time.perf_counter() - tf0) * 1000.0
                    (e2e_s5_frm_ms if mode == "s5" else e2e_s6_frm_ms).append(dt_f)
                    if blur_var >= 100.0 and not pt:
                        sharp.append((ae, kp, cf))
                if len(sharp) >= 2:
                    if mode == "s5":
                        pts3d = core.triangulate_8_corners([s[0] for s in sharp], [s[1] for s in sharp], [s[2] for s in sharp], ndc_swap)
                        core.fit_oriented_cuboid(pts3d)
                    else:
                        p1.fit_and_refine_cuboid_joint([s[0] for s in sharp], [s[1] for s in sharp], [s[2] for s in sharp], ndc_swap)
                    s0 = sharp[len(sharp) // 2]
                    p1.measure_method_b_principled(s0[0], s0[1], ndc_swap)
                dt_v = (time.perf_counter() - tv0) * 1000.0
                (e2e_s5_vid_ms if mode == "s5" else e2e_s6_vid_ms).append(dt_v)

    audit = {
        "excluded_count": len(excluded),
        "excluded_reason_counts": dict(Counter(e["reason"] for e in excluded)),
        "excluded_category_counts": dict(Counter(e["category"] for e in excluded)),
        "excluded_videos": excluded,
        "cached_train_videos": len(cached_vid_ids),
        "cached_train_frames": len(train_records),
        "sampler_epoch_frame_draws": dict(sampled_cats),
        "sampler_epoch_unique_videos_hit": len(sampled_vids),
        "sampler_epoch_unique_vids_by_cat": dict(sampled_vids_by_cat),
        "val_roc_sweep": roc_sweep,
        "mobilenet_features_blocks": block_info,
        "end_to_end_cpu_latency_ms": {
            "s5_per_frame_mean": round(float(np.mean(e2e_s5_frm_ms)), 2),
            "s6_per_frame_mean": round(float(np.mean(e2e_s6_frm_ms)), 2),
            "s5_per_video_mean": round(float(np.mean(e2e_s5_vid_ms)), 2),
            "s6_per_video_mean": round(float(np.mean(e2e_s6_vid_ms)), 2),
        },
    }
    (s6.REPORT_S6_DIR / "session6_audit.json").write_text(json.dumps(audit, indent=2))
    print("Excluded count:", len(excluded), audit["excluded_reason_counts"], audit["excluded_category_counts"])
    print("Sampler draws:", audit["sampler_epoch_frame_draws"], "unique hit:", audit["sampler_epoch_unique_videos_hit"])
    print("End-to-end latency ms:", audit["end_to_end_cpu_latency_ms"])
    print("ROC sweep:")
    for r in roc_sweep:
        print(" ", r)


if __name__ == "__main__":
    main()
