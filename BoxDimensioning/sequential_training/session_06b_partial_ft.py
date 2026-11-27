"""
session_06b_partial_ft.py
=========================
Controlled CPU-only Session 6b experiment:
  - Preserves checkpoints/session_05/best_checkpoint.pt and checkpoints/session_06/best_checkpoint.pt untouched.
  - Freezes features[0:14] from Session 5, caches [160, 7, 7] float16 intermediate features.
  - Fine-tunes features[14:] (initialized from Session 5, lr=1e-4) + SpatialDSNTHead (initialized from Session 6, lr=5e-4).
  - Preserves cat_head & prob_head via supervised + Session 5 distillation loss.
  - Evaluates 4-way paired validation (Session 5 vs Phase 1 vs Session 6 vs Session 6b) with end-to-end CPU latency.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import phase1_candidate as p1  # noqa: E402
import sequential_core as core  # noqa: E402
import session_06_spatial as s6  # noqa: E402

ROOT = Path(r"E:\Compitation\Objectron_Project")
CKPT_S5 = ROOT / "checkpoints" / "session_05" / "best_checkpoint.pt"
CKPT_S6 = ROOT / "checkpoints" / "session_06" / "best_checkpoint.pt"
CKPT_S6B_DIR = ROOT / "checkpoints" / "session_06b"
CACHE_S6B_DIR = ROOT / "feature_cache" / "session_06b"
REPORT_S6B_DIR = ROOT / "reports" / "session_06b"


def assert_cpu_only() -> None:
    if torch.cuda.is_available():
        raise RuntimeError("CPU-only experiment required: torch.cuda.is_available() must be False.")


# ---------------------------------------------------------------------------
# 1. Pre-Training Session 6 Visibility Threshold Sweep (0.88 - 0.96)
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_s6_threshold_sweep() -> Dict[str, Any]:
    assert_cpu_only()
    REPORT_S6B_DIR.mkdir(parents=True, exist_ok=True)
    s5_model, _ = core.load_model_strict_from_checkpoint(CKPT_S5, "cpu")
    s5_model.eval()
    s6_ckpt = torch.load(CKPT_S6, map_location="cpu", weights_only=False)
    s6_model = s6.SpatialBoxCornerNet(s5_model)
    s6_model.spatial_head.load_state_dict(s6_ckpt["spatial_head_state"], strict=True)
    s6_model.eval()

    manifest = json.loads((ROOT / "dataset_manifest" / "expanded_manifest.json").read_text())
    val_entries = [v for v in manifest["videos"] if v["split"] == "val"]
    frames_dir, anno_dir = ROOT / "processed_data" / "frames", ROOT / "processed_data" / "annotations"
    ndc_swap = core.detect_ndc_swap(val_entries, frames_dir, anno_dir)

    cached_videos = []
    for entry in val_entries:
        vid_id, cat, split = entry["id"], entry["category"], entry["split"]
        safe = vid_id.replace("/", "_")
        fd, ap = frames_dir / split / cat / safe, anno_dir / split / cat / f"{safe}.json"
        if not ap.exists():
            continue
        ad = json.loads(ap.read_text())
        frames_data = []
        for jp in sorted(fd.glob("*.jpg")):
            img_bgr = cv2.imread(str(jp))
            if img_bgr is None:
                continue
            fi = jp.stem.split("_")[-1].lstrip("0") or "0"
            ae = ad["frames"].get(fi)
            if not ae or not ae.get("objects") or not ae.get("projection_matrix"):
                continue
            gt_kp2d = np.array(ae["objects"][0]["keypoints_2d"][1:9], dtype=float)
            gt_trunc = bool(np.any((gt_kp2d < 0.01) | (gt_kp2d > 0.99)))
            blur_var = float(cv2.Laplacian(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
            rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            t_in = TF.normalize(TF.to_tensor(Image.fromarray(rgb).resize((224, 224), Image.BILINEAR)), core.IMAGENET_MEAN, core.IMAGENET_STD).unsqueeze(0)
            kp_s6, vis_l, _, _, _ = s6_model(t_in)
            T_mat = np.array(ae["T_cam"], dtype=float).reshape(4, 4)
            frames_data.append({
                "ae": ae,
                "gt_trunc": gt_trunc,
                "blur_var": blur_var,
                "cam_pos": T_mat[:3, 3],
                "kp": kp_s6[0].numpy().reshape(8, 2),
                "vis": torch.sigmoid(vis_l[0]).numpy(),
            })
        if len(frames_data) >= 2:
            cached_videos.append({"video_id": vid_id, "category": cat, "frames": frames_data})

    rows = []
    for thr in [0.88, 0.90, 0.92, 0.94, 0.96]:
        tr_f_tot = tr_f_rej = vis_f_tot = vis_f_fa = 0
        tr_v_tot = tr_v_rej = vis_v_tot = vis_v_fa = 0
        ious = []
        for vid in cached_videos:
            sharp = []
            vid_gt_t = False
            vid_all_t = True
            for r in vid["frames"]:
                if r["gt_trunc"]:
                    vid_gt_t = True
                pt = bool(np.any(r["vis"] < thr) or np.any((r["kp"] < 0.01) | (r["kp"] > 0.99)))
                if not pt:
                    vid_all_t = False
                if r["gt_trunc"]:
                    tr_f_tot += 1
                    if pt or r["blur_var"] < 100.0:
                        tr_f_rej += 1
                else:
                    vis_f_tot += 1
                    if pt:
                        vis_f_fa += 1
                if r["blur_var"] >= 100.0 and not pt:
                    sharp.append(r)

            if vid_gt_t:
                tr_v_tot += 1
                if len(sharp) < 2 or vid_all_t:
                    tr_v_rej += 1
            else:
                vis_v_tot += 1
                if len(sharp) < 2:
                    vis_v_fa += 1

            if len(sharp) < 2:
                continue
            best_base = max(float(np.linalg.norm(sharp[i]["cam_pos"] - sharp[j]["cam_pos"])) for i in range(len(sharp)) for j in range(i + 1, len(sharp)))
            if best_base < 0.05:
                continue
            _, fa, _ = p1.fit_and_refine_cuboid_joint([s["ae"] for s in sharp], [s["kp"] for s in sharp], [s["vis"] for s in sharp], ndc_swap)
            obj0 = sharp[len(sharp) // 2]["ae"]["objects"][0]
            gt_rot = np.array(obj0["rotation_3d"], dtype=float).reshape(3, 3)
            gt_tr = np.array(obj0["translation_3d"], dtype=float)
            gt_c3d = (gt_rot @ (core.UNIT_8 * np.array(obj0["scale_3d"], dtype=float)).T).T + gt_tr
            ious.append(core.approx_3d_iou(fa, gt_c3d))

        acc = len(ious)
        iou_acc = float(np.mean(ious)) if ious else 0.0
        rows.append({
            "vis_thr": thr,
            "frame_trunc_recall_pct": round(tr_f_rej / max(1, tr_f_tot) * 100.0, 1),
            "frame_false_rej_pct": round(vis_f_fa / max(1, vis_f_tot) * 100.0, 1),
            "video_trunc_recall_pct": round(tr_v_rej / max(1, tr_v_tot) * 100.0, 1),
            "video_false_rej_pct": round(vis_v_fa / max(1, vis_v_tot) * 100.0, 1),
            "accepted_videos": acc,
            "coverage_pct": round(acc / len(cached_videos) * 100.0, 1),
            "iou_accepted": round(iou_acc, 3),
            "iou_rej_inclusive": round(iou_acc * acc / len(cached_videos), 3),
        })

    (REPORT_S6B_DIR / "s6_threshold_sweep.json").write_text(json.dumps(rows, indent=2))
    print("Session 6 Threshold Sweep (0.88 - 0.96):")
    for row in rows:
        print(" ", row)
    return {"rows": rows}


# ---------------------------------------------------------------------------
# 2. Intermediate [160, 7, 7] Feature Caching (features[:14] frozen)
# ---------------------------------------------------------------------------

@torch.no_grad()
def cache_mid_features(split: str, s5_model: core.BoxCornerNet, batch_size: int = 32) -> Dict[str, Any]:
    CACHE_S6B_DIR.mkdir(parents=True, exist_ok=True)
    records, vid_counts = s6.collect_split_frames(split, max_videos=None)
    n_frames = len(records)
    feat_path = CACHE_S6B_DIR / f"{split}_mid160_fp16.dat"
    meta_path = CACHE_S6B_DIR / f"{split}_meta.json"

    mm = np.memmap(feat_path, dtype=np.float16, mode="w+", shape=(n_frames, 160, 7, 7))
    stem = nn.Sequential(*list(s5_model.features[:14])).eval()
    t0 = time.perf_counter()
    rss_peak = s6.get_rss_mb()

    for start in range(0, n_frames, batch_size):
        end = min(n_frames, start + batch_size)
        imgs = []
        for r in records[start:end]:
            img = Image.open(r["jpg_path"]).convert("RGB").resize((224, 224), Image.BILINEAR)
            imgs.append(TF.normalize(TF.to_tensor(img), core.IMAGENET_MEAN, core.IMAGENET_STD))
        f160 = stem(torch.stack(imgs, dim=0))
        mm[start:end] = f160.numpy().astype(np.float16)
        rss_peak = max(rss_peak, s6.get_rss_mb())
        if (start // batch_size) % 100 == 0 or end == n_frames:
            el = time.perf_counter() - t0
            print(f"  [mid160-{split}] {end}/{n_frames} ({el:.1f}s, {end/max(el,1e-6):.1f} fps, RSS={rss_peak:.0f} MB)", flush=True)

    mm.flush()
    del mm
    total_s = time.perf_counter() - t0
    disk_mb = feat_path.stat().st_size / (1024.0 * 1024.0)
    summary = {
        "split": split,
        "videos": sum(vid_counts.values()),
        "video_counts": vid_counts,
        "frames": n_frames,
        "cpu_time_s": round(total_s, 2),
        "rss_peak_mb": round(rss_peak, 1),
        "disk_size_mb": round(disk_mb, 2),
        "feature_file": str(feat_path),
    }
    meta_path.write_text(json.dumps(summary, indent=2))
    (CACHE_S6B_DIR / f"{split}_records.json").write_text(json.dumps(records))
    return summary


class MidFeatureDataset(Dataset):
    def __init__(self, split: str):
        meta = json.loads((CACHE_S6B_DIR / f"{split}_meta.json").read_text())
        self.records = json.loads((CACHE_S6B_DIR / f"{split}_records.json").read_text())
        self.n_frames = meta["frames"]
        self.feat_path = Path(meta["feature_file"])
        self.mm = None
        self.cat_ids = np.array([r["cat_id"] for r in self.records], dtype=np.int64)
        self.corners = np.array([r["corners_unclipped"] for r in self.records], dtype=np.float32)
        self.in_frame = np.array([r["in_frame"] for r in self.records], dtype=np.float32)

    def _ensure_open(self):
        if self.mm is None:
            self.mm = np.memmap(self.feat_path, dtype=np.float16, mode="r", shape=(self.n_frames, 160, 7, 7))

    def __len__(self) -> int:
        return self.n_frames

    def __getitem__(self, idx: int):
        self._ensure_open()
        return (
            torch.from_numpy(np.array(self.mm[idx], dtype=np.float32)),
            torch.from_numpy(self.corners[idx]),
            torch.from_numpy(self.in_frame[idx]),
            int(self.cat_ids[idx]),
        )


# ---------------------------------------------------------------------------
# 3. Session 6b Partial Fine-Tuning Model & Training
# ---------------------------------------------------------------------------

class Session6bPartialFTNet(nn.Module):
    """
    - features_stem (features[0:14]): from Session 5, FROZEN
    - features_tail (features[14:17]): from Session 5, FINE-TUNED (lr=1e-4)
    - spatial_head: from Session 6, FINE-TUNED (lr=5e-4)
    - cat_head, prob_head: from Session 5, preserved with supervised + distillation loss
    """

    def __init__(self, s5_model: core.BoxCornerNet, s6_ckpt: Dict[str, Any]):
        super().__init__()
        self.features_stem = nn.Sequential(*list(copy.deepcopy(s5_model.features[:14])))
        for p in self.features_stem.parameters():
            p.requires_grad = False

        self.features_tail = nn.Sequential(*list(copy.deepcopy(s5_model.features[14:])))
        self.avgpool = copy.deepcopy(s5_model.avgpool)
        self.cat_head = copy.deepcopy(s5_model.cat_head)
        self.prob_head = copy.deepcopy(s5_model.prob_head)

        self.spatial_head = s6.SpatialDSNTHead(in_channels=960, num_kpts=8, hm_size=14)
        self.spatial_head.load_state_dict(s6_ckpt["spatial_head_state"], strict=True)

    def forward_from_mid(self, f160: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        f960 = self.features_tail(f160)
        coords, vis_logits, probs = self.spatial_head(f960)
        f_glb = self.avgpool(f960).flatten(1)
        cat_logits = self.cat_head(f_glb)
        box_prob = self.prob_head(f_glb)
        return coords, vis_logits, probs, cat_logits, box_prob

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            f160 = self.features_stem(x)
        return self.forward_from_mid(f160)


def train_session6b(epochs: int = 10, batch_size: int = 64) -> Dict[str, Any]:
    assert_cpu_only()
    CKPT_S6B_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_S6B_DIR.mkdir(parents=True, exist_ok=True)

    s5_model, _ = core.load_model_strict_from_checkpoint(CKPT_S5, "cpu")
    s5_model.eval()
    for p in s5_model.parameters():
        p.requires_grad = False
    s5_tail_ref = nn.Sequential(*list(s5_model.features[14:])).eval()

    s6_ckpt = torch.load(CKPT_S6, map_location="cpu", weights_only=False)
    model = Session6bPartialFTNet(s5_model, s6_ckpt)

    frozen_params = sum(p.numel() for p in model.features_stem.parameters())
    tail_params = sum(p.numel() for p in model.features_tail.parameters())
    head_params = sum(p.numel() for p in model.spatial_head.parameters())
    aux_params = sum(p.numel() for p in model.cat_head.parameters()) + sum(p.numel() for p in model.prob_head.parameters())
    print(f"Frozen features[0:14] params: {frozen_params:,}")
    print(f"Trainable features[14:] (S5 init, lr=1e-4): {tail_params:,}")
    print(f"Trainable SpatialDSNTHead (S6 init, lr=5e-4): {head_params:,}")
    print(f"Preserved cat_head+prob_head (S5 init, lr=1e-4): {aux_params:,}")

    train_ds = MidFeatureDataset("train")
    val_ds = MidFeatureDataset("val")
    sampler = s6.make_balanced_sampler(train_ds)
    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    opt = torch.optim.AdamW([
        {"params": list(model.features_tail.parameters()) + list(model.cat_head.parameters()) + list(model.prob_head.parameters()), "lr": 1e-4},
        {"params": model.spatial_head.parameters(), "lr": 5e-4},
    ], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    best_val_err = 1e9
    best_path = CKPT_S6B_DIR / "best_checkpoint.pt"
    history = []
    seen_vids_cumulative = set()
    t_start = time.perf_counter()

    for ep in range(1, epochs + 1):
        t_ep = time.perf_counter()
        model.train()
        model.features_stem.eval()
        tr_loss = 0.0
        n_tr = 0
        cat_draws = Counter()

        # Track epoch unique videos from sampler order
        ep_indices = list(sampler)
        for idx in ep_indices:
            seen_vids_cumulative.add(train_ds.records[idx]["video_id"])
            cat_draws[train_ds.records[idx]["category"]] += 1

        # Iterate using a deterministic-index DataLoader over ep_indices for exact accounting
        ep_loader = DataLoader(torch.utils.data.Subset(train_ds, ep_indices), batch_size=batch_size, shuffle=False, num_workers=0)
        for f160, gt_kp, gt_vis, gt_cat in ep_loader:
            opt.zero_grad()
            coords, vis_logits, probs, cat_logits, box_prob = model.forward_from_mid(f160)
            loss_sp, _ = s6.spatial_dsnt_loss(coords, vis_logits, probs, gt_kp, gt_vis)
            # Preserve cat_head & prob_head via supervised CE/BCE + Session 5 logit distillation
            with torch.no_grad():
                f960_ref = s5_tail_ref(f160)
                f_glb_ref = s5_model.avgpool(f960_ref).flatten(1)
                cat_ref = s5_model.cat_head(f_glb_ref)
                prob_ref = s5_model.prob_head(f_glb_ref)
            l_cat = F.cross_entropy(cat_logits, gt_cat) + 0.5 * F.kl_div(
                F.log_softmax(cat_logits, dim=-1), F.softmax(cat_ref, dim=-1), reduction="batchmean"
            )
            l_pb = F.binary_cross_entropy(box_prob.clamp(1e-6, 1 - 1e-6), torch.ones_like(box_prob)) + 0.5 * F.mse_loss(box_prob, prob_ref)
            loss = loss_sp + 0.4 * l_cat + 0.2 * l_pb
            loss.backward()
            opt.step()
            tr_loss += float(loss.item()) * f160.size(0)
            n_tr += f160.size(0)
        sched.step()

        model.eval()
        val_errs = []
        vis_tp = vis_fp = vis_fn = vis_tn = 0
        cat_ok = cat_tot = 0
        with torch.no_grad():
            for f160, gt_kp, gt_vis, gt_cat in val_loader:
                coords, vis_logits, _, cat_logits, _ = model.forward_from_mid(f160)
                err = torch.linalg.norm(coords - gt_kp, dim=-1)
                mask = gt_vis > 0.5
                if mask.any():
                    val_errs.append(err[mask].numpy())
                pv = torch.sigmoid(vis_logits) >= 0.5
                gv = gt_vis > 0.5
                vis_tp += int((pv & gv).sum().item())
                vis_fp += int((pv & ~gv).sum().item())
                vis_fn += int((~pv & gv).sum().item())
                vis_tn += int((~pv & ~gv).sum().item())
                cat_ok += int((cat_logits.argmax(dim=-1) == gt_cat).sum().item())
                cat_tot += int(gt_cat.size(0))

        mean_err = float(np.mean(np.concatenate(val_errs)))
        out_rec = vis_tn / max(1, vis_tn + vis_fp) * 100.0
        fa_rej = vis_fn / max(1, vis_tp + vis_fn) * 100.0
        cat_acc = cat_ok / max(1, cat_tot) * 100.0
        ep_s = time.perf_counter() - t_ep
        row = {
            "epoch": ep,
            "train_loss": round(tr_loss / max(1, n_tr), 4),
            "val_inframe_err": round(mean_err, 5),
            "val_outframe_recall_pct": round(out_rec, 2),
            "val_inframe_false_rej_pct": round(fa_rej, 2),
            "val_cat_acc_pct": round(cat_acc, 2),
            "cat_draws": dict(cat_draws),
            "cum_unique_videos": len(seen_vids_cumulative),
            "ep_cpu_s": round(ep_s, 1),
        }
        history.append(row)
        print(f"Epoch {ep:02d}/{epochs} | loss={row['train_loss']:.4f} | val_err={mean_err:.5f} | out_rec={out_rec:.1f}% fa={fa_rej:.1f}% | cat={cat_acc:.1f}% | uniq_v={len(seen_vids_cumulative)} | {ep_s:.1f}s", flush=True)

        if mean_err < best_val_err:
            best_val_err = mean_err
            torch.save({
                "session_id": "6b",
                "epoch": ep,
                "features_tail_state": model.features_tail.state_dict(),
                "spatial_head_state": model.spatial_head.state_dict(),
                "cat_head_state": model.cat_head.state_dict(),
                "prob_head_state": model.prob_head.state_dict(),
                "best_val_inframe_err": best_val_err,
                "transferred_from_s5": str(CKPT_S5),
                "transferred_from_s6": str(CKPT_S6),
                "history": history,
            }, best_path)

    total_train_s = time.perf_counter() - t_start
    summary = {
        "cpu_train_time_s": round(total_train_s, 2),
        "best_val_inframe_err": round(best_val_err, 5),
        "frozen_params": frozen_params,
        "trainable_tail_params": tail_params,
        "trainable_head_params": head_params,
        "trainable_aux_params": aux_params,
        "cum_unique_videos_covered": len(seen_vids_cumulative),
        "rss_peak_mb": round(s6.get_rss_mb(), 1),
        "history": history,
    }
    (REPORT_S6B_DIR / "train_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


# ---------------------------------------------------------------------------
# 4. 4-Way Paired Validation Evaluation (S5 vs Phase 1 vs S6 vs S6b)
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_four_way() -> Dict[str, Any]:
    assert_cpu_only()
    REPORT_S6B_DIR.mkdir(parents=True, exist_ok=True)
    t_eval_start = time.perf_counter()

    s5_model, _ = core.load_model_strict_from_checkpoint(CKPT_S5, "cpu")
    s5_model.eval()
    s6_ckpt = torch.load(CKPT_S6, map_location="cpu", weights_only=False)
    s6_model = s6.SpatialBoxCornerNet(s5_model)
    s6_model.spatial_head.load_state_dict(s6_ckpt["spatial_head_state"], strict=True)
    s6_model.eval()

    s6b_ckpt = torch.load(CKPT_S6B_DIR / "best_checkpoint.pt", map_location="cpu", weights_only=False)
    s6b_model = Session6bPartialFTNet(s5_model, s6_ckpt)
    s6b_model.features_tail.load_state_dict(s6b_ckpt["features_tail_state"], strict=True)
    s6b_model.spatial_head.load_state_dict(s6b_ckpt["spatial_head_state"], strict=True)
    s6b_model.cat_head.load_state_dict(s6b_ckpt["cat_head_state"], strict=True)
    s6b_model.prob_head.load_state_dict(s6b_ckpt["prob_head_state"], strict=True)
    s6b_model.eval()

    manifest = json.loads((ROOT / "dataset_manifest" / "expanded_manifest.json").read_text())
    val_entries = [v for v in manifest["videos"] if v["split"] == "val"]
    frames_dir, anno_dir = ROOT / "processed_data" / "frames", ROOT / "processed_data" / "annotations"
    ndc_swap = core.detect_ndc_swap(val_entries, frames_dir, anno_dir)

    cached_videos = []
    e2e_frame_ms = {"s5": [], "s6": [], "s6b": []}

    for entry in val_entries:
        vid_id, cat, split = entry["id"], entry["category"], entry["split"]
        safe = vid_id.replace("/", "_")
        fd, ap = frames_dir / split / cat / safe, anno_dir / split / cat / f"{safe}.json"
        if not ap.exists():
            continue
        ad = json.loads(ap.read_text())
        frames_data = []
        for jp in sorted(fd.glob("*.jpg")):
            t_io = time.perf_counter()
            img_bgr = cv2.imread(str(jp))
            if img_bgr is None:
                continue
            fi = jp.stem.split("_")[-1].lstrip("0") or "0"
            ae = ad["frames"].get(fi)
            if not ae or not ae.get("objects") or not ae.get("projection_matrix"):
                continue
            blur_var = float(cv2.Laplacian(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
            rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            t_in = TF.normalize(TF.to_tensor(Image.fromarray(rgb).resize((224, 224), Image.BILINEAR)), core.IMAGENET_MEAN, core.IMAGENET_STD).unsqueeze(0)
            pre_s = time.perf_counter() - t_io

            t0 = time.perf_counter()
            kp_s5, cf_s5, _, _ = s5_model(t_in)
            e2e_frame_ms["s5"].append((pre_s + (time.perf_counter() - t0)) * 1000.0)

            t1 = time.perf_counter()
            kp_s6, vis_s6, _, _, _ = s6_model(t_in)
            e2e_frame_ms["s6"].append((pre_s + (time.perf_counter() - t1)) * 1000.0)

            t2 = time.perf_counter()
            kp_s6b, vis_s6b, _, _, _ = s6b_model(t_in)
            e2e_frame_ms["s6b"].append((pre_s + (time.perf_counter() - t2)) * 1000.0)

            gt_kp2d = np.array(ae["objects"][0]["keypoints_2d"][1:9], dtype=float)
            gt_inframe = ((gt_kp2d[:, 0] >= 0.0) & (gt_kp2d[:, 0] <= 1.0) & (gt_kp2d[:, 1] >= 0.0) & (gt_kp2d[:, 1] <= 1.0))
            gt_trunc = bool(np.any((gt_kp2d < 0.01) | (gt_kp2d > 0.99)))
            T_mat = np.array(ae["T_cam"], dtype=float).reshape(4, 4)
            frames_data.append({
                "ae": ae,
                "gt_kp2d": gt_kp2d,
                "gt_inframe": gt_inframe,
                "gt_trunc": gt_trunc,
                "blur_var": blur_var,
                "cam_pos": T_mat[:3, 3],
                "kp_s5": kp_s5[0].numpy().reshape(8, 2),
                "cf_s5": cf_s5[0].numpy(),
                "kp_s6": kp_s6[0].numpy().reshape(8, 2),
                "vis_s6": torch.sigmoid(vis_s6[0]).numpy(),
                "kp_s6b": kp_s6b[0].numpy().reshape(8, 2),
                "vis_s6b": torch.sigmoid(vis_s6b[0]).numpy(),
            })
        if len(frames_data) >= 2:
            cached_videos.append({"video_id": vid_id, "category": cat, "frames": frames_data})

    # Tune Session 6b visibility threshold on val (<= 10% frame false rejection)
    best_s6b_thr = 0.70
    best_s6b_rec = -1.0
    for thr in [0.50, 0.70, 0.80, 0.85, 0.88, 0.90, 0.92, 0.94, 0.96]:
        tr_t = tr_r = v_t = v_f = 0
        for vid in cached_videos:
            for r in vid["frames"]:
                pt = bool(np.any(r["vis_s6b"] < thr) or np.any((r["kp_s6b"] < 0.01) | (r["kp_s6b"] > 0.99)))
                if r["gt_trunc"]:
                    tr_t += 1
                    if pt or r["blur_var"] < 100.0:
                        tr_r += 1
                else:
                    v_t += 1
                    if pt:
                        v_f += 1
        if (v_f / max(1, v_t) * 100.0) <= 10.0:
            rec = tr_r / max(1, tr_t) * 100.0
            if rec > best_s6b_rec:
                best_s6b_rec = rec
                best_s6b_thr = thr

    def _run(mode: str):
        per_vid = {}
        rej_reasons = Counter()
        tr_f_tot = tr_f_rej = vis_f_tot = vis_f_fa = 0
        tr_v_tot = tr_v_rej = vis_v_tot = vis_v_fa = 0
        corner_errs = [[] for _ in range(8)]
        geom_a_s = []

        for vid in cached_videos:
            sharp = []
            vid_gt_t = False
            vid_all_t = True
            n_blur = n_trunc = 0
            for r in vid["frames"]:
                if mode in ("s5_baseline", "phase1"):
                    kp, cf = r["kp_s5"], r["cf_s5"]
                elif mode == "session6":
                    kp, cf = r["kp_s6"], r["vis_s6"]
                else:
                    kp, cf = r["kp_s6b"], r["vis_s6b"]

                for ci in range(8):
                    if r["gt_inframe"][ci]:
                        corner_errs[ci].append(float(np.linalg.norm(kp[ci] - r["gt_kp2d"][ci])))

                if r["gt_trunc"]:
                    vid_gt_t = True
                if mode == "s5_baseline":
                    pt = bool(np.any((kp < 0.015) | (kp > 0.985)))
                elif mode == "phase1":
                    pt = p1.is_truncated_candidate(kp, cf, conf_thr=0.92, border_margin=0.015)
                elif mode == "session6":
                    pt = bool(np.any(cf < 0.70) or np.any((kp < 0.01) | (kp > 0.99)))
                else:
                    pt = bool(np.any(cf < best_s6b_thr) or np.any((kp < 0.01) | (kp > 0.99)))
                if not pt:
                    vid_all_t = False

                if r["gt_trunc"]:
                    tr_f_tot += 1
                    if pt or r["blur_var"] < 100.0:
                        tr_f_rej += 1
                else:
                    vis_f_tot += 1
                    if pt:
                        vis_f_fa += 1

                if r["blur_var"] < 100.0:
                    n_blur += 1
                    continue
                if pt:
                    n_trunc += 1
                    continue
                sharp.append((r, kp, cf))

            if vid_gt_t:
                tr_v_tot += 1
                if len(sharp) < 2 or vid_all_t:
                    tr_v_rej += 1
            else:
                vis_v_tot += 1
                if len(sharp) < 2:
                    vis_v_fa += 1

            if len(sharp) < 2:
                rej_reasons["TOO_FEW_FRAMES(blur)" if n_blur > n_trunc else "TOO_FEW_FRAMES(trunc)"] += 1
                continue
            best_base = max(float(np.linalg.norm(sharp[i][0]["cam_pos"] - sharp[j][0]["cam_pos"])) for i in range(len(sharp)) for j in range(i + 1, len(sharp)))
            if best_base < 0.05:
                rej_reasons["LOW_PARALLAX"] += 1
                continue

            t0 = time.perf_counter()
            if mode == "s5_baseline":
                pts3d = core.triangulate_8_corners([s[0]["ae"] for s in sharp], [s[1] for s in sharp], [s[2] for s in sharp], ndc_swap)
                da, fa, _ = core.fit_oriented_cuboid(pts3d)
            else:
                da, fa, _ = p1.fit_and_refine_cuboid_joint([s[0]["ae"] for s in sharp], [s[1] for s in sharp], [s[2] for s in sharp], ndc_swap)
            geom_a_s.append(time.perf_counter() - t0)

            s0, kp0, _ = sharp[len(sharp) // 2]
            db = p1.measure_method_b_principled(s0["ae"], kp0, ndc_swap)
            obj0 = s0["ae"]["objects"][0]
            gt_sc = np.sort(np.abs(np.array(obj0["scale_3d"], dtype=float)))[::-1] * 100.0
            gt_rot = np.array(obj0["rotation_3d"], dtype=float).reshape(3, 3)
            gt_tr = np.array(obj0["translation_3d"], dtype=float)
            gt_c3d = (gt_rot @ (core.UNIT_8 * np.array(obj0["scale_3d"], dtype=float)).T).T + gt_tr

            a_cm, b_cm = da * 100.0, db * 100.0
            vol_a, vol_b, vol_g = np.prod(a_cm) / 5000.0, np.prod(b_cm) / 5000.0, np.prod(gt_sc) / 5000.0
            per_vid[vid["video_id"]] = {
                "category": vid["category"],
                "mae_a": np.abs(a_cm - gt_sc),
                "mae_b": np.abs(b_cm - gt_sc),
                "iou_a": core.approx_3d_iou(fa, gt_c3d),
                "vol_err_a": abs(vol_a - vol_g) / max(vol_g, 1e-6),
                "vol_err_b": abs(vol_b - vol_g) / max(vol_g, 1e-6),
            }

        per_c = [round(float(np.mean(c)), 5) for c in corner_errs]

        def _agg(cat=None):
            sub = [k for k in per_vid if cat is None or per_vid[k]["category"] == cat]
            n_tot = len(cached_videos) if cat is None else sum(1 for v in cached_videos if v["category"] == cat)
            ma = np.mean([per_vid[k]["mae_a"] for k in sub], axis=0)
            mb = np.mean([per_vid[k]["mae_b"] for k in sub], axis=0)
            iou_acc = float(np.mean([per_vid[k]["iou_a"] for k in sub]))
            v15_acc = float(np.mean([per_vid[k]["vol_err_a"] <= 0.15 for k in sub]) * 100.0)
            return {
                "total": n_tot,
                "accepted": len(sub),
                "rejected": n_tot - len(sub),
                "mae_a_LWH_cm": np.round(ma, 2).tolist(),
                "mean_mae_a_cm": round(float(ma.mean()), 2),
                "iou_accepted": round(iou_acc, 3),
                "iou_rej_inclusive": round(iou_acc * len(sub) / n_tot, 3),
                "vol15_accepted_pct": round(v15_acc, 1),
                "vol15_rej_inclusive_pct": round(v15_acc * len(sub) / n_tot, 1),
                "mean_mae_b_cm": round(float(mb.mean()), 2),
            }

        return {
            "per_vid": per_vid,
            "rejection_reasons": dict(rej_reasons),
            "inframe_8corner_err": round(float(np.mean(per_c)), 5),
            "overall": _agg(),
            "cereal_box": _agg("cereal_box"),
            "book": _agg("book"),
            "trunc_gate": {
                "frame_trunc_recall_pct": round(tr_f_rej / max(1, tr_f_tot) * 100.0, 1),
                "frame_false_rej_pct": round(vis_f_fa / max(1, vis_f_tot) * 100.0, 1),
                "video_trunc_recall_pct": round(tr_v_rej / max(1, tr_v_tot) * 100.0, 1),
                "video_false_rej_pct": round(vis_v_fa / max(1, vis_v_tot) * 100.0, 1),
            },
            "mean_geom_a_s": round(float(np.mean(geom_a_s)), 4),
        }

    r5, rp1, r6, r6b = _run("s5_baseline"), _run("phase1"), _run("session6"), _run("session6b")
    paired_ids = sorted(set(r5["per_vid"]) & set(rp1["per_vid"]) & set(r6["per_vid"]) & set(r6b["per_vid"]))
    paired = {"paired_count": len(paired_ids)}
    for name, r in [("s5_baseline", r5), ("phase1", rp1), ("session6", r6), ("session6b", r6b)]:
        ma = np.mean([r["per_vid"][k]["mae_a"] for k in paired_ids], axis=0)
        paired[name] = {
            "mae_a_LWH_cm": np.round(ma, 2).tolist(),
            "mean_mae_a_cm": round(float(ma.mean()), 2),
            "iou": round(float(np.mean([r["per_vid"][k]["iou_a"] for k in paired_ids])), 3),
            "vol15_pct": round(float(np.mean([r["per_vid"][k]["vol_err_a"] <= 0.15 for k in paired_ids]) * 100.0), 1),
        }

    avg_frames = float(np.mean([len(v["frames"]) for v in cached_videos]))
    e2e_summary = {
        "s5_per_frame_ms": round(float(np.mean(e2e_frame_ms["s5"])), 2),
        "s6_per_frame_ms": round(float(np.mean(e2e_frame_ms["s6"])), 2),
        "s6b_per_frame_ms": round(float(np.mean(e2e_frame_ms["s6b"])), 2),
        "s5_per_video_est_ms": round(float(np.mean(e2e_frame_ms["s5"])) * avg_frames + r5["mean_geom_a_s"] * 1000.0, 2),
        "s6_per_video_est_ms": round(float(np.mean(e2e_frame_ms["s6"])) * avg_frames + r6["mean_geom_a_s"] * 1000.0, 2),
        "s6b_per_video_est_ms": round(float(np.mean(e2e_frame_ms["s6b"])) * avg_frames + r6b["mean_geom_a_s"] * 1000.0, 2),
    }

    out = {
        "best_s6b_vis_thr": best_s6b_thr,
        "cpu_eval_time_s": round(time.perf_counter() - t_eval_start, 2),
        "end_to_end_cpu_latency": e2e_summary,
        "s5_baseline": {k: v for k, v in r5.items() if k != "per_vid"},
        "phase1": {k: v for k, v in rp1.items() if k != "per_vid"},
        "session6": {k: v for k, v in r6.items() if k != "per_vid"},
        "session6b": {k: v for k, v in r6b.items() if k != "per_vid"},
        "paired_intersection": paired,
    }
    (REPORT_S6B_DIR / "four_way_validation_comparison.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["thr_sweep", "cache", "train", "eval"], required=True)
    parser.add_argument("--epochs", type=int, default=10)
    args = parser.parse_args()

    assert_cpu_only()
    if args.mode == "thr_sweep":
        run_s6_threshold_sweep()
    elif args.mode == "cache":
        s5_model, _ = core.load_model_strict_from_checkpoint(CKPT_S5, "cpu")
        tr = cache_mid_features("train", s5_model)
        va = cache_mid_features("val", s5_model)
        (REPORT_S6B_DIR / "cache_summary.json").write_text(json.dumps({
            "train": tr,
            "val": va,
            "total_extract_cpu_s": round(tr["cpu_time_s"] + va["cpu_time_s"], 2),
            "total_disk_mb": round(tr["disk_size_mb"] + va["disk_size_mb"], 2),
        }, indent=2))
    elif args.mode == "train":
        train_session6b(epochs=args.epochs)
    elif args.mode == "eval":
        evaluate_four_way()


if __name__ == "__main__":
    main()
