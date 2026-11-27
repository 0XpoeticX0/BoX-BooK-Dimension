"""
session_06_spatial.py
=====================
Experimental Session 6 (Local CPU-Only Architecture Upgrade):
  - Preserves checkpoints/session_05/best_checkpoint.pt, sequential_core.py, and phase1_candidate.py untouched.
  - Loads the exact Session 5 MobileNetV3-Large backbone (frozen) and reference heads.
  - Adds a spatial 7x7 -> 14x14 heatmap decoder + DSNT sub-pixel coordinate branch
    + explicit per-corner in-frame visibility logits branch.
  - Caches [960, 7, 7] float16 spatial features via memory-mapped arrays in feature_cache/session_06/.
  - Trains on all 2,507 unique training videos (1,088 cereal_box + 1,419 book) with balanced sampling.
  - Evaluates Session 5 vs Phase 1 vs Session 6 on the 400 validation videos (never touches test set).
"""
from __future__ import annotations

import argparse
import json
import os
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

ROOT = Path(r"E:\Compitation\Objectron_Project")
CKPT_S5 = ROOT / "checkpoints" / "session_05" / "best_checkpoint.pt"
CACHE_DIR = ROOT / "feature_cache" / "session_06"
CKPT_S6_DIR = ROOT / "checkpoints" / "session_06"
REPORT_S6_DIR = ROOT / "reports" / "session_06"


def get_rss_mb() -> float:
    """Return current process RSS memory in MB without external dependencies if psutil is absent."""
    try:
        import psutil
        return psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0)
    except Exception:
        return 0.0


def assert_cpu_only() -> None:
    if torch.cuda.is_available():
        raise RuntimeError("CPU-only experiment required: torch.cuda.is_available() must be False or unused.")


# ---------------------------------------------------------------------------
# Experimental Spatial DSNT + Visibility Architecture
# ---------------------------------------------------------------------------

class SpatialDSNTHead(nn.Module):
    """
    Newly initialized spatial corner localization + visibility head.
    Input: spatial feature map [B, 960, 7, 7] from frozen Session 5 MobileNetV3-Large backbone.
    Outputs:
      - coords:     [B, 8, 2] DSNT sub-pixel normalized coordinates in [0, 1]
      - vis_logits: [B, 8]    per-corner in-frame visibility logits
      - heatmaps:   [B, 8, 14, 14] spatial probability distributions
    """

    def __init__(self, in_channels: int = 960, num_kpts: int = 8, hm_size: int = 14):
        super().__init__()
        self.num_kpts = num_kpts
        self.hm_size = hm_size

        self.decoder = nn.Sequential(
            nn.Conv2d(in_channels, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.Hardswish(),
            nn.Upsample(size=(hm_size, hm_size), mode="bilinear", align_corners=False),
            nn.Conv2d(128, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.Hardswish(),
            nn.Conv2d(64, num_kpts, kernel_size=1, bias=True),
        )
        # Per-corner visibility head: spatial attention pooling over [B, 64, 14, 14] + global context
        self.vis_feat = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=1, bias=False),
            nn.BatchNorm2d(64),
            nn.Hardswish(),
        )
        self.vis_mlp = nn.Sequential(
            nn.Linear(64 * 2, 64),
            nn.Hardswish(),
            nn.Dropout(0.15),
            nn.Linear(64, 1),
        )

        # Fixed normalized DSNT coordinate grids in [0, 1]
        lin = (torch.arange(hm_size, dtype=torch.float32) + 0.5) / float(hm_size)
        grid_y, grid_x = torch.meshgrid(lin, lin, indexing="ij")
        self.register_buffer("grid_x", grid_x.reshape(1, 1, hm_size, hm_size).contiguous().clone())
        self.register_buffer("grid_y", grid_y.reshape(1, 1, hm_size, hm_size).contiguous().clone())

    def forward(self, f_map: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits_hm = self.decoder(f_map)  # [B, 8, H, W]
        B, K, H, W = logits_hm.shape
        probs = F.softmax(logits_hm.reshape(B, K, H * W), dim=-1).reshape(B, K, H, W)

        coord_x = (probs * self.grid_x).sum(dim=(-2, -1))  # [B, 8]
        coord_y = (probs * self.grid_y).sum(dim=(-2, -1))  # [B, 8]
        coords = torch.stack([coord_x, coord_y], dim=-1)    # [B, 8, 2]

        # Attention-pooled corner features + global pooled context for visibility logits
        vf = self.vis_feat(f_map)  # [B, 64, 7, 7]
        vf_up = F.interpolate(vf, size=(H, W), mode="bilinear", align_corners=False)  # [B, 64, 14, 14]
        attn = torch.einsum("bkhw,bchw->bkc", probs, vf_up)  # [B, 8, 64]
        glb = vf.mean(dim=(-2, -1)).unsqueeze(1).expand(-1, K, -1)  # [B, 8, 64]
        vis_logits = self.vis_mlp(torch.cat([attn, glb], dim=-1)).squeeze(-1)  # [B, 8]
        return coords, vis_logits, probs


class SpatialBoxCornerNet(nn.Module):
    """
    Controlled Session 6 wrapper:
      - Transfers features, avgpool, head, conf_head, cat_head, prob_head from Session 5 (strict).
      - Adds newly initialized SpatialDSNTHead (`spatial_head`).
    """

    def __init__(self, s5_model: core.BoxCornerNet):
        super().__init__()
        self.features = s5_model.features
        self.avgpool = s5_model.avgpool
        # Reference Session 5 heads (frozen)
        self.s5_head = s5_model.head
        self.s5_conf_head = s5_model.conf_head
        self.cat_head = s5_model.cat_head
        self.prob_head = s5_model.prob_head
        # Newly initialized experimental spatial branch
        self.spatial_head = SpatialDSNTHead(in_channels=960, num_kpts=8, hm_size=14)

    def forward_from_features(self, f_map: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        coords, vis_logits, probs = self.spatial_head(f_map)
        with torch.no_grad():
            f_glb = self.avgpool(f_map).flatten(1)
            s5_kp = self.s5_head(f_glb).sigmoid().reshape(-1, 8, 2)
            s5_cf = self.s5_conf_head(f_glb)
        return coords, vis_logits, probs, s5_kp, s5_cf

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            f_map = self.features(x)
        return self.forward_from_features(f_map)


# ---------------------------------------------------------------------------
# Dataset Enumeration & Feature Extraction / Caching
# ---------------------------------------------------------------------------

def collect_split_frames(split: str, max_videos: Optional[int] = None) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """
    Collect all valid annotated frames for `split` ('train' or 'val') using existing JPEGs & JSONs.
    IMPORTANT: Preserves ALL 2,507 unique training videos (1,088 cereal_box + 1,419 book).
    """
    manifest = json.loads((ROOT / "dataset_manifest" / "expanded_manifest.json").read_text())
    entries = [v for v in manifest["videos"] if v["split"] == split]
    if max_videos is not None:
        entries = entries[:max_videos]

    frames_dir = ROOT / "processed_data" / "frames"
    anno_dir = ROOT / "processed_data" / "annotations"

    records: List[Dict[str, Any]] = []
    vid_counts = Counter()

    for entry in entries:
        vid_id, cat, sp = entry["id"], entry["category"], entry["split"]
        safe = vid_id.replace("/", "_")
        fd = frames_dir / sp / cat / safe
        ap = anno_dir / sp / cat / f"{safe}.json"
        if not ap.exists() or not fd.exists():
            continue
        ad = json.loads(ap.read_text())
        jpgs = sorted(fd.glob("*.jpg"))
        added_this_vid = 0
        for jp in jpgs:
            fi = jp.stem.split("_")[-1].lstrip("0") or "0"
            ae = ad["frames"].get(fi)
            if not ae or not ae.get("objects") or not ae.get("projection_matrix"):
                continue
            obj = ae["objects"][0]
            kp = obj.get("keypoints_2d", [])
            if len(kp) < 9:
                continue
            corners = np.array(kp[1:9], dtype=np.float32)  # UNCLIPPED normalized coords
            in_frame = ((corners[:, 0] >= 0.0) & (corners[:, 0] <= 1.0) &
                        (corners[:, 1] >= 0.0) & (corners[:, 1] <= 1.0)).astype(np.float32)
            # For training, keep frames with >= 2 in-frame corners (includes heavily truncated frames for vis_head!)
            # For val, keep ALL frames so evaluation matches run_phase1_validation.py identically.
            if split == "train" and int(in_frame.sum()) < 2:
                continue
            records.append({
                "video_id": vid_id,
                "category": cat,
                "cat_id": 1 if cat == "cereal_box" else 0,
                "jpg_path": str(jp),
                "corners_unclipped": corners.tolist(),
                "in_frame": in_frame.tolist(),
            })
            added_this_vid += 1
        if added_this_vid > 0:
            vid_counts[cat] += 1

    return records, dict(vid_counts)


@torch.no_grad()
def extract_features_to_memmap(
    split: str,
    s5_model: core.BoxCornerNet,
    max_videos: Optional[int] = None,
    batch_size: int = 32,
    save_dir: Path = CACHE_DIR,
) -> Dict[str, Any]:
    """Extract [960, 7, 7] float16 features using exact Session 5 preprocessing and write to memmap."""
    save_dir.mkdir(parents=True, exist_ok=True)
    records, vid_counts = collect_split_frames(split, max_videos=max_videos)
    n_frames = len(records)
    if n_frames == 0:
        raise RuntimeError(f"No frames collected for split={split}")

    tag = f"{split}_bench{max_videos}" if max_videos is not None else split
    feat_path = save_dir / f"{tag}_features_fp16.dat"
    meta_path = save_dir / f"{tag}_meta.json"

    mm = np.memmap(feat_path, dtype=np.float16, mode="w+", shape=(n_frames, 960, 7, 7))
    s5_model.eval()
    t0 = time.perf_counter()
    rss_peak = get_rss_mb()

    for start in range(0, n_frames, batch_size):
        end = min(n_frames, start + batch_size)
        imgs = []
        for r in records[start:end]:
            img = Image.open(r["jpg_path"]).convert("RGB")
            img = img.resize((224, 224), Image.BILINEAR)
            imgs.append(TF.normalize(TF.to_tensor(img), core.IMAGENET_MEAN, core.IMAGENET_STD))
        batch = torch.stack(imgs, dim=0)
        f_map = s5_model.features(batch)  # [B, 960, 7, 7]
        mm[start:end] = f_map.numpy().astype(np.float16)
        rss_peak = max(rss_peak, get_rss_mb())
        if (start // batch_size) % 50 == 0 or end == n_frames:
            elapsed = time.perf_counter() - t0
            print(f"  [{tag}] {end}/{n_frames} frames ({elapsed:.1f}s, {end/max(elapsed,1e-6):.1f} fps, RSS={rss_peak:.0f} MB)", flush=True)

    mm.flush()
    del mm
    total_s = time.perf_counter() - t0
    disk_mb = feat_path.stat().st_size / (1024.0 * 1024.0)
    n_vids = sum(vid_counts.values())
    summary = {
        "split": split,
        "tag": tag,
        "videos": n_vids,
        "video_counts": vid_counts,
        "frames": n_frames,
        "cpu_time_s": round(total_s, 2),
        "throughput_fps": round(n_frames / max(total_s, 1e-6), 2),
        "throughput_vps": round(n_vids / max(total_s, 1e-6), 2),
        "rss_peak_mb": round(rss_peak, 1),
        "disk_size_mb": round(disk_mb, 2),
        "feature_file": str(feat_path),
        "records": records,
    }
    meta_path.write_text(json.dumps({k: v for k, v in summary.items() if k != "records"}, indent=2))
    (save_dir / f"{tag}_records.json").write_text(json.dumps(records))
    return summary


class CachedFeatureDataset(Dataset):
    """Memory-mapped dataset over cached [960, 7, 7] float16 features (low RAM footprint)."""

    def __init__(self, tag: str, cache_dir: Path = CACHE_DIR):
        meta = json.loads((cache_dir / f"{tag}_meta.json").read_text())
        self.records = json.loads((cache_dir / f"{tag}_records.json").read_text())
        self.n_frames = meta["frames"]
        self.feat_path = Path(meta["feature_file"])
        self.mm = None  # opened lazily per worker

        self.cat_ids = np.array([r["cat_id"] for r in self.records], dtype=np.int64)
        self.corners = np.array([r["corners_unclipped"] for r in self.records], dtype=np.float32)
        self.in_frame = np.array([r["in_frame"] for r in self.records], dtype=np.float32)

    def _ensure_open(self):
        if self.mm is None:
            self.mm = np.memmap(self.feat_path, dtype=np.float16, mode="r", shape=(self.n_frames, 960, 7, 7))

    def __len__(self) -> int:
        return self.n_frames

    def __getitem__(self, idx: int):
        self._ensure_open()
        feat = torch.from_numpy(np.array(self.mm[idx], dtype=np.float32))
        return (
            feat,
            torch.from_numpy(self.corners[idx]),
            torch.from_numpy(self.in_frame[idx]),
            int(self.cat_ids[idx]),
        )


def make_balanced_sampler(ds: CachedFeatureDataset) -> WeightedRandomSampler:
    """Balance cereal_box vs book while giving every unique video equal within-category exposure."""
    vid_frame_counts = Counter(r["video_id"] for r in ds.records)
    cat_vid_counts = Counter()
    seen = set()
    for r in ds.records:
        if r["video_id"] not in seen:
            seen.add(r["video_id"])
            cat_vid_counts[r["cat_id"]] += 1

    weights = []
    for r in ds.records:
        # 1 / (num_videos_in_cat * frames_in_this_video) => 50/50 category balance + uniform video weight
        w = 1.0 / (max(1, cat_vid_counts[r["cat_id"]]) * max(1, vid_frame_counts[r["video_id"]]))
        weights.append(w)
    return WeightedRandomSampler(weights=torch.DoubleTensor(weights), num_samples=len(ds), replacement=True)


# ---------------------------------------------------------------------------
# Losses & Training
# ---------------------------------------------------------------------------

def spatial_dsnt_loss(
    coords: torch.Tensor,
    vis_logits: torch.Tensor,
    probs: torch.Tensor,
    gt_corners: torch.Tensor,
    gt_in_frame: torch.Tensor,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    1. WingLoss strictly on in-frame corners (never fabricate out-of-frame DSNT targets).
    2. Gaussian heatmap KL regularization on in-frame corners to sharpen spatial peaks.
    3. BCEWithLogitsLoss on all 8 corners for explicit in-frame vs out-of-frame visibility.
    """
    B, K, H, W = probs.shape
    # Masked WingLoss on in-frame corners only
    diff = (coords - gt_corners).abs()
    w, eps = 0.1, 0.02
    c_const = w - w * np.log(1.0 + w / eps)
    wing = torch.where(diff < w, w * torch.log(1.0 + diff / eps), diff - c_const)
    mask = gt_in_frame.unsqueeze(-1)  # [B, 8, 1]
    l_kp = (wing * mask).sum() / mask.sum().clamp_min(1.0)

    # Gaussian target heatmap regularization on in-frame corners
    lin = (torch.arange(H, dtype=torch.float32, device=coords.device) + 0.5) / float(H)
    gy, gx = torch.meshgrid(lin, lin, indexing="ij")
    sigma = 1.0 / float(H)
    dx = gx.reshape(1, 1, H, W) - gt_corners[..., 0].reshape(B, K, 1, 1)
    dy = gy.reshape(1, 1, H, W) - gt_corners[..., 1].reshape(B, K, 1, 1)
    tgt_hm = torch.exp(-(dx * dx + dy * dy) / (2.0 * sigma * sigma))
    tgt_hm = tgt_hm / tgt_hm.sum(dim=(-2, -1), keepdim=True).clamp_min(1e-8)
    kl = -(tgt_hm * torch.log(probs.clamp_min(1e-8))).sum(dim=(-2, -1))  # [B, 8]
    l_hm = (kl * gt_in_frame).sum() / gt_in_frame.sum().clamp_min(1.0)

    # Per-corner visibility loss
    l_vis = F.binary_cross_entropy_with_logits(vis_logits, gt_in_frame)

    total = 20.0 * l_kp + 0.25 * l_hm + 1.0 * l_vis
    return total, {"kp": float(l_kp.item()), "hm": float(l_hm.item()), "vis": float(l_vis.item())}


def train_session6(epochs: int = 12, batch_size: int = 64, lr: float = 1e-3) -> Dict[str, Any]:
    assert_cpu_only()
    CKPT_S6_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_S6_DIR.mkdir(parents=True, exist_ok=True)

    s5_model, _ = core.load_model_strict_from_checkpoint(CKPT_S5, "cpu")
    for p in s5_model.parameters():
        p.requires_grad = False
    model = SpatialBoxCornerNet(s5_model)

    # Document transferred vs newly initialized parameters
    transferred_params = sum(p.numel() for p in s5_model.parameters())
    new_params = sum(p.numel() for p in model.spatial_head.parameters())
    print(f"Transferred Session 5 params (frozen): {transferred_params:,}")
    print(f"Newly initialized SpatialDSNTHead params (trainable): {new_params:,}")

    train_ds = CachedFeatureDataset("train")
    val_ds = CachedFeatureDataset("val")
    sampler = make_balanced_sampler(train_ds)
    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    opt = torch.optim.AdamW(model.spatial_head.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    best_val_err = 1e9
    best_path = CKPT_S6_DIR / "best_checkpoint.pt"
    history = []
    t_start = time.perf_counter()

    for ep in range(1, epochs + 1):
        t_ep = time.perf_counter()
        model.train()
        tr_loss = 0.0
        n_tr = 0
        for feat, gt_kp, gt_vis, _ in train_loader:
            opt.zero_grad()
            coords, vis_logits, probs, _, _ = model.forward_from_features(feat)
            loss, _ = spatial_dsnt_loss(coords, vis_logits, probs, gt_kp, gt_vis)
            loss.backward()
            opt.step()
            tr_loss += float(loss.item()) * feat.size(0)
            n_tr += feat.size(0)
        sched.step()

        model.eval()
        val_errs_s6, val_errs_s5 = [], []
        vis_tp = vis_fp = vis_fn = vis_tn = 0
        with torch.no_grad():
            for feat, gt_kp, gt_vis, _ in val_loader:
                coords, vis_logits, _, s5_kp, _ = model.forward_from_features(feat)
                err_s6 = torch.linalg.norm(coords - gt_kp, dim=-1)  # [B, 8]
                err_s5 = torch.linalg.norm(s5_kp - gt_kp, dim=-1)
                mask = gt_vis > 0.5
                if mask.any():
                    val_errs_s6.append(err_s6[mask].numpy())
                    val_errs_s5.append(err_s5[mask].numpy())
                pred_v = torch.sigmoid(vis_logits) >= 0.5
                gt_v = gt_vis > 0.5
                vis_tp += int((pred_v & gt_v).sum().item())
                vis_fp += int((pred_v & ~gt_v).sum().item())
                vis_fn += int((~pred_v & gt_v).sum().item())
                vis_tn += int((~pred_v & ~gt_v).sum().item())

        mean_s6 = float(np.mean(np.concatenate(val_errs_s6)))
        mean_s5 = float(np.mean(np.concatenate(val_errs_s5)))
        trunc_rec = vis_tn / max(1, vis_tn + vis_fp) * 100.0
        false_rej = vis_fn / max(1, vis_tp + vis_fn) * 100.0
        ep_s = time.perf_counter() - t_ep
        row = {
            "epoch": ep,
            "train_loss": round(tr_loss / max(1, n_tr), 4),
            "val_inframe_err_s6": round(mean_s6, 5),
            "val_inframe_err_s5_ref": round(mean_s5, 5),
            "val_outframe_recall_pct": round(trunc_rec, 2),
            "val_inframe_false_rej_pct": round(false_rej, 2),
            "ep_cpu_s": round(ep_s, 1),
        }
        history.append(row)
        print(f"Epoch {ep:02d}/{epochs} | loss={row['train_loss']:.4f} | val_err S6={mean_s6:.5f} (S5={mean_s5:.5f}) | outframe_rec={trunc_rec:.1f}% false_rej={false_rej:.1f}% | {ep_s:.1f}s", flush=True)

        if mean_s6 < best_val_err:
            best_val_err = mean_s6
            torch.save({
                "session_id": 6,
                "epoch": ep,
                "spatial_head_state": model.spatial_head.state_dict(),
                "best_val_inframe_err": best_val_err,
                "transferred_from": str(CKPT_S5),
                "transferred_params": transferred_params,
                "new_params": new_params,
                "history": history,
            }, best_path)

    total_train_s = time.perf_counter() - t_start
    summary = {
        "cpu_train_time_s": round(total_train_s, 2),
        "best_val_inframe_err": round(best_val_err, 5),
        "transferred_params": transferred_params,
        "new_params": new_params,
        "rss_mb": round(get_rss_mb(), 1),
        "history": history,
    }
    (REPORT_S6_DIR / "train_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


# ---------------------------------------------------------------------------
# Paired Validation Comparison: Session 5 vs Phase 1 vs Session 6
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_paired_validation() -> Dict[str, Any]:
    assert_cpu_only()
    REPORT_S6_DIR.mkdir(parents=True, exist_ok=True)
    t_eval_start = time.perf_counter()

    s5_model, _ = core.load_model_strict_from_checkpoint(CKPT_S5, "cpu")
    s5_model.eval()
    s6_ckpt = torch.load(CKPT_S6_DIR / "best_checkpoint.pt", map_location="cpu", weights_only=False)
    s6_model = SpatialBoxCornerNet(s5_model)
    s6_model.spatial_head.load_state_dict(s6_ckpt["spatial_head_state"], strict=True)
    s6_model.eval()

    manifest = json.loads((ROOT / "dataset_manifest" / "expanded_manifest.json").read_text())
    val_entries = [v for v in manifest["videos"] if v["split"] == "val"]
    frames_dir = ROOT / "processed_data" / "frames"
    anno_dir = ROOT / "processed_data" / "annotations"
    ndc_swap = core.detect_ndc_swap(val_entries, frames_dir, anno_dir)

    cached_videos = []
    lat_s5, lat_s6 = [], []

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
            gt_inframe = ((gt_kp2d[:, 0] >= 0.0) & (gt_kp2d[:, 0] <= 1.0) &
                          (gt_kp2d[:, 1] >= 0.0) & (gt_kp2d[:, 1] <= 1.0))
            gt_trunc = bool(np.any((gt_kp2d < 0.01) | (gt_kp2d > 0.99)))
            blur_var = float(cv2.Laplacian(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
            rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            t_in = TF.normalize(TF.to_tensor(Image.fromarray(rgb).resize((224, 224), Image.BILINEAR)), core.IMAGENET_MEAN, core.IMAGENET_STD).unsqueeze(0)

            t0 = time.perf_counter()
            kp_s5, cf_s5, _, _ = s5_model(t_in)
            lat_s5.append((time.perf_counter() - t0) * 1000.0)

            t1 = time.perf_counter()
            kp_s6, vis_logits_s6, _, _, _ = s6_model(t_in)
            lat_s6.append((time.perf_counter() - t1) * 1000.0)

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
                "vis_s6": torch.sigmoid(vis_logits_s6[0]).numpy(),
            })
        if len(frames_data) >= 2:
            cached_videos.append({"video_id": vid_id, "category": cat, "frames": frames_data})

    # Tune Session 6 visibility threshold on val (locked test untouched)
    best_s6_thr = 0.5
    best_s6_score = -1.0
    for thr in [0.35, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]:
        tr_tot = tr_rej = vis_tot = vis_fa = 0
        for vid in cached_videos:
            for r in vid["frames"]:
                pred_t = bool(np.any(r["vis_s6"] < thr) or np.any((r["kp_s6"] < 0.01) | (r["kp_s6"] > 0.99)))
                if r["gt_trunc"]:
                    tr_tot += 1
                    if pred_t or r["blur_var"] < 100.0:
                        tr_rej += 1
                else:
                    vis_tot += 1
                    if pred_t:
                        vis_fa += 1
        fa_pct = vis_fa / max(1, vis_tot) * 100.0
        tr_pct = tr_rej / max(1, tr_tot) * 100.0
        if fa_pct <= 10.0 and tr_pct > best_s6_score:
            best_s6_score = tr_pct
            best_s6_thr = thr

    def _run_pipeline(mode: str):
        per_vid = {}
        rej_reasons = Counter()
        tr_f_tot = tr_f_rej = vis_f_tot = vis_f_fa = 0
        tr_v_tot = tr_v_rej = vis_v_tot = vis_v_fa = 0
        corner_errs_inframe = [[] for _ in range(8)]
        geom_a_s, geom_b_s = [], []

        for vid in cached_videos:
            sharp = []
            vid_gt_trunc = False
            vid_all_trunc = True
            n_blur = n_trunc = 0
            for r in vid["frames"]:
                kp = r["kp_s6"] if mode == "session6" else r["kp_s5"]
                cf = r["vis_s6"] if mode == "session6" else r["cf_s5"]
                for ci in range(8):
                    if r["gt_inframe"][ci]:
                        corner_errs_inframe[ci].append(float(np.linalg.norm(kp[ci] - r["gt_kp2d"][ci])))

                if r["gt_trunc"]:
                    vid_gt_trunc = True
                if mode == "s5_baseline":
                    pt = bool(np.any((kp < 0.015) | (kp > 0.985)))
                elif mode == "phase1":
                    pt = p1.is_truncated_candidate(kp, cf, conf_thr=0.92, border_margin=0.015)
                else:
                    pt = bool(np.any(cf < best_s6_thr) or np.any((kp < 0.01) | (kp > 0.99)))
                if not pt:
                    vid_all_trunc = False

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

            if vid_gt_trunc:
                tr_v_tot += 1
                if len(sharp) < 2 or vid_all_trunc:
                    tr_v_rej += 1
            else:
                vis_v_tot += 1
                if len(sharp) < 2:
                    vis_v_fa += 1

            if len(sharp) < 2:
                rej_reasons["TOO_FEW_FRAMES(blur)" if n_blur > n_trunc else "TOO_FEW_FRAMES(trunc)"] += 1
                continue
            best_base = max(
                float(np.linalg.norm(sharp[i][0]["cam_pos"] - sharp[j][0]["cam_pos"]))
                for i in range(len(sharp)) for j in range(i + 1, len(sharp))
            )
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
            t1 = time.perf_counter()
            db = p1.measure_method_b_principled(s0["ae"], kp0, ndc_swap)
            geom_b_s.append(time.perf_counter() - t1)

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

        per_c = [round(float(np.mean(c)), 5) for c in corner_errs_inframe]

        def _agg(keys=None, cat=None):
            sub_ids = [k for k in (keys if keys is not None else per_vid.keys()) if k in per_vid and (cat is None or per_vid[k]["category"] == cat)]
            n_tot = len(cached_videos) if cat is None else sum(1 for v in cached_videos if v["category"] == cat)
            if not sub_ids:
                return {}
            ma = np.mean([per_vid[k]["mae_a"] for k in sub_ids], axis=0)
            mb = np.mean([per_vid[k]["mae_b"] for k in sub_ids], axis=0)
            iou_acc = float(np.mean([per_vid[k]["iou_a"] for k in sub_ids]))
            v15_acc = float(np.mean([per_vid[k]["vol_err_a"] <= 0.15 for k in sub_ids]) * 100.0)
            v15_b = float(np.mean([per_vid[k]["vol_err_b"] <= 0.15 for k in sub_ids]) * 100.0)
            return {
                "total": n_tot,
                "accepted": len(sub_ids),
                "rejected": n_tot - len(sub_ids),
                "mae_a_LWH_cm": np.round(ma, 2).tolist(),
                "mean_mae_a_cm": round(float(ma.mean()), 2),
                "iou_accepted": round(iou_acc, 3),
                "iou_rej_inclusive": round(iou_acc * len(sub_ids) / n_tot, 3),
                "vol15_accepted_pct": round(v15_acc, 1),
                "vol15_rej_inclusive_pct": round(v15_acc * len(sub_ids) / n_tot, 1),
                "mae_b_LWH_cm": np.round(mb, 2).tolist(),
                "mean_mae_b_cm": round(float(mb.mean()), 2),
                "vol15_b_pct": round(v15_b, 1),
            }

        return {
            "per_vid": per_vid,
            "rejection_reasons": dict(rej_reasons),
            "inframe_8corner_err": round(float(np.mean(per_c)), 5),
            "inframe_per_corner_err": per_c,
            "overall": _agg(),
            "cereal_box": _agg(cat="cereal_box"),
            "book": _agg(cat="book"),
            "trunc_gate": {
                "frame_trunc_recall_pct": round(tr_f_rej / max(1, tr_f_tot) * 100.0, 1),
                "frame_false_rej_pct": round(vis_f_fa / max(1, vis_f_tot) * 100.0, 1),
                "video_trunc_recall_pct": round(tr_v_rej / max(1, tr_v_tot) * 100.0, 1),
                "video_false_rej_pct": round(vis_v_fa / max(1, vis_v_tot) * 100.0, 1),
            },
            "mean_geom_a_s": round(float(np.mean(geom_a_s)), 4),
            "mean_geom_b_s": round(float(np.mean(geom_b_s)), 4),
        }

    res_s5 = _run_pipeline("s5_baseline")
    res_p1 = _run_pipeline("phase1")
    res_s6 = _run_pipeline("session6")

    # Paired intersection across all 3 models
    paired_ids = sorted(set(res_s5["per_vid"]) & set(res_p1["per_vid"]) & set(res_s6["per_vid"]))
    paired_summary = {"paired_count": len(paired_ids)}
    for name, res in [("s5_baseline", res_s5), ("phase1", res_p1), ("session6", res_s6)]:
        ma = np.mean([res["per_vid"][k]["mae_a"] for k in paired_ids], axis=0)
        iou = float(np.mean([res["per_vid"][k]["iou_a"] for k in paired_ids]))
        v15 = float(np.mean([res["per_vid"][k]["vol_err_a"] <= 0.15 for k in paired_ids]) * 100.0)
        paired_summary[name] = {
            "mae_a_LWH_cm": np.round(ma, 2).tolist(),
            "mean_mae_a_cm": round(float(ma.mean()), 2),
            "iou": round(iou, 3),
            "vol15_pct": round(v15, 1),
        }

    eval_time_s = time.perf_counter() - t_eval_start
    out = {
        "best_s6_vis_thr": best_s6_thr,
        "cpu_eval_time_s": round(eval_time_s, 2),
        "cpu_inference_ms": {"s5": round(float(np.mean(lat_s5)), 2), "s6": round(float(np.mean(lat_s6)), 2)},
        "s5_baseline": {k: v for k, v in res_s5.items() if k != "per_vid"},
        "phase1": {k: v for k, v in res_p1.items() if k != "per_vid"},
        "session6": {k: v for k, v in res_s6.items() if k != "per_vid"},
        "paired_intersection": paired_summary,
    }
    (REPORT_S6_DIR / "session6_validation_comparison.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["benchmark", "cache", "train", "eval"], required=True)
    parser.add_argument("--epochs", type=int, default=12)
    args = parser.parse_args()

    assert_cpu_only()
    if args.mode == "benchmark":
        s5_model, _ = core.load_model_strict_from_checkpoint(CKPT_S5, "cpu")
        bench = extract_features_to_memmap("train", s5_model, max_videos=100)
        # Estimate full dataset (2,507 train + 400 val = 2,907 videos)
        est_frames = int(bench["frames"] * (2907.0 / max(1, bench["videos"])))
        est_disk_mb = bench["disk_size_mb"] * (2907.0 / max(1, bench["videos"]))
        est_time_s = bench["cpu_time_s"] * (2907.0 / max(1, bench["videos"]))
        print("\n=== 100-VIDEO CPU BENCHMARK SUMMARY ===")
        print(f"Observed: {bench['videos']} videos, {bench['frames']} frames in {bench['cpu_time_s']}s ({bench['throughput_fps']} fps, {bench['throughput_vps']} vps)")
        print(f"Peak RSS RAM: {bench['rss_peak_mb']} MB | Disk: {bench['disk_size_mb']} MB")
        print(f"Estimated full (2,907 videos): ~{est_frames} frames, ~{est_disk_mb/1024:.2f} GB disk, ~{est_time_s/60:.1f} CPU-min")
        REPORT_S6_DIR.mkdir(parents=True, exist_ok=True)
        (REPORT_S6_DIR / "cpu_benchmark_100.json").write_text(json.dumps({
            "bench": {k: v for k, v in bench.items() if k != "records"},
            "est_full_frames": est_frames,
            "est_full_disk_gb": round(est_disk_mb / 1024.0, 2),
            "est_full_cpu_min": round(est_time_s / 60.0, 2),
        }, indent=2))
    elif args.mode == "cache":
        s5_model, _ = core.load_model_strict_from_checkpoint(CKPT_S5, "cpu")
        tr = extract_features_to_memmap("train", s5_model, max_videos=None)
        va = extract_features_to_memmap("val", s5_model, max_videos=None)
        (REPORT_S6_DIR / "cache_summary.json").write_text(json.dumps({
            "train": {k: v for k, v in tr.items() if k != "records"},
            "val": {k: v for k, v in va.items() if k != "records"},
            "total_extract_cpu_s": round(tr["cpu_time_s"] + va["cpu_time_s"], 2),
            "total_disk_gb": round((tr["disk_size_mb"] + va["disk_size_mb"]) / 1024.0, 2),
        }, indent=2))
    elif args.mode == "train":
        train_session6(epochs=args.epochs)
    elif args.mode == "eval":
        evaluate_paired_validation()


if __name__ == "__main__":
    main()
