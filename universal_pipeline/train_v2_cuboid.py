"""
Separate V2 Class-Agnostic 3D Parcel Geometry Training Runner:
  - Variants: 'highres_corner', 'constrained_cuboid', 'full_multitask'
  - Uses ONLY manifests/class_agnostic_3d/class_agnostic_3d_{train,val}_manifest.json
  - Saves separately to checkpoints/universal_20gb/v2_<variant>/
  - Validation-driven checkpoint selection, early stopping (patience=5), and safe resume.
  - Does NOT touch existing V1 baselines or locked test manifests.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader


def _ram_avail_gb() -> float:
    try:
        import psutil
        return round(psutil.virtual_memory().available / (1024 ** 3), 2)
    except Exception:
        return -1.0

from universal_pipeline.class_agnostic_model import CUBOID_FACES
from universal_pipeline.config import load_config
from universal_pipeline.trainer import CheckpointManager, UniversalCornerDataset
from universal_pipeline.v2_cuboid_model import V2GeometryNet, V2MultiTaskLoss
from universal_pipeline.validator import ALL_12_EDGES, H_PAIRS, L_PAIRS, W_PAIRS


def _rasterize_aux_56(coords: torch.Tensor, hw: int = 56) -> torch.Tensor:
    """Rasterize 2D cuboid convex hull mask (ch 0) and 12-edge boundary map (ch 1) at 56x56."""
    B = coords.shape[0]
    out = np.zeros((B, 2, hw, hw), dtype=np.float32)
    c_np = coords.detach().cpu().numpy()
    for b in range(B):
        pts = np.round(c_np[b] * hw).astype(np.int32)
        if np.all(np.isfinite(pts)) and np.max(np.abs(pts)) < hw * 4:
            hull = cv2.convexHull(pts)
            cv2.fillConvexPoly(out[b, 0], hull, 1.0)
            for a, b2 in ALL_12_EDGES:
                cv2.line(out[b, 1], tuple(pts[a]), tuple(pts[b2]), 1.0, 1)
    return torch.from_numpy(out).to(coords.device)


def _eval_v2(
    model: V2GeometryNet,
    criterion: V2MultiTaskLoss,
    val_3d: List[Dict[str, Any]],
) -> Dict[str, Any]:
    ds = UniversalCornerDataset(val_3d, img_size=224, is_train=False)
    loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=0)
    model.eval()

    sym_errs, ord_errs, pck2s, pck5s, pck10s, edge_l2s, edge_rels, edge_angs = [], [], [], [], [], [], [], []
    crossed_cnt = 0
    by_src = defaultdict(list)

    def _seg_int(p1, p2, p3, p4):
        def ccw(a, b, c):
            return (c[1] - a[1]) * (b[0] - a[0]) > (b[1] - a[1]) * (c[0] - a[0])
        return (ccw(p1, p3, p4) != ccw(p2, p3, p4)) and (ccw(p1, p2, p3) != ccw(p1, p2, p4))

    idx_off = 0
    with torch.no_grad():
        for batch in loader:
            out = model(batch["image"])
            cp = out["coords"]
            mc, _ = criterion.match_gt_symmetry(cp, batch["coords"], batch["vis"])
            cp_np, mc_np, gt_np = cp.numpy(), mc.numpy(), batch["coords"].numpy()
            for bi in range(len(cp_np)):
                rec = val_3d[idx_off]
                idx_off += 1
                pc, gc = cp_np[bi], mc_np[bi]
                ce = np.linalg.norm(pc - gc, axis=-1)
                se = float(ce.mean())
                sym_errs.append(se)
                ord_errs.append(float(np.linalg.norm(pc - gt_np[bi], axis=-1).mean()))
                pck2s.append(float(np.mean(ce <= 0.02)))
                pck5s.append(float(np.mean(ce <= 0.05)))
                pck10s.append(float(np.mean(ce <= 0.10)))
                by_src[rec["source"]].append(se)
                if any(_seg_int(pc[a], pc[b], pc[c], pc[d]) or _seg_int(pc[b], pc[c], pc[d], pc[a]) for a, b, c, d in CUBOID_FACES):
                    crossed_cnt += 1
                for a, b in ALL_12_EDGES:
                    vp, vt = pc[b] - pc[a], gc[b] - gc[a]
                    edge_l2s.append(float(np.linalg.norm(vp - vt)))
                    lg, lp = max(1e-3, float(np.linalg.norm(vt))), float(np.linalg.norm(vp))
                    edge_rels.append(abs(lp - lg) / lg)
                    if lp > 1e-6 and lg > 1e-6:
                        edge_angs.append(float(np.degrees(np.arccos(np.clip(np.dot(vp, vt) / (lp * lg), -1.0, 1.0)))))
                    else:
                        edge_angs.append(90.0)

    n = max(1, len(sym_errs))
    return {
        "count": len(sym_errs),
        "mean_sym_corner_err": round(float(np.mean(sym_errs)), 5),
        "median_sym_corner_err": round(float(np.median(sym_errs)), 5),
        "mean_ordered_corner_err": round(float(np.mean(ord_errs)), 5),
        "median_ordered_corner_err": round(float(np.median(ord_errs)), 5),
        "pck_at_2pct": round(float(np.mean(pck2s)), 4),
        "pck_at_5pct": round(float(np.mean(pck5s)), 4),
        "pck_at_10pct": round(float(np.mean(pck10s)), 4),
        "mean_edge_vec_l2": round(float(np.mean(edge_l2s)), 5),
        "mean_edge_len_rel_err": round(float(np.mean(edge_rels)), 4),
        "mean_edge_angle_deg": round(float(np.mean(edge_angs)), 2),
        "valid_topology_rate": round(1.0 - (crossed_cnt / n), 4),
        "per_source_sym": {k: round(float(np.mean(v)), 5) for k, v in sorted(by_src.items())},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=["highres_corner", "constrained_cuboid", "full_multitask"], default="full_multitask")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--patience", type=int, default=5)
    args = parser.parse_args()

    cfg = load_config(r"E:\Compitation\config_20gb.yaml")
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    torch.set_num_threads(max(4, (os.cpu_count() or 12) - 2))
    exp_dir = Path(cfg["paths"]["manifests_dir"]) / "class_agnostic_3d"
    train_3d = json.loads((exp_dir / "class_agnostic_3d_train_manifest.json").read_text(encoding="utf-8"))["samples"]
    val_3d = json.loads((exp_dir / "class_agnostic_3d_val_manifest.json").read_text(encoding="utf-8"))["samples"]

    model = V2GeometryNet(variant=args.variant, pretrained=True)
    criterion = V2MultiTaskLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3, min_lr=1e-6)

    ckpt_dir = Path(cfg["paths"]["checkpoints_dir"]) / f"v2_{args.variant}"
    ckpt_mgr = CheckpointManager(ckpt_dir)
    start_epoch, global_step, best_val, no_improve = 0, 0, 1e9, 0
    latest = ckpt_mgr.load_latest()
    if latest is not None:
        model.load_state_dict(latest["model_state"])
        optimizer.load_state_dict(latest["optimizer_state"])
        if latest.get("scheduler_state"):
            scheduler.load_state_dict(latest["scheduler_state"])
        start_epoch = int(latest["epoch"]) + 1
        global_step = int(latest["global_step"])
        best_val = float(latest["best_val_metric"])

    ratios = {"omni3d": 0.50, "blenderproc_synthetic": 0.50}
    history = []
    for ep in range(start_epoch, args.epochs):
        t0 = time.time()
        train_ds = UniversalCornerDataset(train_3d, img_size=224, is_train=True, ratios=ratios, epoch=ep)
        loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=2)
        print(f"[V2:{args.variant} Epoch {ep}] Starting {len(train_ds)} samples ({len(loader)} batches)...", flush=True)
        model.train()
        ep_loss, n_b = 0.0, 0
        for batch in loader:
            optimizer.zero_grad()
            out = model(batch["image"])
            aux_t = _rasterize_aux_56(batch["coords"], 56) if args.variant == "full_multitask" else None
            loss, _ = criterion(out, batch["coords"], batch["vis"], batch["has_3d"], batch["obj_gt"], aux_targets=aux_t)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            ep_loss += float(loss.item())
            n_b += 1
            global_step += 1

        val_stats = _eval_v2(model, criterion, val_3d)
        mean_val = val_stats["mean_sym_corner_err"]
        scheduler.step(mean_val)
        is_best = mean_val < best_val
        if is_best:
            best_val = mean_val
            no_improve = 0
        else:
            no_improve += 1

        ckpt_mgr.save(
            model=model, optimizer=optimizer, scheduler=scheduler, scaler=None,
            epoch=ep, global_step=global_step, best_val=best_val,
            manifest_version=f"v2_{args.variant}", processed_shards=[], cfg=cfg, is_best=is_best,
        )
        ep_s = max(1.0, time.time() - t0)
        row = {
            "epoch": ep,
            "train_loss": round(ep_loss / max(1, n_b), 4),
            "lr": optimizer.param_groups[0]["lr"],
            "throughput_samples_s": round(len(train_ds) / ep_s, 1),
            "ram_avail_gb": _ram_avail_gb(),
            **val_stats,
            "elapsed_s": round(ep_s, 1),
        }
        history.append(row)
        print(f"[V2:{args.variant} Epoch {ep}] {json.dumps(row)}", flush=True)
        if no_improve >= args.patience:
            print(f"[V2:{args.variant}] Early stopping at epoch {ep}.", flush=True)
            break

    rep_p = Path(cfg["paths"]["reports_dir"]) / f"v2_{args.variant}_val_history.json"
    rep_p.write_text(json.dumps({"variant": args.variant, "best_val_sym_err": best_val, "history": history}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
