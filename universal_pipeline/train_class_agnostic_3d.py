"""
Separate Class-Agnostic 3D Cuboid Geometry Training Experiment:
  - Uses ONLY manifests/class_agnostic_3d/class_agnostic_3d_{train,val}_manifest.json
  - Saves to checkpoints/universal_20gb/class_agnostic_dsnt/ (strictly separate from parcel_dsnt)
  - Learns 8-corner geometry independently of semantic category (cat_head unused/detached).
  - Locked class_agnostic_3d_test_manifest.json is evaluated ONLY ONCE after training.
  - DO NOT RUN until user reviews evaluation and expanded dataset audit.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader

from universal_pipeline.class_agnostic_model import (
    CUBOID_FACES,
    SymmetryAwareCuboidLoss,
    load_class_agnostic_from_session6,
)
from universal_pipeline.config import load_config
from universal_pipeline.trainer import CheckpointManager, UniversalCornerDataset
from universal_pipeline.validator import ALL_12_EDGES, H_PAIRS, L_PAIRS, W_PAIRS


def _seg_intersect_2d(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, p4: np.ndarray) -> bool:
    def ccw(a, b, c):
        return (c[1] - a[1]) * (b[0] - a[0]) > (b[1] - a[1]) * (c[0] - a[0])
    return (ccw(p1, p3, p4) != ccw(p2, p3, p4)) and (ccw(p1, p2, p3) != ccw(p1, p2, p4))


def _is_invalid_topo(corners: np.ndarray) -> bool:
    for a, b, c, d in CUBOID_FACES:
        if _seg_intersect_2d(corners[a], corners[b], corners[c], corners[d]) or _seg_intersect_2d(
            corners[b], corners[c], corners[d], corners[a]
        ):
            return True
    for pairs in (L_PAIRS, W_PAIRS, H_PAIRS):
        vecs = np.array([corners[b] - corners[a] for a, b in pairs], dtype=np.float32)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        if np.any(norms < 1e-4):
            return True
        dirs = vecs / np.maximum(norms, 1e-6)
        md = dirs.mean(axis=0)
        mn = np.linalg.norm(md)
        if mn < 1e-4 or np.any((dirs @ (md / mn)) < 0.0):
            return True
    return False


def _eval_split(
    model: torch.nn.Module,
    criterion: SymmetryAwareCuboidLoss,
    samples: List[Dict[str, Any]],
) -> Dict[str, Any]:
    ds = UniversalCornerDataset(samples, img_size=224, is_train=False)
    loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=0)
    model.eval()
    all_ord_errs: List[float] = []
    all_sym_errs: List[float] = []
    all_edge_ep: List[float] = []
    all_edge_ang: List[float] = []
    inv_topo_cnt = 0
    uncertain_vis = 0
    total_vis = 0
    by_src_sym: Dict[str, List[float]] = defaultdict(list)
    by_src_ord: Dict[str, List[float]] = defaultdict(list)
    by_cat_sym: Dict[str, List[float]] = defaultdict(list)
    idx_offset = 0
    with torch.no_grad():
        for batch in loader:
            c_p, v_p, _ = model(batch["image"])
            m_coords, _ = criterion.match_gt_symmetry(c_p, batch["coords"], batch["vis"])
            ord_e = torch.norm(c_p - batch["coords"], dim=-1).mean(dim=-1).cpu().numpy()
            sym_e = torch.norm(c_p - m_coords, dim=-1).mean(dim=-1).cpu().numpy()
            uncertain_vis += int(((v_p > 0.2) & (v_p < 0.8)).sum().item())
            total_vis += int(v_p.numel())

            cp_np = c_p.cpu().numpy()
            mc_np = m_coords.cpu().numpy()
            for bi in range(len(cp_np)):
                rec = samples[idx_offset]
                eo, es = float(ord_e[bi]), float(sym_e[bi])
                all_ord_errs.append(eo)
                all_sym_errs.append(es)
                by_src_sym[rec["source"]].append(es)
                by_src_ord[rec["source"]].append(eo)
                by_cat_sym[f"{rec['source']}::{rec.get('category')}"].append(es)

                pred_c, gt_c = cp_np[bi], mc_np[bi]
                if _is_invalid_topo(pred_c):
                    inv_topo_cnt += 1
                c_errs = np.linalg.norm(pred_c - gt_c, axis=-1)
                for a, b in ALL_12_EDGES:
                    all_edge_ep.append(float(0.5 * (c_errs[a] + c_errs[b])))
                    vp, vt = pred_c[b] - pred_c[a], gt_c[b] - gt_c[a]
                    np_v, nt_v = float(np.linalg.norm(vp)), float(np.linalg.norm(vt))
                    if np_v < 1e-6 or nt_v < 1e-6:
                        all_edge_ang.append(90.0)
                    else:
                        cos_a = float(np.clip(np.dot(vp, vt) / (np_v * nt_v), -1.0, 1.0))
                        all_edge_ang.append(float(np.degrees(np.arccos(cos_a))))
                idx_offset += 1
    n = max(1, len(all_sym_errs))
    return {
        "count": len(all_sym_errs),
        "mean_sym_corner_err_norm": round(float(np.mean(all_sym_errs)) if all_sym_errs else 0.0, 5),
        "median_sym_corner_err_norm": round(float(np.median(all_sym_errs)) if all_sym_errs else 0.0, 5),
        "mean_ordered_corner_err_norm": round(float(np.mean(all_ord_errs)) if all_ord_errs else 0.0, 5),
        "mean_edge_endpoint_norm": round(float(np.mean(all_edge_ep)) if all_edge_ep else 0.0, 5),
        "mean_edge_angle_deg": round(float(np.mean(all_edge_ang)) if all_edge_ang else 0.0, 2),
        "invalid_topology_rate": round(inv_topo_cnt / n, 4),
        "uncertain_vis_rate": round(uncertain_vis / max(1, total_vis), 4),
        "per_source_sym": {k: round(float(np.mean(v)), 5) for k, v in sorted(by_src_sym.items())},
        "per_source_ordered": {k: round(float(np.mean(v)), 5) for k, v in sorted(by_src_ord.items())},
        "per_category_sym": {k: round(float(np.mean(v)), 5) for k, v in sorted(by_cat_sym.items())},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=8)
    args = parser.parse_args()

    cfg = load_config(r"E:\Compitation\config_20gb.yaml")
    torch.set_num_threads(max(4, (os.cpu_count() or 12) - 2))
    exp_dir = Path(cfg["paths"]["manifests_dir"]) / "class_agnostic_3d"
    train_3d = json.loads((exp_dir / "class_agnostic_3d_train_manifest.json").read_text(encoding="utf-8"))["samples"]
    val_3d = json.loads((exp_dir / "class_agnostic_3d_val_manifest.json").read_text(encoding="utf-8"))["samples"]
    test_3d = json.loads((exp_dir / "class_agnostic_3d_test_manifest.json").read_text(encoding="utf-8"))["samples"]

    baselines = cfg["paths"]["baselines"]
    model, transfer_audit = load_class_agnostic_from_session6(
        Path(baselines["session_05_ckpt"]), Path(baselines["session_06_ckpt"]), device="cpu"
    )

    tr_cfg = cfg["training"]
    optimizer = torch.optim.AdamW([
        {"params": model.features.parameters(), "lr": float(tr_cfg["lr_backbone"])},
        {"params": model.spatial_head.parameters(), "lr": float(tr_cfg["lr_head"])},
        {"params": model.objectness_head.parameters(), "lr": float(tr_cfg["lr_head"])},
    ], weight_decay=float(tr_cfg["weight_decay"]))
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3, min_lr=1e-6)
    criterion = SymmetryAwareCuboidLoss(tr_cfg["edge_loss_weights"])

    ckpt_dir = Path(cfg["paths"]["checkpoints_dir"]) / "class_agnostic_dsnt"
    ckpt_mgr = CheckpointManager(ckpt_dir)
    start_epoch = 0
    global_step = 0
    best_val = 1e9
    latest = ckpt_mgr.load_latest()
    if latest is not None:
        model.load_state_dict(latest["model_state"])
        optimizer.load_state_dict(latest["optimizer_state"])
        if latest.get("scheduler_state"):
            scheduler.load_state_dict(latest["scheduler_state"])
        start_epoch = int(latest["epoch"]) + 1
        global_step = int(latest["global_step"])
        best_val = float(latest["best_val_metric"])

    def _rec_key(r: Dict[str, Any]) -> str:
        return f"{r['source']}|{r['image_path']}|{r.get('bbox_2d_xyxy')}"

    total_synth = sum(1 for r in train_3d if r["source"] == "blenderproc_synthetic")
    total_omni = sum(1 for r in train_3d if r["source"] == "omni3d")
    seen_synth: set = set()
    seen_omni: set = set()
    ratios = {"omni3d": 0.50, "blenderproc_synthetic": 0.50}

    for prev_ep in range(start_epoch):
        prev_ds = UniversalCornerDataset(train_3d, img_size=224, is_train=True, ratios=ratios, epoch=prev_ep)
        for r in prev_ds.samples:
            if r["source"] == "blenderproc_synthetic":
                seen_synth.add(_rec_key(r))
            elif r["source"] == "omni3d":
                seen_omni.add(_rec_key(r))

    history = []
    t0 = time.time()
    for ep in range(start_epoch, args.epochs):
        ep_t0 = time.time()
        train_ds = UniversalCornerDataset(train_3d, img_size=224, is_train=True, ratios=ratios, epoch=ep)
        for r in train_ds.samples:
            if r["source"] == "blenderproc_synthetic":
                seen_synth.add(_rec_key(r))
            elif r["source"] == "omni3d":
                seen_omni.add(_rec_key(r))
        train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=2)
        print(f"[ClassAgnostic Epoch {ep}] Starting {len(train_ds)} samples ({len(train_loader)} batches)...", flush=True)
        model.train()
        ep_loss = 0.0
        n_batches = 0
        for batch in train_loader:
            optimizer.zero_grad()
            c_p, v_p, o_p = model(batch["image"])
            loss, _ = criterion(c_p, v_p, o_p, batch["coords"], batch["vis"], batch["has_3d"], batch["obj_gt"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(tr_cfg["grad_clip_norm"]))
            optimizer.step()
            ep_loss += float(loss.item())
            n_batches += 1
            global_step += 1

        val_stats = _eval_split(model, criterion, val_3d)
        mean_val = val_stats["mean_sym_corner_err_norm"]
        scheduler.step(mean_val)
        is_best = mean_val < best_val
        if is_best:
            best_val = mean_val
        ckpt_mgr.save(
            model=model, optimizer=optimizer, scheduler=scheduler, scaler=None,
            epoch=ep, global_step=global_step, best_val=best_val,
            manifest_version="class_agnostic_3d_v1", processed_shards=[], cfg=cfg, is_best=is_best,
        )
        row = {
            "epoch": ep,
            "sample_count": len(train_ds),
            "source_distribution": dict(sorted(Counter(r["source"] for r in train_ds.samples).items())),
            "cumulative_unique_coverage": {
                "blenderproc_synthetic": f"{len(seen_synth)}/{total_synth}",
                "omni3d": f"{len(seen_omni)}/{total_omni}",
                "total": f"{len(seen_synth) + len(seen_omni)}/{len(train_3d)}",
            },
            "train_loss": round(ep_loss / max(1, n_batches), 5),
            "val_sym_corner_err": mean_val,
            "val_ordered_corner_err": val_stats["mean_ordered_corner_err_norm"],
            "val_edge_endpoint_norm": val_stats["mean_edge_endpoint_norm"],
            "val_edge_angle_deg": val_stats["mean_edge_angle_deg"],
            "val_invalid_topology_rate": val_stats["invalid_topology_rate"],
            "val_per_source_sym": val_stats["per_source_sym"],
            "val_per_source_ordered": val_stats["per_source_ordered"],
            "val_per_family_sym": val_stats["per_category_sym"],
            "uncertain_vis_rate": val_stats["uncertain_vis_rate"],
            "elapsed_s": round(time.time() - ep_t0, 1),
        }
        history.append(row)
        print(f"[ClassAgnostic Epoch {ep}] {json.dumps(row)}", flush=True)

    best_st = torch.load(ckpt_mgr.best_path, map_location="cpu", weights_only=False)
    model.load_state_dict(best_st["model_state"])
    test_stats = _eval_split(model, criterion, test_3d)
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "transfer_audit": transfer_audit,
        "elapsed_cpu_hours": round((time.time() - t0) / 3600.0, 4),
        "best_val_corner_err": round(best_val, 5),
        "locked_test_eval": test_stats,
        "history": history,
    }
    rep_p = Path(cfg["paths"]["reports_dir"]) / "class_agnostic_3d_training_report.json"
    rep_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("CLASS_AGNOSTIC_TRAINING_COMPLETE:", json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
