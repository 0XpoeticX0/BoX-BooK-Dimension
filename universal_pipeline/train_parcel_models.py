"""
Approved Full Parcel-Model Training Script:
  1. Model A: YOLO11n initialized from official COCO pretrained yolo11n.pt
     trained on audited yolo_parcel_workspace (0: rectangular_package, + hard negatives).
  2. Model B: Spatial DSNT (Session 5 + Session 6 initialization) trained strictly
     on audited parcel_train/val 3D manifests (zero books/laptops).
  3. Locked parcel_test_manifest.json is evaluated ONLY ONCE after training & model selection.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader

from universal_pipeline.config import load_config
from universal_pipeline.models import UniversalEdgeAwareLoss, load_universal_from_session6
from universal_pipeline.trainer import CheckpointManager, UniversalCornerDataset


def _verify_test_lock(manifests_dir: Path) -> None:
    lock_p = manifests_dir / "parcel_test_manifest.lock.json"
    test_p = manifests_dir / "parcel_test_manifest.json"
    lock = json.loads(lock_p.read_text(encoding="utf-8"))
    actual_sha = hashlib.sha256(test_p.read_bytes()).hexdigest()
    if lock.get("sha256") != actual_sha:
        raise RuntimeError(f"Locked test manifest SHA-256 mismatch! Expected {lock.get('sha256')}, got {actual_sha}")


def _ram_avail_gb() -> float:
    try:
        import psutil
        return round(psutil.virtual_memory().available / (1024 ** 3), 2)
    except Exception:
        return -1.0


def train_yolo_parcel(cfg: Dict[str, Any], epochs: int = 8) -> Dict[str, Any]:
    from ultralytics import YOLO

    ws = Path(cfg["paths"]["data_root"]) / "yolo_parcel_workspace"
    official_pt = Path(cfg["paths"]["workspace_root"]) / "yolo11n.pt"
    if not official_pt.exists():
        raise FileNotFoundError(f"Official COCO pretrained yolo11n.pt not found at {official_pt}")

    ckpt_root = Path(cfg["paths"]["checkpoints_dir"])
    run_dir = ckpt_root / "yolo11n_parcel"
    last_pt = run_dir / "weights" / "last.pt"
    best_pt = run_dir / "weights" / "best.pt"
    results_csv = run_dir / "results.csv"

    # If YOLO already completed >= epochs, preserve weights and do NOT re-train or re-run test
    if best_pt.exists() and results_csv.exists():
        import csv as _csv
        with results_csv.open("r", encoding="utf-8") as f:
            rows = list(_csv.DictReader(f))
        if len(rows) >= epochs:
            last_row = rows[-1]
            best_row = max(rows, key=lambda r: float(r.get("metrics/mAP50-95(B)", 0.0)))
            print(f"[YOLO11n] Already completed {len(rows)}/{epochs} epochs; preserving {best_pt}.", flush=True)
            return {
                "init_weights": str(official_pt),
                "best_pt": str(best_pt),
                "completed_epochs": len(rows),
                "val_metrics": {
                    "precision": round(float(best_row.get("metrics/precision(B)", 0.0)), 4),
                    "recall": round(float(best_row.get("metrics/recall(B)", 0.0)), 4),
                    "mAP50": round(float(best_row.get("metrics/mAP50(B)", 0.0)), 4),
                    "mAP50_95": round(float(best_row.get("metrics/mAP50-95(B)", 0.0)), 4),
                },
                "note": "Preserved completed 8-epoch YOLO11n checkpoint without retraining or re-evaluating test.",
            }

    resume_flag = last_pt.exists()
    init_weights = str(last_pt) if resume_flag else str(official_pt)

    print(f"[YOLO11n] Starting from {init_weights} (resume={resume_flag}) for {epochs} epochs...", flush=True)
    t0 = time.time()
    model = YOLO(init_weights)
    res = model.train(
        data=str(ws / "data.yaml"),
        epochs=epochs,
        imgsz=320,
        batch=16,
        device="cpu",
        workers=4,
        optimizer="AdamW",
        lr0=0.001,
        patience=5,
        project=str(ckpt_root),
        name="yolo11n_parcel",
        exist_ok=True,
        resume=resume_flag,
        plots=True,
        verbose=True,
    )
    elapsed_h = round((time.time() - t0) / 3600.0, 4)
    best_pt = run_dir / "weights" / "best.pt"
    best_model = YOLO(str(best_pt)) if best_pt.exists() else model

    val_res = best_model.val(data=str(ws / "data.yaml"), split="val", imgsz=320, device="cpu", verbose=False)
    test_res = best_model.val(data=str(ws / "data.yaml"), split="test", imgsz=320, device="cpu", verbose=False)

    def _extract_metrics(vr: Any) -> Dict[str, float]:
        rd = getattr(vr, "results_dict", {}) or {}
        return {
            "precision": round(float(rd.get("metrics/precision(B)", 0.0)), 4),
            "recall": round(float(rd.get("metrics/recall(B)", 0.0)), 4),
            "mAP50": round(float(rd.get("metrics/mAP50(B)", 0.0)), 4),
            "mAP50_95": round(float(rd.get("metrics/mAP50-95(B)", 0.0)), 4),
        }

    return {
        "init_weights": str(official_pt),
        "best_pt": str(best_pt),
        "elapsed_cpu_hours": elapsed_h,
        "val_metrics": _extract_metrics(val_res),
        "locked_test_metrics": _extract_metrics(test_res),
    }


def _eval_dsnt_split(model: torch.nn.Module, samples: List[Dict[str, Any]]) -> Dict[str, Any]:
    ds = UniversalCornerDataset(samples, img_size=224, is_train=False)
    loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=0)
    model.eval()
    all_errs: List[float] = []
    by_src: Dict[str, List[float]] = defaultdict(list)
    idx_offset = 0
    with torch.no_grad():
        for batch in loader:
            c_p, _, _, _, _ = model(batch["image"])
            errs = torch.norm(c_p - batch["coords"], dim=-1).mean(dim=-1).cpu().numpy()
            for e in errs:
                all_errs.append(float(e))
                src = samples[idx_offset]["source"]
                by_src[src].append(float(e))
                idx_offset += 1
    return {
        "count": len(all_errs),
        "mean_corner_err_norm": round(float(np.mean(all_errs)) if all_errs else 0.0, 5),
        "per_source_corner_err_norm": {k: round(float(np.mean(v)), 5) for k, v in sorted(by_src.items())},
    }


def train_dsnt_parcel(cfg: Dict[str, Any], epochs: int = 8) -> Dict[str, Any]:
    manifests_dir = Path(cfg["paths"]["manifests_dir"])
    train_all = json.loads((manifests_dir / "parcel_train_manifest.json").read_text(encoding="utf-8"))["samples"]
    val_all = json.loads((manifests_dir / "parcel_val_manifest.json").read_text(encoding="utf-8"))["samples"]
    test_all = json.loads((manifests_dir / "parcel_test_manifest.json").read_text(encoding="utf-8"))["samples"]

    train_3d = [r for r in train_all if r.get("has_3d_corners", False)]
    val_3d = [r for r in val_all if r.get("has_3d_corners", False)]
    test_3d = [r for r in test_all if r.get("has_3d_corners", False)]

    baselines = cfg["paths"]["baselines"]
    model, transfer_audit = load_universal_from_session6(
        Path(baselines["session_05_ckpt"]), Path(baselines["session_06_ckpt"]), device="cpu"
    )
    tr_cfg = cfg["training"]
    optimizer = torch.optim.AdamW([
        {"params": model.features.parameters(), "lr": float(tr_cfg["lr_backbone"])},
        {"params": model.spatial_head.parameters(), "lr": float(tr_cfg["lr_head"])},
        {"params": model.objectness_head.parameters(), "lr": float(tr_cfg["lr_head"])},
    ], weight_decay=float(tr_cfg["weight_decay"]))
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3, min_lr=1e-6)
    criterion = UniversalEdgeAwareLoss(tr_cfg["edge_loss_weights"])

    ckpt_dir = Path(cfg["paths"]["checkpoints_dir"]) / "parcel_dsnt"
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

    from collections import Counter as _Counter

    def _rec_key(r: Dict[str, Any]) -> str:
        return f"{r['source']}|{r['image_path']}|{r.get('bbox_2d_xyxy')}"

    total_synth = sum(1 for r in train_3d if r["source"] == "blenderproc_synthetic")
    total_omni = sum(1 for r in train_3d if r["source"] == "omni3d")
    seen_synth: set = set()
    seen_omni: set = set()
    for prev_ep in range(start_epoch):
        prev_ds = UniversalCornerDataset(
            train_3d,
            img_size=224,
            is_train=True,
            ratios={"omni3d": 0.45, "blenderproc_synthetic": 0.55},
            epoch=prev_ep,
        )
        for r in prev_ds.samples:
            if r["source"] == "blenderproc_synthetic":
                seen_synth.add(_rec_key(r))
            elif r["source"] == "omni3d":
                seen_omni.add(_rec_key(r))

    history = []
    t_start = time.time()
    no_improve = 0
    for ep in range(start_epoch, epochs):
        ep_t0 = time.time()
        train_ds = UniversalCornerDataset(
            train_3d,
            img_size=224,
            is_train=True,
            ratios={"omni3d": 0.45, "blenderproc_synthetic": 0.55},
            epoch=ep,
        )
        src_dist = dict(sorted(_Counter(r["source"] for r in train_ds.samples).items()))
        ep_unique_synth = set()
        for r in train_ds.samples:
            if r["source"] == "blenderproc_synthetic":
                k = _rec_key(r)
                ep_unique_synth.add(k)
                seen_synth.add(k)
            elif r["source"] == "omni3d":
                seen_omni.add(_rec_key(r))
        train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=2)

        model.train()
        ep_loss = 0.0
        n_batches = 0
        for batch in train_loader:
            optimizer.zero_grad()
            c_p, v_p, _, _, o_p = model(batch["image"])
            loss, _ = criterion(c_p, v_p, o_p, batch["coords"], batch["vis"], batch["has_3d"], batch["obj_gt"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(tr_cfg["grad_clip_norm"]))
            optimizer.step()
            ep_loss += float(loss.item())
            n_batches += 1
            global_step += 1

        val_stats = _eval_dsnt_split(model, val_3d)
        mean_val = val_stats["mean_corner_err_norm"]
        scheduler.step(mean_val)
        is_best = mean_val < best_val
        if is_best:
            best_val = mean_val
            no_improve = 0
        else:
            no_improve += 1

        ckpt_mgr.save(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=None,
            epoch=ep,
            global_step=global_step,
            best_val=best_val,
            manifest_version="parcel_v1",
            processed_shards=[],
            cfg=cfg,
            is_best=is_best,
        )
        ep_s = max(1.0, time.time() - ep_t0)
        throughput = round(len(train_ds) / ep_s, 1)
        row = {
            "epoch": ep,
            "sample_count": len(train_ds),
            "source_distribution": src_dist,
            "epoch_unique_synthetic": len(ep_unique_synth),
            "cumulative_unique_coverage": {
                "blenderproc_synthetic": f"{len(seen_synth)}/{total_synth}",
                "omni3d": f"{len(seen_omni)}/{total_omni}",
                "total": f"{len(seen_synth) + len(seen_omni)}/{len(train_3d)}",
            },
            "train_loss": round(ep_loss / max(1, n_batches), 5),
            "val_corner_err": mean_val,
            "val_by_source": val_stats["per_source_corner_err_norm"],
            "throughput_samples_s": throughput,
            "ram_avail_gb": _ram_avail_gb(),
        }
        history.append(row)
        print(f"[DSNT Epoch {ep}] {json.dumps(row)}", flush=True)
        if no_improve >= 5:
            break

    # Load best checkpoint for final locked-test evaluation & export
    best_st = torch.load(ckpt_mgr.best_path, map_location="cpu", weights_only=False)
    model.load_state_dict(best_st["model_state"])
    test_stats = _eval_dsnt_split(model, test_3d)

    exp_dir = ckpt_dir / "exported"
    exp_dir.mkdir(parents=True, exist_ok=True)
    dummy = torch.randn(1, 3, 224, 224)
    ts_path = exp_dir / "parcel_boxcorner_spatial_ts.pt"
    onnx_path = exp_dir / "parcel_boxcorner_spatial.onnx"
    torch.jit.trace(model.eval(), dummy).save(str(ts_path))
    torch.onnx.export(
        model.eval(), dummy, str(onnx_path),
        input_names=["image"],
        output_names=["corners", "vis_prob", "cat_logits", "box_prob", "objectness_logit"],
        opset_version=17, dynamo=False,
    )

    return {
        "transfer_audit": transfer_audit,
        "elapsed_cpu_hours": round((time.time() - t_start) / 3600.0, 4),
        "best_val_corner_err": round(best_val, 5),
        "locked_test_eval": test_stats,
        "history": history,
        "exports": {"torchscript": str(ts_path), "onnx": str(onnx_path)},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--yolo-epochs", type=int, default=8)
    parser.add_argument("--dsnt-epochs", type=int, default=8)
    args = parser.parse_args()

    cfg = load_config(r"E:\Compitation\config_20gb.yaml")
    torch.set_num_threads(max(4, (os.cpu_count() or 12) - 2))
    _verify_test_lock(Path(cfg["paths"]["manifests_dir"]))

    yolo_res = train_yolo_parcel(cfg, epochs=args.yolo_epochs)
    dsnt_res = train_dsnt_parcel(cfg, epochs=args.dsnt_epochs)

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "yolo11n_parcel": yolo_res,
        "spatial_dsnt_parcel": dsnt_res,
    }
    rep_p = Path(cfg["paths"]["reports_dir"]) / "parcel_final_training_report.json"
    rep_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("TRAINING_COMPLETE:", json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
