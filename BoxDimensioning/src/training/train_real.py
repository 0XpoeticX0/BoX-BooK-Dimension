"""
src/training/train_real.py
==========================
Train BoxCornerNet on real-life Objectron video frames.
Uses RealLifeBoxDataset with:
  - ALL downloaded Objectron MOV files (no limit)
  - Real background negatives from edge crops
  - Focal loss to prevent positive-class collapse
  - 25 epochs with cosine LR schedule

Usage:
  cd E:\Compitation
  python BoxDimensioning\src\training\train_real.py
"""
from __future__ import annotations

import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.training.box_corner_net import BoxCornerNet
from src.training.dataset_real import RealLifeBoxDataset

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("train_real")


# -------------------------------------------------------------------------
# Focal loss (γ=2) to prevent collapse on easy positives
# -------------------------------------------------------------------------

def focal_bce_loss(logits: torch.Tensor, targets: torch.Tensor,
                   gamma: float = 2.0, alpha: float = 0.6) -> torch.Tensor:
    """Binary focal loss with class-balancing alpha."""
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    prob = torch.sigmoid(logits)
    # p_t = prob for positive, (1-prob) for negative
    p_t = targets * prob + (1 - targets) * (1 - prob)
    alpha_t = targets * alpha + (1 - targets) * (1 - alpha)
    focal_weight = alpha_t * (1 - p_t) ** gamma
    return (focal_weight * bce).mean()


def compute_geometric_loss(pred_corners: torch.Tensor) -> torch.Tensor:
    """Enforce parallel opposing edges of the projected cuboid."""
    B = pred_corners.shape[0]
    C = pred_corners.view(B, 8, 2)
    e01 = C[:, 1] - C[:, 0]; e32 = C[:, 2] - C[:, 3]
    e45 = C[:, 5] - C[:, 4]; e76 = C[:, 6] - C[:, 7]
    e03 = C[:, 3] - C[:, 0]; e12 = C[:, 2] - C[:, 1]
    return (
        torch.mean(torch.sum((e01 - e32) ** 2, dim=-1)) +
        torch.mean(torch.sum((e45 - e76) ** 2, dim=-1)) +
        torch.mean(torch.sum((e03 - e12) ** 2, dim=-1))
    )


# -------------------------------------------------------------------------
# Training
# -------------------------------------------------------------------------

def train(
    epochs: int = 25,
    batch_size: int = 32,
    lr: float = 8e-4,
    negative_ratio: float = 0.45,
    output_dir: str = "checkpoints",
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Device: %s", device)

    out_path = PROJECT_ROOT / output_dir
    out_path.mkdir(parents=True, exist_ok=True)

    objectron_dir = str(PROJECT_ROOT / "data" / "objectron")

    logger.info("Building datasets (loading all MOV files)...")
    # Train: 3000 samples
    train_ds = RealLifeBoxDataset(
        num_samples=3000,
        objectron_dir=objectron_dir,
        negative_ratio=negative_ratio,
        is_val=False,
    )
    # Validation: 600 samples
    val_ds = RealLifeBoxDataset(
        num_samples=600,
        objectron_dir=objectron_dir,
        negative_ratio=negative_ratio,
        is_val=True,
    )

    logger.info("Positive frames in pool: %d", len(train_ds.real_frames))
    logger.info("Negative crops in pool: %d", len(train_ds.neg_frames))

    if len(train_ds.real_frames) < 50:
        logger.error(
            "Too few real frames (%d). Download more Objectron sequences first:\n"
            "  python BoxDimensioning\\data\\download_objectron.py "
            "--categories cereal_box book shoe --split test --limit 20",
            len(train_ds.real_frames),
        )
        return None, None

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model = BoxCornerNet(pretrained=True).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=5e-6)
    criterion_reg = nn.SmoothL1Loss(reduction="none")

    best_val_loss = float("inf")
    best_path = out_path / "box_corner_net.pt"
    start = time.time()

    logger.info("Starting training: %d epochs, batch=%d, lr=%.1e, neg_ratio=%.2f",
                epochs, batch_size, lr, negative_ratio)

    for epoch in range(1, epochs + 1):
        # ---- TRAIN ----
        model.train()
        t_loss, t_correct, t_total = 0.0, 0, 0
        t_tp, t_tn, t_fp, t_fn = 0, 0, 0, 0

        for batch in train_loader:
            imgs    = batch["image"].to(device)
            is_box  = batch["is_box"].to(device)
            gt_bbox = batch["bbox"].to(device)
            gt_corn = batch["corners"].to(device)
            gt_dims = batch["dims"].to(device)

            optimizer.zero_grad()
            preds = model(imgs)

            l_cls  = focal_bce_loss(preds["is_box_logit"], is_box)
            pos_mask = (is_box > 0.5).float()
            num_pos  = torch.clamp(pos_mask.sum(), min=1.0)

            l_bbox = (criterion_reg(preds["bbox"], gt_bbox).mean(-1) * pos_mask).sum() / num_pos
            l_corn = (criterion_reg(preds["corners"], gt_corn).mean(-1) * pos_mask).sum() / num_pos
            l_geom = compute_geometric_loss(preds["corners"]) if pos_mask.sum() > 0 else torch.tensor(0.0, device=device)
            l_dims = (criterion_reg(preds["dims"], gt_dims).mean(-1) * pos_mask).sum() / num_pos

            loss = l_cls * 2.0 + l_bbox * 1.5 + l_corn * 3.5 + l_geom * 0.4 + l_dims * 0.8
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

            t_loss += loss.item() * len(imgs)
            pred_bin = (preds["is_box_prob"] > 0.5).float()
            t_correct += (pred_bin == is_box).sum().item()
            t_total += len(imgs)

            # Per-class counts
            pos_gt = (is_box > 0.5)
            neg_gt = ~pos_gt
            t_tp += (pred_bin[pos_gt] > 0.5).sum().item()
            t_fn += (pred_bin[pos_gt] <= 0.5).sum().item()
            t_tn += (pred_bin[neg_gt] <= 0.5).sum().item()
            t_fp += (pred_bin[neg_gt] > 0.5).sum().item()

        scheduler.step()

        # ---- VALIDATE ----
        model.eval()
        v_loss, v_correct, v_total = 0.0, 0, 0
        v_tp, v_tn, v_fp, v_fn = 0, 0, 0, 0
        v_corner_err, v_pos = 0.0, 0

        with torch.no_grad():
            for batch in val_loader:
                imgs    = batch["image"].to(device)
                is_box  = batch["is_box"].to(device)
                gt_bbox = batch["bbox"].to(device)
                gt_corn = batch["corners"].to(device)
                gt_dims = batch["dims"].to(device)

                preds    = model(imgs)
                l_cls    = focal_bce_loss(preds["is_box_logit"], is_box)
                pos_mask = (is_box > 0.5).float()
                num_pos  = torch.clamp(pos_mask.sum(), min=1.0)

                l_bbox   = (criterion_reg(preds["bbox"], gt_bbox).mean(-1) * pos_mask).sum() / num_pos
                l_corn   = (criterion_reg(preds["corners"], gt_corn).mean(-1) * pos_mask).sum() / num_pos
                l_geom   = compute_geometric_loss(preds["corners"]) if pos_mask.sum() > 0 else torch.tensor(0.0, device=device)
                l_dims   = (criterion_reg(preds["dims"], gt_dims).mean(-1) * pos_mask).sum() / num_pos

                v_loss   += (l_cls * 2.0 + l_bbox * 1.5 + l_corn * 3.5 + l_geom * 0.4 + l_dims * 0.8).item() * len(imgs)

                pred_bin = (preds["is_box_prob"] > 0.5).float()
                v_correct += (pred_bin == is_box).sum().item()
                v_total += len(imgs)

                pos_gt = (is_box > 0.5)
                neg_gt = ~pos_gt
                v_tp += (pred_bin[pos_gt] > 0.5).sum().item()
                v_fn += (pred_bin[pos_gt] <= 0.5).sum().item()
                v_tn += (pred_bin[neg_gt] <= 0.5).sum().item()
                v_fp += (pred_bin[neg_gt] > 0.5).sum().item()

                for i in range(len(is_box)):
                    if is_box[i] > 0.5:
                        v_corner_err += torch.abs(preds["corners"][i] - gt_corn[i]).mean().item()
                        v_pos += 1

        avg_t  = t_loss / t_total
        avg_v  = v_loss / v_total
        v_acc  = v_correct / v_total * 100
        t_acc  = t_correct / t_total * 100
        tpr    = v_tp / max(1, v_tp + v_fn) * 100  # True Positive Rate (sensitivity)
        tnr    = v_tn / max(1, v_tn + v_fp) * 100  # True Negative Rate (specificity)
        c_mae  = v_corner_err / max(1, v_pos) * 224

        logger.info(
            f"[{epoch:02d}/{epochs}] "
            f"TrLoss={avg_t:.4f} ValLoss={avg_v:.4f} "
            f"TrAcc={t_acc:.1f}% ValAcc={v_acc:.1f}% "
            f"TPR={tpr:.1f}% TNR={tnr:.1f}% "
            f"CornerMAE={c_mae:.1f}px"
        )

        if avg_v < best_val_loss:
            best_val_loss = avg_v
            torch.save({
                "model_state_dict": model.state_dict(),
                "epoch": epoch,
                "val_loss": avg_v,
                "val_acc": v_acc,
                "tpr": tpr,
                "tnr": tnr,
                "corner_mae_px": c_mae,
            }, str(best_path))
            logger.info("  ✓ Saved best checkpoint (epoch %d, valAcc=%.1f%%, TPR=%.1f%%, TNR=%.1f%%)",
                        epoch, v_acc, tpr, tnr)

    elapsed = time.time() - start
    logger.info("Training complete in %.1f s (%.1f min)", elapsed, elapsed / 60)

    # Export ONNX
    onnx_path = out_path / "box_corner_net.onnx"
    try:
        model.eval()
        dummy = torch.randn(1, 3, 224, 224, device=device)
        torch.onnx.export(
            model, dummy, str(onnx_path),
            input_names=["image"],
            output_names=["is_box_logit", "is_box_prob", "bbox", "corners", "dims"],
            opset_version=14,
            dynamic_axes={"image": {0: "batch_size"}},
        )
        logger.info("ONNX exported to %s (%.1f MB)", onnx_path, onnx_path.stat().st_size / 1e6)
    except Exception as e:
        logger.warning("ONNX export failed: %s", e)

    return model, best_path


if __name__ == "__main__":
    train(epochs=25, batch_size=32, lr=8e-4, negative_ratio=0.45)
