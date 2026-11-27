"""
src/training/train_box_corner_net.py
===================================
Training pipeline for BoxCornerNet:
1. Trains on combined Objectron, synthetic packages, and negative clutter scenes.
2. Optimizes multi-task loss (BCE classification + SmoothL1 corners + geometric cuboid constraint).
3. Evaluates accuracy, corner MAE, and false positive rejection rate.
4. Exports PyTorch (.pt) and ONNX (.onnx) checkpoints for deployment.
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
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.training.box_corner_net import BoxCornerNet
from src.training.dataset import BoxCornerDataset

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] [%(levelname)s] %(message)s")
logger = logging.getLogger("train_box_corner_net")


def compute_geometric_loss(pred_corners: torch.Tensor) -> torch.Tensor:
    """Enforce parallel opposing edge constraints of 3D cuboid perspective projections."""
    # pred_corners: (B, 16) -> (B, 8, 2)
    B = pred_corners.shape[0]
    C = pred_corners.view(B, 8, 2)

    # Opposite edges in front quad: (0->1) vs (3->2)
    e01 = C[:, 1] - C[:, 0]
    e32 = C[:, 2] - C[:, 3]
    loss_front = torch.mean(torch.sum((e01 - e32) ** 2, dim=-1))

    # Opposite edges in back quad: (4->5) vs (7->6)
    e45 = C[:, 5] - C[:, 4]
    e76 = C[:, 6] - C[:, 7]
    loss_back = torch.mean(torch.sum((e45 - e76) ** 2, dim=-1))

    # Opposite vertical edges: (0->3) vs (1->2)
    e03 = C[:, 3] - C[:, 0]
    e12 = C[:, 2] - C[:, 1]
    loss_vert = torch.mean(torch.sum((e03 - e12) ** 2, dim=-1))

    return loss_front + loss_back + loss_vert


def train_model(
    epochs: int = 15,
    batch_size: int = 32,
    lr: float = 1.2e-3,
    output_dir: str = "checkpoints",
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Training device: %s", device)

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # 1. Prepare Datasets
    objectron_dir = str(PROJECT_ROOT / "data" / "objectron")
    logger.info("Loading training and validation datasets...")
    train_ds = BoxCornerDataset(num_samples=1800, objectron_dir=objectron_dir, is_val=False)
    val_ds = BoxCornerDataset(num_samples=350, objectron_dir=objectron_dir, is_val=True)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    # 2. Initialize Model
    model = BoxCornerNet(pretrained=True).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    criterion_cls = nn.BCEWithLogitsLoss()
    criterion_reg = nn.SmoothL1Loss(reduction="none")

    best_val_loss = float("inf")
    best_pt_path = out_path / "box_corner_net.pt"

    start_time = time.time()
    logger.info("Starting training for %d epochs...", epochs)

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        train_cls_correct = 0
        train_total = 0

        for batch in train_loader:
            imgs = batch["image"].to(device)
            is_box = batch["is_box"].to(device)
            gt_bbox = batch["bbox"].to(device)
            gt_corners = batch["corners"].to(device)
            gt_dims = batch["dims"].to(device)

            optimizer.zero_grad()
            preds = model(imgs)

            # 1. Classification loss
            l_cls = criterion_cls(preds["is_box_logit"], is_box)

            # 2. Regression losses (only for positive box samples)
            pos_mask = (is_box > 0.5).float()
            num_pos = torch.clamp(pos_mask.sum(), min=1.0)

            l_bbox = (criterion_reg(preds["bbox"], gt_bbox).mean(dim=-1) * pos_mask).sum() / num_pos
            l_corners_raw = (criterion_reg(preds["corners"], gt_corners).mean(dim=-1) * pos_mask).sum() / num_pos
            l_geom = compute_geometric_loss(preds["corners"]) if pos_mask.sum() > 0 else torch.tensor(0.0, device=device)
            l_dims = (criterion_reg(preds["dims"], gt_dims).mean(dim=-1) * pos_mask).sum() / num_pos

            total_loss = l_cls * 1.5 + l_bbox * 2.0 + l_corners_raw * 4.0 + l_geom * 0.5 + l_dims * 1.0

            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            train_loss += total_loss.item() * len(imgs)
            pred_binary = (preds["is_box_prob"] > 0.5).float()
            train_cls_correct += (pred_binary == is_box).sum().item()
            train_total += len(imgs)

        scheduler.step()

        # Validation step
        model.eval()
        val_loss = 0.0
        val_cls_correct = 0
        val_total = 0
        val_corner_err = 0.0
        val_pos_count = 0
        val_fp_count = 0
        val_neg_count = 0

        with torch.no_grad():
            for batch in val_loader:
                imgs = batch["image"].to(device)
                is_box = batch["is_box"].to(device)
                gt_bbox = batch["bbox"].to(device)
                gt_corners = batch["corners"].to(device)
                gt_dims = batch["dims"].to(device)

                preds = model(imgs)
                l_cls = criterion_cls(preds["is_box_logit"], is_box)
                pos_mask = (is_box > 0.5).float()
                num_pos = torch.clamp(pos_mask.sum(), min=1.0)

                l_bbox = (criterion_reg(preds["bbox"], gt_bbox).mean(dim=-1) * pos_mask).sum() / num_pos
                l_corners_raw = (criterion_reg(preds["corners"], gt_corners).mean(dim=-1) * pos_mask).sum() / num_pos
                l_geom = compute_geometric_loss(preds["corners"]) if pos_mask.sum() > 0 else torch.tensor(0.0, device=device)
                l_dims = (criterion_reg(preds["dims"], gt_dims).mean(dim=-1) * pos_mask).sum() / num_pos

                batch_vloss = l_cls * 1.5 + l_bbox * 2.0 + l_corners_raw * 4.0 + l_geom * 0.5 + l_dims * 1.0
                val_loss += batch_vloss.item() * len(imgs)

                pred_binary = (preds["is_box_prob"] > 0.5).float()
                val_cls_correct += (pred_binary == is_box).sum().item()
                val_total += len(imgs)

                # Corner error on positives
                for i in range(len(is_box)):
                    if is_box[i] > 0.5:
                        err = torch.abs(preds["corners"][i] - gt_corners[i]).mean().item()
                        val_corner_err += err
                        val_pos_count += 1
                    else:
                        val_neg_count += 1
                        if pred_binary[i] > 0.5:
                            val_fp_count += 1

        avg_train_loss = train_loss / train_total
        avg_val_loss = val_loss / val_total
        val_acc = (val_cls_correct / val_total) * 100.0
        val_mae_corner = (val_corner_err / max(1, val_pos_count)) * 224.0  # in pixels on 224x224
        fp_rate = (val_fp_count / max(1, val_neg_count)) * 100.0

        logger.info(
            f"Epoch [{epoch:02d}/{epochs:02d}] "
            f"Train Loss: {avg_train_loss:.4f} | "
            f"Val Loss: {avg_val_loss:.4f} | "
            f"Val Cls Acc: {val_acc:.1f}% | "
            f"Corner MAE: {val_mae_corner:.1f} px | "
            f"False Pos Rate: {fp_rate:.1f}%"
        )

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "val_loss": avg_val_loss,
                    "val_acc": val_acc,
                    "corner_mae_px": val_mae_corner,
                },
                str(best_pt_path),
            )
            logger.info(" Saved new best model checkpoint to %s", best_pt_path)

    elapsed = time.time() - start_time
    logger.info("Training complete in %.1f seconds.", elapsed)

    # 3. Export to ONNX
    onnx_path = out_path / "box_corner_net.onnx"
    try:
        model.eval()
        dummy_input = torch.randn(1, 3, 224, 224, device=device)
        torch.onnx.export(
            model,
            dummy_input,
            str(onnx_path),
            input_names=["image"],
            output_names=["is_box_logit", "is_box_prob", "bbox", "corners", "dims"],
            opset_version=14,
            dynamic_axes={"image": {0: "batch_size"}},
        )
        logger.info(" Exported ONNX model to %s (%.1f MB)", onnx_path, onnx_path.stat().st_size / (1024 * 1024))
    except Exception as e:
        logger.warning("Could not export ONNX: %s", e)

    return model, best_pt_path


if __name__ == "__main__":
    train_model(epochs=15, batch_size=32, lr=1.2e-3)
