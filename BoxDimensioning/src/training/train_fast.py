"""
src/training/train_fast.py
==========================
Fast BoxCornerNet trainer using pre-extracted JPEG frames.
Run scripts/extract_frames.py first.

Usage:
  cd E:\Compitation
  python BoxDimensioning\src\training\train_fast.py
"""
from __future__ import annotations

import logging
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.training.box_corner_net import BoxCornerNet
from src.training.dataset_fast import FastBoxDataset

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("train_fast")


def focal_bce_loss(logits, targets, gamma=2.0, alpha=0.6):
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    prob = torch.sigmoid(logits)
    p_t = targets * prob + (1 - targets) * (1 - prob)
    alpha_t = targets * alpha + (1 - targets) * (1 - alpha)
    return (alpha_t * (1 - p_t) ** gamma * bce).mean()


def geo_loss(pred_corners):
    B = pred_corners.shape[0]
    C = pred_corners.view(B, 8, 2)
    e01=C[:,1]-C[:,0]; e32=C[:,2]-C[:,3]
    e45=C[:,5]-C[:,4]; e76=C[:,6]-C[:,7]
    e03=C[:,3]-C[:,0]; e12=C[:,2]-C[:,1]
    return (torch.mean(torch.sum((e01-e32)**2,-1)) +
            torch.mean(torch.sum((e45-e76)**2,-1)) +
            torch.mean(torch.sum((e03-e12)**2,-1)))


def train(epochs=25, batch_size=32, lr=8e-4, neg_ratio=0.45):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Device: %s", device)

    frames_dir = str(PROJECT_ROOT / "data" / "frames")
    logger.info("Loading dataset from %s ...", frames_dir)

    train_ds = FastBoxDataset(num_samples=4000, negative_ratio=neg_ratio, is_val=False, frames_dir=frames_dir)
    val_ds   = FastBoxDataset(num_samples=800,  negative_ratio=neg_ratio, is_val=True,  frames_dir=frames_dir)
    logger.info("Train pos=%d neg=%d | Val pos=%d neg=%d",
                len(train_ds.pos_paths), len(train_ds.neg_paths),
                len(val_ds.pos_paths),   len(val_ds.neg_paths))

    if len(train_ds.pos_paths) < 50:
        logger.error("Need at least 50 positive frames. Run extract_frames.py first.")
        return None, None

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=0)

    model = BoxCornerNet(pretrained=True).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=5e-6)
    reg_loss  = nn.SmoothL1Loss(reduction="none")

    best_val = float("inf")
    best_path = PROJECT_ROOT / "checkpoints" / "box_corner_net.pt"
    best_path.parent.mkdir(exist_ok=True)
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        # ---- TRAIN ----
        model.train()
        tl, tc, tt = 0.0, 0, 0
        tp, fn, tn, fp = 0, 0, 0, 0

        for batch in train_loader:
            imgs  = batch["image"].to(device)
            isbox = batch["is_box"].to(device)
            gbbox = batch["bbox"].to(device)
            gcorn = batch["corners"].to(device)
            gdims = batch["dims"].to(device)

            optimizer.zero_grad()
            p = model(imgs)

            lcls = focal_bce_loss(p["is_box_logit"], isbox)
            pmask = (isbox > 0.5).float()
            np_   = pmask.sum().clamp(min=1)
            lbox  = (reg_loss(p["bbox"],   gbbox).mean(-1) * pmask).sum() / np_
            lcorn = (reg_loss(p["corners"],gcorn).mean(-1) * pmask).sum() / np_
            lgeo  = geo_loss(p["corners"]) if pmask.sum() > 0 else torch.tensor(0., device=device)
            ldims = (reg_loss(p["dims"],   gdims).mean(-1) * pmask).sum() / np_

            loss = lcls*2.0 + lbox*1.5 + lcorn*3.5 + lgeo*0.4 + ldims*0.8
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

            pb = (p["is_box_prob"] > 0.5).float()
            tl += loss.item() * len(imgs); tc += (pb==isbox).sum().item(); tt += len(imgs)
            pg = isbox > 0.5; ng = ~pg
            tp += (pb[pg] > 0.5).sum().item(); fn += (pb[pg] <= 0.5).sum().item()
            tn += (pb[ng] <= 0.5).sum().item(); fp += (pb[ng] > 0.5).sum().item()

        scheduler.step()

        # ---- VAL ----
        model.eval()
        vl, vc, vt = 0.0, 0, 0
        vtp, vfn, vtn, vfp = 0, 0, 0, 0
        vcerr, vnp = 0.0, 0

        with torch.no_grad():
            for batch in val_loader:
                imgs  = batch["image"].to(device)
                isbox = batch["is_box"].to(device)
                gbbox = batch["bbox"].to(device)
                gcorn = batch["corners"].to(device)
                gdims = batch["dims"].to(device)

                p     = model(imgs)
                lcls  = focal_bce_loss(p["is_box_logit"], isbox)
                pmask = (isbox > 0.5).float()
                np_   = pmask.sum().clamp(min=1)
                lbox  = (reg_loss(p["bbox"],   gbbox).mean(-1) * pmask).sum() / np_
                lcorn = (reg_loss(p["corners"],gcorn).mean(-1) * pmask).sum() / np_
                lgeo  = geo_loss(p["corners"]) if pmask.sum() > 0 else torch.tensor(0., device=device)
                ldims = (reg_loss(p["dims"],   gdims).mean(-1) * pmask).sum() / np_

                vl += (lcls*2+lbox*1.5+lcorn*3.5+lgeo*0.4+ldims*0.8).item() * len(imgs)
                pb  = (p["is_box_prob"] > 0.5).float()
                vc += (pb==isbox).sum().item(); vt += len(imgs)
                pg  = isbox > 0.5; ng = ~pg
                vtp += (pb[pg]>0.5).sum().item(); vfn += (pb[pg]<=0.5).sum().item()
                vtn += (pb[ng]<=0.5).sum().item(); vfp += (pb[ng]>0.5).sum().item()
                for i in range(len(isbox)):
                    if isbox[i] > 0.5:
                        vcerr += torch.abs(p["corners"][i]-gcorn[i]).mean().item()
                        vnp   += 1

        tpr = vtp / max(1, vtp+vfn) * 100
        tnr = vtn / max(1, vtn+vfp) * 100
        vacc= vc/vt*100
        cmae= vcerr/max(1,vnp)*224
        logger.info(
            "[%02d/%d] TrLoss=%.4f ValLoss=%.4f TrAcc=%.1f%% ValAcc=%.1f%% "
            "TPR=%.1f%% TNR=%.1f%% CornerMAE=%.1fpx",
            epoch, epochs, tl/tt, vl/vt, tc/tt*100, vacc, tpr, tnr, cmae
        )

        if vl/vt < best_val:
            best_val = vl/vt
            torch.save({
                "model_state_dict": model.state_dict(),
                "epoch": epoch, "val_loss": vl/vt,
                "val_acc": vacc, "tpr": tpr, "tnr": tnr, "corner_mae_px": cmae,
            }, str(best_path))
            logger.info("  ✓ Checkpoint saved (TPR=%.1f%% TNR=%.1f%%)", tpr, tnr)

    elapsed = time.time() - t0
    logger.info("Done in %.1fs (%.1fmin). Best val_loss=%.4f", elapsed, elapsed/60, best_val)

    # ONNX export from best checkpoint
    try:
        best_ckpt = torch.load(str(best_path), map_location=device)
        model.load_state_dict(best_ckpt["model_state_dict"])
        model.eval()
        dummy = torch.randn(1, 3, 224, 224, device=device)
        onnx_path = PROJECT_ROOT / "checkpoints" / "box_corner_net.onnx"
        torch.onnx.export(
            model, dummy, str(onnx_path),
            input_names=["image"],
            output_names=["is_box_logit","is_box_prob","bbox","corners","dims"],
            opset_version=14,
            dynamic_axes={"image":{0:"batch_size"}},
        )
        logger.info("ONNX: %s (%.1fMB)", onnx_path, onnx_path.stat().st_size/1e6)
    except Exception as e:
        logger.warning("ONNX export failed: %s", e)

    return model, best_path


if __name__ == "__main__":
    train(epochs=25, batch_size=32, lr=8e-4, neg_ratio=0.45)
