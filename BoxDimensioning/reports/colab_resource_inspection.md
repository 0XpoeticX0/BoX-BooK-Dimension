# Colab Resource Inspection Report

**Inspected:** 2026-11-26  
**Notebook:** https://colab.research.google.com/drive/1Qe-LGyozfj6qwEUzPYZtf7x6dqUvF4xl  
**Signed-in Account:** `mahifwk@gmail.com`

## Hardware & Quota Observed
| Resource | Value |
|---|---|
| Runtime Status | Connected (`Python 3 Google Compute Engine backend (GPU)`) |
| GPU Model | **NVIDIA Tesla T4** (free tier) |
| GPU VRAM | **15,360 MiB** (`15.64 GB` via PyTorch) |
| NVIDIA Driver / CUDA | `580.82.07` / `CUDA 13.0` |
| System RAM | `13.6 GB` (`12.67 GiB`) |
| Free Disk | `120.8 GB` (`112.64 GiB`) |
| Premium GPUs (`A100`, `L4`, `H100`, `G4`) | **Disabled** (requires Google AI Ultra upgrade) |
| Compute Units | **0 Compute Units** ("You are not subscribed. Resources offered free of charge are not guaranteed.") |
| Estimated Session Limit | Up to **4 hours 40 minutes** at current usage level |

## Training Plan & Budget Assessment
- **Mandatory Budget (`GEMINI.md` Rule 3 & Project Spec):** `<= 1 GPU-hour`.
- **Model:** `BoxCornerNet` (MobileNetV3-Large pretrained on ImageNet, ~5.4M parameters, `224x224` input).
- **Dataset:** Objectron `cereal_box` + `book` (300 train+val videos, 100 untouched test videos; ~3 frames/video for training ≈ 765 train / 135 val frames).
- **Estimated GPU Training Time on T4 (FP16 AMP, batch size 32):** ~5–15 minutes for 25 epochs (well within the 1 GPU-hour limit).
- **Estimated Dataset Download + Frame Extraction Time:** ~15–30 minutes (network-bound; persisted to Google Drive so it only runs once).
- **Estimated Drive Storage:** ~2–4 GB for extracted frames, annotations, checkpoints, and exported models.
- **Interruption Risks:** Free-tier T4 has 0 guaranteed compute units and can disconnect on idle or capacity limits (~4h 40m max). Mitigated by atomic per-epoch checkpointing + MD5 verification on Google Drive (`Objectron_Project/checkpoints/`).

## Recommended Training Configuration
- `batch_size = 32`, `img_size = 224`, `mixed_precision = True` (FP16)
- `optimizer = AdamW(lr_backbone=1e-4, lr_head=1e-3, weight_decay=1e-4)`
- `scheduler = CosineAnnealingLR`, `max_epochs = 25`, `patience = 6`
- Auto-benchmark 3 batches before epoch 0 and cap `max_epochs` if projected time > 1 GPU-hour.
