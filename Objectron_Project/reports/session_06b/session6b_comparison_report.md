# Session 6b Partial Backbone Fine-Tuning Report (CPU-Only)

**Date:** 2026-11-27  
**Execution Device:** CPU only (`torch.cuda.is_available() == False`)  
**GPU Budget Preserved:** `0.00` GPU-hours used (`0.86 / 1.00` GPU-hours cumulative unchanged)  
**Preserved Checkpoints (Untouched):**
- `E:\Compitation\Objectron_Project\checkpoints\session_05\best_checkpoint.pt`
- `E:\Compitation\Objectron_Project\checkpoints\session_06\best_checkpoint.pt`
- Locked `400`-video test dataset (never accessed)

---

## 1. Pre-Training Session 6 Visibility Threshold Sweep (`0.88 – 0.96`)

| `vis_thr` | Frame Trunc Recall | Frame False Rej | Video Trunc Recall | Video False Rej | Accepted Videos | Coverage | 3D IoU (Acc / Rej-incl) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.88` | `75.8%` | `3.9%` | `22.3%` | `5.6%` | `352 / 400` | `88.0%` | `0.447` / `0.393` |
| `0.90` | `77.3%` | `4.3%` | `23.1%` | `5.6%` | `351 / 400` | `87.8%` | `0.446` / `0.391` |
| `0.92` | `78.8%` | `4.8%` | `23.1%` | `5.9%` | `349 / 400` | `87.2%` | `0.445` / `0.388` |
| `0.94` | `80.2%` | `5.7%` | `23.8%` | `6.3%` | `347 / 400` | `86.8%` | `0.443` / `0.384` |
| `0.96` | `81.1%` | `6.6%` | `24.6%` | `7.0%` | `344 / 400` | `86.0%` | `0.442` / `0.380` |

**Finding:** None of `0.88–0.96` on frozen Session 6 meets the `≥ 90%` truncation recall requirement (max `81.1%` at `0.96`), while raising the threshold reduces coverage (`90.0% -> 86.0%`) and rejection-inclusive 3D IoU (`0.407 -> 0.380`).

---

## 2. Session 6b Architecture, Caching & CPU Compute Accounting

- **Implementation:** `E:\Compitation\BoxDimensioning\sequential_training\session_06b_partial_ft.py`
- **Parameter Transfer:**
  - `features[0:14]` (from Session 5, **frozen**): `1,221,712` params
  - `features[14:]` (from Session 5, **fine-tuned**, `lr=1e-4`): `1,750,240` params
  - `SpatialDSNTHead` (from Session 6, **fine-tuned**, `lr=5e-4`): `1,250,441` params
  - `cat_head` + `prob_head` (from Session 5, supervised + logit distillation, `lr=1e-4`): `123,203` params (`val_cat_acc = 98.7%`)
- **Feature Cache (`[160, 7, 7]` `float16` memmap):**
  - Train (`2,458` videos: `1,075` `cereal_box`, `1,383` `book`; `17,979` frames): `144.22 s` CPU, `1,111.0 MB` peak RSS, `268.85 MB` disk.
  - Val (`400` videos: `200` `cereal_box`, `200` `book`; `2,425` frames): `19.33 s` CPU, `862.3 MB` peak RSS, `36.26 MB` disk.
  - Total cache: `163.55 s` CPU, **`305.11 MB`** disk.
- **Training (`10` epochs, balanced sampler):** `317.04 s` CPU, `857.8 MB` peak RSS, **`2,458 / 2,458`** unique training videos covered by Epoch 2.
- **4-Way Evaluation:** `96.47 s` CPU. **Total Session 6b CPU time:** `577.06 s` (`9.62` CPU-min), **`0.00` GPU-hours**.

---

## 3. 4-Way Validation Comparison (`n = 400` Validation Videos)

| Metric | Session 5 | Phase 1 | **Session 6** | Session 6b |
| :--- | :---: | :---: | :---: | :---: |
| **In-Frame 8-Corner Err** | `0.06237` | `0.06237` | `0.05730` | **`0.05725`** |
| **Accepted / Rejected** | `379 / 21` (`94.8%`) | `335 / 65` (`83.8%`) | **`360 / 40`** (`90.0%`) | `348 / 52` (`87.0%`) |
| **Method A MAE (Overall)** | `3.97 cm` | `3.82 cm` | **`3.62 cm`** | `3.86 cm` |
| **3D IoU (Acc / Rej-incl)** | `0.414` / `0.392` | `0.422` / `0.354` | **`0.452`** / **`0.407`** | `0.446` / `0.388` |
| **VolWt ±15% (Acc / Rej-incl)** | `28.8%` / `27.2%` | `28.7%` / `24.0%` | **`32.8%`** / **`29.5%`** | `30.2%` / `26.2%` |
| **Cereal Box MAE / IoU (Acc)** | `5.09 cm` / `0.428` | `4.93 cm` / `0.430` | **`4.72 cm`** / **`0.460`** | `5.13 cm` / `0.455` |
| **Book MAE / IoU (Acc)** | `2.77 cm` / `0.397` | `2.57 cm` / `0.414` | **`2.41 cm`** / **`0.443`** | `2.48 cm` / `0.435` |
| **Method B MAE (Overall)** | `3.93 cm` | `3.65 cm` | **`3.48 cm`** | `3.52 cm` |
| **Paired (`n = 331`) MAE / IoU / Vol15** | `3.93` / `0.411` / `28.7%` | `3.85` / `0.421` / `27.8%` | **`3.73`** / **`0.458`** / **`32.6%`** | `3.86` / `0.450` / `30.2%` |
| **Frame Trunc Recall / False Rej** | `14.5%` / `0.0%` | **`88.2%`** / `9.8%` | `67.6%` / **`1.9%`** | `78.2%` / `5.2%` |
| **Video Trunc Recall / False Rej** | `3.8%` / `4.4%` | **`31.5%`** / `7.0%` | `16.9%` / **`4.8%`** | `25.4%` / `5.9%` |
| **End-to-End CPU Latency (Frame / Video)** | `14.88 ms` / `90.70 ms` | — | `15.62 ms` / `106.50 ms` | `15.52 ms` / `104.62 ms` |

---

## 4. Promotion Decision: **DO NOT PROMOTE Session 6b**

- **Result:** Although Session 6b slightly lowered in-frame 2D error (`0.05730 -> 0.05725`), **every downstream 3D metric regressed relative to Session 6** (`3.62 -> 3.86 cm` overall MAE, `5.13 cm` cereal_box MAE worse than Session 5's `5.09 cm`, `0.452 -> 0.446` accepted 3D IoU, `0.407 -> 0.388` rejection-inclusive 3D IoU, and `360 -> 348` accepted videos).
- **Decision:** Keep **Session 5** (`checkpoints/session_05/best_checkpoint.pt`) as the permanent production fallback and **Session 6** (`checkpoints/session_06/best_checkpoint.pt`) as the strongest experimental model. Do **not** promote Session 6b.
