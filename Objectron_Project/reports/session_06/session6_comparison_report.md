# Experimental Session 6 (Local CPU-Only) Comparison Report

**Date:** 2026-11-27  
**Execution Device:** CPU only (`torch.cuda.is_available() == False`, `torch_directml == False`)  
**GPU Budget Preserved:** `0.00` GPU-hours used in Session 6 (`0.86 / 1.00` GPU-hours cumulative unchanged)  
**Protected Baselines (Untouched):**
- `E:\Compitation\Objectron_Project\checkpoints\session_05\best_checkpoint.pt`
- `E:\Compitation\BoxDimensioning\sequential_training\sequential_core.py`
- `E:\Compitation\BoxDimensioning\sequential_training\phase1_candidate.py`
- Locked 400-video test set (never accessed)

---

## 1. Architecture & Weight Transfer Audit

- **Implementation:** `E:\Compitation\BoxDimensioning\sequential_training\session_06_spatial.py`
- **Checkpoint:** `E:\Compitation\Objectron_Project\checkpoints\session_06\best_checkpoint.pt`
- **Transferred from Session 5 (frozen):** `3,846,667` parameters (`features.*` MobileNetV3-Large backbone, `avgpool`, `s5_head`, `s5_conf_head`, `cat_head`, `prob_head`).
- **Newly initialized (trainable, NOT restored from Session 5):** `1,250,441` parameters in `SpatialDSNTHead` (`7×7 -> 14×14` spatial heatmap decoder, differentiable DSNT coordinate grid, and spatial-attention-pooled per-corner visibility MLP).

### Ground-Truth Annotation Semantics
- Verified `keypoints_2d[1:9]` in `processed_data/annotations` are **unclipped** (`u ∈ [-0.5447, 3.4680]`, `v ∈ [-0.4036, 1.1112]`), so out-of-frame vs in-frame corners can be established accurately.
- Verified `objects[0].visibility` is `0.0` across all sampled annotations, so **self-occlusion / inter-object occlusion cannot be established** from these annotations.
- **Loss design:** DSNT coordinate WingLoss and Gaussian KL regularization are masked strictly to **in-frame** corners (`0 <= u <= 1` and `0 <= v <= 1`), never forcing DSNT to fabricate out-of-frame coordinates; `vis_head` is trained with `BCEWithLogitsLoss` on all 8 corners.

---

## 2. CPU Benchmark, Feature Cache & Compute Accounting

| Stage | Scope | CPU Time | Throughput / Peak RSS | Disk / Notes |
| :--- | :--- | :---: | :---: | :--- |
| **100-Video Benchmark** | `100` train videos (`627` frames) | `6.76 s` | `92.68 fps` / `850.1 MB` | `56.26 MB` (`~1.60 GB` / `~3.3 min` est. full) |
| **Feature Cache (Train)** | `2,458` valid of `2,507` videos (`1,075` cereal, `1,383` book; `17,979` frames) | `191.53 s` | `93.87 fps` / `2,469.3 MB` | `1,613.11 MB` (`float16` memmap) |
| **Feature Cache (Val)** | `400` videos (`200` cereal, `200` book; `2,425` frames) | `26.36 s` | `92.00 fps` / `1,097.9 MB` | `217.58 MB` (`1.79 GB` total cache) |
| **Head Training (12 ep)** | `SpatialDSNTHead` (`1.25M` params), balanced sampling | `285.06 s` | `~23.7 s/ep` / `2,327.6 MB` | Best val in-frame err: `0.05729` (ep 12) |
| **Paired Validation** | `400` val videos (S5 vs Phase 1 vs S6) | `83.93 s` | `10.61 ms` (S5) / `11.82 ms` (S6) | Geometry A: `0.0133 s` |
| **Total CPU Time** | Cache + Train + Eval | **`586.88 s` (`9.78` CPU-min)** | — | **`0.00` GPU-hours** |

*(Note: `49` of the `2,507` unique training videos had `< 2` in-frame corners on all frames and were excluded by the `>= 2` in-frame corner filter; all remaining `2,458` videos were exposed via 50/50 category-balanced `WeightedRandomSampler`.)*

---

## 3. Validation Comparison: Session 5 vs Phase 1 vs Session 6 (`n = 400`)

### 3.1 In-Frame Corner Localization Error
- **Session 5 / Phase 1:** `0.06237` (per-corner: `[0.06183, 0.06379, 0.06083, 0.06042, 0.05666, 0.06156, 0.06562, 0.06825]`)
- **Session 6 Spatial DSNT:** **`0.05730`** (**`-8.1%`**, per-corner: `[0.05886, 0.05776, 0.05782, 0.05334, 0.05209, 0.05550, 0.06036, 0.06270]`) — every corner improved.

### 3.2 Overall & Category-Wise Metrics (All 400 Validation Videos)

| Split | Metric | Session 5 Original | Phase 1 Candidate | Session 6 Spatial |
| :--- | :--- | :---: | :---: | :---: |
| **Overall (400)** | Accepted / Rejected | `379` / `21` (`94.8%`) | `335` / `65` (`83.8%`) | **`360` / `40`** (`90.0%`) |
| | Method A MAE `[L,W,H]` (cm) | `[5.09, 4.20, 2.63]` | `[4.80, 4.25, 2.40]` | **`[4.54, 4.09, 2.23]`** |
| | Method A Mean MAE (cm) | `3.97` | `3.82` | **`3.62`** |
| | 3D IoU (Accepted / **Rej-incl**) | `0.414` / `0.392` | `0.422` / `0.354` | **`0.452`** / **`0.407`** |
| | VolWt ±15% (Accepted / **Rej-incl**) | `28.8%` / `27.2%` | `28.7%` / `24.0%` | **`32.8%`** / **`29.5%`** |
| | Method B Mean MAE (cm) / Vol15 | `3.93` / `33.8%` | `3.65` / **`37.0%`** | **`3.48`** / `33.3%` |
| **Cereal Box (200)** | Accepted / Rejected | `197` / `3` | `177` / `23` | `188` / `12` |
| | Method A Mean MAE (cm) | `5.09` | `4.93` | **`4.72`** |
| | 3D IoU (Accepted / Rej-incl) | `0.428` / `0.422` | `0.430` / `0.381` | **`0.460`** / **`0.432`** |
| | VolWt ±15% (Accepted / Rej-incl) | `30.5%` / `30.0%` | `31.6%` / `28.0%` | **`39.9%`** / **`37.5%`** |
| | Method B Mean MAE (cm) | `3.17` | `2.86` | **`2.64`** |
| **Book (200)** | Accepted / Rejected | `182` / `18` | `158` / `42` | `172` / `28` |
| | Method A Mean MAE (cm) | `2.77` | `2.57` | **`2.41`** |
| | 3D IoU (Accepted / Rej-incl) | `0.397` / `0.362` | `0.414` / `0.327` | **`0.443`** / **`0.381`** |
| | VolWt ±15% (Accepted / Rej-incl) | `26.9%` / `24.5%` | `25.3%` / `20.0%` | `25.0%` / `21.5%` |
| | Method B Mean MAE (cm) | `4.77` | `4.53` | **`4.41`** |

### 3.3 Paired Intersection (`n = 332` Identical Videos Accepted by All 3)
- **Session 5:** MAE `3.92 cm` (`[5.13, 4.19, 2.46]`), 3D IoU `0.411`, VolWt ±15% `28.9%`
- **Phase 1:** MAE `3.84 cm` (`[4.83, 4.28, 2.41]`), 3D IoU `0.422`, VolWt ±15% `28.0%`
- **Session 6:** MAE **`3.72 cm`** (`[4.65, 4.22, 2.28]`), 3D IoU **`0.458`**, VolWt ±15% **`32.8%`**

### 3.4 Rejection Reasons & Truncation Gate (`best_s6_vis_thr = 0.70`)
- **Rejection Breakdown:**
  - **Session 5 (`21`):** `TOO_FEW_FRAMES(blur): 17`, `LOW_PARALLAX: 4`
  - **Phase 1 (`65`):** `TOO_FEW_FRAMES(trunc): 41`, `TOO_FEW_FRAMES(blur): 19`, `LOW_PARALLAX: 5`
  - **Session 6 (`40`):** `TOO_FEW_FRAMES(trunc): 15`, `TOO_FEW_FRAMES(blur): 20`, `LOW_PARALLAX: 5`
- **Truncation Gate:**
  - **Session 5:** Frame `14.5%` recall / `0.0%` false rej | Video `3.8%` recall / `4.4%` false rej
  - **Phase 1:** Frame **`88.2%`** recall / `9.8%` false rej | Video **`31.5%`** recall / `7.0%` false rej
  - **Session 6 (`vis_thr=0.70`):** Frame `67.6%` recall / **`1.9%`** false rej | Video `16.9%` recall / **`4.8%`** false rej

---

## 4. Promotion Assessment (No Auto-Promotion)

- **Genuine Improvements:** Spatial DSNT reduced in-frame 8-corner error by `8.1%`, improved paired 3D IoU (`0.411 -> 0.458`) and rejection-inclusive 3D IoU (`0.392 -> 0.407`), lowered MAE in **both** `cereal_box` (`5.09 -> 4.72 cm`) and `book` (`2.77 -> 2.41 cm`), and recovered coverage from `83.8%` (Phase 1) to `90.0%` (`360/400`) with only `+1.21 ms` CPU latency (`10.61 -> 11.82 ms`).
- **Remaining Gaps:** Book VolWt ±15% (`25.0%` vs `26.9%` S5) and truncation recall (`67.6%` vs `88.2%` Phase 1) did not surpass all targets, and overall acceptance criteria A2 (`≤ 2.0 cm`), A3 (`≥ 75%`), A4 (`≥ 0.50`), and A6 (`≥ 90%`) remain unmet with a frozen backbone.
- **Decision:** Keep [best_checkpoint.pt](file:///E:/Compitation/Objectron_Project/checkpoints/session_05/best_checkpoint.pt) as the permanent fallback. Session 6 is saved separately at `checkpoints/session_06/best_checkpoint.pt` for your review.
