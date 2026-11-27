# Phase 1 Validation-Only Geometry & Quality-Gate Comparison Report

**Date:** 2026-11-27  
**Scope:** Validation-only (`400` Objectron validation videos: `200` `cereal_box`, `200` `book`)  
**Model Weights:** `E:\Compitation\Objectron_Project\checkpoints\session_05\best_checkpoint.pt` (`46,540,885` bytes, untouched)  
**Locked Holdout:** The `400`-video test dataset was **not** used for threshold selection, geometry tuning, or evaluation in Phase 1.

---

## 1. Changed & Added Files (Baseline Preserved)

- **Preserved untouched:**
  - `E:\Compitation\Objectron_Project\checkpoints\session_05\best_checkpoint.pt` (no retraining, no weight edits)
  - `E:\Compitation\BoxDimensioning\sequential_training\sequential_core.py` (original Session 5 baseline preserved)
- **Added Phase 1 candidate & validation scripts:**
  - `E:\Compitation\BoxDimensioning\sequential_training\phase1_candidate.py`
    - **Method A (`reconstruct_method_a_candidate`):** Confidence-weighted, row-normalized IRLS DLT triangulation followed by Procrustes rigid-cuboid initialization and bounded 9-DoF joint reprojection Bundle Adjustment (`scipy.optimize.least_squares` with Huber loss, `max_nfev=100`, extents bounded to `[0.70, 1.30]` of initial Procrustes extents and center bounded to `±0.35 m`, falling back to Procrustes seed if final reprojection error exceeds initial error).
    - **Method B (`reconstruct_method_b_candidate`):** AR ground-plane single-view reconstruction with a grazing-angle stability guard (`min_dot > 0.30`); when grazing rays occur (common on flat books), projects the box center onto the AR ground plane to stabilize metric depth instead of allowing near-parallel per-corner rays to blow up dimensions.
    - **Truncation Gate (`is_truncated_candidate`):** Combines `conf_head` confidence threshold (`conf_thr = 0.92`) with normalized border proximity (`border = 0.015`).
  - `E:\Compitation\BoxDimensioning\sequential_training\run_phase1_validation.py` — Runs side-by-side Baseline S5 vs Phase 1 Candidate on all 400 validation videos and sweeps the validation truncation ROC curve.
- **Generated Artifacts:**
  - `E:\Compitation\Objectron_Project\reports\phase1_comparison_report.json`
  - `E:\Compitation\Objectron_Project\reports\phase1_comparison_report.md`
  - `E:\Compitation\Objectron_Project\visualizations\phase1_validation_comparison.png`

---

## 2. Overall & Category-Wise Comparison (400 Validation Videos)

### 2.1 Method A (Multi-View) — Accepted-Only vs Rejection-Inclusive

| Split | Metric | Baseline S5 | Phase 1 Candidate | Delta |
| :--- | :--- | :---: | :---: | :---: |
| **Overall (400)** | Accepted / Rejected | `379` / `21` | `336` / `64` | `-43` acc / `+43` rej |
| | Method A MAE [L, W, H] (cm) | `[5.09, 4.18, 2.62]` | `[4.76, 4.31, 2.42]` | `[-0.33, +0.13, -0.20]` |
| | Method A Mean MAE (cm) | `3.96` | `3.83` | **`-0.13 cm`** |
| | 3D IoU (**Accepted-only**) | `0.413` | `0.424` | **`+0.011`** |
| | 3D IoU (**Rejection-inclusive**) | `0.391` | `0.356` | `-0.035` |
| | VolWt ±15% (**Accepted-only**) | `27.7%` | `29.5%` | **`+1.8 pp`** |
| | VolWt ±15% (**Rejection-inclusive**) | `26.2%` | `24.8%` | `-1.4 pp` |
| **Cereal Box (200)** | Accepted / Rejected | `197` / `3` | `178` / `22` | `-19` acc / `+19` rej |
| | Method A MAE [L, W, H] (cm) | `[6.16, 5.57, 3.49]` | `[6.00, 5.61, 3.18]` | `[-0.16, +0.04, -0.31]` |
| | Method A Mean MAE (cm) | `5.07` | `4.93` | **`-0.14 cm`** |
| | 3D IoU (Accepted / Rej-incl) | `0.428` / `0.422` | `0.432` / `0.384` | `+0.004` / `-0.038` |
| | VolWt ±15% (Accepted / Rej-incl) | `29.9%` / `29.5%` | `32.6%` / `29.0%` | `+2.7 pp` / `-0.5 pp` |
| **Book (200)** | Accepted / Rejected | `182` / `18` | `158` / `42` | `-24` acc / `+24` rej |
| | Method A MAE [L, W, H] (cm) | `[3.93, 2.68, 1.67]` | `[3.37, 2.85, 1.57]` | `[-0.56, +0.17, -0.10]` |
| | Method A Mean MAE (cm) | `2.76` | `2.60` | **`-0.16 cm`** |
| | 3D IoU (Accepted / Rej-incl) | `0.396` / `0.361` | `0.416` / `0.328` | `+0.020` / `-0.033` |
| | VolWt ±15% (Accepted / Rej-incl) | `25.3%` / `23.0%` | `25.9%` / `20.5%` | `+0.6 pp` / `-2.5 pp` |

> **Selection-Bias Note:** Because the Phase 1 quality gate rejects `64` videos (`16.0%`) vs `21` (`5.25%`) in Baseline S5, accepted-only metrics improve (`3.96 -> 3.83 cm` MAE, `0.413 -> 0.424` IoU, `27.7% -> 29.5%` VolWt ±15%), while rejection-inclusive metrics drop (`0.391 -> 0.356` IoU, `26.2% -> 24.8%` VolWt ±15%) when rejected videos are scored as `0`.

### 2.2 Method B (Single-View AR Ground Plane) — Accepted-Only

| Split | Metric | Baseline S5 | Phase 1 Candidate | Delta |
| :--- | :--- | :---: | :---: | :---: |
| **Overall** | Method B MAE [L, W, H] (cm) | `[13.30, 7.23, 2.35]` | `[5.07, 3.62, 2.11]` | `[-8.23, -3.61, -0.24]` |
| | Method B Mean MAE (cm) | `7.63` | `3.60` | **`-4.03 cm (-52.8%)`** |
| | Method B VolWt ±15% | `34.0%` | `35.7%` | **`+1.7 pp`** |
| **Cereal Box** | Method B MAE [L, W, H] (cm) | `[3.42, 2.87, 3.11]` | `[3.30, 2.56, 2.65]` | `[-0.12, -0.31, -0.46]` |
| | Method B Mean MAE (cm) | `3.13` | `2.84` | **`-0.29 cm`** |
| | Method B VolWt ±15% | `43.1%` | `46.6%` | **`+3.5 pp`** |
| **Book** | Method B MAE [L, W, H] (cm) | `[24.01, 11.95, 1.52]` | `[7.05, 4.81, 1.51]` | `[-16.96, -7.14, -0.01]` |
| | Method B Mean MAE (cm) | `12.49` | `4.46` | **`-8.03 cm (-64.3%)`** |
| | Method B VolWt ±15% | `24.2%` | `23.4%` | `-0.8 pp` |

### 2.3 Processing Time (CPU Geometry Only)

- **Method A mean geometry latency:** `0.0005 s` (Baseline S5) vs `0.0113 s` (Phase 1 Candidate) — well below the `2.0 s` A7 threshold.
- **Method B mean geometry latency:** `0.0002 s` (Baseline S5) vs `0.0003 s` (Phase 1 Candidate).

---

## 3. Truncation Quality-Gate ROC Analysis (Validation Set)

Selected operating point within the `≤ 10%` frame false-rejection constraint:
- **`conf_thr = 0.92`**, **`border = 0.015`**
- **Frame-level:** `87.9%` truncated rejection (`87.91%` in ROC sweep) at `9.4%` false rejection (`9.44%`), compared to Baseline S5 (`14.5%` truncated rejection, `0.0%` false rejection).
- **Video-level:** `30.8%` truncated rejection at `6.7%` false rejection, compared to Baseline S5 (`3.8%` truncated rejection, `4.4%` false rejection).

Selected ROC sweep points (`border = 0.015`):

| `conf_thr` | Frame Truncated Reject (%) | Frame False Reject (%) |
| :---: | :---: | :---: |
| `0.50` | `61.95%` | `0.67%` |
| `0.65` | `70.50%` | `1.44%` |
| `0.75` | `76.99%` | `2.30%` |
| `0.85` | `82.89%` | `4.60%` |
| `0.88` | `84.96%` | `6.38%` |
| `0.90` | `86.43%` | `8.10%` |
| **`0.92`** | **`87.91%`** | **`9.44%`** |
| `0.94` | `89.68%` | `11.98%` |

Even at `conf_thr = 0.94`, frame-level truncated rejection (`89.68%`) sits just below `90%` while false rejection exceeds `10%` (`11.98%`), confirming that a pure post-hoc confidence threshold on the existing `1×1` pooled `BoxCornerNet` cannot simultaneously hit `≥ 90%` truncated rejection and `≤ 10%` false rejection.

---

## 4. Honest Acceptance Criteria Status (Validation Set)

| Criterion | Target | Phase 1 Candidate (Measured Val) | Status |
| :--- | :--- | :--- | :---: |
| **A2** Dimension MAE | `≤ 2.0 cm` | Method A `[4.76, 4.31, 2.42] cm` (mean `3.83 cm`) | **Not Met** |
| **A3** VolWt ±15% | `≥ 75%` | `29.5%` (accepted) / `24.8%` (rej-inclusive) | **Not Met** |
| **A4** 3D IoU | `≥ 0.50` | `0.424` (accepted) / `0.356` (rej-inclusive) | **Not Met** |
| **A6** Truncation Reject | `≥ 90%` (≤10% false rej) | `87.9%` frame (`9.4%` false), `30.8%` video (`6.7%` false) | **Not Met** |
| **A7** Method A Latency | `≤ 2.0 s` | `0.0113 s` geometry | **Met** (geometry step) |

---

## 5. Recommendation: Proceed to Phase 2

Phase 1 demonstrates consistent, measurable improvements in geometry and truncation gating without modifying `checkpoints/session_05/best_checkpoint.pt` or `sequential_core.py`:
- Method A accepted MAE improved `3.96 -> 3.83 cm` and 3D IoU improved `0.413 -> 0.424`.
- Method B flat-book instability was cut by `64.3%` (`12.49 -> 4.46 cm`), reducing overall Method B MAE from `7.63 -> 3.60 cm`.
- Frame-level truncation detection jumped from `14.5% -> 87.9%` while keeping false rejections under `10%` (`9.4%`).

However, geometry and thresholding alone **cannot** close the remaining gap to A2 (`≤ 2.0 cm`), A3 (`≥ 75%`), A4 (`≥ 0.50`), and A6 (`≥ 90%`), because the upstream `BoxCornerNet` uses `1×1` global average pooling with sigmoid-bounded coordinates, which limits 2D corner localization precision and clips out-of-frame corner predictions.

**Recommended Phase 2 Focus:**
1. Upgrade the corner localization head from `1×1` global average pooling to a spatial heatmap / DSNT-style sub-pixel corner head (preserving MobileNetV3-Large backbone compatibility) with explicit per-corner visibility/in-frame logits.
2. Balance `book` vs `cereal_box` sampling (incorporating the excluded `book` training videos) and train within the `≤ 1 GPU-hour` budget, keeping the `400`-video test set locked until Phase 2 validation passes.
