# Session 6c: Hybrid Spatial + Geometry + Quality Gate Report (Validation-Only)

**Date:** 2026-11-27  
**Scope:** Validation-only (`400` Objectron validation videos; `0` training, `0.00` GPU-hours; test set untouched)  
**Preserved Checkpoints (Untouched):**
- `E:\Compitation\Objectron_Project\checkpoints\session_05\best_checkpoint.pt`
- `E:\Compitation\Objectron_Project\checkpoints\session_06\best_checkpoint.pt`
- `E:\Compitation\Objectron_Project\checkpoints\session_06b\best_checkpoint.pt`

---

## 1. Complementary Quality Gate & Video-Level Gating Findings

- **Complementary Gate (`vis_s6 < 0.50` OR `cf_s5 < 0.80` OR border `< 0.015`):**
  - Session 6 `vis_head` alone (`< 0.70`) achieved `67.6%` frame truncation recall at `1.9%` false rejection (`360/400` accepted).
  - Combining Session 6 `vis_head` (`< 0.50`) with Session 5 `conf_head` (`< 0.80`) boosted frame truncation recall to **`82.3%`** (`+14.7 pp`) at **`4.0%` false rejection** (`350/400` accepted = `87.5%` coverage).
- **Video-Level Quality Gating (Retaining Partially-Truncated Videos with $\ge 2$ Clean Views):**
  - In Candidate 5, **`100` videos** that contained $\ge 1$ truncated frame still had $\ge 2$ sharp, non-truncated views and were retained for multi-view triangulation.
  - Those `100` retained partially-truncated videos achieved **`0.433` 3D IoU** (`4.29 cm` MAE, `27.0%` VolWt ±15%), confirming that rejecting an entire video whenever any single frame is truncated would discard valid, high-IoU measurements.

---

## 2. 5-Candidate Comparison (`n = 400` Validation Videos)

| Candidate | Coverage | MAE [Overall / Cereal / Book] (cm) | 3D IoU (Acc / **Rej-incl**) | VolWt ±15% (Acc / **Rej-incl**) | Frame Trunc (Rec / False) | Video Trunc (Rec / False) | E2E CPU ms/vid |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. S5 Original** | `379/400` (`94.8%`) | `3.97` / `5.09` / `2.77` | `0.414` / `0.392` | `28.8%` / `27.2%` | `14.5%` / `0.0%` | `3.8%` / `4.4%` | `89.45 ms` |
| **2. S6 + S5 Geom (`vis<0.70`)** | `360/400` (`90.0%`) | `3.83` / `4.80` / `2.77` | `0.419` / `0.377` | `26.7%` / `24.0%` | `67.6%` / `1.9%` | `16.9%` / `4.8%` | `94.31 ms` |
| **3. S6 + P1 Geom (`border`)** | **`381/400` (`95.2%`)** | `3.75` / `4.92` / `2.50` | **`0.462`** / **`0.440`** | **`33.9%`** / **`32.3%`** | `8.8%` / `0.0%` | `2.3%` / `4.4%` | `105.09 ms` |
| **4. S6 + Hybrid Gate + S5 Geom** | `350/400` (`87.5%`) | `3.86` / `4.88` / `2.73` | `0.422` / `0.369` | `28.0%` / `24.5%` | **`82.3%`** / `4.0%` | **`22.3%`** / `5.9%` | `94.30 ms` |
| **5. S6 + P1 Geom + Hybrid Gate** | `350/400` (`87.5%`) | **`3.65`** / **`4.80`** / **`2.38`** | `0.450` / `0.394` | `31.7%` / `27.8%` | **`82.3%`** / `4.0%` | **`22.3%`** / `5.9%` | `104.95 ms` |

### Paired Intersection (`n = 348` Identical Videos Accepted by All 5)
- **1. S5 Original:** `3.87 cm` MAE | `0.413` IoU | `28.7%` Vol15
- **2. S6 + S5 Geom:** `3.86 cm` MAE | `0.424` IoU | `27.0%` Vol15
- **3. S6 + P1 Geom:** **`3.64 cm`** MAE | **`0.464`** IoU | **`33.6%`** Vol15
- **4. S6 + Hybrid Gate + S5 Geom:** `3.86 cm` MAE | `0.423` IoU | `28.2%` Vol15
- **5. S6 + P1 Geom + Hybrid Gate:** `3.67 cm` MAE | `0.450` IoU | `31.9%` Vol15

---

## 3. Best Overall Configuration

1. **Best Rejection-Inclusive 3D Accuracy & Coverage:** **Candidate 3 (`Session 6 SpatialDSNTHead + Phase 1 Method A Geometry`)** — achieves **`0.440` rejection-inclusive 3D IoU** (`+0.048` over S5), **`32.3%` rejection-inclusive VolWt ±15%** (`+5.1 pp` over S5), **`95.2%` coverage (`381/400`)**, and **`3.64 cm` / `0.464` IoU** on the paired `n=348` set at `105.09 ms/video`, though with only `8.8%` border-based truncation recall.
2. **Best Balanced Accuracy + Truncation Gate:** **Candidate 5 (`Session 6 + Phase 1 Geometry + Hybrid Gate [vis<0.50 | cf<0.80 | border<0.015]`)** — delivers **`82.3%` frame truncation recall** at `4.0%` false rejection, **`3.65 cm` MAE** (`4.80 cm` cereal, `2.38 cm` book), and **`0.394` rejection-inclusive 3D IoU** (`0.450` accepted) at `104.95 ms/video`.

*(Note: Acceptance criteria A2 `≤2.0 cm`, A3 `≥75%`, A4 `≥0.50`, and A6 `≥90%` remain unmet; `session6c_hybrid_comparison.json` records the full sweep.)*
