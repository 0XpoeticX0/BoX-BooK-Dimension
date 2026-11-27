# Session 6d: Adaptive Multi-View Quality and Geometry Optimization Report

**Date:** 2026-11-27  
**Scope:** Validation-only (`400` Objectron validation videos; `94.38 s` CPU time, `0` training, `0.00` GPU-hours; test set untouched)  
**Preserved Checkpoints & Baselines (Untouched):**
- `E:\Compitation\Objectron_Project\checkpoints\session_05\best_checkpoint.pt`
- `E:\Compitation\Objectron_Project\checkpoints\session_06\best_checkpoint.pt`
- `E:\Compitation\Objectron_Project\checkpoints\session_06b\best_checkpoint.pt`
- `sequential_core.py`, `phase1_candidate.py`, `session_06c_hybrid.py`

---

## 1. Reconciliation of Candidate 5 (`100` Partially-Truncated Kept vs `350 / 400` Accepted)

Across the `400` validation videos, **`130`** contain $\ge 1$ ground-truth truncated frame and **`270`** contain `0` ground-truth truncated frames:

| Configuration | `gt_trunc` Kept / Rej (of 130) | `gt_clean` Kept / Rej (of 270) | Total Accepted / Rejected |
| :--- | :---: | :---: | :---: |
| **1. S5 Baseline** | `125` / `5` | `254` / `16` | `379` / `21` (`94.8%`) |
| **2. S6 Original (`vis<0.70`)** | `107` / `23` | `253` / `17` | `360` / `40` (`90.0%`) |
| **3. Cand 3 (`S6 + P1 Geom`)** | `127` / `3` | `254` / `16` | **`381` / `19` (`95.2%`)** |
| **4. Cand 5 (`S6c Comb Gate`)** | **`100` / `30`** | **`250` / `20`** | **`350` / `50` (`87.5%`)** |
| **5. S6d Adaptive (`v2`)** | `90` / `40` | `247` / `23` | `337` / `63` (`84.2%`) |

For Candidate 5, `100` kept partially-truncated videos + `250` kept clean videos = **`350` accepted** (`30 + 20 = 50` rejected).

---

## 2. Quality-Gate & Minimum-View (`2, 3, 4`) Findings

- **Target `≥ 90%` Frame Truncation Recall at `≤ 10%` False Rejection:** `feasible_90_10_count = 0` across the adaptive sweep (`vis_thr × cf_thr × border`). The closest operating point (`vis_thr=0.85, cf_thr=0.90, border=0.015`) reached **`88.5%`** frame truncation recall at **`9.25%`** (`9.3%`) false rejection.
- **Minimum Valid-View Ablation (`min_views ∈ {2, 3, 4}`):**

| Config | `min_views` | Coverage | Mean MAE (cm) | 3D IoU (Acc / **Rej-incl**) | VolWt ±15% (Acc / **Rej-incl**) | Video Trunc (Rec / False) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Cand 3** | `2` | **`95.2%`** (`381`) | **`3.75`** | `0.462` / **`0.440`** | `33.9%` / **`32.3%`** | `2.3%` / `4.4%` |
| **Cand 3** | `3` | `87.2%` (`349`) | `3.87` | `0.467` / `0.407` | `34.7%` / `30.2%` | `11.5%` / `13.0%` |
| **Cand 3** | `4` | `74.2%` (`297`) | `3.96` | `0.475` / `0.353` | `35.7%` / `26.5%` | `21.5%` / `27.8%` |
| **S6d Adaptive** | `2` | `84.2%` (`337`) | `3.80` | `0.445` / `0.375` | `31.5%` / `26.5%` | `30.0%` / `7.4%` |
| **S6d Adaptive** | `3` | `72.0%` (`288`) | `3.94` | `0.455` / `0.328` | `32.3%` / `23.3%` | `45.4%` / `19.3%` |
| **S6d Adaptive** | `4` | `59.0%` (`236`) | `4.16` | `0.462` / `0.272` | `32.6%` / `19.3%` | `60.8%` / `31.5%` |

Requiring `min_views = 3` or `4` severely degrades coverage, rejection-inclusive 3D IoU, and video false rejection; **`min_views = 2`** is optimal.

---

## 3. 5-Way Validation Comparison (`n = 400`, `min_views = 2`)

| Candidate | Coverage | MAE [All / Cereal / Book] (cm) | 3D IoU (Acc / **Rej-incl**) | VolWt ±15% (Acc / **Rej-incl**) | Frame Trunc (Rec / False) | Video Trunc (Rec / False) | E2E CPU ms/vid |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. S5 Baseline** | `379/400` (`94.8%`) | `3.97` / `5.09` / `2.77` | `0.414` / `0.392` | `28.8%` / `27.2%` | `14.5%` / `0.0%` | `3.8%` / `4.4%` | `89.80 ms` |
| **2. S6 Original** | `360/400` (`90.0%`) | `3.83` / `4.80` / `2.77` | `0.419` / `0.377` | `26.7%` / `24.0%` | `67.6%` / `1.9%` | `16.9%` / `4.8%` | `94.30 ms` |
| **3. Cand 3 (`S6+P1`)** | **`381/400` (`95.2%`)** | `3.75` / `4.92` / `2.50` | **`0.462`** / **`0.440`** | **`33.9%`** / **`32.3%`** | `8.8%` / `0.0%` | `2.3%` / `4.4%` | `105.05 ms` |
| **4. Cand 5 (`S6c`)** | `350/400` (`87.5%`) | **`3.65`** / **`4.80`** / **`2.38`** | `0.450` / `0.394` | `31.7%` / `27.8%` | `82.3%` / `4.0%` | `22.3%` / `5.9%` | `104.98 ms` |
| **5. S6d Adaptive** | `337/400` (`84.2%`) | `3.80` / `4.91` / `2.55` | `0.445` / `0.375` | `31.5%` / `26.5%` | **`88.5%`** / `9.3%` | **`30.0%`** / `7.4%` | `105.30 ms` |

### Paired Intersection (`n = 337` Identical Videos Accepted by All 5)
- **1. S5 Baseline:** `3.95 cm` MAE | `0.411` IoU | `29.1%` Vol15
- **2. S6 Original:** `3.93 cm` MAE | `0.423` IoU | `27.0%` Vol15
- **3. Cand 3 (`S6 + P1`):** **`3.71 cm`** MAE | **`0.463`** IoU | **`33.5%`** Vol15
- **4. Cand 5 (`S6c`):** `3.74 cm` MAE | `0.452` IoU | `32.3%` Vol15
- **5. S6d Adaptive:** `3.80 cm` MAE | `0.445` IoU | `31.5%` Vol15

---

## 4. Final Decision: **Keep Candidate 3 as Primary Configuration**

Session 6d Adaptive (`88.5%` frame truncation recall at `9.3%` false rejection) did **not** improve over Candidate 3 or Candidate 5: it lowered coverage to `84.2%`, lowered rejection-inclusive 3D IoU (`0.440 -> 0.375`), and performed worse on the `n = 337` paired intersection (`3.80 cm`, `0.445` IoU vs Candidate 3's `3.71 cm`, `0.463` IoU). **Candidate 3 (`Session 6 + Phase 1 Geometry`, `min_views=2`)** remains the strongest overall configuration (`95.2%` coverage, `0.440` rejection-inclusive 3D IoU, `105.05 ms/video`), with **Candidate 5** (`87.5%` coverage, `82.3%` frame truncation recall at `4.0%` false rejection) as the safety-gated alternative.
