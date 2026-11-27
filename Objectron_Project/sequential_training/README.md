# Sequential 5-Session Objectron Training Guide

Continuous fine-tuning pipeline for your running `MobileNetV3-Large` (`BoxCornerNet`) Objectron 8-corner detector.

> **IMPORTANT — Training Budget Notice:**
> `GEMINI.md` Rule 3 and the original project specification state: *"Training (if any) <= 1 GPU-hour."*
> Running Sessions 1–5 totals **up to 5 GPU-hours** (5 × ≤ 60 min sessions). Session 1's ≤ 1h checkpoint stays preserved separately in `checkpoints/session_01/best_checkpoint.pt` so you always retain a compliant ≤ 1h model alongside the 5-hour model. Confirm instructor/spec approval before submitting a > 1h-trained checkpoint.

---

## Execution Order (Colab or Local)

Wait for your currently running Colab Session 1 (`Objectron_BoxDim_Complete.ipynb`) to finish (do **not** interrupt it), then copy `sequential_training/` to Drive or run directly in Colab with Drive mounted at `/content/drive`:

```bash
# 1. Verify & archive existing Session 1 checkpoint + evaluate fixed validation baseline
#    (NEVER restarts Session 1 or overwrites existing checkpoints)
python 01_session_1.py

# 2. Cohort 2 (+250 new videos/cat = 500 new) + 25% replay from Session 1 (max 60 min GPU)
python 02_session_2.py

# 3. Cohort 3 (+250 new videos/cat = 500 new) + 25% replay from Sessions 1-2 (max 60 min GPU)
python 03_session_3.py

# 4. Cohort 4 (remaining ~1,150+ valid train videos, hard-example mining) + 30% replay (max 60 min GPU)
python 04_session_4.py

# 5. Balanced full-pool fine-tuning + ONNX export + untouched 400-video test eval + comparison report
python 05_session_5.py
```

*(On local PC or custom path, pass `--drive-root <path_to_Objectron_Project>`.)*

---

## Continuity & Crash Recovery Guarantees

- **Strict single-model chain:** `02_session_2.py` → `05_session_5.py` strictly load the preceding session's `best_checkpoint.pt` using `strict=True` architecture inspection. If any checkpoint is missing or incompatible, execution halts immediately rather than silently reinitializing ImageNet weights.
- **No overwritten sessions:** Each session writes exclusively to `checkpoints/session_01/` .. `checkpoints/session_05/` and `training_logs/session_01/` .. `session_05/`.
- **Atomic writes + intra-epoch recovery:** Every checkpoint writes to `.tmp_*`, reloads to verify structure, hashes MD5, backs up `prev_valid_checkpoint.pt`, and saves every 10 minutes + every epoch. Re-running an interrupted session automatically resumes from its `latest_checkpoint.pt`.

---

## Dataset Split Structure (`dataset_manifest/expanded_manifest.json`)

| Split | `cereal_box` Videos | `book` Videos | Total | Usage |
|---|---:|---:|---:|---|
| Train Cohort 1 | ~128 | ~128 | ~256 | Session 1 (existing) |
| Train Cohort 2 | 250 | 250 | 500 | Session 2 + 25% S1 replay |
| Train Cohort 3 | 250 | 250 | 500 | Session 3 + 25% S1–2 replay |
| Train Cohort 4 | ~460 | ~691 | ~1,151 | Session 4 (hard-example focus) + 30% replay |
| **Total Distinct Train** | **1,088** | **1,419** | **2,507** | Session 5 balanced fine-tuning |
| **Validation (Fixed)** | **200** | **200** | **400** | Evaluated identically after every session |
| **Test (Untouched)** | **200** | **200** | **400** | Evaluated once after Session 5 |

*(Counts adjust automatically if Session 1 used slightly different train counts, while keeping strict video-level zero overlap.)*

---

## Outputs Produced

- Per-session fixed validation reports: `validation_results/session_01_val.json` .. `session_05_val.json`
- Final PyTorch, TorchScript & ONNX models: `exported_models/boxcornernet_session5_best.*`
- Untouched test results (Method A vs Method B vs Classical CV + Quality Gate A6): `test_results/final_session5_test_results.json`
- Cross-session comparison & evaluation report: `reports/sequential_training_comparison.json` and `.md`
