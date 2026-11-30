# 20 GB Universal Rectangular-Object Pipeline — Run Instructions

## 1. Overview
This pipeline builds a curated 20 GB multi-source rectangular-object dataset (`E:\Compitation\universal_20gb_dataset\`) and progressively upgrades:
- **Stage 1 Detector:** Existing 2-class YOLO11n `.pt` (`box_like_object`, `product_candidate`)
- **Stage 2 8-Corner Geometry:** Existing Session 6 MobileNetV3-Large Spatial DSNT (`Objectron_Project/checkpoints/session_06/best_checkpoint.pt` + `session_05/best_checkpoint.pt`)

## 2. Exact Storage Budget (20.0 GB)
| Source | Retained Target | Supervision Role |
|---|---:|---|
| Omni3D (`box`, `cereal box`, `books`, `stationery`) | 6.0 GB | 3D Geometry + 2D Detector |
| Objectron (`book`, `cereal_box`, `laptop` aux) | 4.0 GB | 3D Geometry + 2D Detector |
| BlenderProc Synthetic (16 packaging families) | 4.0 GB | Exact 3D Geometry + 2D Detector |
| Objects365 (`Book`, `Storage box`, `Computer Box` + negatives) | 3.0 GB | 2D Detector & Objectness Only |
| SKU-110K (stratified training subset) | 3.0 GB | 2D `product_candidate` Proposals Only |

## 3. CLI Execution Commands
```powershell
# Download and prepare data in 256 MB shards
python run_20gb_pipeline.py --mode download

# Download and progressively train once data gates are satisfied
python run_20gb_pipeline.py --mode progressive

# Resume interrupted downloading, manifest generation, or training
python run_20gb_pipeline.py --mode resume

# Audit manifests, diversity matrix, and GPU budget status
python run_20gb_pipeline.py --mode audit

# Evaluate Session 6 baseline vs Universal model per category
python run_20gb_pipeline.py --mode evaluate
```

On Windows, double-click **`RUN_20GB_PIPELINE.bat`** for an interactive menu, or pass flags directly:
```cmd
RUN_20GB_PIPELINE.bat --mode audit
```

## 4. Continuous Training Policy (`GEMINI.md` Updated)
- Legacy 2-class Objectron baseline recorded **0.86 GPU-hours** (archived as `historical_prior_gpu_hours`).
- For this 20 GB Universal Rectangular-Object project, continuous progressive training is authorized:
  - `training_budget_mode: continuous`
  - `max_training_hours: null`
  - `enforce_legacy_one_hour_limit: false`
  - `allow_progressive_training: true`
- No `--approve-gpu-budget` flag is required. Training stops only on dataset exhaustion, validation convergence/plateau, hardware safety limits, or explicit user interruption. CPU time, local GPU time, and cloud GPU time are tracked separately.
