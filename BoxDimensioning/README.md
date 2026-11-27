# BoxDim AI — 3D Box Measurement for Volumetric-Weight Billing

**Project 3 | Computer Vision Coursework**  
Measure L×W×H of cardboard boxes from phone video using AR camera data, neural corner detection, and multi-view geometry.

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download sample data (checks storage first)
python scripts/download_data.py --categories cereal_box book --max-train 150 --max-test 50

# 3. Run full pipeline on a test video
python -m boxdim.app --video <path_or_objectron_id>

# 4. Run acceptance criteria tests (requires data)
pytest tests/test_acceptance_criteria.py -v
```

---

## Project Structure

```
BoxDimensioning/
├── notebooks/
│   └── Objectron_BoxDim_Complete.ipynb   ← COLAB TRAINING NOTEBOOK (run this in Colab)
├── src/
│   ├── calibration.py      F1: OpenCV chessboard calibration + Objectron intrinsics
│   ├── segmentation.py     F2: Classical (Canny/Hough) + neural corner detection
│   ├── method_a.py         F3: Multi-view geometry + triangulation + cuboid fit
│   ├── method_b.py         F4: Single-view metrology + monocular depth
│   ├── quality_gate.py     F5: Blur/truncation/baseline/fit-residual rejection
│   ├── output.py           F6: JSON output + wireframe visualization
│   ├── objectron_reader.py     Objectron proto parser + frame extractor
│   ├── metrics.py              MAE, 3D IoU, volumetric weight accuracy
│   └── utils.py                Geometry helpers (triangulate, fit cuboid, project)
├── tests/
│   ├── test_acceptance_criteria.py   A1–A7 automated verification
│   ├── test_method_a.py
│   ├── test_method_b.py
│   ├── test_calibration.py
│   ├── test_quality_gate.py
│   └── test_segmentation.py
├── scripts/
│   ├── download_data.py        Dataset download with manifest
│   └── start_usb_phone.py      USB phone live scanning bridge
├── configs/
│   └── config.yaml             All tunable parameters
├── android_native_app/         Standalone Android APK (see below)
└── requirements.txt
```

---

## Google Colab Training (GPU Required)

1. **Open the notebook in Colab:**  
   Upload `notebooks/Objectron_BoxDim_Complete.ipynb` to your Google Drive, then open it in Colab.  
   Or open your existing notebook: https://colab.research.google.com/drive/1Qe-LGyozfj6qwEUzPYZtf7x6dqUvF4xl

2. **Set runtime to GPU:**  
   `Runtime → Change runtime type → T4 GPU` (or best available)

3. **Sign in to Google** (required to connect runtime and mount Drive)

4. **Run all cells top-to-bottom** — training auto-resumes from Drive checkpoints after disconnection

5. **After training, download from Drive:**
   - `Objectron_Project/exported_models/boxcornernet_best.onnx` → copy to `e:\Compitation\box_corner_net.onnx`
   - `Objectron_Project/reports/final_evaluation_report.json`

---

## Colab Resource Inspection (pre-training)

> **⚠ AUTHORIZATION REQUIRED:** Colab blocks all runtime execution until you sign in.  
> Please sign in with your Google account in the Colab browser pane, then re-run Cell 0.

What was observed before sign-in block:
- Available GPU options: **T4 GPU**, v5e-1 TPU (AI Ultra required)
- Runtime type: Python 3
- Status: Disconnected (no GPU allocated yet)
- Compute Units: cannot be queried programmatically — check at colab.research.google.com under your account

**Before starting full training:**
- Run Cell 0 (resource inspection) and confirm GPU type, VRAM, and disk
- Training budget: **≤ 1 GPU-hour** (per GEMINI.md Rule 3)
- Cell 9 auto-adjusts `max_epochs` if estimated time exceeds budget

---

## Functional Requirements Status

| Req | Description | Status |
|-----|-------------|--------|
| F1 | Camera calibration (chessboard + Objectron intrinsic check) | ✅ Implemented |
| F2 | Classical (Canny/Hough) + Neural (BoxCornerNet) corner detection | ✅ Implemented |
| F3 | Method A: multi-view triangulation + cuboid fit | ✅ Implemented |
| F4 | Method B: single-view metrology + AR depth | ✅ Implemented |
| F5 | Quality gate: BLUR / TRUNCATED / LOW_BASELINE / HIGH_FIT_RESIDUAL | ✅ Implemented |
| F6 | JSON output + 3D wireframe visualization | ✅ Implemented |

---

## Acceptance Criteria

| ID | Criterion | Implementation |
|----|-----------|----------------|
| A1 | Calibration RMS ≤ 0.6 px | `src/calibration.py` + Cell 13 |
| A2 | Method A MAE ≤ 2.0 cm/dimension | `src/method_a.py` + Cell 14 |
| A3 | Vol weight ±15% ≥ 75% test videos | `src/metrics.py` + Cell 14 |
| A4 | Method A 3D IoU ≥ 0.50 | `src/metrics.py` |
| A5 | Method B vs A comparison | Cell 14 / `src/method_b.py` |
| A6 | Quality gate ≥ 90% truncated rejection, ≤ 10% false | `src/quality_gate.py` |
| A7 | Method A latency ≤ 2 s on CPU | `src/method_a.py` (timed) |

---

## Checkpoint & Recovery System

All training artifacts are saved to Google Drive under `Objectron_Project/`:

```
checkpoints/
  ckpt_epoch_000.pt        Per-epoch checkpoint (atomic write + hash verified)
  ckpt_epoch_001.pt
  ...
  latest_checkpoint.pt     Always points to most recent valid checkpoint
  checkpoint_index.json    Hash + metadata for integrity check

best_model/
  best_checkpoint.pt       Best validation epoch checkpoint
  best_model_meta.json

exported_models/
  boxcornernet_best.pt     Full PyTorch model
  boxcornernet_best.onnx   ONNX (for Android / CPU inference)
  boxcornernet_best_torchscript.pt
  model_metadata.json      Keypoint convention, normalization params
```

**Recovery**: Just re-run Cell 9 — it auto-finds and restores the latest valid checkpoint.

---

## Model Architecture

```
Input: RGB image [1, 3, 224, 224]  (ImageNet normalized)
  ↓
MobileNetV3-Large (pretrained ImageNet, features only)
  ↓
GlobalAveragePool → [960]
  ↓
┌─────────────────┬─────────────────┬──────────────────┬──────────────┐
│ Keypoint Head   │ Confidence Head │ Category Head    │ BoxProb Head │
│ 960→512→256→16  │ 960→128→8       │ 960→64→2         │ 960→64→1     │
│ (8×xy, sigmoid) │ (sigmoid)       │ (CE loss)        │ (sigmoid)    │
└─────────────────┴─────────────────┴──────────────────┴──────────────┘

Loss = 10×WingLoss(kpts) + 0.5×BCE(conf) + 0.5×CE(cat) + 0.3×BCE(prob)
Optimizer: AdamW (backbone lr=1e-4, head lr=1e-3)
Scheduler: CosineAnnealingLR
```

**ONNX interface** (for Android `MainActivity.kt`):
- Input: `image [1,3,224,224]`
- Outputs: `is_box_prob [1]`, `bbox [1,4]`, `corners [1,16]`, `dims [1,3]`

---

## Android APK

The standalone Android app (`BoxDim-AI.apk`) uses the ONNX model directly on-device:
- No web server required
- Native ONNX Runtime (`onnxruntime-android:1.19.2`)
- `MainActivity.kt` exposes `BoxDimNative.predictBoxNeural()` to JavaScript
- WebView UI: corner reticles only (no fake box overlay), 3D memory from orbit tracking

---

## Dataset

**Google Objectron** — cereal_box + book categories  
- Train: 150 videos/category × 2 = 300 total  
- Val: ~15% carved from train by video ID (not frame)  
- Test: 50 videos/category × 2 = 100 total (untouched until final eval)  
- Frames: 10 extracted per video → 3 selected for training  
- Storage: ~2–4 GB on Drive (frames + annotations)

**Ground truth used only in:**  
- `src/evaluation/` and `tests/` (post-inference accuracy benchmarking)  
- Never in inference path (GEMINI.md Rule 1)

---

## Dependencies

```
torch>=2.1  torchvision>=0.16  timm>=1.0  onnx>=1.14  onnxruntime>=1.16
opencv-python>=4.8  numpy>=1.24  scipy>=1.10  scikit-learn>=1.3
matplotlib>=3.7  albumentations>=1.3  open3d>=0.17  protobuf>=4.0
requests>=2.31  tqdm>=4.65  pyyaml>=6.0  Pillow>=10.0
```

Install: `pip install -r requirements.txt`
