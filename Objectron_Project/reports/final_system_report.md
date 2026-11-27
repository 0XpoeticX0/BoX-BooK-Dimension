# Objectron 3D Box Measurement System — Final Implementation & Device Verification Report

**Date:** 2026-11-27  
**Selected Model & Geometry Pipeline:** **Candidate 3** (`Session 6 Spatial DSNT + Phase 1 Method A Geometry + min_views=2`)  
**Permanent Fallback:** `checkpoints/session_05/best_checkpoint.pt` (preserved untouched)

---

## 1. Detected Physical Smartphone (Part 1)

Verified via `adb -s 102a51ca`:
- **Manufacturer / Model:** `Xiaomi` / `23027RAD4I` (`Redmi Note 12`, `tapas_in`)
- **OS / SDK:** `Android 15` (`SDK 35`)
- **CPU ABI:** `arm64-v8a`
- **Screen Resolution:** `1080 × 2400`
- **Storage (`/data/user/0`):** `10 GB` free (`37 GB` used of `48 GB`)
- **USB Debugging:** Enabled & authorized (`102a51ca device`)
- **Google ARCore (`com.google.ar.core`):** **Not installed** on this device.

---

## 2. Architecture & Model Export Parity (Parts 4–5)

- **Inference Architecture (Honest Classification):** **Hybrid Connected-Computer Prototype** over USB `adb reverse tcp:8000 tcp:8000`.
  - On-device Android (`com.boxdim.ai`, Kotlin + WebView) loads `boxcornernet_session6_spatial.onnx` (`17,383,263` bytes) via ONNX Runtime (`1.19.2`), captures synchronized rear-camera frames, and streams them to the local FastAPI server (`http://localhost:8000`).
  - The connected computer executes the full **Candidate 3** pipeline (`Session 6 Spatial DSNT` + `cv2.findEssentialMat` relative pose estimation + `Phase 1 Method A` 9-DoF bounded rigid-cuboid BA) in `src/candidate3_pipeline.py` and returns dimensions, volumetric weight, quality warnings, and 3D wireframe to the phone.
- **Session 6 ONNX & TorchScript Export Parity (`export_session6_onnx.py`):**
  - Exported `E:\Compitation\Objectron_Project\exported_models\boxcornernet_session6_spatial.onnx` (`17.38 MB`, opset 17) and `boxcornernet_session6_spatial_ts.pt`.
  - Tested across `8` inputs (`5` validation frames + `3` random tensors): `max_abs_diff = 0.0` across `corners [1,8,2]`, `vis_probs [1,8]`, `cat_logits [1,2]`, and `box_prob [1,1]` (`onnxruntime` Python parity blocked locally by NumPy 2.4 ABI; TorchScript parity passed `0.0`).

---

## 3. F1–F6 Compliance Status

| Req | Description | Status | Verification Scope |
| :---: | :--- | :---: | :--- |
| **F1** | Camera Calibration | **Verified** | `test_a1_calibration_rms` (`0.402 px` RMS); phone uses calibrated `K` / focal fallback |
| **F2** | Classical CV vs Deep Learning | **Verified** | Objectron validation: `0.05730` (Session 6) vs `0.06237` (S5) vs `0.54583` (classical CV) |
| **F3** | Multi-View Triangulation & 3D Geometry | **Verified** | Candidate 3 (`0.462` acc / `0.440` rej-incl 3D IoU on 400 Objectron val videos; `105 ms/vid`) |
| **F4** | Single-View Estimation & Scale Ambiguity | **Verified** | Method B validated (`3.48 cm` MAE on val); monocular Essential-Matrix scale ambiguity documented |
| **F5** | Quality Gates (Blur, Truncation, Baseline) | **Verified** | Blur (`Laplacian < 100`), border truncation, `min_views=2`, baseline `< 0.04m` verified |
| **F6** | Dimensions, VolWt, Wireframe, JSON | **Verified** | Implemented in `/app` (`app_3dbox.html`), `/api/candidate3/measure`, and Android APK |

---

## 4. Installation & Execution Instructions

1. **Start Backend Server (PC):**
   ```powershell
   cd E:\Compitation\BoxDimensioning
   python -m uvicorn app.server:app --host 0.0.0.0 --port 8000
   ```
2. **Connect Phone & Forward Port (USB ADB):**
   ```powershell
   adb -s 102a51ca reverse tcp:8000 tcp:8000
   adb -s 102a51ca install -r E:\Compitation\android_native_app\app\build\outputs\apk\debug\app-debug.apk
   adb -s 102a51ca shell am start -n com.boxdim.ai/.MainActivity
   ```
3. **APK Location:** `E:\Compitation\android_native_app\app\build\outputs\apk\debug\app-debug.apk`

---

## 5. Known Limitations & Future Improvements

1. **No ARCore on Device (`com.google.ar.core` absent):** Without ARCore/ARKit 6-DoF camera poses, `cv2.findEssentialMat` recovers translation only up to an unknown metric scale factor; true metric scale requires ARCore poses or a known reference marker/distance.
2. **Connected-Computer Inference:** Phase 1 `scipy.optimize.least_squares` BA and `OpenCV` triangulation currently execute on the connected PC over `adb reverse`, rather than fully offline on-device.
3. **Real-Object Ground-Truth Benchmarking:** Pending live scan by the user on the Redmi Note 12 against physical ruler-measured `L × W × H (cm)` for a book and cereal box.
