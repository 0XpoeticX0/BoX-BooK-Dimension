# BoX-BooK-Dimension

On-device 3D Box & Book Dimensioning for Volumetric-Weight Billing.

## Examples

### Book — Single-Image Quick 3D Scan (Redmi Note 12 · `com.boxdim.ai`)
| Input Image | Predicted 8 Corners & Reprojection | Reconstructed 3D Model |
| :---: | :---: | :---: |
| ![Book Input](examples/book_input.jpg) | ![Book 2D Corners](examples/book_2d_corners.png) | ![Book Quick 3D](examples/book_quick_3d.png) |

### Cereal Box — Reference-Scaled & Volumetric Weight (Redmi Note 12 · `com.boxdim.ai`)
| Input Image | Calibrated 3D Model + Volume & Vol Weight |
| :---: | :---: |
| ![Cereal Input](examples/cereal_input.jpg) | ![Cereal Calibrated 3D](examples/cereal_quick_3d_calibrated.png) |

## Architecture
- **`android_parcel_v3/`** — **Parcel3D (`com.boxdim.parcel3d`, `v3.4.0-offline`)** native Kotlin + Jetpack Compose Material 3 offline parcel dimensioning app for Redmi Note 12 (Android 15, Snapdragon 685):
  - **On-Device AI Models** (`android_parcel_v3/app/src/main/assets/models/`):
    - `yolo11n_parcel_320.onnx` (`10.05 MB`) — Parcel bounding-box detector
    - `v1_class_agnostic_224.onnx` (`16.37 MB`) — Class-agnostic 8-corner DSNT geometry model
  - **Tracking, Edge Refinement & VIO**:
    - `PersistentPackageTracker` (`PKG-xx` track ID, 5-frame dip bridging with optical-flow shift, corner jump outlier rejection)
    - `ImageEdgeEvidence` (Sobel local corner refinement, visible vs. hidden 12-edge scoring, full-frame blur)
    - `VisualInertialOdometry` + `ImuSynchronizer` + `CameraCalibration` (Camera2 + IMU VIO without ARCore)
    - `GeometrySolver3D` (multi-view DLT triangulation & rigid cuboid fitting) + `SingleViewSolver3D`
  - **Automatic Result States**: `Measuring`, `Measurement successful`, `Low confidence — rescan required`, `Metric calibration required`, `Unsupported object geometry`, plus automatic Volume (`L × W × H`), Volumetric Weight (`L × W × H / divisor`, default `5000`), Camera Distance, SQLite history (with `NULL` for unscaled dimensions), and JSON export.
  - **Build & Unit Test**:
    ```powershell
    cd android_parcel_v3
    .\gradlew.bat :app:testDebugUnitTest :app:assembleRelease --no-daemon
    ```
- **`universal_pipeline/`** — Universal 20 GB training, ONNX export, and validation pipeline (`config_20gb.yaml`, `RUN_INSTRUCTIONS.md`).
- **`android_native_app/`** — Legacy native Kotlin Android application (`vio` / `arcore` flavors).
- **`Objectron_Project/`** — Training, ONNX export, and validation scripts (`eval_f4_single_vs_f3.py`).
- **On-Device AI Models** (`android_native_app/app/src/main/assets/models/`):
  - `detector_book_cereal.onnx` — 2-class YOLO11n (`Book`, `Cereal Box`)
  - `boxcornernet_session6_spatial.onnx` — MobileNetV3-Large Session 6 Spatial DSNT 8-corner predictor
- **3D Geometry & Volumetric Billing**:
  - `SingleViewSolver3D`: Vanishing-direction estimation, SO(3) orthogonalization, closed-form 5-DoF + Levenberg-Marquardt refinement, explicit scale handling (`Measured`, `Reference-scaled`, `Depth-estimated`, `Category-estimated`, `Scale-uncertain`), Volume (`L × W × H`), and configurable Volumetric Weight (`(L × W × H) / divisor`).
  - `GeometrySolver3D`: Multi-view Candidate 3 triangulation and rigid cuboid fitting.
