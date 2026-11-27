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
- **`android_native_app/`** — Native Kotlin Android application with two independent product flavors:
  - `vio` (`com.boxdim.ai`): Redmi Note 12 Camera2 + IMU Visual-Inertial Odometry (VIO) + Single-View Quick 3D Scan.
  - `arcore` (`com.boxdim.ar`): Motorola moto g96 5G ARCore 6-DoF + Depth API + Single-View Quick 3D Scan.
- **`Objectron_Project/`** — Training, ONNX export, and validation scripts (`eval_f4_single_vs_f3.py`).
- **On-Device AI Models** (`android_native_app/app/src/main/assets/models/`):
  - `detector_book_cereal.onnx` — 2-class YOLO11n (`Book`, `Cereal Box`)
  - `boxcornernet_session6_spatial.onnx` — MobileNetV3-Large Session 6 Spatial DSNT 8-corner predictor
- **3D Geometry & Volumetric Billing**:
  - `SingleViewSolver3D`: Vanishing-direction estimation, SO(3) orthogonalization, closed-form 5-DoF + Levenberg-Marquardt refinement, explicit scale handling (`Measured`, `Reference-scaled`, `Depth-estimated`, `Category-estimated`, `Scale-uncertain`), Volume (`L × W × H`), and configurable Volumetric Weight (`(L × W × H) / divisor`).
  - `GeometrySolver3D`: Multi-view Candidate 3 triangulation and rigid cuboid fitting.
