# BoX-BooK-Dimension

On-device 3D Box & Book Dimensioning for Volumetric-Weight Billing.

## Highlights
- **Android Native Apps** (`android_native_app/`):
  - `vio` flavor (`com.boxdim.ai`): Redmi Note 12 on-device Camera2 + IMU Visual-Inertial Odometry (VIO) + Quick 3D Scan (single-view 2D-to-3D reconstruction).
  - `arcore` flavor (`com.boxdim.ar`): Motorola moto g96 5G ARCore 6-DoF + Depth API + Quick 3D Scan.
- **On-Device AI Models**:
  - 2-class YOLO11n (`Book`, `Cereal Box`) ONNX detector (`detector_book_cereal.onnx`)
  - MobileNetV3-Large Session 6 Spatial DSNT 8-corner ONNX model (`boxcornernet_session6_spatial.onnx`)
- **Single-View & Multi-View 3D Geometry**:
  - `SingleViewSolver3D`: Vanishing-direction estimation + SO(3) orthogonalization + 5-DoF closed-form + Levenberg-Marquardt reprojection refinement, explicit scale handling (`Measured`, `Reference-scaled`, `Depth-estimated`, `Category-estimated`, `Scale-uncertain`), Volume (`L × W × H`), and configurable Volumetric Weight (`(L × W × H) / divisor`).
  - `GeometrySolver3D`: Multi-view Candidate 3 triangulation + rigid cuboid fitting.
