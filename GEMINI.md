# Project 3: Box Dimensioning from Phone Video for Volumetric-Weight Billing
## Workspace Guardrails & Architectural Invariants (`GEMINI.md`)

This file defines the strict, non-negotiable architectural guardrails and engineering constraints for **Project 3: Box Dimensioning from Phone Video for Volumetric-Weight Billing**. Every agent, module, and script in this workspace MUST adhere to these rules at all times.

---

### RULE 1: ZERO GROUND-TRUTH LEAKAGE (STRICT INFERENCE ISOLATION)
- **Prohibited Modules:** Code inside `src/calibration/`, `src/segmentation/`, `src/geometry/`, `src/tracking/`, `src/quality_gate/`, `src/camera/`, and `app/` is **strictly forbidden** from reading, parsing, or referencing Objectron ground-truth 3D boxes (`geometry.pbdata` bounding box annotations, keypoint labels, or synthetic dimensions).
- **Authorized Modules:** Ground truth `geometry.pbdata` reading is permitted **ONLY** within `src/evaluation/` and `tests/` for post-inference accuracy benchmarking against Acceptance Criteria A2–A5.
- **Inference Verification:** At runtime, the inference pipeline receives ONLY the raw video frames, camera intrinsics $K$, and user click prompt $(u, v)$ (or AR ground plane / depth estimation). It must reconstruct metric dimensions independently.

---

### RULE 2: NO RIGID / FAKE OVERLAYS (TRUE 6-DoF 3D VERTEX DEFORMATION)
- **Prohibited Patterns:** Never draw an axis-aligned 2D rectangle, a rigid static screen-space template, or an overlay that merely translates based on the 2D box centroid $(x, y)$.
- **Mandatory 3D Pipeline:** The wireframe must represent a true 6-Degrees-of-Freedom (6-DoF) physical cuboid with 8 independently computed 3D vertices ($V_0 \dots V_7$) in world/camera space.
- **Perspective Dynamics:** As the camera moves, rotates, pitches, or changes distance, every one of the 12 edges must deform, pivot, and scale in accordance with true projective pinhole geometry ($P_i \sim K [R | t] V_i$).

---

### RULE 3: LOCAL CPU/DIRECTML EFFICIENCY & BOUNDED LATENCY
- **Model Efficiency:** AI models (`SAM 2.1 Tiny` / `MobileSAM`, `Depth-Anything-V2-Small`) must run efficiently on local CPU / DirectML.
- **Latency Threshold (A7):** Multi-view Method A geometric cuboid fitting must execute in $\le 2.0\text{ seconds}$ per measurement on CPU.
- **Training Guardrail:** Any fine-tuning or keypoint head training on Objectron training frames must strictly require $\le 1\text{ GPU-hour}$ (or $\le 15\text{ minutes}$ on a lightweight head).

---

### RULE 4: AUTO-VERIFY EVERYTHING (NO UNVERIFIED CLAIMS)
- The implementation is not complete until all of the following are verified:
  1. `pytest tests/test_acceptance_criteria.py -v` passes with all 7 criteria (A1–A7) validated.
  2. The interactive dark-mode web application (`http://localhost:8000`) renders cleanly with zero JavaScript console or WebSocket errors.
  3. The USB Phone Bridge (`scripts/start_usb_phone.py`) detects the connected Android phone, sets up `adb reverse tcp:8000 tcp:8000`, and streams live rear-camera frames with live distance telemetry and 3D cuboid reconstruction.
