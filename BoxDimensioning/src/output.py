"""
output.py
=========
Output formatting, export, visualization, and wireframe projection module.
Exports measurements to JSON / CSV, draws 3D wireframe overlays, generates
comparison visualisations for viva demo, and formats metric evaluation summaries.
"""

from __future__ import annotations

import csv
import json
import logging
import os
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

try:
    import cv2  # type: ignore
    _HAS_CV2 = True
except ImportError:  # pragma: no cover
    _HAS_CV2 = False

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # type: ignore
    _HAS_PLT = True
except ImportError:  # pragma: no cover
    _HAS_PLT = False

from src.utils import corners_8_from_center_lwh, project_points

logger = logging.getLogger(__name__)

# Standard 12 edges of a cuboid given 8 corners ordered as:
# 4 bottom corners (0, 1, 2, 3) in CCW, then 4 top corners (4, 5, 6, 7) in CCW.
CUBOID_EDGES: list[tuple[int, int]] = [
    (0, 1), (1, 2), (2, 3), (3, 0),  # bottom face
    (4, 5), (5, 6), (6, 7), (7, 4),  # top face
    (0, 4), (1, 5), (2, 6), (3, 7),  # vertical edges
]


# ---------------------------------------------------------------------------
# JSON Serialization Helper
# ---------------------------------------------------------------------------

class NumpyEncoder(json.JSONEncoder):
    """Custom JSON encoder converting NumPy scalars and arrays to Python types."""
    def default(self, obj: Any) -> Any:
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


# ---------------------------------------------------------------------------
# Projection and Wireframe Drawing
# ---------------------------------------------------------------------------

def project_box_wireframe(
    corners_3d: np.ndarray,
    K: np.ndarray,
    pose_4x4: np.ndarray,
) -> np.ndarray:
    """Project 8 3D box corners to 2D image coordinates.

    Parameters
    ----------
    corners_3d : np.ndarray (8, 3)
        3D corners in world frame.
    K : np.ndarray (3, 3)
        Camera intrinsics.
    pose_4x4 : np.ndarray (4, 4)
        World-to-camera SE3 pose matrix.

    Returns
    -------
    np.ndarray (8, 2)
        Projected 2D pixel coordinates.
    """
    P = np.asarray(pose_4x4, dtype=float)
    R = P[:3, :3]
    t = P[:3, 3]
    return project_points(corners_3d, K, R, t)


def draw_wireframe(
    image: np.ndarray,
    corners_3d: np.ndarray,
    K: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    color: tuple[int, int, int] = (0, 255, 0),
    thickness: int = 2,
) -> np.ndarray:
    """Project 8 corners of a 3D box into the image, draw 12 edges and dimension labels.

    Parameters
    ----------
    image : np.ndarray (H, W, 3)
        Input RGB/BGR image.
    corners_3d : np.ndarray (8, 3)
        3D box corners ordered as 4 bottom, 4 top (both CCW).
    K : np.ndarray (3, 3)
        Camera intrinsic matrix.
    R : np.ndarray (3, 3)
        Rotation matrix from world to camera.
    t : np.ndarray (3,)
        Translation vector from world to camera.
    color : tuple[int, int, int]
        Line colour (default: green (0, 255, 0)).
    thickness : int
        Line thickness in pixels (default: 2).

    Returns
    -------
    np.ndarray (H, W, 3)
        Annotated image with wireframe and L, W, H labels.
    """
    annotated = image.copy()
    if not _HAS_CV2:
        return annotated

    corners_2d = project_points(corners_3d, K, R, t)

    # Draw the 12 wireframe edges
    for i, j in CUBOID_EDGES:
        pt1 = (int(round(corners_2d[i, 0])), int(round(corners_2d[i, 1])))
        pt2 = (int(round(corners_2d[j, 0])), int(round(corners_2d[j, 1])))
        cv2.line(annotated, pt1, pt2, color, thickness, cv2.LINE_AA)

    # Compute metric edge lengths for annotation if corners are valid
    c3d = np.asarray(corners_3d, dtype=float)
    l_m = float(np.linalg.norm(c3d[1] - c3d[0]))
    w_m = float(np.linalg.norm(c3d[2] - c3d[1]))
    h_m = float(np.linalg.norm(c3d[4] - c3d[0]))

    # Label L on edge (0, 1), W on edge (1, 2), H on edge (0, 4)
    label_specs = [
        ((0, 1), f"L: {l_m * 100:.1f}cm" if l_m > 0 else "L"),
        ((1, 2), f"W: {w_m * 100:.1f}cm" if w_m > 0 else "W"),
        ((0, 4), f"H: {h_m * 100:.1f}cm" if h_m > 0 else "H"),
    ]

    for (i, j), label in label_specs:
        pt1 = corners_2d[i]
        pt2 = corners_2d[j]
        mid_x = int(round((pt1[0] + pt2[0]) / 2.0))
        mid_y = int(round((pt1[1] + pt2[1]) / 2.0))
        cv2.putText(
            annotated,
            label,
            (mid_x, mid_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )

    return annotated


def draw_box_wireframe(
    image: np.ndarray,
    corners_2d: np.ndarray,
    color: tuple[int, int, int] = (0, 255, 0),
    thickness: int = 2,
    dimensions_text: Optional[str] = None,
) -> np.ndarray:
    """Draw 12 edges connecting 8 projected corners on an image.

    Parameters
    ----------
    image : np.ndarray (H, W, 3)
    corners_2d : np.ndarray (8, 2)
    color : tuple[int, int, int]
    thickness : int
    dimensions_text : str, optional

    Returns
    -------
    np.ndarray (H, W, 3)
        Annotated image.
    """
    annotated = image.copy()
    if not _HAS_CV2:
        return annotated

    pts = np.asarray(corners_2d, dtype=float)
    if pts.shape[0] >= 8:
        for i, j in CUBOID_EDGES:
            pt1 = (int(round(pts[i, 0])), int(round(pts[i, 1])))
            pt2 = (int(round(pts[j, 0])), int(round(pts[j, 1])))
            cv2.line(annotated, pt1, pt2, color, thickness, cv2.LINE_AA)

    if dimensions_text:
        cv2.putText(
            annotated,
            dimensions_text,
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )

    return annotated


# ---------------------------------------------------------------------------
# Results JSON Formatting & File I/O
# ---------------------------------------------------------------------------

def create_result_json(
    measurement: dict,
    sequence_name: str,
    frame_index: int,
) -> dict:
    """Create the standard output JSON dictionary and validate all required fields.

    Parameters
    ----------
    measurement : dict
        Measurement dictionary containing box dimensions and quality info.
    sequence_name : str
        Name of the Objectron sequence.
    frame_index : int
        Index of the frame evaluated.

    Returns
    -------
    dict
        Standard result dictionary with keys:
        ``sequence``, ``frame_index``, ``L_cm``, ``W_cm``, ``H_cm``,
        ``volumetric_weight_kg``, ``method``, ``quality_flags``, ``timestamp``.

    Raises
    ------
    ValueError
        If any required field is missing or cannot be derived.
    """
    # Extract dimensions in cm
    l_cm = measurement.get("L_cm")
    w_cm = measurement.get("W_cm")
    h_cm = measurement.get("H_cm")

    if (l_cm is None or w_cm is None or h_cm is None) and "lwh" in measurement:
        lwh = np.asarray(measurement["lwh"], dtype=float)
        l_cm = float(lwh[0] * 100.0)
        w_cm = float(lwh[1] * 100.0)
        h_cm = float(lwh[2] * 100.0)

    if l_cm is None or w_cm is None or h_cm is None:
        raise ValueError(
            f"Measurement must specify L_cm, W_cm, and H_cm (or 'lwh' in metres). Got: {measurement}"
        )

    # Volumetric weight
    vw_kg = measurement.get("volumetric_weight_kg")
    if vw_kg is None:
        vw_kg = float(float(l_cm) * float(w_cm) * float(h_cm) / 5000.0)

    method = measurement.get("method", "Method_A")
    quality_flags = measurement.get("quality_flags", {})
    timestamp = measurement.get("timestamp") or datetime.utcnow().isoformat() + "Z"

    result = {
        "sequence": str(sequence_name),
        "frame_index": int(frame_index),
        "L_cm": round(float(l_cm), 2),
        "W_cm": round(float(w_cm), 2),
        "H_cm": round(float(h_cm), 2),
        "volumetric_weight_kg": round(float(vw_kg), 3),
        "method": str(method),
        "quality_flags": quality_flags if isinstance(quality_flags, dict) else {},
        "timestamp": str(timestamp),
    }

    # Validate all fields present
    required_keys = [
        "sequence", "frame_index", "L_cm", "W_cm", "H_cm",
        "volumetric_weight_kg", "method", "quality_flags", "timestamp"
    ]
    for key in required_keys:
        if key not in result or result[key] is None:
            raise ValueError(f"Missing required field in output JSON: {key}")

    return result


def save_result(
    image_annotated: np.ndarray,
    result_json: dict,
    output_dir: str,
    filename_stem: str,
) -> dict:
    """Save annotated wireframe image and JSON result to disk.

    Parameters
    ----------
    image_annotated : np.ndarray
        Annotated image.
    result_json : dict
        Standard result JSON dict.
    output_dir : str
        Target output directory.
    filename_stem : str
        Base filename (without extension).

    Returns
    -------
    dict
        ``{"image_path": str, "json_path": str}``
    """
    os.makedirs(output_dir, exist_ok=True)

    image_path = os.path.join(output_dir, f"{filename_stem}_wireframe.png")
    json_path = os.path.join(output_dir, f"{filename_stem}_result.json")

    if _HAS_CV2 and image_annotated is not None:
        cv2.imwrite(image_path, image_annotated)
    elif image_annotated is not None and _HAS_PLT:
        # Fallback to matplotlib if cv2 is not available
        plt.imsave(image_path, image_annotated)

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(result_json, f, indent=2, cls=NumpyEncoder)

    return {
        "image_path": image_path,
        "json_path": json_path,
    }


# ---------------------------------------------------------------------------
# Comparison Image (Method A vs Method B vs Ground Truth)
# ---------------------------------------------------------------------------

def create_comparison_image(
    image: np.ndarray,
    measurement_a: dict,
    measurement_b: dict,
    gt: dict,
    K: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
) -> np.ndarray:
    """Generate a side-by-side comparison image: Method A vs Method B with GT overlay.

    Parameters
    ----------
    image : np.ndarray (H, W, 3)
        Input frame image.
    measurement_a : dict
        Method A prediction (dimensions and optional 3D corners).
    measurement_b : dict
        Method B prediction (dimensions and optional 3D corners).
    gt : dict
        Ground truth dimensions and optional 3D corners.
    K : np.ndarray (3, 3)
        Camera intrinsic matrix.
    R : np.ndarray (3, 3)
        World-to-camera rotation.
    t : np.ndarray (3,)
        World-to-camera translation.

    Returns
    -------
    np.ndarray
        Side-by-side visual comparison image for evaluation and viva demo.
    """
    img_left = image.copy()
    img_right = image.copy()

    # Draw Method A wireframe on left
    if "corners_3d" in measurement_a:
        img_left = draw_wireframe(img_left, measurement_a["corners_3d"], K, R, t, color=(0, 255, 0), thickness=2)

    # Draw Method B wireframe on right
    if "corners_3d" in measurement_b:
        img_right = draw_wireframe(img_right, measurement_b["corners_3d"], K, R, t, color=(255, 128, 0), thickness=2)

    # Add titles & stats on each panel
    if _HAS_CV2:
        # Left Panel (Method A)
        la = measurement_a.get("L_cm", 0.0)
        wa = measurement_a.get("W_cm", 0.0)
        ha = measurement_a.get("H_cm", 0.0)
        vwa = measurement_a.get("volumetric_weight_kg", (la * wa * ha) / 5000.0)
        cv2.putText(img_left, "Method A (Sparse SfM)", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        cv2.putText(
            img_left,
            f"{la:.1f} x {wa:.1f} x {ha:.1f} cm | {vwa:.2f} kg",
            (20, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
        )

        # Right Panel (Method B)
        lb = measurement_b.get("L_cm", 0.0)
        wb = measurement_b.get("W_cm", 0.0)
        hb = measurement_b.get("H_cm", 0.0)
        vwb = measurement_b.get("volumetric_weight_kg", (lb * wb * hb) / 5000.0)
        cv2.putText(img_right, "Method B (Metric Depth)", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 128, 0), 2)
        cv2.putText(
            img_right,
            f"{lb:.1f} x {wb:.1f} x {hb:.1f} cm | {vwb:.2f} kg",
            (20, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
        )

        # Concatenate panels horizontally
        combined = np.hstack([img_left, img_right])

        # Bottom banner for Ground Truth
        l_gt = gt.get("L_cm", 0.0)
        w_gt = gt.get("W_cm", 0.0)
        h_gt = gt.get("H_cm", 0.0)
        vw_gt = gt.get("volumetric_weight_kg", (l_gt * w_gt * h_gt) / 5000.0 if (l_gt and w_gt and h_gt) else 0.0)

        banner_height = 60
        banner = np.zeros((banner_height, combined.shape[1], 3), dtype=np.uint8)
        gt_text = (
            f"Ground Truth: {l_gt:.1f} x {w_gt:.1f} x {h_gt:.1f} cm  |  "
            f"Vol. Weight: {vw_gt:.2f} kg"
        )
        cv2.putText(
            banner,
            gt_text,
            (30, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2,
        )

        comparison_img = np.vstack([combined, banner])
        return comparison_img

    return np.hstack([img_left, img_right])


# ---------------------------------------------------------------------------
# Batch Export and Metric Summary Table
# ---------------------------------------------------------------------------

def export_results_json(
    results: list[dict],
    output_path: str,
) -> None:
    """Save evaluation or prediction results to a formatted JSON file."""
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, cls=NumpyEncoder)


def export_results_csv(
    results: list[dict],
    output_path: str,
) -> None:
    """Save results list to a CSV file."""
    if not results:
        return

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    # Collect unique fieldnames across all result dictionaries
    fieldnames: list[str] = []
    for r in results:
        for k in r.keys():
            if k not in fieldnames:
                fieldnames.append(k)

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            row = {}
            for k, v in r.items():
                if isinstance(v, (dict, list)):
                    row[k] = json.dumps(v, cls=NumpyEncoder)
                else:
                    row[k] = v
            writer.writerow(row)


def plot_error_distribution(
    results: list[dict],
    output_path: str,
) -> None:
    """Generate and save MAE and volumetric error distribution plots.

    Parameters
    ----------
    results : list[dict]
        Evaluation results with error metrics.
    output_path : str
        Output file path (e.g. ``outputs/error_distribution.png``).
    """
    if not _HAS_PLT:
        logger.warning("matplotlib not available; skipping error distribution plot.")
        return

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    err_L, err_W, err_H, err_vw = [], [], [], []
    for r in results:
        if "err_L_cm" in r:
            err_L.append(r["err_L_cm"])
        elif "L_cm" in r and "gt_L_cm" in r:
            err_L.append(abs(r["L_cm"] - r["gt_L_cm"]))

        if "err_W_cm" in r:
            err_W.append(r["err_W_cm"])
        elif "W_cm" in r and "gt_W_cm" in r:
            err_W.append(abs(r["W_cm"] - r["gt_W_cm"]))

        if "err_H_cm" in r:
            err_H.append(r["err_H_cm"])
        elif "H_cm" in r and "gt_H_cm" in r:
            err_H.append(abs(r["H_cm"] - r["gt_H_cm"]))

        if "volumetric_weight_error_pct" in r:
            err_vw.append(r["volumetric_weight_error_pct"])
        elif "volumetric_weight_kg" in r and "gt_volumetric_weight_kg" in r and r["gt_volumetric_weight_kg"] > 0:
            err_vw.append(abs(r["volumetric_weight_kg"] - r["gt_volumetric_weight_kg"]) / r["gt_volumetric_weight_kg"] * 100.0)

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    fig.suptitle("Dimension and Volumetric Error Distributions", fontsize=14)

    axes[0, 0].hist(err_L, bins=10, color="skyblue", edgecolor="black")
    axes[0, 0].set_title("Length Absolute Error (cm)")
    axes[0, 0].set_xlabel("Error (cm)")

    axes[0, 1].hist(err_W, bins=10, color="salmon", edgecolor="black")
    axes[0, 1].set_title("Width Absolute Error (cm)")
    axes[0, 1].set_xlabel("Error (cm)")

    axes[1, 0].hist(err_H, bins=10, color="lightgreen", edgecolor="black")
    axes[1, 0].set_title("Height Absolute Error (cm)")
    axes[1, 0].set_xlabel("Error (cm)")

    axes[1, 1].hist(err_vw, bins=10, color="gold", edgecolor="black")
    axes[1, 1].set_title("Volumetric Weight Error (%)")
    axes[1, 1].set_xlabel("Error (%)")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


def render_result_summary(
    metrics_summary: dict,
    output_path: Optional[str] = None,
) -> str:
    """Format metrics dict (A1-A6) into a markdown summary table.

    Parameters
    ----------
    metrics_summary : dict
        Dictionary of computed metric values.
    output_path : str, optional
        Path to save the generated markdown summary.

    Returns
    -------
    str
        Markdown formatted string.
    """
    mae_l = metrics_summary.get("mae_L", 0.0)
    mae_w = metrics_summary.get("mae_W", 0.0)
    mae_h = metrics_summary.get("mae_H", 0.0)
    iou = metrics_summary.get("iou_3d_mean", metrics_summary.get("mean_iou_3d", 0.0))
    vol_acc = metrics_summary.get("vol_weight_within_15pct_rate", metrics_summary.get("vol_accuracy_pct", 0.0))
    rej_rate = metrics_summary.get("true_rejection_rate", metrics_summary.get("truncation_rejection_rate", 0.0))
    false_rej = metrics_summary.get("false_rejection_rate", 0.0)

    pass_l = "PASS" if mae_l <= 2.0 else "FAIL"
    pass_w = "PASS" if mae_w <= 2.0 else "FAIL"
    pass_h = "PASS" if mae_h <= 2.0 else "FAIL"
    pass_iou = "PASS" if iou >= 0.50 else "FAIL"
    pass_vol = "PASS" if vol_acc >= 0.75 else "FAIL"
    pass_rej = "PASS" if rej_rate >= 0.90 else "FAIL"
    pass_frej = "PASS" if false_rej <= 0.10 else "FAIL"

    table_lines = [
        "# Box Dimensioning Evaluation Summary (A1-A6)",
        "",
        "| Metric | Value | Threshold | Status |",
        "| :--- | :--- | :--- | :--- |",
        f"| **A1: MAE Length** | {mae_l:.2f} cm | ≤ 2.0 cm | **{pass_l}** |",
        f"| **A2: MAE Width** | {mae_w:.2f} cm | ≤ 2.0 cm | **{pass_w}** |",
        f"| **A3: MAE Height** | {mae_h:.2f} cm | ≤ 2.0 cm | **{pass_h}** |",
        f"| **A4: Mean 3D IoU** | {iou:.3f} | ≥ 0.50 | **{pass_iou}** |",
        f"| **A5: Vol. Weight Error ≤15%** | {vol_acc * 100:.1f}% | ≥ 75.0% | **{pass_vol}** |",
        f"| **A6: Truncated Rejection Rate** | {rej_rate * 100:.1f}% | ≥ 90.0% | **{pass_rej}** |",
        f"| **A6: False Rejection Rate** | {false_rej * 100:.1f}% | ≤ 10.0% | **{pass_frej}** |",
        "",
    ]
    md_text = "\n".join(table_lines)

    if output_path is not None:
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(md_text)

    return md_text
