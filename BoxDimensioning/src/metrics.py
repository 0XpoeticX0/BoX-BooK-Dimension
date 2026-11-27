"""
metrics.py
==========
Evaluation metrics for the Box Dimensioning project.

Metrics A1-A6:
  A1: MAE L (cm)
  A2: MAE W (cm)
  A3: MAE H (cm)
  A4: Mean 3D IoU
  A5: Volumetric weight error (%)
  A6: Sequence success rate (%)
"""

from __future__ import annotations

import logging
from typing import List, Optional

import numpy as np
from scipy.spatial import ConvexHull  # type: ignore

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Geometric helpers
# ---------------------------------------------------------------------------

def box_corners_from_lwh_pose(
    lwh_m: np.ndarray,
    rotation_3x3: np.ndarray,
    translation_3: np.ndarray,
) -> np.ndarray:
    """Compute 8 corner positions of a cuboid in world/camera space.

    Parameters
    ----------
    lwh_m : array-like (3,)
        Length, Width, Height in metres.
    rotation_3x3 : array-like (3,3)
        Rotation matrix from object frame to world frame.
    translation_3 : array-like (3,)
        Translation of the box centre in world frame.

    Returns
    -------
    corners : np.ndarray (8, 3)
        3D coordinates of all 8 corners.
    """
    lwh = np.asarray(lwh_m, dtype=float)
    R = np.asarray(rotation_3x3, dtype=float)
    t = np.asarray(translation_3, dtype=float)

    l, w, h = lwh / 2.0  # half-extents

    # 8 corners in local object frame (centred at origin)
    local = np.array([
        [-l, -w, -h],
        [ l, -w, -h],
        [ l,  w, -h],
        [-l,  w, -h],
        [-l, -w,  h],
        [ l, -w,  h],
        [ l,  w,  h],
        [-l,  w,  h],
    ], dtype=float)

    # Transform to world frame
    corners = (R @ local.T).T + t  # (8, 3)
    return corners


# ---------------------------------------------------------------------------
# 3D IoU using convex hull intersection volume
# ---------------------------------------------------------------------------

def _convex_hull_volume(pts: np.ndarray) -> float:
    """Return the volume of the convex hull of *pts* (N×3)."""
    try:
        hull = ConvexHull(pts)
        return float(hull.volume)
    except Exception:
        return 0.0


def iou_3d(
    box1_corners: np.ndarray,
    box2_corners: np.ndarray,
    n_samples: int = 50_000,
) -> float:
    """Estimate 3D IoU between two cuboids defined by their 8 corners.

    Uses Monte-Carlo sampling inside the axis-aligned bounding box of the
    union to estimate the intersection volume, then computes:
      IoU = V_intersection / V_union

    For exact computation the ConvexHull of each box is used to test point
    membership (via the half-space representation).

    Parameters
    ----------
    box1_corners : np.ndarray (8, 3)
    box2_corners : np.ndarray (8, 3)
    n_samples : int
        Monte-Carlo sample count (higher = more accurate but slower).

    Returns
    -------
    float in [0, 1]
    """
    b1 = np.asarray(box1_corners, dtype=float)
    b2 = np.asarray(box2_corners, dtype=float)

    try:
        hull1 = ConvexHull(b1)
        hull2 = ConvexHull(b2)
    except Exception:
        return 0.0

    vol1 = float(hull1.volume)
    vol2 = float(hull2.volume)

    if vol1 == 0 or vol2 == 0:
        return 0.0

    # Axis-aligned bounding box of the union
    all_pts = np.vstack([b1, b2])
    lo = all_pts.min(axis=0)
    hi = all_pts.max(axis=0)
    extent = hi - lo

    rng = np.random.default_rng(42)
    samples = rng.uniform(lo, hi, size=(n_samples, 3))

    def _in_hull(pts: np.ndarray, hull: ConvexHull) -> np.ndarray:
        # A×x ≤ b for all half-spaces  (equations: [A | b])
        A = hull.equations[:, :3]
        b = hull.equations[:, 3]
        return np.all(samples @ A.T + b[None, :] <= 1e-10, axis=1)

    in1 = _in_hull(samples, hull1)
    in2 = _in_hull(samples, hull2)
    in_both = in1 & in2
    in_either = in1 | in2

    n_either = in_either.sum()
    if n_either == 0:
        return 0.0

    # Scale to real volumes
    box_volume = float(np.prod(extent)) if np.all(extent > 0) else 1.0
    sample_density = n_samples / box_volume if box_volume > 0 else 1.0

    vol_intersection = in_both.sum() / n_samples * box_volume
    vol_union = in_either.sum() / n_samples * box_volume

    return float(vol_intersection / vol_union) if vol_union > 0 else 0.0


# ---------------------------------------------------------------------------
# Dimension metrics
# ---------------------------------------------------------------------------

def mae_dimensions(
    pred_lwh: np.ndarray,
    gt_lwh: np.ndarray,
) -> dict:
    """Per-axis Mean Absolute Error in centimetres.

    Parameters
    ----------
    pred_lwh : array-like (3,)  or (N, 3)
        Predicted L, W, H in centimetres.
    gt_lwh : array-like (3,)  or (N, 3)
        Ground-truth L, W, H in centimetres.

    Returns
    -------
    dict with keys: ``mae_L``, ``mae_W``, ``mae_H``, ``mae_mean`` (all cm).
    """
    pred = np.asarray(pred_lwh, dtype=float)
    gt = np.asarray(gt_lwh, dtype=float)

    if pred.ndim == 1:
        pred = pred[None, :]
        gt = gt[None, :]

    err = np.abs(pred - gt)
    mae_L = float(err[:, 0].mean())
    mae_W = float(err[:, 1].mean())
    mae_H = float(err[:, 2].mean())
    return {
        "mae_L": mae_L,
        "mae_W": mae_W,
        "mae_H": mae_H,
        "mae_mean": float(np.mean([mae_L, mae_W, mae_H])),
    }


# ---------------------------------------------------------------------------
# Volumetric weight
# ---------------------------------------------------------------------------

def volumetric_weight(
    L_cm: float,
    W_cm: float,
    H_cm: float,
    divisor: float = 5000.0,
) -> float:
    """Compute volumetric (dimensional) weight in kg.

    ``vw = L_cm × W_cm × H_cm / divisor``

    Standard logistics divisor is 5000 (DHL, FedEx, UPS domestic).

    Parameters
    ----------
    L_cm, W_cm, H_cm : float
        Box dimensions in centimetres.
    divisor : float
        Volumetric divisor (default 5000).

    Returns
    -------
    float : volumetric weight in kg.
    """
    return float(L_cm * W_cm * H_cm / divisor)


def volumetric_weight_error_pct(
    pred_lwh_cm: np.ndarray,
    gt_lwh_cm: np.ndarray,
    divisor: float = 5000.0,
) -> float:
    """Percentage error in volumetric weight.

    Parameters
    ----------
    pred_lwh_cm : array-like (3,)
        Predicted L, W, H in cm.
    gt_lwh_cm : array-like (3,)
        Ground-truth L, W, H in cm.
    divisor : float

    Returns
    -------
    float : |pred_vw - gt_vw| / gt_vw × 100  (percentage).
    """
    p = np.asarray(pred_lwh_cm, dtype=float)
    g = np.asarray(gt_lwh_cm, dtype=float)
    pred_vw = volumetric_weight(p[0], p[1], p[2], divisor)
    gt_vw = volumetric_weight(g[0], g[1], g[2], divisor)
    if gt_vw == 0:
        return 0.0
    return float(abs(pred_vw - gt_vw) / gt_vw * 100.0)


# ---------------------------------------------------------------------------
# Full test-set evaluator
# ---------------------------------------------------------------------------

def evaluate_test_set(results: list[dict], divisor: float = 5000.0) -> dict:
    """Compute all A1-A6 metrics over a list of per-sequence result dicts.

    Accepts dicts with either:
      - ``pred_lwh_cm`` and ``gt_lwh_cm`` (arrays/lists of 3), OR
      - ``L_cm, W_cm, H_cm`` and ``gt_L_cm, gt_W_cm, gt_H_cm``

    Optional keys:
        pred_corners : array (8,3) — predicted box corners in metres
        gt_corners   : array (8,3) — ground-truth box corners in metres
        success      : bool — whether the sequence was processed successfully
        accepted     : bool — quality gate pass/fail
        gt_accepted  : bool — ground truth of whether frame/sequence is valid

    Returns
    -------
    dict with both descriptive keys (mae_L, vol_weight_within_15pct, etc.)
    and standard benchmark keys (A1_mae_L_cm, etc.).
    """
    if not results:
        return {
            "mae_L": float("nan"),
            "mae_W": float("nan"),
            "mae_H": float("nan"),
            "A1_mae_L_cm": float("nan"),
            "A2_mae_W_cm": float("nan"),
            "A3_mae_H_cm": float("nan"),
            "vol_weight_within_15pct": 0.0,
            "mean_iou_3d": float("nan"),
            "A4_iou3d_mean": float("nan"),
            "A5_vw_error_pct": float("nan"),
            "A6_success_rate_pct": float("nan"),
            "reject_rate": 0.0,
            "false_reject_rate": 0.0,
            "n_sequences": 0,
            "n_success": 0,
        }

    all_pred = []
    all_gt = []
    iou_scores = []
    vw_errors = []
    successes = []
    rejections = []
    false_rejections = []
    total_gt_valid = 0
    total_gt_invalid = 0
    true_rejections = 0

    for r in results:
        # Support both naming conventions
        if "pred_lwh_cm" in r:
            pred = np.asarray(r["pred_lwh_cm"], dtype=float)
        elif "L_cm" in r:
            pred = np.array([r["L_cm"], r["W_cm"], r["H_cm"]], dtype=float)
        elif "lwh_cm" in r:
            pred = np.asarray(r["lwh_cm"], dtype=float)
        else:
            raise KeyError("Result dict must contain 'pred_lwh_cm' or 'L_cm, W_cm, H_cm'")

        if "gt_lwh_cm" in r:
            gt = np.asarray(r["gt_lwh_cm"], dtype=float)
        elif "gt_L_cm" in r:
            gt = np.array([r["gt_L_cm"], r["gt_W_cm"], r["gt_H_cm"]], dtype=float)
        else:
            raise KeyError("Result dict must contain 'gt_lwh_cm' or 'gt_L_cm, gt_W_cm, gt_H_cm'")

        all_pred.append(pred)
        all_gt.append(gt)

        vw_err = volumetric_weight_error_pct(pred, gt, divisor)
        vw_errors.append(vw_err)

        if "pred_corners" in r and "gt_corners" in r:
            iou = iou_3d(
                np.asarray(r["pred_corners"], dtype=float),
                np.asarray(r["gt_corners"], dtype=float),
            )
            iou_scores.append(iou)
        else:
            # If explicit corners are not provided, estimate IoU from axis-aligned boxes
            # using predicted and gt dimensions at origin
            try:
                b1 = box_corners_from_lwh_pose(pred / 100.0, np.eye(3), np.zeros(3))
                b2 = box_corners_from_lwh_pose(gt / 100.0, np.eye(3), np.zeros(3))
                iou = iou_3d(b1, b2, n_samples=10000)
                iou_scores.append(iou)
            except Exception:
                pass

        successes.append(bool(r.get("success", True)))

        # Quality gate rejection stats
        accepted = r.get("accepted", True)
        rejections.append(not accepted)

        if "gt_accepted" in r:
            if r["gt_accepted"]:
                total_gt_valid += 1
                if not accepted:
                    false_rejections.append(True)
                else:
                    false_rejections.append(False)
            else:
                total_gt_invalid += 1
                if not accepted:
                    true_rejections += 1

    pred_arr = np.array(all_pred)   # (N, 3)
    gt_arr = np.array(all_gt)       # (N, 3)
    err = np.abs(pred_arr - gt_arr)

    n_success = sum(successes)
    n_total = len(results)

    mae_L = float(err[:, 0].mean())
    mae_W = float(err[:, 1].mean())
    mae_H = float(err[:, 2].mean())
    mean_iou = float(np.mean(iou_scores)) if iou_scores else 0.0

    vw_within_15 = float(np.mean([1.0 if e <= 15.0 else 0.0 for e in vw_errors])) if vw_errors else 0.0
    if total_gt_invalid > 0:
        reject_rate = float(true_rejections / total_gt_invalid)
    else:
        reject_rate = float(np.mean(rejections)) if rejections else 1.0
    false_reject_rate = float(np.mean(false_rejections)) if total_gt_valid > 0 else 0.0

    return {
        "mae_L": mae_L,
        "mae_W": mae_W,
        "mae_H": mae_H,
        "A1_mae_L_cm": mae_L,
        "A2_mae_W_cm": mae_W,
        "A3_mae_H_cm": mae_H,
        "vol_weight_within_15pct": vw_within_15,
        "mean_iou_3d": mean_iou,
        "A4_iou3d_mean": mean_iou,
        "A5_vw_error_pct": float(np.mean(vw_errors)),
        "A6_success_rate_pct": float(n_success / n_total * 100) if n_total else float("nan"),
        "reject_rate": reject_rate,
        "false_reject_rate": false_reject_rate,
        "n_sequences": n_total,
        "n_success": n_success,
    }
