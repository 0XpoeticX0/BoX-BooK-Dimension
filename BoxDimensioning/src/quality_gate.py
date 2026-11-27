"""
quality_gate.py
===============
Quality gate and frame rejection filters for Box Dimensioning.
Rejects blurry frames, static frame pairs, poorly fitted cuboids, and truncated boxes.
Ensures compliance with Acceptance Criteria A6 (≥90% rejection of truncated frames,
≤10% false rejections of fully-visible frames).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

try:
    from src.utils import compute_baseline, laplacian_variance
except ImportError:
    from utils import compute_baseline, laplacian_variance  # type: ignore

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Quality Report Data Structure
# ---------------------------------------------------------------------------

@dataclass
class QualityReport:
    """Report holding sequence and frame quality check statistics."""
    total_frames: int = 0
    passed_frames: int = 0
    rejected_blurry: int = 0
    rejected_static: int = 0
    rejected_truncated: int = 0
    rejected_fit: int = 0
    flags: dict = field(default_factory=dict)

    @property
    def pass_rate(self) -> float:
        return (self.passed_frames / self.total_frames) if self.total_frames > 0 else 0.0


# ---------------------------------------------------------------------------
# Core Quality Check Functions
# ---------------------------------------------------------------------------

def check_blur(image: np.ndarray, threshold: float = 100.0) -> dict:
    """Check if an image has sufficient sharpness via Laplacian variance.

    Parameters
    ----------
    image : np.ndarray
        Grayscale or colour image (H, W) or (H, W, C).
    threshold : float
        Minimum Laplacian variance threshold (default: 100.0).

    Returns
    -------
    dict
        ``{"passed": bool, "reason": str, "score": float}``
        reason is ``"BLUR_TOO_HIGH"`` if failed, else empty string.
    """
    if image is None or image.size == 0:
        return {"passed": False, "reason": "BLUR_TOO_HIGH", "score": 0.0}

    score = float(laplacian_variance(image))
    passed = bool(score >= threshold)
    return {
        "passed": passed,
        "reason": "" if passed else "BLUR_TOO_HIGH",
        "score": score,
    }


def check_truncation(
    corners_2d: np.ndarray,
    image_shape: tuple,
    margin_px: int = 5,
) -> dict:
    """Check if 2D projected corners are truncated by the image boundaries.

    A corner is considered truncated if it falls outside the image or within
    ``margin_px`` pixels of any image boundary.

    Parameters
    ----------
    corners_2d : np.ndarray (N, 2)
        2D pixel coordinates of box corners.
    image_shape : tuple
        Image shape (H, W) or (H, W, C).
    margin_px : int
        Pixel margin from image border (default: 5).

    Returns
    -------
    dict
        ``{"passed": bool, "reason": str, "truncated_corners": list[int]}``
        reason is ``"BOX_TRUNCATED"`` if any corner is truncated, else empty string.
    """
    if corners_2d is None:
        return {"passed": True, "reason": "", "truncated_corners": []}

    pts = np.asarray(corners_2d, dtype=float)
    if pts.size == 0:
        return {"passed": True, "reason": "", "truncated_corners": []}

    H, W = int(image_shape[0]), int(image_shape[1])
    truncated_corners: list[int] = []

    for i, pt in enumerate(pts):
        x, y = float(pt[0]), float(pt[1])
        if (x < margin_px) or (x > (W - 1 - margin_px)) or (y < margin_px) or (y > (H - 1 - margin_px)):
            truncated_corners.append(i)

    passed = len(truncated_corners) == 0
    return {
        "passed": passed,
        "reason": "" if passed else "BOX_TRUNCATED",
        "truncated_corners": truncated_corners,
    }


def check_baseline(
    pose1: np.ndarray,
    pose2: np.ndarray,
    min_baseline_m: float = 0.05,
) -> dict:
    """Compute translation distance between two camera poses and verify adequacy.

    Parameters
    ----------
    pose1 : np.ndarray (4, 4) or (3, 4) or (3,)
        Camera pose 1 (world-to-camera SE3 matrix or position).
    pose2 : np.ndarray (4, 4) or (3, 4) or (3,)
        Camera pose 2 (world-to-camera SE3 matrix or position).
    min_baseline_m : float
        Minimum required translation between camera centres in metres (default: 0.05).

    Returns
    -------
    dict
        ``{"passed": bool, "reason": str, "baseline_m": float}``
        reason is ``"BASELINE_TOO_SMALL"`` if failed, else empty string.
    """
    P1 = np.asarray(pose1, dtype=float)
    P2 = np.asarray(pose2, dtype=float)

    if P1.shape == (4, 4) and P2.shape == (4, 4):
        baseline_m = float(compute_baseline(P1, P2))
    elif P1.shape == (3, 4) and P2.shape == (3, 4):
        c1 = -(P1[:3, :3].T @ P1[:3, 3])
        c2 = -(P2[:3, :3].T @ P2[:3, 3])
        baseline_m = float(np.linalg.norm(c2 - c1))
    elif P1.size == 3 and P2.size == 3:
        baseline_m = float(np.linalg.norm(P2.ravel() - P1.ravel()))
    else:
        # Fallback to compute_baseline
        baseline_m = float(compute_baseline(P1, P2))

    passed = bool(baseline_m >= min_baseline_m)
    return {
        "passed": passed,
        "reason": "" if passed else "BASELINE_TOO_SMALL",
        "baseline_m": baseline_m,
    }


def check_fit_residual(residual: float, threshold: float = 0.03) -> dict:
    """Check if the 3D cuboid fitting residual is acceptable.

    Parameters
    ----------
    residual : float
        Mean fitting residual in metres.
    threshold : float
        Maximum acceptable residual in metres (default: 0.03).

    Returns
    -------
    dict
        ``{"passed": bool, "reason": str, "residual": float}``
        reason is ``"FIT_RESIDUAL_TOO_HIGH"`` if failed, else empty string.
    """
    res_val = float(residual)
    passed = bool(res_val <= threshold)
    return {
        "passed": passed,
        "reason": "" if passed else "FIT_RESIDUAL_TOO_HIGH",
        "residual": res_val,
    }


def evaluate_frame(
    image: Optional[np.ndarray],
    corners_2d: Optional[np.ndarray],
    config: Optional[dict] = None,
    pose1: Optional[np.ndarray] = None,
    pose2: Optional[np.ndarray] = None,
    residual: Optional[float] = None,
) -> dict:
    """Run all applicable quality checks on a frame and return an aggregated verdict.

    Parameters
    ----------
    image : np.ndarray, optional
        Frame image for sharpness evaluation.
    corners_2d : np.ndarray (N, 2), optional
        Projected corners for truncation evaluation.
    config : dict, optional
        Configuration dictionary containing quality_gate thresholds.
    pose1, pose2 : np.ndarray, optional
        Camera poses for baseline check.
    residual : float, optional
        Cuboid fitting residual in metres.

    Returns
    -------
    dict
        ``{"accepted": bool, "reason_codes": list[str], "checks": dict}``
    """
    cfg = config or {}
    q_cfg = cfg.get("quality_gate", cfg)

    blur_thresh = float(q_cfg.get("blur_threshold", 100.0))
    margin_px = int(q_cfg.get("truncation_margin_px", 5))
    min_baseline = float(q_cfg.get("baseline_min_m", 0.05))
    fit_thresh = float(q_cfg.get("fit_residual_max", 0.03))

    checks: dict[str, Any] = {}

    if image is not None:
        checks["blur"] = check_blur(image, threshold=blur_thresh)
        img_shape = image.shape
    else:
        img_shape = (1080, 1920)

    if corners_2d is not None:
        checks["truncation"] = check_truncation(corners_2d, img_shape, margin_px=margin_px)

    if pose1 is not None and pose2 is not None:
        checks["baseline"] = check_baseline(pose1, pose2, min_baseline_m=min_baseline)

    if residual is not None:
        checks["fit_residual"] = check_fit_residual(residual, threshold=fit_thresh)

    reason_codes: list[str] = [
        chk["reason"] for chk in checks.values() if not chk.get("passed", False) and chk.get("reason")
    ]
    accepted = len(reason_codes) == 0

    return {
        "accepted": accepted,
        "reason_codes": reason_codes,
        "checks": checks,
    }


def evaluate_rejection_accuracy(
    results: list[Union[dict, bool]],
    gt_truncated: list[bool],
) -> dict:
    """Evaluate quality gate rejection accuracy against ground truth truncation labels.

    Evaluates requirement A6:
      - True Rejection Rate (recall on truncated frames) ≥ 0.90
      - False Rejection Rate (false alarm rate on visible frames) ≤ 0.10

    Parameters
    ----------
    results : list[dict or bool]
        List of frame evaluation results (each with 'accepted' bool) or boolean acceptances.
    gt_truncated : list[bool]
        List of ground truth flags where True means the frame is truncated (should be rejected).

    Returns
    -------
    dict with keys:
        - ``true_rejection_rate`` : float (0.0 to 1.0)
        - ``false_rejection_rate`` : float (0.0 to 1.0)
        - ``confusion_matrix`` : dict with counts for true_rejections, false_acceptances,
                                 false_rejections, true_acceptances
    """
    if len(results) != len(gt_truncated):
        raise ValueError(
            f"Length mismatch: results ({len(results)}) vs gt_truncated ({len(gt_truncated)})"
        )

    tr = 0  # True Rejections: GT is truncated (True) AND rejected (accepted == False)
    fa = 0  # False Acceptances: GT is truncated (True) AND accepted (accepted == True)
    fr = 0  # False Rejections: GT is fully visible (False) AND rejected (accepted == False)
    ta = 0  # True Acceptances: GT is fully visible (False) AND accepted (accepted == True)

    for res, is_trunc in zip(results, gt_truncated):
        if isinstance(res, dict):
            accepted = bool(res.get("accepted", True))
        else:
            accepted = bool(res)

        if is_trunc:
            if not accepted:
                tr += 1
            else:
                fa += 1
        else:
            if not accepted:
                fr += 1
            else:
                ta += 1

    total_trunc = tr + fa
    total_visible = fr + ta

    trr = float(tr / total_trunc) if total_trunc > 0 else 1.0
    frr = float(fr / total_visible) if total_visible > 0 else 0.0

    confusion_matrix = {
        "true_rejections": tr,
        "false_acceptances": fa,
        "false_rejections": fr,
        "true_acceptances": ta,
    }

    return {
        "true_rejection_rate": trr,
        "false_rejection_rate": frr,
        "confusion_matrix": confusion_matrix,
    }


# ---------------------------------------------------------------------------
# High-Level Sequence Filters (Backwards Compatibility & Sequence Pipeline)
# ---------------------------------------------------------------------------

def filter_blurry_frames(
    frames: list[dict],
    threshold: float = 100.0,
) -> tuple[list[dict], list[int]]:
    """Reject frames with Laplacian variance below threshold.

    Parameters
    ----------
    frames : list[dict]
        List of frame dictionaries containing an 'image' ndarray.
    threshold : float
        Sharpness threshold (Laplacian variance).

    Returns
    -------
    tuple[list[dict], list[int]]
        (kept_frames, kept_indices)
    """
    kept_frames: list[dict] = []
    kept_indices: list[int] = []

    for idx, frame in enumerate(frames):
        img = frame.get("image")
        if img is None:
            continue
        chk = check_blur(img, threshold=threshold)
        if chk["passed"]:
            kept_frames.append(frame)
            kept_indices.append(idx)

    return kept_frames, kept_indices


def filter_static_pairs(
    pairs: list[tuple[int, int]],
    frames: list[dict],
    min_baseline_m: float = 0.05,
) -> list[tuple[int, int]]:
    """Reject frame pairs with baseline translation less than min_baseline_m.

    Parameters
    ----------
    pairs : list[tuple[int, int]]
        Index pairs (i, j).
    frames : list[dict]
        List of frames containing 'camera_pose' or 'pose'.
    min_baseline_m : float
        Minimum camera displacement in metres.

    Returns
    -------
    list[tuple[int, int]]
        Valid pairs meeting the baseline requirement.
    """
    valid_pairs: list[tuple[int, int]] = []

    for i, j in pairs:
        if i >= len(frames) or j >= len(frames):
            continue
        pose_i = frames[i].get("camera_pose", frames[i].get("pose"))
        pose_j = frames[j].get("camera_pose", frames[j].get("pose"))
        if pose_i is None or pose_j is None:
            continue

        chk = check_baseline(pose_i, pose_j, min_baseline_m=min_baseline_m)
        if chk["passed"]:
            valid_pairs.append((i, j))

    return valid_pairs


def filter_poor_fit(
    fit_residual: float,
    max_residual_m: float = 0.03,
) -> bool:
    """Return True if cuboid fit residual is within acceptable threshold."""
    return check_fit_residual(fit_residual, threshold=max_residual_m)["passed"]


def filter_truncated_boxes(
    corners_2d: np.ndarray,
    image_shape: tuple[int, int],
    margin_px: int = 5,
) -> bool:
    """Return True if box is fully inside image with margin_px border."""
    return check_truncation(corners_2d, image_shape, margin_px=margin_px)["passed"]


def quality_gate_sequence(
    frames: list[dict],
    config: Optional[dict] = None,
) -> tuple[list[dict], QualityReport]:
    """Run all quality filters on sequence frames and compile a QualityReport.

    Parameters
    ----------
    frames : list[dict]
        Sequence frames.
    config : dict, optional
        Configuration parameters.

    Returns
    -------
    tuple[list[dict], QualityReport]
        (passed_frames, quality_report)
    """
    cfg = config or {}
    q_cfg = cfg.get("quality_gate", cfg)

    blur_thresh = float(q_cfg.get("blur_threshold", 100.0))
    margin_px = int(q_cfg.get("truncation_margin_px", 5))

    passed_frames: list[dict] = []
    report = QualityReport(total_frames=len(frames))

    for frame in frames:
        img = frame.get("image")
        corners_2d = frame.get("corners_2d")

        is_blurry = False
        if img is not None:
            b_chk = check_blur(img, threshold=blur_thresh)
            if not b_chk["passed"]:
                is_blurry = True
                report.rejected_blurry += 1

        is_truncated = False
        if corners_2d is not None and img is not None:
            t_chk = check_truncation(corners_2d, img.shape, margin_px=margin_px)
            if not t_chk["passed"]:
                is_truncated = True
                report.rejected_truncated += 1

        if not is_blurry and not is_truncated:
            passed_frames.append(frame)

    report.passed_frames = len(passed_frames)
    return passed_frames, report
