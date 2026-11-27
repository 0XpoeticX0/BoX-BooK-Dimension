"""
segmentation.py
===============
Box segmentation and 2D corner localization module.
Provides classical edge/contour/vanishing-point pipeline and SAM-based learned pipeline.
"""

from __future__ import annotations

import logging
from typing import List, Optional, Tuple, Dict, Any
import numpy as np
import cv2

try:
    from sklearn.cluster import KMeans
    _HAS_SKLEARN = True
except ImportError:
    _HAS_SKLEARN = False

logger = logging.getLogger(__name__)


def detect_edges(
    image: np.ndarray,
    method: str = "canny",
    low_thresh: int = 50,
    high_thresh: int = 150,
) -> np.ndarray:
    """Detect edges using Canny or Sobel.

    Parameters
    ----------
    image : np.ndarray
        Input BGR or Grayscale image.
    method : str
        'canny' or 'sobel'.
    low_thresh, high_thresh : int
        Thresholds for Canny or Sobel magnitude.

    Returns
    -------
    np.ndarray
        Binary edge mask (H, W) uint8 with values {0, 255}.
    """
    if image is None or image.size == 0:
        raise ValueError("Input image is empty or None")

    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    elif image.ndim == 2:
        gray = image.copy()
    else:
        raise ValueError(f"Unsupported image dimensions: {image.ndim}")

    if gray.dtype != np.uint8:
        gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    blurred = cv2.GaussianBlur(gray, (5, 5), 1.4)

    m = method.lower()
    if m == "canny":
        edges = cv2.Canny(blurred, int(low_thresh), int(high_thresh))
    elif m == "sobel":
        grad_x = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3)
        magnitude = cv2.magnitude(grad_x, grad_y)
        # Threshold gradient magnitude to binary uint8 {0, 255}
        edges = (magnitude > float(low_thresh)).astype(np.uint8) * 255
    else:
        raise ValueError(f"Unknown edge detection method: {method}. Expected 'canny' or 'sobel'.")

    return edges


def find_box_contours(
    edge_image: np.ndarray,
    min_area: float = 1000.0,
) -> list[np.ndarray]:
    """Find quadrilateral contours corresponding to box faces.

    Parameters
    ----------
    edge_image : np.ndarray
        Binary edge mask.
    min_area : float
        Minimum contour area threshold.

    Returns
    -------
    list[np.ndarray]
        List of approximated polygon contours (4-8 vertices each).
    """
    if edge_image is None or edge_image.size == 0:
        return []

    if edge_image.dtype != np.uint8:
        edge_image = (edge_image > 0).astype(np.uint8) * 255

    # Morphological closing to bridge small edge gaps
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    closed = cv2.morphologyEx(edge_image, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        contours, _ = cv2.findContours(closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    box_contours = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue

        perimeter = cv2.arcLength(cnt, True)
        if perimeter <= 0:
            continue

        approx = cv2.approxPolyDP(cnt, 0.02 * perimeter, True)
        if 4 <= len(approx) <= 8:
            box_contours.append(approx)
        elif len(approx) > 8:
            approx_looser = cv2.approxPolyDP(cnt, 0.04 * perimeter, True)
            if 4 <= len(approx_looser) <= 8:
                box_contours.append(approx_looser)

    # Sort contours by area descending
    box_contours.sort(key=lambda c: cv2.contourArea(c), reverse=True)
    return box_contours


def find_vanishing_points(
    lines: np.ndarray,
) -> list[np.ndarray]:
    """Cluster lines from HoughLinesP and compute vanishing points.

    Parameters
    ----------
    lines : np.ndarray
        Line segments from cv2.HoughLinesP (N, 1, 4) or (N, 4).

    Returns
    -------
    list[np.ndarray]
        Up to 3 vanishing points in 2D coordinates.
    """
    if lines is None or len(lines) == 0:
        return []

    lines_arr = np.asarray(lines, dtype=float).reshape(-1, 4)
    if len(lines_arr) < 2:
        return []

    # Filter out very short segments
    dx = lines_arr[:, 2] - lines_arr[:, 0]
    dy = lines_arr[:, 3] - lines_arr[:, 1]
    lengths = np.hypot(dx, dy)
    valid = lengths > 1e-3
    if np.sum(valid) < 2:
        return []

    lines_arr = lines_arr[valid]
    dx = dx[valid]
    dy = dy[valid]

    angles = np.arctan2(dy, dx)
    features = np.column_stack([np.cos(2 * angles), np.sin(2 * angles)])

    n_lines = len(lines_arr)
    max_k = min(3, max(1, n_lines // 2))

    vanishing_points: list[np.ndarray] = []

    def _intersect(subset: np.ndarray) -> Optional[np.ndarray]:
        if len(subset) < 2:
            return None
        p1 = np.column_stack([subset[:, 0:2], np.ones(len(subset))])
        p2 = np.column_stack([subset[:, 2:4], np.ones(len(subset))])
        L = np.cross(p1, p2)
        norms = np.hypot(L[:, 0], L[:, 1])
        valid_l = norms > 1e-6
        if np.sum(valid_l) < 2:
            return None
        L = L[valid_l] / norms[valid_l, None]

        if len(L) == 2:
            pt_h = np.cross(L[0], L[1])
            if abs(pt_h[2]) > 1e-6:
                return pt_h[:2] / pt_h[2]
            return None

        A = L[:, :2]
        b = -L[:, 2]
        _, s, _ = np.linalg.svd(A)
        if s[-1] < 1e-5:
            _, _, Vt = np.linalg.svd(L)
            pt_h = Vt[-1]
            if abs(pt_h[2]) > 1e-6:
                return pt_h[:2] / pt_h[2]
            return None
        vp, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
        if vp is not None and not np.isnan(vp).any() and not np.isinf(vp).any():
            return vp
        return None

    if _HAS_SKLEARN and max_k > 1:
        try:
            kmeans = KMeans(n_clusters=max_k, n_init=10, random_state=42)
            labels = kmeans.fit_predict(features)
            for c in range(max_k):
                c_lines = lines_arr[labels == c]
                vp = _intersect(c_lines)
                if vp is not None:
                    vanishing_points.append(vp)
        except Exception as e:
            logger.debug(f"KMeans clustering error: {e}")

    # Fallback to intersecting all lines together if no VPs found from clusters
    if len(vanishing_points) == 0:
        vp = _intersect(lines_arr)
        if vp is not None:
            vanishing_points.append(vp)

    return vanishing_points[:3]


def localize_corners_classical(
    image: np.ndarray,
) -> dict:
    """Full classical pipeline: edges -> contours -> Hough lines -> vanishing points -> corners.

    Parameters
    ----------
    image : np.ndarray
        Input BGR or Grayscale image.

    Returns
    -------
    dict
        {
            "corners_2d": np.ndarray [Nx2],
            "confidence": float,
            "vanishing_points": list,
            "contours": list
        }
    """
    if image is None or image.size == 0:
        return {
            "corners_2d": np.zeros((0, 2), dtype=float),
            "confidence": 0.0,
            "vanishing_points": [],
            "contours": [],
        }

    H, W = image.shape[:2]

    # Step 1: Detect edges
    edge_image = detect_edges(image, method="canny", low_thresh=50, high_thresh=150)

    # Step 2: Morphological operations to clean edges
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    cleaned_edges = cv2.morphologyEx(edge_image, cv2.MORPH_CLOSE, kernel)

    # Step 3: Find contours looking like box faces
    min_area = max(500.0, 0.005 * (H * W))
    contours = find_box_contours(cleaned_edges, min_area=min_area)
    if not contours:
        contours = find_box_contours(cleaned_edges, min_area=200.0)

    # Step 4: Hough lines and vanishing points
    lines = cv2.HoughLinesP(
        cleaned_edges,
        rho=1,
        theta=np.pi / 180,
        threshold=40,
        minLineLength=max(20, min(H, W) // 20),
        maxLineGap=10,
    )
    vanishing_points = find_vanishing_points(lines) if lines is not None else []

    # Step 5: Corner candidates
    corners_2d = np.zeros((0, 2), dtype=float)
    confidence = 0.2

    if contours:
        best_cnt = contours[0]
        pts = best_cnt.reshape(-1, 2).astype(float)
        corners_2d = pts
        num_v = len(pts)
        area = cv2.contourArea(best_cnt)
        area_ratio = area / (H * W + 1e-6)

        if num_v == 4:
            confidence = 0.85
        elif 4 <= num_v <= 8:
            confidence = 0.70
        else:
            confidence = 0.50

        if 0.02 <= area_ratio <= 0.90:
            confidence = min(0.95, confidence + 0.05)
        if len(vanishing_points) >= 2:
            confidence = min(0.98, confidence + 0.05)
    else:
        # Fallback corner detection via Harris / goodFeaturesToTrack
        if image.ndim == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        corners_gftt = cv2.goodFeaturesToTrack(gray, maxCorners=8, qualityLevel=0.05, minDistance=20)
        if corners_gftt is not None and len(corners_gftt) >= 4:
            corners_2d = corners_gftt.reshape(-1, 2).astype(float)
            confidence = 0.35

    return {
        "corners_2d": corners_2d,
        "confidence": float(confidence),
        "vanishing_points": vanishing_points,
        "contours": contours,
    }


def localize_corners_sam(
    image: np.ndarray,
    model_path: Optional[str] = None,
) -> dict:
    """Localize box corners using Segment Anything Model (SAM) with classical fallback.

    Parameters
    ----------
    image : np.ndarray
        Input BGR image.
    model_path : str, optional
        Path to SAM checkpoint.

    Returns
    -------
    dict
        Same schema as localize_corners_classical.
    """
    if model_path is None:
        logger.warning("SAM checkpoint not provided (model_path=None); falling back to classical pipeline.")
        return localize_corners_classical(image)

    try:
        from segment_anything import SamAutomaticMaskGenerator, sam_model_registry
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"
        model_type = "vit_b"
        if "vit_h" in model_path:
            model_type = "vit_h"
        elif "vit_l" in model_path:
            model_type = "vit_l"

        sam = sam_model_registry[model_type](checkpoint=model_path)
        sam.to(device=device)
        mask_generator = SamAutomaticMaskGenerator(sam)

        if image.ndim == 3 and image.shape[2] == 3:
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            rgb_image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)

        masks = mask_generator.generate(rgb_image)
        if not masks:
            logger.warning("SAM produced no masks; falling back to classical pipeline.")
            return localize_corners_classical(image)

        best_contour = None
        best_area = 0.0

        for mask_dict in masks:
            seg = mask_dict["segmentation"].astype(np.uint8) * 255
            cnts, _ = cv2.findContours(seg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not cnts:
                continue
            cnt = max(cnts, key=cv2.contourArea)
            area = cv2.contourArea(cnt)
            if area < 500:
                continue
            peri = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
            if 4 <= len(approx) <= 8 and area > best_area:
                best_area = area
                best_contour = approx

        if best_contour is not None:
            corners_2d = best_contour.reshape(-1, 2).astype(float)
            return {
                "corners_2d": corners_2d,
                "confidence": 0.88,
                "vanishing_points": [],
                "contours": [best_contour],
            }
        else:
            logger.warning("No box-like mask found by SAM; falling back to classical pipeline.")
            return localize_corners_classical(image)

    except Exception as e:
        logger.warning(f"SAM execution failed ({e}); falling back to classical pipeline.")
        return localize_corners_classical(image)


def select_best_box_corners(
    result: dict,
    image_shape: tuple[int, int],
) -> np.ndarray:
    """Select the 4 best corners of the visible box face in standard order.

    Order: top-left, top-right, bottom-right, bottom-left.

    Parameters
    ----------
    result : dict
        Output from localize_corners_classical or localize_corners_sam.
    image_shape : tuple[int, int]
        (H, W) of image.

    Returns
    -------
    np.ndarray (4, 2)
    """
    corners = result.get("corners_2d")
    contours = result.get("contours", [])

    selected_pts = None

    # Check if any contour has exactly 4 vertices
    for cnt in contours:
        cnt_pts = np.asarray(cnt, dtype=float).reshape(-1, 2)
        if len(cnt_pts) == 4:
            selected_pts = cnt_pts
            break

    # If no 4-point contour, inspect corners_2d
    if selected_pts is None and corners is not None and len(corners) >= 4:
        c_arr = np.asarray(corners, dtype=float).reshape(-1, 2)
        if len(c_arr) == 4:
            selected_pts = c_arr
        else:
            rect = cv2.minAreaRect(c_arr.astype(np.float32))
            selected_pts = cv2.boxPoints(rect)

    # If still not found or insufficient points, default to centered rectangle
    if selected_pts is None or len(selected_pts) < 4:
        H, W = image_shape[:2]
        selected_pts = np.array([
            [0.2 * W, 0.2 * H],
            [0.8 * W, 0.2 * H],
            [0.8 * W, 0.8 * H],
            [0.2 * W, 0.8 * H],
        ], dtype=float)

    # Order corners: TL, TR, BR, BL
    pts = np.asarray(selected_pts, dtype=float).reshape(-1, 2)[:4]
    centroid = np.mean(pts, axis=0)
    angles = np.arctan2(pts[:, 1] - centroid[1], pts[:, 0] - centroid[0])
    order = np.argsort(angles)
    sorted_pts = pts[order]

    # Top-left has minimum sum of (x + y)
    tl_idx = np.argmin(sorted_pts[:, 0] + sorted_pts[:, 1])
    ordered = np.roll(sorted_pts, -tl_idx, axis=0)
    return ordered


def refine_corners(
    image: np.ndarray,
    corners: np.ndarray,
) -> np.ndarray:
    """Refine corner coordinates to sub-pixel accuracy using cv2.cornerSubPix.

    Parameters
    ----------
    image : np.ndarray
        Input image.
    corners : np.ndarray
        Initial (N, 2) corners.

    Returns
    -------
    np.ndarray (N, 2)
        Sub-pixel refined corners.
    """
    if image is None or corners is None or len(corners) == 0:
        return corners

    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    elif image.ndim == 2:
        gray = image.copy()
    else:
        return corners

    if gray.dtype != np.uint8:
        gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    pts = np.asarray(corners, dtype=np.float32).reshape(-1, 1, 2)
    H, W = gray.shape[:2]
    pts[:, 0, 0] = np.clip(pts[:, 0, 0], 2, max(2, W - 3))
    pts[:, 0, 1] = np.clip(pts[:, 0, 1], 2, max(2, H - 3))

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    try:
        refined = cv2.cornerSubPix(gray, pts, (5, 5), (-1, -1), criteria)
        return refined.reshape(-1, 2).astype(float)
    except Exception as e:
        logger.warning(f"cornerSubPix failed ({e}); returning original corners.")
        return np.asarray(corners, dtype=float).reshape(-1, 2)


# ---------------------------------------------------------------------------
# True Edge & Corner Locking via GrabCut & solvePnP
# ---------------------------------------------------------------------------

def segment_object_grabcut(
    img: np.ndarray,
    tap_px: int,
    tap_py: int,
    roi_pad: int = 150,
    iter_count: int = 3,
) -> tuple[np.ndarray, bool]:
    """GrabCut segmentation helper delegating to src.edge_segmenter."""
    from src.edge_segmenter import segment_object_grabcut as _seg
    return _seg(img, tap_px, tap_py, roi_pad=roi_pad, iter_count=iter_count)


def extract_boundary_and_vertices(
    mask: np.ndarray,
    img: Optional[np.ndarray] = None,
    tap_pt: Optional[tuple[int, int]] = None,
) -> dict:
    """Boundary and 6-8 hull vertex extraction delegating to src.edge_segmenter."""
    from src.edge_segmenter import extract_boundary_and_vertices as _extract
    return _extract(mask, img=img, tap_pt=tap_pt)


def align_cuboid_pnp(
    corners_2d: np.ndarray,
    K: np.ndarray,
    dist_coeffs: Optional[np.ndarray] = None,
    lwh_m_hint: Optional[tuple[float, float, float]] = None,
) -> dict:
    """solvePnP cuboid alignment delegating to src.edge_segmenter."""
    from src.edge_segmenter import align_cuboid_pnp as _align
    return _align(corners_2d, K=K, dist_coeffs=dist_coeffs, lwh_m_hint=lwh_m_hint)


def lock_object_at_tap(
    img: np.ndarray,
    tap_px: int,
    tap_py: int,
    K: Optional[np.ndarray] = None,
) -> dict:
    """End-to-end edge & corner locking delegating to src.edge_segmenter."""
    from src.edge_segmenter import lock_object_at_tap as _lock
    return _lock(img, tap_px, tap_py, K=K)

