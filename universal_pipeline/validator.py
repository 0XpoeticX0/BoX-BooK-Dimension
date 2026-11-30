"""
Annotation normalization, 3D-to-2D reprojection validation, corner-ordering
mapping into Session 6 UNIT_8 convention, deduplication, split isolation,
and diversity/quality reporting.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


# Exact Session 6 Corner Convention (matches SingleViewSolver3D.kt and eval_f4_single_vs_f3.py)
UNIT_8 = np.array([
    [-0.5, -0.5, -0.5],  # 0
    [-0.5, -0.5,  0.5],  # 1
    [-0.5,  0.5, -0.5],  # 2
    [-0.5,  0.5,  0.5],  # 3
    [ 0.5, -0.5, -0.5],  # 4
    [ 0.5, -0.5,  0.5],  # 5
    [ 0.5,  0.5, -0.5],  # 6
    [ 0.5,  0.5,  0.5],  # 7
], dtype=np.float64)

L_PAIRS = [(0, 4), (1, 5), (2, 6), (3, 7)]
W_PAIRS = [(0, 2), (1, 3), (4, 6), (5, 7)]
H_PAIRS = [(0, 1), (2, 3), (4, 5), (6, 7)]
ALL_12_EDGES = L_PAIRS + W_PAIRS + H_PAIRS


def compute_file_md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_dhash(img_bgr: np.ndarray, hash_size: int = 8) -> int:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    val = 0
    for bit in diff.flatten():
        val = (val << 1) | int(bool(bit))
    return val


def hamming_distance(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def project_3d_to_2d(pts_3d: np.ndarray, K: np.ndarray) -> Optional[np.ndarray]:
    """Project (8, 3) camera-space 3D points using 3x3 intrinsics K. Returns (8, 2) pixel coords or None."""
    pts = np.asarray(pts_3d, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)
    if pts.shape != (8, 3) or K.shape != (3, 3):
        return None
    if not (np.isfinite(pts).all() and np.isfinite(K).all()):
        return None
    if np.any(pts[:, 2] <= 0.05):
        return None
    proj = (K @ pts.T).T
    uv = proj[:, :2] / proj[:, 2:3]
    if not np.isfinite(uv).all():
        return None
    return uv


def map_3d_cuboid_to_session6_order(pts_3d: np.ndarray) -> Tuple[Optional[np.ndarray], Dict[str, Any]]:
    """
    Given 8 unordered or source-ordered 3D cuboid vertices in camera space (8, 3),
    recover the cuboid's local orthonormal frame (R_local), reorder the 8 vertices into
    exact Session 6 UNIT_8 order, and verify cuboid orthogonality & positive dimensions.
    """
    pts = np.asarray(pts_3d, dtype=np.float64)
    if pts.shape != (8, 3) or not np.isfinite(pts).all():
        return None, {"valid": False, "reason": "invalid_shape_or_nan"}

    center = pts.mean(axis=0)
    centered = pts - center
    # SVD / covariance eigenvectors give the 3 principal cuboid axes
    cov = (centered.T @ centered) / 8.0
    eigvals, eigvecs = np.linalg.eigh(cov)
    # Sort descending by variance so axis 0 = longest, 1 = middle, 2 = shortest
    idx = np.argsort(eigvals)[::-1]
    R = eigvecs[:, idx]
    if np.linalg.det(R) < 0:
        R[:, 2] *= -1.0

    # Local coordinates of the 8 vertices in the recovered frame
    local = centered @ R  # (8, 3)
    signs = (local >= 0).astype(int)  # 0 or 1 per axis

    # Map each vertex to its unique octant index in UNIT_8:
    # UNIT_8 index = s0*4 + s1*2 + s2
    octant_map: Dict[int, int] = {}
    for v_idx in range(8):
        key = int(signs[v_idx, 0] * 4 + signs[v_idx, 1] * 2 + signs[v_idx, 2])
        if key in octant_map:
            return None, {"valid": False, "reason": "degenerate_octants"}
        octant_map[key] = v_idx

    if len(octant_map) != 8:
        return None, {"valid": False, "reason": "incomplete_8_octants"}

    ordered_pts = np.stack([pts[octant_map[k]] for k in range(8)], axis=0)

    # Verify edge orthogonality & parallel consistency across all 12 edges
    def avg_edge_vec(pairs: List[Tuple[int, int]]) -> Tuple[np.ndarray, float]:
        vecs = np.array([ordered_pts[b] - ordered_pts[a] for a, b in pairs], dtype=np.float64)
        lens = np.linalg.norm(vecs, axis=1)
        mean_len = float(np.mean(lens))
        if mean_len <= 1e-4 or np.std(lens) / max(mean_len, 1e-6) > 0.15:
            return np.zeros(3), 0.0
        mean_dir = np.mean(vecs / np.maximum(lens[:, None], 1e-8), axis=0)
        n = np.linalg.norm(mean_dir)
        return (mean_dir / n if n > 1e-6 else np.zeros(3)), mean_len

    dL, lenL = avg_edge_vec(L_PAIRS)
    dW, lenW = avg_edge_vec(W_PAIRS)
    dH, lenH = avg_edge_vec(H_PAIRS)
    if min(lenL, lenW, lenH) <= 1e-4:
        return None, {"valid": False, "reason": "zero_or_inconsistent_edge_length"}

    ortho_lw = abs(float(np.dot(dL, dW)))
    ortho_lh = abs(float(np.dot(dL, dH)))
    ortho_wh = abs(float(np.dot(dW, dH)))
    max_cos = max(ortho_lw, ortho_lh, ortho_wh)
    if max_cos > 0.18:
        return None, {"valid": False, "reason": f"non_orthogonal_edges_cos_{max_cos:.3f}"}

    return ordered_pts, {
        "valid": True,
        "dimensions_m": [round(lenL, 5), round(lenW, 5), round(lenH, 5)],
        "max_ortho_cos": round(max_cos, 4),
    }


def validate_2d_and_3d_sample(
    corners_3d_cam: Optional[np.ndarray],
    K: Optional[np.ndarray],
    img_w: int,
    img_h: int,
    bbox_2d_xyxy: Optional[List[float]] = None,
    corners_2d_norm_precomputed: Optional[np.ndarray] = None,
    reproj_max_err_px: float = 25.0,
) -> Tuple[bool, Dict[str, Any]]:
    """
    Validate a sample's 3D geometry and 2D projection consistency.
    Never clips original unclipped 2D corner coordinates.
    Separates in-frame visibility from truncation.
    """
    if img_w <= 0 or img_h <= 0:
        return False, {"reason": "invalid_image_dimensions"}

    ordered_3d = None
    geom_info: Dict[str, Any] = {}
    uv_px: Optional[np.ndarray] = None

    if corners_3d_cam is not None and K is not None:
        ordered_3d, geom_info = map_3d_cuboid_to_session6_order(corners_3d_cam)
        if not geom_info.get("valid", False):
            return False, {"reason": f"3d_cuboid_check_failed:{geom_info.get('reason')}"}
        uv_px = project_3d_to_2d(ordered_3d, K)
        if uv_px is None:
            return False, {"reason": "reprojection_behind_camera_or_nan"}
    elif corners_2d_norm_precomputed is not None:
        arr = np.asarray(corners_2d_norm_precomputed, dtype=np.float64)
        if arr.shape != (8, 2) or not np.isfinite(arr).all():
            return False, {"reason": "invalid_precomputed_2d_corners"}
        uv_px = np.column_stack([arr[:, 0] * img_w, arr[:, 1] * img_h])
    else:
        return False, {"reason": "no_3d_or_2d_corners"}

    uv_norm = np.column_stack([uv_px[:, 0] / img_w, uv_px[:, 1] / img_h])
    in_frame_vis = [
        bool(0.0 <= float(x) <= 1.0 and 0.0 <= float(y) <= 1.0)
        for x, y in uv_norm
    ]
    if sum(in_frame_vis) < 3:
        return False, {"reason": "fewer_than_3_inframe_corners"}

    truncated = any(not v for v in in_frame_vis)

    # Compare projected bounding box with source 2D bbox if provided
    reproj_err_px = 0.0
    if bbox_2d_xyxy is not None and len(bbox_2d_xyxy) == 4:
        px_min_x, px_min_y = float(np.min(uv_px[:, 0])), float(np.min(uv_px[:, 1]))
        px_max_x, px_max_y = float(np.max(uv_px[:, 0])), float(np.max(uv_px[:, 1]))
        # Clip projected bbox to image bounds to compare against 2D detector bbox
        c_min_x = max(0.0, min(float(img_w), px_min_x))
        c_min_y = max(0.0, min(float(img_h), px_min_y))
        c_max_x = max(0.0, min(float(img_w), px_max_x))
        c_max_y = max(0.0, min(float(img_h), px_max_y))
        bx1, by1, bx2, by2 = [float(v) for v in bbox_2d_xyxy]
        if (c_max_x - c_min_x) > 4.0 and (c_max_y - c_min_y) > 4.0 and (bx2 - bx1) > 4.0 and (by2 - by1) > 4.0:
            ix1, iy1 = max(c_min_x, bx1), max(c_min_y, by1)
            ix2, iy2 = min(c_max_x, bx2), min(c_max_y, by2)
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            union = ((c_max_x - c_min_x) * (c_max_y - c_min_y) + (bx2 - bx1) * (by2 - by1) - inter)
            iou2d = inter / max(union, 1e-6)
            if iou2d < 0.25:
                return False, {"reason": f"reprojection_2d_iou_too_low_{iou2d:.3f}"}
            reproj_err_px = float(np.mean([
                abs(c_min_x - bx1), abs(c_min_y - by1), abs(c_max_x - bx2), abs(c_max_y - by2)
            ]))
            if reproj_err_px > reproj_max_err_px * 3.0 and iou2d < 0.45:
                return False, {"reason": f"reprojection_bbox_mismatch_{reproj_err_px:.1f}px"}

    return True, {
        "corners_2d_unclipped_norm": [[round(float(x), 6), round(float(y), 6)] for x, y in uv_norm],
        "corners_3d_cam_ordered": ordered_3d.tolist() if ordered_3d is not None else None,
        "in_frame_vis": in_frame_vis,
        "truncated": truncated,
        "reproj_bbox_diff_px": round(reproj_err_px, 2),
        "geom_info": geom_info,
    }


class Deduplicator:
    """Tracks exact MD5 and perceptual dHash to prevent cross-split or intra-split duplicates."""

    def __init__(self, hamming_thresh: int = 5):
        self.hamming_thresh = hamming_thresh
        self.seen_md5: set[str] = set()
        self.seen_dhashes: List[int] = []
        self.exact_dups = 0
        self.near_dups = 0

    def is_duplicate(self, img_path: Path) -> Tuple[bool, str]:
        md5 = compute_file_md5(img_path)
        if md5 in self.seen_md5:
            self.exact_dups += 1
            return True, "exact_md5"
        img = cv2.imread(str(img_path))
        if img is None:
            return True, "corrupt_image"
        dh = compute_dhash(img)
        # Fast scan of recent hashes (bounded window for O(1) amortized speed)
        for prev in self.seen_dhashes[-4096:]:
            if hamming_distance(dh, prev) <= self.hamming_thresh:
                self.near_dups += 1
                return True, "near_dhash"
        self.seen_md5.add(md5)
        self.seen_dhashes.append(dh)
        return False, "unique"


def assign_sequence_splits(
    records: List[Dict[str, Any]],
    train_ratio: float = 0.80,
    val_ratio: float = 0.10,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Split strictly by sequence_id / video_id / source_image_id so frames from the
    same sequence never leak across train, val, and test.
    """
    by_group: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for rec in records:
        gid = f"{rec['source']}::{rec.get('sequence_id') or rec.get('image_id')}"
        by_group[gid].append(rec)

    train_recs, val_recs, test_recs = [], [], []
    for gid, grp in by_group.items():
        # Respect explicit official split if already locked to val/test
        official_split = grp[0].get("official_split")
        if official_split == "val":
            val_recs.extend(grp)
            continue
        if official_split == "test":
            test_recs.extend(grp)
            continue

        # Deterministic hash split on group ID
        h = int(hashlib.sha256(gid.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
        if h < train_ratio:
            train_recs.extend(grp)
        elif h < train_ratio + val_ratio:
            val_recs.extend(grp)
        else:
            test_recs.extend(grp)

    return train_recs, val_recs, test_recs


def build_and_write_manifests_and_reports(
    cfg: Dict[str, Any],
    records: List[Dict[str, Any]],
    quality_stats: Dict[str, Any],
    dedup_stats: Dict[str, int],
) -> Dict[str, Any]:
    """Write all required JSON manifests and Markdown reports."""
    manifests_dir = Path(cfg["paths"]["manifests_dir"])
    reports_dir = Path(cfg["paths"]["reports_dir"])
    manifests_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    ratios = cfg["validation"]["split_ratios"]
    train_recs, val_recs, test_recs = assign_sequence_splits(
        records, float(ratios["train"]), float(ratios["val"])
    )

    now = datetime.now(timezone.utc).isoformat()
    for name, data in [
        ("universal_train_manifest.json", train_recs),
        ("universal_val_manifest.json", val_recs),
        ("universal_test_manifest.json", test_recs),
    ]:
        payload = {"generated_at": now, "count": len(data), "samples": data}
        tmp = manifests_dir / f"{name}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        tmp.replace(manifests_dir / name)

    # Diversity stats
    by_source = Counter(r["source"] for r in records)
    by_category = Counter(r.get("category", "unknown") for r in records)
    by_role = Counter(r.get("supervision_role", "unknown") for r in records)
    synth_count = sum(1 for r in records if r.get("is_synthetic", False))
    real_3d_count = sum(1 for r in records if not r.get("is_synthetic", False) and r.get("has_3d_corners", False))
    synth_3d_count = sum(1 for r in records if r.get("is_synthetic", False) and r.get("has_3d_corners", False))

    diversity_report = {
        "generated_at": now,
        "total_samples": len(records),
        "splits": {"train": len(train_recs), "val": len(val_recs), "test": len(test_recs)},
        "by_source": dict(by_source),
        "by_category": dict(by_category),
        "by_supervision_role": dict(by_role),
        "real_3d_samples": real_3d_count,
        "synthetic_3d_samples": synth_3d_count,
        "synthetic_ratio": round(synth_count / max(1, len(records)), 4),
        "deduplication": dedup_stats,
    }
    with open(manifests_dir / "dataset_diversity_report.json", "w", encoding="utf-8") as f:
        json.dump(diversity_report, f, indent=2)

    with open(manifests_dir / "annotation_quality_report.json", "w", encoding="utf-8") as f:
        json.dump({"generated_at": now, **quality_stats}, f, indent=2)

    source_registry = {
        "generated_at": now,
        "sources": {
            name: {
                "target_gb": sc["target_gb"],
                "role": sc["role"],
                "license": sc["license"],
                "is_synthetic": bool(sc.get("is_synthetic", False)),
                "retained_samples": by_source.get(name, 0),
                "output_dir": sc["output_dir"],
            }
            for name, sc in cfg["sources"].items()
        },
    }
    with open(manifests_dir / "source_registry.json", "w", encoding="utf-8") as f:
        json.dump(source_registry, f, indent=2)

    # Write Markdown reports
    _write_markdown_reports(reports_dir, source_registry, diversity_report, quality_stats)
    return diversity_report


def _write_markdown_reports(
    reports_dir: Path,
    source_registry: Dict[str, Any],
    diversity: Dict[str, Any],
    quality: Dict[str, Any],
) -> None:
    reg_lines = [
        "# Dataset Source Registry",
        f"Generated: `{source_registry['generated_at']}`",
        "",
        "| Source | Target (GB) | Role | Synthetic | Retained Samples | License |",
        "|---|---:|---|---|---:|---|",
    ]
    for name, info in source_registry["sources"].items():
        reg_lines.append(
            f"| `{name}` | {info['target_gb']:.1f} | `{info['role']}` | {info['is_synthetic']} | {info['retained_samples']} | {info['license']} |"
        )
    (reports_dir / "dataset_source_registry.md").write_text("\n".join(reg_lines), encoding="utf-8")

    div_lines = [
        "# Dataset Diversity Report",
        f"Generated: `{diversity['generated_at']}`",
        "",
        f"- **Total verified samples:** {diversity['total_samples']}",
        f"- **Splits:** Train={diversity['splits']['train']}, Val={diversity['splits']['val']}, Test={diversity['splits']['test']}",
        f"- **Real 3D-supervised samples:** {diversity['real_3d_samples']}",
        f"- **Synthetic 3D-supervised samples:** {diversity['synthetic_3d_samples']}",
        "",
        "## Category Breakdown",
        "| Category | Count |",
        "|---|---:|",
    ]
    for cat, cnt in sorted(diversity["by_category"].items(), key=lambda x: -x[1]):
        div_lines.append(f"| `{cat}` | {cnt} |")
    (reports_dir / "dataset_diversity_report.md").write_text("\n".join(div_lines), encoding="utf-8")

    qual_lines = [
        "# Annotation Quality Report",
        f"Generated: `{diversity['generated_at']}`",
        "",
        "```json",
        json.dumps(quality, indent=2),
        "```",
    ]
    (reports_dir / "annotation_quality_report.md").write_text("\n".join(qual_lines), encoding="utf-8")
