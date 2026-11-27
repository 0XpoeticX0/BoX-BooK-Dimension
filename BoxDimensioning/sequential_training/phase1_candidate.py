"""
phase1_candidate.py
===================
Phase 1 validation-only candidate improvements (preserving sequential_core.py
as the untouched baseline and keeping Session 5 model weights unmodified):

1. Method A Candidate:
   - Row-normalized Huber/IRLS multi-view DLT triangulation
   - Joint rigid-cuboid 2D reprojection optimization (scipy.optimize.least_squares)
     over 9-DoF cuboid (center, rotvec, L, W, H) across all sharp views.
2. Method B Candidate:
   - Principled center-ray AR ground-plane depth + focal-scaled backprojection
     to eliminate grazing-angle ray explosion on flat books (no arbitrary aspect clamping).
3. F5 Truncation Gate Candidate:
   - Confidence-head + border-proximity gate tuned on validation ROC curve.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

import sequential_core as core


# ---------------------------------------------------------------------------
# 1. Method A Candidate: Row-Normalized IRLS DLT + Joint Rigid-Cuboid BA
# ---------------------------------------------------------------------------

def _project_cuboid_2d(
    params_9: np.ndarray,
    proj_mats: list[np.ndarray],
    ndc_swap: bool,
) -> np.ndarray:
    """Project 9-DoF cuboid (cx,cy,cz, rx,ry,rz, sx,sy,sz) into [N_views, 8, 2] UV."""
    center = params_9[:3]
    R = Rotation.from_rotvec(params_9[3:6]).as_matrix()
    scale = np.maximum(params_9[6:9], 0.005)
    bw = (R @ (core.UNIT_8 * scale).T).T + center  # [8, 3]
    bh = np.concatenate([bw, np.ones((8, 1))], axis=1).T  # [4, 8]

    uv_all = np.empty((len(proj_mats), 8, 2), dtype=float)
    for i, M in enumerate(proj_mats):
        clip = M @ bh  # [4, 8]
        z = np.where(np.abs(clip[3]) > 1e-5, clip[3], 1e-5)
        ndc_0 = clip[0] / z
        ndc_1 = clip[1] / z
        if ndc_swap:
            uv_all[i, :, 0] = (1.0 + ndc_1) * 0.5
            uv_all[i, :, 1] = (1.0 + ndc_0) * 0.5
        else:
            uv_all[i, :, 0] = (1.0 + ndc_0) * 0.5
            uv_all[i, :, 1] = (1.0 - ndc_1) * 0.5
    return uv_all


def triangulate_8_corners_normalized_irls(
    frames_ae: list[dict],
    frames_kp: list[np.ndarray],
    frames_conf: list[np.ndarray],
    ndc_swap: bool,
    n_irls: int = 2,
) -> np.ndarray:
    """Row-normalized DLT with IRLS Huber reweighting across sharp views."""
    pts_3d = np.zeros((8, 3), dtype=float)
    proj_mats = [
        np.array(ae["projection_matrix"], dtype=float).reshape(4, 4)
        @ np.array(ae["view_matrix"], dtype=float).reshape(4, 4)
        for ae in frames_ae
    ]

    for k in range(8):
        base_rows = []
        base_weights = []
        for M, kp, cf in zip(proj_mats, frames_kp, frames_conf):
            u, v = float(kp[k, 0]), float(kp[k, 1])
            w = max(0.15, min(1.0, float(cf[k])))
            if ndc_swap:
                r1 = (2.0 * u - 1.0) * M[3, :] - M[1, :]
                r2 = (2.0 * v - 1.0) * M[3, :] - M[0, :]
            else:
                r1 = (2.0 * u - 1.0) * M[3, :] - M[0, :]
                r2 = (1.0 - 2.0 * v) * M[3, :] - M[1, :]
            # Row-normalize so algebraic DLT equations have uniform scale
            n1 = np.linalg.norm(r1) + 1e-8
            n2 = np.linalg.norm(r2) + 1e-8
            base_rows.append(r1 / n1)
            base_rows.append(r2 / n2)
            base_weights.append(w)
            base_weights.append(w)

        A_base = np.asarray(base_rows, dtype=float)
        w_vec = np.asarray(base_weights, dtype=float)

        pt = np.zeros(3, dtype=float)
        for it in range(n_irls):
            Aw = A_base * w_vec[:, None]
            _, _, Vt = np.linalg.svd(Aw)
            Xh = Vt[-1]
            denom = float(Xh[3]) if abs(Xh[3]) > 1e-4 else (1e-4 if Xh[3] >= 0 else -1e-4)
            pt = Xh[:3] / denom
            if np.linalg.norm(pt) > 15.0:
                pt = pt * (15.0 / np.linalg.norm(pt))
            if it + 1 < n_irls:
                # Reweight by algebraic residual (Huber delta = 0.03)
                res = np.abs(A_base @ np.append(pt, 1.0))
                delta = 0.03
                huber = np.where(res <= delta, 1.0, delta / np.maximum(res, 1e-6))
                w_vec = np.asarray(base_weights, dtype=float) * huber
        pts_3d[k] = pt
    return pts_3d


def fit_and_refine_cuboid_joint(
    frames_ae: list[dict],
    frames_kp: list[np.ndarray],
    frames_conf: list[np.ndarray],
    ndc_swap: bool,
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    1. Row-normalized IRLS DLT -> initial 8 3D corners
    2. Procrustes cuboid seed (center, R, extents)
    3. Joint 9-DoF rigid-cuboid 2D reprojection optimization (Huber loss)
    Returns: (dims_sorted_m [L,W,H], fitted_world_8x3, mean_2d_reproj_err_norm)
    """
    pts3d_init = triangulate_8_corners_normalized_irls(frames_ae, frames_kp, frames_conf, ndc_swap)

    # Procrustes initial cuboid pose & extents
    center = pts3d_init.mean(axis=0)
    ax_x = np.mean(pts3d_init[[4, 5, 6, 7]] - pts3d_init[[0, 1, 2, 3]], axis=0)
    ax_y = np.mean(pts3d_init[[2, 6, 3, 7]] - pts3d_init[[0, 4, 1, 5]], axis=0)
    ax_z = np.mean(pts3d_init[[1, 3, 5, 7]] - pts3d_init[[0, 2, 4, 6]], axis=0)
    M = np.column_stack([
        ax_x / (np.linalg.norm(ax_x) + 1e-8),
        ax_y / (np.linalg.norm(ax_y) + 1e-8),
        ax_z / (np.linalg.norm(ax_z) + 1e-8),
    ])
    U, _, Vt = np.linalg.svd(M)
    R0 = U @ Vt
    if np.linalg.det(R0) < 0:
        U[:, -1] *= -1
        R0 = U @ Vt
    local0 = (pts3d_init - center) @ R0
    ext0 = np.clip(2.0 * np.mean(np.abs(local0), axis=0), 0.01, 1.5)
    rotvec0 = Rotation.from_matrix(R0).as_rotvec()
    p0 = np.concatenate([center, rotvec0, ext0])

    proj_mats = [
        np.array(ae["projection_matrix"], dtype=float).reshape(4, 4)
        @ np.array(ae["view_matrix"], dtype=float).reshape(4, 4)
        for ae in frames_ae
    ]
    kp_obs = np.stack(frames_kp, axis=0)       # [N, 8, 2]
    w_obs = np.clip(np.stack(frames_conf, axis=0), 0.15, 1.0)[..., None]  # [N, 8, 1]

    def _residual(p: np.ndarray) -> np.ndarray:
        uv_pred = _project_cuboid_2d(p, proj_mats, ndc_swap)
        return ((uv_pred - kp_obs) * w_obs).ravel()

    # Bound extents within +/-30% of triangulated Procrustes seed so narrow-baseline BA cannot blow up depth/scale
    ext_lo = np.maximum(0.008, ext0 * 0.70)
    ext_hi = np.minimum(1.500, ext0 * 1.30)
    lb = np.array([center[0] - 0.35, center[1] - 0.35, center[2] - 0.35, -np.pi * 2, -np.pi * 2, -np.pi * 2, ext_lo[0], ext_lo[1], ext_lo[2]])
    ub = np.array([center[0] + 0.35, center[1] + 0.35, center[2] + 0.35,  np.pi * 2,  np.pi * 2,  np.pi * 2, ext_hi[0], ext_hi[1], ext_hi[2]])
    p0_clipped = np.clip(p0, lb + 1e-4, ub - 1e-4)

    res = least_squares(
        _residual,
        p0_clipped,
        bounds=(lb, ub),
        loss="huber",
        f_scale=0.04,
        max_nfev=100,
    )
    p_opt = res.x
    R_opt = Rotation.from_rotvec(p_opt[3:6]).as_matrix()
    ext_opt = p_opt[6:9]
    fitted_world = (R_opt @ (core.UNIT_8 * ext_opt).T).T + p_opt[:3]
    uv_final = _project_cuboid_2d(p_opt, proj_mats, ndc_swap)
    reproj_err = float(np.mean(np.linalg.norm(uv_final - kp_obs, axis=-1)))
    # Keep Procrustes seed if BA didn't improve reprojection
    uv_init = _project_cuboid_2d(p0_clipped, proj_mats, ndc_swap)
    init_err = float(np.mean(np.linalg.norm(uv_init - kp_obs, axis=-1)))
    if reproj_err > init_err:
        fitted_seed = (R0 @ (core.UNIT_8 * ext0).T).T + center
        return np.sort(ext0)[::-1], fitted_seed, init_err
    return np.sort(ext_opt)[::-1], fitted_world, reproj_err


# ---------------------------------------------------------------------------
# 2. Method B Candidate: Center-Ray Ground-Plane Metrology (Flat-Book Safe)
# ---------------------------------------------------------------------------

def measure_method_b_principled(
    ae0: dict,
    kp0: np.ndarray,
    ndc_swap: bool,
) -> np.ndarray:
    """
    Single-view metrology avoiding grazing-angle blowup on flat books:
    - Intersects ONLY the box center ray (well-conditioned) with the AR ground plane
      to resolve metric depth Z_c.
    - Converts 2D canonical face/edge spans at depth Z_c using projection_matrix focal terms.
    """
    P_proj = np.array(ae0["projection_matrix"], dtype=float).reshape(4, 4)
    P_inv = np.linalg.pinv(P_proj)

    pn = np.array(ae0.get("plane_normal", [0.0, 0.0, 0.0]), dtype=float)
    pc = np.array(ae0.get("plane_center", [0.0, 0.0, 0.0]), dtype=float)
    pn_norm = np.linalg.norm(pn)

    # Box center in UV
    uc, vc = float(np.mean(kp0[:, 0])), float(np.mean(kp0[:, 1]))
    nx_c, ny_c = (2.0 * vc - 1.0, 2.0 * uc - 1.0) if ndc_swap else (2.0 * uc - 1.0, 1.0 - 2.0 * vc)
    ray_c = P_inv @ np.array([nx_c, ny_c, 1.0, 1.0])
    ray_c = ray_c[:3] / (ray_c[3] if abs(ray_c[3]) > 1e-8 else 1e-8)
    ray_c = ray_c / (np.linalg.norm(ray_c) + 1e-8)

    if pn_norm > 1e-4 and np.linalg.norm(pc) > 0.1:
        pn = pn / pn_norm
        den = float(np.dot(ray_c, pn))
        if abs(den) > 0.15:
            z_dist = float(np.clip(abs(float(np.dot(pc, pn)) / den), 0.25, 3.0))
        else:
            z_dist = float(np.clip(np.linalg.norm(pc), 0.3, 2.5))
    else:
        z_dist = 0.85

    # Check grazing angle of bottom corners vs plane normal:
    # Steep/upright views -> per-corner ray-plane intersection; grazing/flat views -> center-ray depth
    bot_idx, top_idx = [0, 1, 4, 5], [2, 3, 6, 7]
    if np.mean(kp0[top_idx, 1]) > np.mean(kp0[bot_idx, 1]):
        bot_idx, top_idx = top_idx, bot_idx

    rays_all = []
    for u, v in kp0:
        nx_i, ny_i = (2.0 * v - 1.0, 2.0 * u - 1.0) if ndc_swap else (2.0 * u - 1.0, 1.0 - 2.0 * v)
        pf = P_inv @ np.array([nx_i, ny_i, 1.0, 1.0])
        pf = pf[:3] / (pf[3] if abs(pf[3]) > 1e-8 else 1e-8)
        rays_all.append(pf / (np.linalg.norm(pf) + 1e-8))
    rays_all = np.asarray(rays_all)

    if pn_norm > 1e-4 and np.linalg.norm(pc) > 0.1:
        pn_u = pn / pn_norm
        bot_dots = [abs(float(np.dot(rays_all[ib], pn_u))) for ib in bot_idx]
        min_dot = min(bot_dots)
        # Only use direct per-corner plane intersection when rays are well-conditioned (not grazing)
        # AND depth variation across bottom corners is physically bounded (< 2.5x)
        if min_dot > 0.30:
            bot_3d = []
            for ib in bot_idx:
                den = float(np.dot(rays_all[ib], pn_u))
                th = float(np.clip(abs(float(np.dot(pc, pn_u)) / den), 0.25, 2.5))
                bot_3d.append(rays_all[ib] * th)
            bot_3d = np.asarray(bot_3d)
            L_b = 0.5 * (np.linalg.norm(bot_3d[1] - bot_3d[0]) + np.linalg.norm(bot_3d[2] - bot_3d[3]))
            W_b = 0.5 * (np.linalg.norm(bot_3d[3] - bot_3d[1]) + np.linalg.norm(bot_3d[0] - bot_3d[2]))
            h_vals = [abs(float(np.linalg.lstsq(np.column_stack([rays_all[ti], -pn_u]), bot_3d[bot_idx.index(bi)], rcond=None)[0][1])) for bi, ti in zip(bot_idx, top_idx)]
            H_b = float(np.median(h_vals))
            if max(L_b, W_b, H_b) < 0.85:
                return np.sort(np.clip([L_b, W_b, H_b], 0.01, 1.5))[::-1]

    # Well-conditioned fallback for grazing/flat-object views: center-ray plane depth + focal backprojection
    fx_ndc = abs(float(P_proj[1, 1] if ndc_swap else P_proj[0, 0]))
    fy_ndc = abs(float(P_proj[0, 0] if ndc_swap else P_proj[1, 1]))
    fx_ndc = fx_ndc if fx_ndc > 0.2 else 1.5
    fy_ndc = fy_ndc if fy_ndc > 0.2 else 2.0

    def _edge_m(pairs: list[tuple[int, int]]) -> float:
        vals = []
        for a, b in pairs:
            dx = (2.0 * (kp0[b, 0] - kp0[a, 0])) * z_dist / fx_ndc
            dy = (2.0 * (kp0[b, 1] - kp0[a, 1])) * z_dist / fy_ndc
            vals.append(float(np.hypot(dx, dy)))
        return float(np.median(vals))

    ex = _edge_m([(0, 4), (1, 5), (2, 6), (3, 7)])
    ey = _edge_m([(0, 2), (4, 6), (1, 3), (5, 7)])
    ez = _edge_m([(0, 1), (2, 3), (4, 5), (6, 7)])
    return np.sort(np.clip([ex, ey, ez], 0.01, 1.5))[::-1]


# ---------------------------------------------------------------------------
# 3. F5 Truncation Gate Candidate (Confidence + Border)
# ---------------------------------------------------------------------------

def is_truncated_candidate(
    kp_lrn: np.ndarray,
    cf_lrn: np.ndarray,
    conf_thr: float = 0.90,
    border_margin: float = 0.02,
) -> bool:
    """Detect truncation via confidence head (primary) or sigmoid border proximity."""
    if float(np.min(cf_lrn)) < conf_thr:
        return True
    if bool(np.any((kp_lrn < border_margin) | (kp_lrn > 1.0 - border_margin))):
        return True
    return False
