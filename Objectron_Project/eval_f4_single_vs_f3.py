"""
Evaluate Original F4 Single-View 2D-to-3D Reconstruction vs F3 Multi-View Candidate 3
on the fixed 400 Objectron validation videos (zero test-set usage, zero retraining).
Mirrors SingleViewSolver3D.kt mathematics identically in Python/NumPy.
"""
from __future__ import annotations

import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image

ROOT = Path(r"E:\Compitation\Objectron_Project")
VAL_RECORDS = ROOT / "feature_cache" / "session_06" / "val_records.json"
ANNO_DIR = ROOT / "processed_data" / "annotations" / "val"
TS_MODEL = ROOT / "exported_models" / "boxcornernet_session6_spatial_ts.pt"
S6D_REPORT = ROOT / "reports" / "session_06d" / "session6d_comparison_report.json"

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

L_PAIRS = [(0, 4), (1, 5), (2, 6), (3, 7)]
W_PAIRS = [(0, 2), (1, 3), (4, 6), (5, 7)]
H_PAIRS = [(0, 1), (2, 3), (4, 5), (6, 7)]

UNIT_8 = np.array([
    [-0.5, -0.5, -0.5], [-0.5, -0.5,  0.5],
    [-0.5,  0.5, -0.5], [-0.5,  0.5,  0.5],
    [ 0.5, -0.5, -0.5], [ 0.5, -0.5,  0.5],
    [ 0.5,  0.5, -0.5], [ 0.5,  0.5,  0.5],
], dtype=np.float64)

RH_SIGNS = [(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)]


def _normalize(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-8 else np.array([1.0, 0.0, 0.0])


def _est_vp(rx: np.ndarray, ry: np.ndarray, vis: np.ndarray, pairs: list[tuple[int, int]]) -> tuple[np.ndarray, float]:
    M = np.zeros((3, 3), dtype=np.float64)
    delta = np.zeros(2, dtype=np.float64)
    wt = 0.0
    for a, b in pairs:
        ra = np.array([rx[a], ry[a], 1.0])
        rb = np.array([rx[b], ry[b], 1.0])
        l = np.cross(rb, ra)
        ln = np.linalg.norm(l)
        if ln < 1e-7:
            continue
        l /= ln
        len2d = math.hypot(rx[b] - rx[a], ry[b] - ry[a])
        w = math.sqrt(max(0.05, float(vis[a])) * max(0.05, float(vis[b]))) * max(0.01, len2d)
        M += w * np.outer(l, l)
        delta += w * np.array([rx[b] - rx[a], ry[b] - ry[a]])
        wt += w
    if wt < 1e-7:
        return np.array([1.0, 0.0, 0.0]), 0.0
    evals, evecs = np.linalg.eigh(M)
    d = evecs[:, 0].copy()
    obs = float(np.clip((evals[1] - evals[0]) / max(1e-8, evals[-1]), 0.0, 1.0))
    if d[0] * delta[0] + d[1] * delta[1] < 0.0:
        d = -d
    return _normalize(d), obs


def _build_triad(dx, cx, dy, cy, dz, cz) -> np.ndarray:
    axes = [dx, dy, dz]
    order = sorted([0, 1, 2], key=lambda k: -[cx, cy, cz][k])
    i0, i1, i2 = order
    v0 = _normalize(axes[i0])
    v1 = _normalize(axes[i1] - np.dot(axes[i1], v0) * v0)
    if np.linalg.norm(v1) < 0.5:
        v1 = _normalize(np.cross(v0, np.array([1.0, 0.0, 0.0]) if abs(v0[0]) < 0.8 else np.array([0.0, 1.0, 0.0])))
    v2 = _normalize(np.cross(v0, v1))
    if np.dot(v2, axes[i2]) < 0.0:
        v2 = -v2
    cols = [None, None, None]
    cols[i0], cols[i1], cols[i2] = v0, v1, v2
    R = np.column_stack(cols)
    if np.linalg.det(R) < 0.0:
        R[:, i2] *= -1.0
    return R


def _solve_linear(R: np.ndarray, rx: np.ndarray, ry: np.ndarray, w_pt: np.ndarray):
    A = np.zeros((16, 5), dtype=np.float64)
    b = np.zeros(16, dtype=np.float64)
    W = np.zeros(16, dtype=np.float64)
    for i in range(8):
        uv = UNIT_8[i]
        wx = (R[0, :] - rx[i] * R[2, :]) * uv
        wy = (R[1, :] - ry[i] * R[2, :]) * uv
        A[2 * i] = [1.0, 0.0, wx[0], wx[1], wx[2]]
        b[2 * i] = rx[i]
        A[2 * i + 1] = [0.0, 1.0, wy[0], wy[1], wy[2]]
        b[2 * i + 1] = ry[i]
        W[2 * i] = W[2 * i + 1] = w_pt[i] ** 2
    Aw = A * W[:, None]
    ata = A.T @ Aw + 1e-6 * np.eye(5)
    atb = Aw.T @ b
    try:
        return np.linalg.solve(ata, atb)
    except np.linalg.LinAlgError:
        return None


def _so3_exp(w: np.ndarray) -> np.ndarray:
    th = float(np.linalg.norm(w))
    if th < 1e-8:
        K = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]], dtype=np.float64)
        return np.eye(3) + K
    k = w / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]], dtype=np.float64)
    return np.eye(3) + math.sin(th) * K + (1.0 - math.cos(th)) * (K @ K)


def solve_single_view(corners_norm: np.ndarray, vis: np.ndarray, K: np.ndarray, img_w: int, img_h: int):
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    u = corners_norm[:, 0] * img_w
    v = corners_norm[:, 1] * img_h
    rx = (u - cx) / fx
    ry = (v - cy) / fy
    w_pt = np.sqrt(np.clip(vis, 0.05, 1.0))

    dx, ocx = _est_vp(rx, ry, vis, L_PAIRS)
    dy, ocy = _est_vp(rx, ry, vis, W_PAIRS)
    dz, ocz = _est_vp(rx, ry, vis, H_PAIRS)
    base_R = _build_triad(dx, ocx, dy, ocy, dz, ocz)

    def reproj_err(R, tx, ty, L, W, H, weights):
        ext = np.array([L, W, H])
        pts = np.array([tx, ty, 1.0]) + (UNIT_8 * ext) @ R.T
        z = np.maximum(0.05, pts[:, 2])
        pu = fx * (pts[:, 0] / z) + cx
        pv = fy * (pts[:, 1] / z) + cy
        du = weights * (pu - u)
        dv = weights * (pv - v)
        return np.concatenate([du, dv]), float(np.sum(du * du + dv * dv))

    best = None
    best_cost = 1e18
    for s in RH_SIGNS:
        Rt = base_R * np.array(s)[None, :]
        sol = _solve_linear(Rt, rx, ry, w_pt)
        if sol is None:
            continue
        tx, ty, lx, wy, hz = sol
        if lx <= 0.015 or wy <= 0.015 or hz <= 0.015:
            continue
        _, cost = reproj_err(Rt, tx, ty, lx, wy, hz, w_pt)
        if cost < best_cost:
            best_cost = cost
            best = (Rt, tx, ty, lx, wy, hz)

    if best is None:
        span_u = max(0.08, float(rx.max() - rx.min()))
        span_v = max(0.08, float(ry.max() - ry.min()))
        best = (base_R, float(rx.mean()), float(ry.mean()), span_u * 0.85, span_v * 0.7, min(span_u, span_v) * 0.35)

    R, tx, ty, lx, wy, hz = best
    log_dims = np.log(np.clip([lx, wy, hz], 0.02, 2.0))
    lam = 1e-2
    _, cur_cost = reproj_err(R, tx, ty, math.exp(log_dims[0]), math.exp(log_dims[1]), math.exp(log_dims[2]), w_pt)
    eps = 1e-4
    for _ in range(12):
        r0, _ = reproj_err(R, tx, ty, math.exp(log_dims[0]), math.exp(log_dims[1]), math.exp(log_dims[2]), w_pt)
        J = np.zeros((16, 8), dtype=np.float64)
        for p in range(8):
            if p < 3:
                dw = np.zeros(3); dw[p] = eps
                Rp = _so3_exp(dw) @ R
                r1, _ = reproj_err(Rp, tx, ty, math.exp(log_dims[0]), math.exp(log_dims[1]), math.exp(log_dims[2]), w_pt)
            elif p == 3:
                r1, _ = reproj_err(R, tx + eps, ty, math.exp(log_dims[0]), math.exp(log_dims[1]), math.exp(log_dims[2]), w_pt)
            elif p == 4:
                r1, _ = reproj_err(R, tx, ty + eps, math.exp(log_dims[0]), math.exp(log_dims[1]), math.exp(log_dims[2]), w_pt)
            else:
                ld = log_dims.copy(); ld[p - 5] += eps
                r1, _ = reproj_err(R, tx, ty, math.exp(ld[0]), math.exp(ld[1]), math.exp(ld[2]), w_pt)
            J[:, p] = (r1 - r0) / eps
        try:
            step = np.linalg.solve(J.T @ J + lam * np.eye(8), -(J.T @ r0))
        except np.linalg.LinAlgError:
            break
        Rn = _so3_exp(step[:3]) @ R
        txn, tyn = tx + step[3], ty + step[4]
        ldn = np.clip(log_dims + step[5:8], -4.2, 0.9)
        _, nxt_cost = reproj_err(Rn, txn, tyn, math.exp(ldn[0]), math.exp(ldn[1]), math.exp(ldn[2]), w_pt)
        if nxt_cost < cur_cost:
            R, tx, ty, log_dims, cur_cost = Rn, txn, tyn, ldn, nxt_cost
            lam = max(1e-4, lam * 0.5)
        else:
            lam = min(100.0, lam * 3.0)

    ext = np.sort(np.exp(log_dims))[::-1]
    ar = np.array([1.0, np.clip(ext[1] / ext[0], 0.18, 1.0), np.clip(ext[2] / ext[0], 0.06, ext[1] / ext[0])])
    _, sq_unw = reproj_err(R, tx, ty, math.exp(log_dims[0]), math.exp(log_dims[1]), math.exp(log_dims[2]), np.ones(8))
    rmse_px = math.sqrt(sq_unw / 8.0)
    ortho_err = float(np.max(np.abs(R.T @ R - np.eye(3))))
    return ar, rmse_px, ortho_err


def main():
    t0 = time.perf_counter()
    records = json.loads(VAL_RECORDS.read_text(encoding="utf-8"))
    by_vid = defaultdict(list)
    for r in records:
        by_vid[r["video_id"]].append(r)

    model = torch.jit.load(str(TS_MODEL), map_location="cpu")
    model.eval()

    c2d_errs = []
    reproj_pxs = []
    ortho_errs = []
    rel_ratio_errs = []
    ref_maes_cm = []
    prior_maes_cm = []
    vol_wt_ref_errs = []

    for vid, frames in by_vid.items():
        # Pick sharpest well-framed image per video
        rec = max(frames, key=lambda x: sum(x["in_frame"]))
        cat = rec["category"]
        anno_file = ANNO_DIR / cat / (vid.replace("/", "_") + ".json")
        if not anno_file.exists():
            continue
        anno = json.loads(anno_file.read_text(encoding="utf-8"))
        jpg_path = Path(rec["jpg_path"])
        frame_id = str(int(jpg_path.stem.split("_")[-1]))
        fr = anno["frames"].get(frame_id)
        if not fr or not fr.get("objects"):
            continue
        obj = fr["objects"][0]
        gt_scale_m = sorted(obj["scale_3d"], reverse=True)
        gt_cm = np.array(gt_scale_m) * 100.0
        gt_ar = gt_cm / max(1e-6, gt_cm[0])

        # Objectron raw projection_matrix/K maps portrait/landscape original image
        K_raw = np.array(fr["K"], dtype=np.float64).reshape(3, 3)
        img = Image.open(jpg_path).convert("RGB")
        W_img, H_img = img.size
        # Adjust K if frame was saved at scaled resolution vs anno principal point*2
        anno_w = max(W_img, int(round(K_raw[0, 2] * 2)))
        anno_h = max(H_img, int(round(K_raw[1, 2] * 2)))
        K = K_raw.copy()
        K[0, 0] *= W_img / anno_w; K[0, 2] *= W_img / anno_w
        K[1, 1] *= H_img / anno_h; K[1, 2] *= H_img / anno_h

        pil_224 = img.resize((224, 224), Image.BILINEAR)
        t_in = TF.normalize(TF.to_tensor(pil_224), IMAGENET_MEAN, IMAGENET_STD).unsqueeze(0)
        with torch.no_grad():
            corners_t, vis_t, _, _ = model(t_in)
        pred_kp = corners_t[0].numpy().reshape(8, 2)
        pred_vis = torch.sigmoid(vis_t[0]).numpy()

        gt_kp = np.array(rec["corners_unclipped"], dtype=np.float64)
        c2d_err = float(np.mean(np.linalg.norm(pred_kp - gt_kp, axis=1)))
        c2d_errs.append(c2d_err)

        ar, rmse_px, ortho_err = solve_single_view(pred_kp, pred_vis, K, W_img, H_img)
        reproj_pxs.append(rmse_px)
        ortho_errs.append(ortho_err)

        rel_err = float(np.mean(np.abs(ar[1:] - gt_ar[1:]) / np.maximum(0.05, gt_ar[1:]))) * 100.0
        rel_ratio_errs.append(rel_err)

        # Reference-scaled MAE when longest GT side is given
        pred_ref_cm = gt_cm[0] * ar
        ref_maes_cm.append(float(np.mean(np.abs(pred_ref_cm - gt_cm))))
        gt_vol_wt = float(np.prod(gt_cm)) / 5000.0
        ref_vol_wt = float(np.prod(pred_ref_cm)) / 5000.0
        vol_wt_ref_errs.append(abs(ref_vol_wt - gt_vol_wt) / max(0.01, gt_vol_wt) * 100.0)

        # Uncalibrated Category Prior baseline MAE (no reference / no depth)
        prior_l = 28.5 if cat == "cereal_box" else 22.5
        pred_prior_cm = prior_l * ar
        prior_maes_cm.append(float(np.mean(np.abs(pred_prior_cm - gt_cm))))

    s6d = json.loads(S6D_REPORT.read_text(encoding="utf-8"))
    cand3 = next(c for c in s6d["main_5_comparison"] if c["name"] == "3_s6_p1_cand3")

    summary = {
        "n_val_videos": len(c2d_errs),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "mode_a_single_view_f4": {
            "mean_2d_corner_err_norm": round(float(np.mean(c2d_errs)), 5),
            "median_3d_reproj_rmse_px": round(float(np.median(reproj_pxs)), 2),
            "shape_ortho_max_err": round(float(np.max(ortho_errs)), 7),
            "shape_valid_pct": round(100.0 * sum(1 for o in ortho_errs if o < 1e-4) / len(ortho_errs), 2),
            "mean_rel_dim_ratio_err_pct": round(float(np.mean(rel_ratio_errs)), 2),
            "ref_calibrated_dim_mae_cm": round(float(np.mean(ref_maes_cm)), 2),
            "ref_calibrated_vol_wt_mape_pct": round(float(np.mean(vol_wt_ref_errs)), 2),
            "uncalibrated_category_prior_mae_cm": round(float(np.mean(prior_maes_cm)), 2),
        },
        "mode_b_multiview_f3_cand3": cand3["overall"],
    }
    out_path = ROOT / "reports" / "f4_vs_f3_validation.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
