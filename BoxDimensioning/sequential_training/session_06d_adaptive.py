"""
session_06d_adaptive.py
=======================
Validation-only Session 6d experiment: Adaptive Multi-View Quality and Geometry Optimization.
- Preserves Session 5, Session 6, Session 6b checkpoints, Session 6c, and Phase 1 untouched.
- Zero training, zero GPU usage, NEVER accesses the test set.
- Evaluates:
  1. Five quality gates on the 400 validation videos (frame & video truncation recall/false rej).
  2. Minimum valid-view ablation (min_views = 2, 3, 4).
  3. Adaptive per-frame outlier pruning + confidence-weighted Phase 1 Method A geometry.
  4. 5-way comparison: S5, S6, S6+P1 (Cand 3), S6c Cand 5, and S6d Adaptive.
  5. Exact reconciliation of Cand 5's 100 partially-truncated kept videos with 350/400 accepted.
"""
from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import phase1_candidate as p1  # noqa: E402
import sequential_core as core  # noqa: E402
import session_06_spatial as s6  # noqa: E402

ROOT = Path(r"E:\Compitation\Objectron_Project")
CKPT_S5 = ROOT / "checkpoints" / "session_05" / "best_checkpoint.pt"
CKPT_S6 = ROOT / "checkpoints" / "session_06" / "best_checkpoint.pt"
REPORT_S6D_DIR = ROOT / "reports" / "session_06d"


def project_3d_to_2d(pts3d: np.ndarray, ae: Dict[str, Any], ndc_swap: bool) -> np.ndarray:
    P = np.array(ae["projection_matrix"], dtype=float).reshape(4, 4)
    pts_h = np.hstack([pts3d, np.ones((pts3d.shape[0], 1), dtype=float)])
    clip = (P @ pts_h.T).T
    w = np.where(np.abs(clip[:, 3:4]) > 1e-8, clip[:, 3:4], 1e-8)
    ndc = clip[:, :3] / w
    if ndc_swap:
        u = 0.5 * (ndc[:, 1] + 1.0)
        v = 0.5 * (ndc[:, 0] + 1.0)
    else:
        u = 0.5 * (ndc[:, 0] + 1.0)
        v = 0.5 * (1.0 - ndc[:, 1])
    return np.stack([u, v], axis=-1)


def adaptive_reconstruct_method_a(
    sharp: List[Tuple[Dict[str, Any], np.ndarray, np.ndarray]],
    ndc_swap: bool,
    min_views: int = 2,
) -> Tuple[np.ndarray, np.ndarray, float, int]:
    """
    Adaptive multi-view Method A:
      1. Run Phase 1 joint rigid-cuboid fit on all sharp frames.
      2. If >= min_views + 2 frames exist, inspect per-frame 2D reprojection RMSE.
         If the worst frame has RMSE > 1.8x median RMSE (geometric outlier),
         drop that frame individually (keeping >= min_views & >= 0.05m baseline)
         and re-fit only if it lowers median reprojection RMSE.
    Returns (dims_m, corners3d, median_reproj_err, num_views_used).
    """
    aes = [s[0]["ae"] for s in sharp]
    kps = [s[1] for s in sharp]
    cfs = [s[2] for s in sharp]
    da, fa, _ = p1.fit_and_refine_cuboid_joint(aes, kps, cfs, ndc_swap)

    frame_rmses = []
    for ae, kp, cf in zip(aes, kps, cfs):
        proj = project_3d_to_2d(fa, ae, ndc_swap)
        w = np.clip(cf, 0.05, 1.0)
        err = np.sqrt(np.sum(w[:, None] * (proj - kp) ** 2) / np.sum(w))
        frame_rmses.append(float(err))
    med_rmse = float(np.median(frame_rmses))

    if len(sharp) >= max(4, min_views + 1):
        worst_idx = int(np.argmax(frame_rmses))
        if frame_rmses[worst_idx] > 1.8 * max(med_rmse, 1e-4):
            pruned = [s for i, s in enumerate(sharp) if i != worst_idx]
            bb = max(
                float(np.linalg.norm(pruned[i][0]["cam_pos"] - pruned[j][0]["cam_pos"]))
                for i in range(len(pruned))
                for j in range(i + 1, len(pruned))
            )
            if bb >= 0.05:
                da2, fa2, _ = p1.fit_and_refine_cuboid_joint(
                    [s[0]["ae"] for s in pruned],
                    [s[1] for s in pruned],
                    [s[2] for s in pruned],
                    ndc_swap,
                )
                rmses2 = []
                for ae, kp, cf in zip([s[0]["ae"] for s in pruned], [s[1] for s in pruned], [s[2] for s in pruned]):
                    proj = project_3d_to_2d(fa2, ae, ndc_swap)
                    w = np.clip(cf, 0.05, 1.0)
                    rmses2.append(float(np.sqrt(np.sum(w[:, None] * (proj - kp) ** 2) / np.sum(w))))
                med2 = float(np.median(rmses2))
                if med2 < med_rmse:
                    return da2, fa2, med2, len(pruned)

    return da, fa, med_rmse, len(sharp)


@torch.no_grad()
def main():
    assert not torch.cuda.is_available(), "CPU-only validation required."
    REPORT_S6D_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    s5_model, _ = core.load_model_strict_from_checkpoint(CKPT_S5, "cpu")
    s5_model.eval()
    s6_ckpt = torch.load(CKPT_S6, map_location="cpu", weights_only=False)
    s6_model = s6.SpatialBoxCornerNet(s5_model)
    s6_model.spatial_head.load_state_dict(s6_ckpt["spatial_head_state"], strict=True)
    s6_model.eval()

    manifest = json.loads((ROOT / "dataset_manifest" / "expanded_manifest.json").read_text())
    val_entries = [v for v in manifest["videos"] if v["split"] == "val"]
    frames_dir, anno_dir = ROOT / "processed_data" / "frames", ROOT / "processed_data" / "annotations"
    ndc_swap = core.detect_ndc_swap(val_entries, frames_dir, anno_dir)

    cached_videos = []
    e2e_s5_frm, e2e_s6_frm = [], []

    for entry in val_entries:
        vid_id, cat, split = entry["id"], entry["category"], entry["split"]
        safe = vid_id.replace("/", "_")
        fd, ap = frames_dir / split / cat / safe, anno_dir / split / cat / f"{safe}.json"
        if not ap.exists():
            continue
        ad = json.loads(ap.read_text())
        frames_data = []
        for jp in sorted(fd.glob("*.jpg")):
            t_io = time.perf_counter()
            img_bgr = cv2.imread(str(jp))
            if img_bgr is None:
                continue
            fi = jp.stem.split("_")[-1].lstrip("0") or "0"
            ae = ad["frames"].get(fi)
            if not ae or not ae.get("objects") or not ae.get("projection_matrix"):
                continue
            blur_var = float(cv2.Laplacian(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
            rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            t_in = TF.normalize(TF.to_tensor(Image.fromarray(rgb).resize((224, 224), Image.BILINEAR)), core.IMAGENET_MEAN, core.IMAGENET_STD).unsqueeze(0)
            pre_s = time.perf_counter() - t_io

            t0 = time.perf_counter()
            kp_s5, cf_s5, _, _ = s5_model(t_in)
            e2e_s5_frm.append((pre_s + (time.perf_counter() - t0)) * 1000.0)

            t1 = time.perf_counter()
            kp_s6, vis_l, _, _, _ = s6_model(t_in)
            e2e_s6_frm.append((pre_s + (time.perf_counter() - t1)) * 1000.0)

            gt_kp2d = np.array(ae["objects"][0]["keypoints_2d"][1:9], dtype=float)
            gt_trunc = bool(np.any((gt_kp2d < 0.01) | (gt_kp2d > 0.99)))
            T_mat = np.array(ae["T_cam"], dtype=float).reshape(4, 4)
            frames_data.append({
                "ae": ae,
                "gt_trunc": gt_trunc,
                "blur_var": blur_var,
                "cam_pos": T_mat[:3, 3],
                "kp_s5": kp_s5[0].numpy().reshape(8, 2),
                "cf_s5": cf_s5[0].numpy(),
                "kp_s6": kp_s6[0].numpy().reshape(8, 2),
                "vis_s6": torch.sigmoid(vis_l[0]).numpy(),
            })
        if len(frames_data) >= 2:
            cached_videos.append({"video_id": vid_id, "category": cat, "frames": frames_data})

    # 1. Compare all 5 quality gates + adaptive hybrid sweep (targeting >=90% frame recall, <=10% false rej)
    adaptive_sweep = []
    for v_thr in [0.50, 0.70, 0.85, 0.90]:
        for c_thr in [0.80, 0.85, 0.88, 0.90, 0.92]:
            for bm in [0.015, 0.025]:
                tr_f = tr_r = vis_f = vis_fa = 0
                for vid in cached_videos:
                    for r in vid["frames"]:
                        pt = bool(
                            np.any((r["kp_s6"] < bm) | (r["kp_s6"] > (1.0 - bm)))
                            or np.any(r["vis_s6"] < v_thr)
                            or np.any(r["cf_s5"] < c_thr)
                        )
                        if r["gt_trunc"]:
                            tr_f += 1
                            if pt or r["blur_var"] < 100.0:
                                tr_r += 1
                        else:
                            vis_f += 1
                            if pt:
                                vis_fa += 1
                rec = tr_r / max(1, tr_f) * 100.0
                fa = vis_fa / max(1, vis_f) * 100.0
                adaptive_sweep.append({"vis_thr": v_thr, "cf_thr": c_thr, "border": bm, "frame_trunc_recall_pct": round(rec, 2), "frame_false_rej_pct": round(fa, 2)})

    feasible_90 = [g for g in adaptive_sweep if g["frame_trunc_recall_pct"] >= 90.0 and g["frame_false_rej_pct"] <= 10.0]
    if feasible_90:
        best_adp_gate = min(feasible_90, key=lambda g: (g["frame_false_rej_pct"], -g["frame_trunc_recall_pct"]))
    else:
        feasible_10 = [g for g in adaptive_sweep if g["frame_false_rej_pct"] <= 10.0]
        best_adp_gate = max(feasible_10, key=lambda g: (g["frame_trunc_recall_pct"], -g["frame_false_rej_pct"]))
    print("Best Adaptive Gate (target >=90% rec, <=10% false):", best_adp_gate, "feasible_90_count:", len(feasible_90))

    def _eval_config(name: str, use_s6_kp: bool, geom_mode: str, gate_mode: str, min_views: int = 2):
        per_vid = {}
        rej_reasons = Counter()
        tr_f_tot = tr_f_rej = vis_f_tot = vis_f_fa = 0
        tr_v_tot = tr_v_rej = vis_v_tot = vis_v_fa = 0
        reconcile = {"gt_trunc_kept": 0, "gt_trunc_rej": 0, "gt_clean_kept": 0, "gt_clean_rej": 0}
        geom_a_s = []
        pruned_count = 0

        for vid in cached_videos:
            sharp = []
            vid_gt_t = False
            vid_all_t = True
            n_blur = n_trunc = 0
            for r in vid["frames"]:
                kp = r["kp_s6"] if use_s6_kp else r["kp_s5"]
                cf_geom = 0.5 * (r["vis_s6"] + r["cf_s5"]) if gate_mode == "adaptive_6d" else (r["vis_s6"] if use_s6_kp else r["cf_s5"])

                if r["gt_trunc"]:
                    vid_gt_t = True
                if gate_mode == "s5_conf":
                    pt = bool(np.any((kp < 0.015) | (kp > 0.985)))
                elif gate_mode == "s6_vis":
                    pt = bool(np.any(r["vis_s6"] < 0.70) or np.any((kp < 0.01) | (kp > 0.99)))
                elif gate_mode == "p1_border":
                    pt = bool(np.any((kp < 0.015) | (kp > 0.985)))
                elif gate_mode == "s6c_comb":
                    pt = bool(np.any((kp < 0.015) | (kp > 0.985)) or np.any(r["vis_s6"] < 0.50) or np.any(r["cf_s5"] < 0.80))
                elif gate_mode == "adaptive_6d":
                    bm = best_adp_gate["border"]
                    pt = bool(
                        np.any((kp < bm) | (kp > (1.0 - bm)))
                        or np.any(r["vis_s6"] < best_adp_gate["vis_thr"])
                        or np.any(r["cf_s5"] < best_adp_gate["cf_thr"])
                    )
                else:
                    raise ValueError(gate_mode)

                if not pt:
                    vid_all_t = False
                if r["gt_trunc"]:
                    tr_f_tot += 1
                    if pt or r["blur_var"] < 100.0:
                        tr_f_rej += 1
                else:
                    vis_f_tot += 1
                    if pt:
                        vis_f_fa += 1

                if r["blur_var"] < 100.0:
                    n_blur += 1
                    continue
                if pt:
                    n_trunc += 1
                    continue
                sharp.append((r, kp, cf_geom))

            if vid_gt_t:
                tr_v_tot += 1
                if len(sharp) < min_views or vid_all_t:
                    tr_v_rej += 1
            else:
                vis_v_tot += 1
                if len(sharp) < min_views:
                    vis_v_fa += 1

            if len(sharp) < min_views:
                rej_reasons["TOO_FEW_FRAMES(blur)" if n_blur > n_trunc else "TOO_FEW_FRAMES(trunc)"] += 1
                reconcile["gt_trunc_rej" if vid_gt_t else "gt_clean_rej"] += 1
                continue
            best_base = max(float(np.linalg.norm(sharp[i][0]["cam_pos"] - sharp[j][0]["cam_pos"])) for i in range(len(sharp)) for j in range(i + 1, len(sharp)))
            if best_base < 0.05:
                rej_reasons["LOW_PARALLAX"] += 1
                reconcile["gt_trunc_rej" if vid_gt_t else "gt_clean_rej"] += 1
                continue

            reconcile["gt_trunc_kept" if vid_gt_t else "gt_clean_kept"] += 1

            t0 = time.perf_counter()
            if geom_mode == "s5":
                pts3d = core.triangulate_8_corners([s[0]["ae"] for s in sharp], [s[1] for s in sharp], [s[2] for s in sharp], ndc_swap)
                da, fa, _ = core.fit_oriented_cuboid(pts3d)
            elif geom_mode == "p1":
                da, fa, _ = p1.fit_and_refine_cuboid_joint([s[0]["ae"] for s in sharp], [s[1] for s in sharp], [s[2] for s in sharp], ndc_swap)
            else:
                da, fa, _, n_used = adaptive_reconstruct_method_a(sharp, ndc_swap, min_views=min_views)
                if n_used < len(sharp):
                    pruned_count += 1
            geom_a_s.append(time.perf_counter() - t0)

            s0, _, _ = sharp[len(sharp) // 2]
            obj0 = s0["ae"]["objects"][0]
            gt_sc = np.sort(np.abs(np.array(obj0["scale_3d"], dtype=float)))[::-1] * 100.0
            gt_rot = np.array(obj0["rotation_3d"], dtype=float).reshape(3, 3)
            gt_tr = np.array(obj0["translation_3d"], dtype=float)
            gt_c3d = (gt_rot @ (core.UNIT_8 * np.array(obj0["scale_3d"], dtype=float)).T).T + gt_tr

            a_cm = da * 100.0
            vol_a, vol_g = np.prod(a_cm) / 5000.0, np.prod(gt_sc) / 5000.0
            per_vid[vid["video_id"]] = {
                "category": vid["category"],
                "mae_a": np.abs(a_cm - gt_sc),
                "iou_a": core.approx_3d_iou(fa, gt_c3d),
                "vol_err_a": abs(vol_a - vol_g) / max(vol_g, 1e-6),
            }

        def _agg(cat=None):
            sub = [k for k in per_vid if cat is None or per_vid[k]["category"] == cat]
            n_tot = len(cached_videos) if cat is None else sum(1 for v in cached_videos if v["category"] == cat)
            ma = np.mean([per_vid[k]["mae_a"] for k in sub], axis=0)
            iou_acc = float(np.mean([per_vid[k]["iou_a"] for k in sub]))
            v15_acc = float(np.mean([per_vid[k]["vol_err_a"] <= 0.15 for k in sub]) * 100.0)
            return {
                "total": n_tot,
                "accepted": len(sub),
                "rejected": n_tot - len(sub),
                "coverage_pct": round(len(sub) / n_tot * 100.0, 1),
                "mae_a_LWH_cm": np.round(ma, 2).tolist(),
                "mean_mae_a_cm": round(float(ma.mean()), 2),
                "iou_accepted": round(iou_acc, 3),
                "iou_rej_inclusive": round(iou_acc * len(sub) / n_tot, 3),
                "vol15_accepted_pct": round(v15_acc, 1),
                "vol15_rej_inclusive_pct": round(v15_acc * len(sub) / n_tot, 1),
            }

        avg_f = float(np.mean([len(v["frames"]) for v in cached_videos]))
        frm_ms = float(np.mean(e2e_s6_frm if use_s6_kp else e2e_s5_frm))
        return {
            "name": name,
            "min_views": min_views,
            "per_vid": per_vid,
            "rejection_reasons": dict(rej_reasons),
            "reconciliation_trunc_vs_clean": reconcile,
            "outlier_pruned_videos": pruned_count,
            "overall": _agg(),
            "cereal_box": _agg("cereal_box"),
            "book": _agg("book"),
            "trunc_gate": {
                "frame_trunc_recall_pct": round(tr_f_rej / max(1, tr_f_tot) * 100.0, 1),
                "frame_false_rej_pct": round(vis_f_fa / max(1, vis_f_tot) * 100.0, 1),
                "video_trunc_recall_pct": round(tr_v_rej / max(1, tr_v_tot) * 100.0, 1),
                "video_false_rej_pct": round(vis_v_fa / max(1, vis_v_tot) * 100.0, 1),
            },
            "e2e_cpu_ms_per_video": round(frm_ms * avg_f + float(np.mean(geom_a_s)) * 1000.0, 2),
        }

    # Main 5-way comparison
    c1_s5 = _eval_config("1_s5_baseline", False, "s5", "s5_conf", min_views=2)
    c2_s6 = _eval_config("2_s6_original", True, "s5", "s6_vis", min_views=2)
    c3_cand3 = _eval_config("3_s6_p1_cand3", True, "p1", "p1_border", min_views=2)
    c4_cand5 = _eval_config("4_s6c_cand5", True, "p1", "s6c_comb", min_views=2)
    c5_6d_v2 = _eval_config("5_s6d_adaptive_v2", True, "adaptive", "adaptive_6d", min_views=2)

    # Min-views ablation (2, 3, 4) on Candidate 3 & Session 6d
    ablation_min_views = [
        _eval_config("cand3_min2", True, "p1", "p1_border", min_views=2),
        _eval_config("cand3_min3", True, "p1", "p1_border", min_views=3),
        _eval_config("cand3_min4", True, "p1", "p1_border", min_views=4),
        c5_6d_v2,
        _eval_config("6d_adaptive_v3", True, "adaptive", "adaptive_6d", min_views=3),
        _eval_config("6d_adaptive_v4", True, "adaptive", "adaptive_6d", min_views=4),
    ]

    main5 = [c1_s5, c2_s6, c3_cand3, c4_cand5, c5_6d_v2]
    paired_ids = sorted(set.intersection(*(set(c["per_vid"]) for c in main5)))
    paired = {"paired_count": len(paired_ids)}
    for c in main5:
        ma = np.mean([c["per_vid"][k]["mae_a"] for k in paired_ids], axis=0)
        paired[c["name"]] = {
            "mean_mae_a_cm": round(float(ma.mean()), 2),
            "iou": round(float(np.mean([c["per_vid"][k]["iou_a"] for k in paired_ids])), 3),
            "vol15_pct": round(float(np.mean([c["per_vid"][k]["vol_err_a"] <= 0.15 for k in paired_ids]) * 100.0), 1),
        }

    out = {
        "cpu_time_s": round(time.perf_counter() - t_start, 2),
        "best_adaptive_gate": best_adp_gate,
        "feasible_90_10_count": len(feasible_90),
        "main_5_comparison": [{k: v for k, v in c.items() if k != "per_vid"} for c in main5],
        "min_views_ablation": [{k: v for k, v in c.items() if k != "per_vid"} for c in ablation_min_views],
        "paired_intersection": paired,
    }
    (REPORT_S6D_DIR / "session6d_comparison_report.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
