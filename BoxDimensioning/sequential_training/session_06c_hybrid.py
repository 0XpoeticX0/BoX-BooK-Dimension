"""
session_06c_hybrid.py
=====================
Validation-only Session 6c experiment: Hybrid Spatial + Geometry + Quality Gate.
- Preserves Session 5, Session 6, and Session 6b checkpoints untouched.
- Uses ZERO training and ZERO GPU time; NEVER accesses the test set.
- Evaluates complementary Session 5 conf_head + Session 6 vis_head gating,
  video-level quality gating (retaining videos with >=2 clean sharp views),
  and compares 5 candidates on the 400 validation videos.
"""
from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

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
REPORT_S6C_DIR = ROOT / "reports" / "session_06c"


@torch.no_grad()
def main():
    assert not torch.cuda.is_available(), "CPU-only validation required."
    REPORT_S6C_DIR.mkdir(parents=True, exist_ok=True)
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
    e2e_pre_plus_fwd_s5 = []
    e2e_pre_plus_fwd_s6 = []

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
            e2e_pre_plus_fwd_s5.append((pre_s + (time.perf_counter() - t0)) * 1000.0)

            t1 = time.perf_counter()
            kp_s6, vis_l, _, s5_kp_ref, s5_cf_ref = s6_model(t_in)
            e2e_pre_plus_fwd_s6.append((pre_s + (time.perf_counter() - t1)) * 1000.0)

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

    # 1. Sweep complementary quality gates: vis_s6 < vis_thr OR cf_s5 < cf_thr OR border
    gate_sweep = []
    for vis_thr in [0.0, 0.50, 0.70, 0.80, 0.85]:
        for cf_thr in [0.0, 0.80, 0.85, 0.88, 0.90, 0.92]:
            if vis_thr == 0.0 and cf_thr == 0.0:
                continue
            tr_f = tr_f_r = vis_f = vis_f_fa = 0
            n_acc = 0
            for vid in cached_videos:
                sharp = []
                for r in vid["frames"]:
                    pt = bool(
                        np.any((r["kp_s6"] < 0.015) | (r["kp_s6"] > 0.985))
                        or (vis_thr > 0.0 and np.any(r["vis_s6"] < vis_thr))
                        or (cf_thr > 0.0 and np.any(r["cf_s5"] < cf_thr))
                    )
                    if r["gt_trunc"]:
                        tr_f += 1
                        if pt or r["blur_var"] < 100.0:
                            tr_f_r += 1
                    else:
                        vis_f += 1
                        if pt:
                            vis_f_fa += 1
                    if r["blur_var"] >= 100.0 and not pt:
                        sharp.append(r)
                if len(sharp) >= 2:
                    bb = max(float(np.linalg.norm(sharp[i]["cam_pos"] - sharp[j]["cam_pos"])) for i in range(len(sharp)) for j in range(i + 1, len(sharp)))
                    if bb >= 0.05:
                        n_acc += 1
            fr_rec = tr_f_r / max(1, tr_f) * 100.0
            fr_fa = vis_f_fa / max(1, vis_f) * 100.0
            gate_sweep.append({
                "vis_thr": vis_thr,
                "cf_thr": cf_thr,
                "frame_trunc_recall_pct": round(fr_rec, 1),
                "frame_false_rej_pct": round(fr_fa, 1),
                "accepted_videos": n_acc,
                "coverage_pct": round(n_acc / len(cached_videos) * 100.0, 1),
            })

    # Select calibrated hybrid gate: frame_false_rej <= 8.5% & coverage >= 87.5% maximizing frame_trunc_recall
    feasible_gates = [g for g in gate_sweep if g["frame_false_rej_pct"] <= 8.5 and g["coverage_pct"] >= 87.5 and g["vis_thr"] > 0 and g["cf_thr"] > 0]
    best_gate = max(feasible_gates, key=lambda g: (g["frame_trunc_recall_pct"], g["coverage_pct"]))
    print("Best Calibrated Hybrid Gate:", best_gate)

    def _eval_candidate(name: str, use_s6_kp: bool, geom_mode: str, gate_mode: str):
        per_vid = {}
        rej_reasons = Counter()
        tr_f_tot = tr_f_rej = vis_f_tot = vis_f_fa = 0
        tr_v_tot = tr_v_rej = vis_v_tot = vis_v_fa = 0
        partial_trunc_kept = 0
        geom_a_s = []

        for vid in cached_videos:
            sharp = []
            vid_gt_t = False
            vid_all_t = True
            n_blur = n_trunc = 0
            for r in vid["frames"]:
                kp = r["kp_s6"] if use_s6_kp else r["kp_s5"]
                cf_geom = r["vis_s6"] if use_s6_kp else r["cf_s5"]

                if r["gt_trunc"]:
                    vid_gt_t = True
                if gate_mode == "s5_border":
                    pt = bool(np.any((kp < 0.015) | (kp > 0.985)))
                elif gate_mode == "s6_vis070":
                    pt = bool(np.any(r["vis_s6"] < 0.70) or np.any((kp < 0.01) | (kp > 0.99)))
                elif gate_mode == "hybrid_cal":
                    pt = bool(
                        np.any((kp < 0.015) | (kp > 0.985))
                        or np.any(r["vis_s6"] < best_gate["vis_thr"])
                        or np.any(r["cf_s5"] < best_gate["cf_thr"])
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
                if len(sharp) < 2 or vid_all_t:
                    tr_v_rej += 1
            else:
                vis_v_tot += 1
                if len(sharp) < 2:
                    vis_v_fa += 1

            if len(sharp) < 2:
                rej_reasons["TOO_FEW_FRAMES(blur)" if n_blur > n_trunc else "TOO_FEW_FRAMES(trunc)"] += 1
                continue
            best_base = max(float(np.linalg.norm(sharp[i][0]["cam_pos"] - sharp[j][0]["cam_pos"])) for i in range(len(sharp)) for j in range(i + 1, len(sharp)))
            if best_base < 0.05:
                rej_reasons["LOW_PARALLAX"] += 1
                continue

            if vid_gt_t:
                partial_trunc_kept += 1

            t0 = time.perf_counter()
            if geom_mode == "s5":
                pts3d = core.triangulate_8_corners([s[0]["ae"] for s in sharp], [s[1] for s in sharp], [s[2] for s in sharp], ndc_swap)
                da, fa, _ = core.fit_oriented_cuboid(pts3d)
            else:
                da, fa, _ = p1.fit_and_refine_cuboid_joint([s[0]["ae"] for s in sharp], [s[1] for s in sharp], [s[2] for s in sharp], ndc_swap)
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
                "had_gt_trunc": vid_gt_t,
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
        frm_ms = float(np.mean(e2e_pre_plus_fwd_s6 if use_s6_kp else e2e_pre_plus_fwd_s5))
        geom_ms = float(np.mean(geom_a_s)) * 1000.0
        return {
            "name": name,
            "per_vid": per_vid,
            "rejection_reasons": dict(rej_reasons),
            "partial_trunc_videos_kept": partial_trunc_kept,
            "overall": _agg(),
            "cereal_box": _agg("cereal_box"),
            "book": _agg("book"),
            "trunc_gate": {
                "frame_trunc_recall_pct": round(tr_f_rej / max(1, tr_f_tot) * 100.0, 1),
                "frame_false_rej_pct": round(vis_f_fa / max(1, vis_f_tot) * 100.0, 1),
                "video_trunc_recall_pct": round(tr_v_rej / max(1, tr_v_tot) * 100.0, 1),
                "video_false_rej_pct": round(vis_v_fa / max(1, vis_v_tot) * 100.0, 1),
            },
            "e2e_cpu_ms_per_video": round(frm_ms * avg_f + geom_ms, 2),
        }

    candidates = [
        _eval_candidate("1_s5_original", use_s6_kp=False, geom_mode="s5", gate_mode="s5_border"),
        _eval_candidate("2_s6_original_geom", use_s6_kp=True, geom_mode="s5", gate_mode="s6_vis070"),
        _eval_candidate("3_s6_plus_p1_geom", use_s6_kp=True, geom_mode="p1", gate_mode="s5_border"),
        _eval_candidate("4_s6_plus_cal_gate", use_s6_kp=True, geom_mode="s5", gate_mode="hybrid_cal"),
        _eval_candidate("5_s6_plus_p1_geom_plus_cal_gate", use_s6_kp=True, geom_mode="p1", gate_mode="hybrid_cal"),
    ]

    paired_ids = sorted(set.intersection(*(set(c["per_vid"]) for c in candidates)))
    paired = {"paired_count": len(paired_ids)}
    for c in candidates:
        ma = np.mean([c["per_vid"][k]["mae_a"] for k in paired_ids], axis=0)
        paired[c["name"]] = {
            "mean_mae_a_cm": round(float(ma.mean()), 2),
            "iou": round(float(np.mean([c["per_vid"][k]["iou_a"] for k in paired_ids])), 3),
            "vol15_pct": round(float(np.mean([c["per_vid"][k]["vol_err_a"] <= 0.15 for k in paired_ids]) * 100.0), 1),
        }

    # Check accuracy on the partially-truncated videos that were KEPT (>=2 clean views) in Candidate 5
    c5 = candidates[4]
    kept_trunc_ids = [k for k, v in c5["per_vid"].items() if v["had_gt_trunc"]]
    kept_trunc_stats = {
        "count": len(kept_trunc_ids),
        "mean_mae_a_cm": round(float(np.mean([c5["per_vid"][k]["mae_a"] for k in kept_trunc_ids])), 2),
        "iou": round(float(np.mean([c5["per_vid"][k]["iou_a"] for k in kept_trunc_ids])), 3),
        "vol15_pct": round(float(np.mean([c5["per_vid"][k]["vol_err_a"] <= 0.15 for k in kept_trunc_ids]) * 100.0), 1),
    }

    out = {
        "cpu_time_s": round(time.perf_counter() - t_start, 2),
        "best_calibrated_hybrid_gate": best_gate,
        "gate_sweep": gate_sweep,
        "candidates": [{k: v for k, v in c.items() if k != "per_vid"} for c in candidates],
        "paired_intersection": paired,
        "kept_partially_truncated_videos_c5": kept_trunc_stats,
    }
    (REPORT_S6C_DIR / "session6c_hybrid_comparison.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if k != "gate_sweep"}, indent=2))


if __name__ == "__main__":
    main()
