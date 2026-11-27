"""
run_phase1_validation.py
========================
Validation-only controlled comparison: Baseline (Session 5) vs Phase 1 Candidate.
Strictly preserves checkpoints/session_05/best_checkpoint.pt and NEVER touches test set.

Outputs:
  - reports/phase1_comparison_report.json
  - reports/phase1_comparison_report.md
  - visualizations/phase1_validation_comparison.png
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import sequential_core as core  # noqa: E402
import phase1_candidate as p1   # noqa: E402


ROOT = Path(r"E:\Compitation\Objectron_Project")
CKPT_S5 = ROOT / "checkpoints" / "session_05" / "best_checkpoint.pt"


@torch.no_grad()
def run_validation_sweep():
    manifest = json.loads((ROOT / "dataset_manifest" / "expanded_manifest.json").read_text())
    val_entries = [v for v in manifest["videos"] if v["split"] == "val"]
    frames_dir = ROOT / "processed_data" / "frames"
    anno_dir = ROOT / "processed_data" / "annotations"

    model, _ = core.load_model_strict_from_checkpoint(CKPT_S5, "cpu")
    model.eval()
    ndc_swap = core.detect_ndc_swap(val_entries, frames_dir, anno_dir)

    # Pre-cache model predictions on all validation frames ONCE (model weights untouched!)
    cached_videos = []
    frame_records = []

    for entry in val_entries:
        vid_id, cat, split = entry["id"], entry["category"], entry["split"]
        safe = vid_id.replace("/", "_")
        fd = frames_dir / split / cat / safe
        ap = anno_dir / split / cat / f"{safe}.json"
        if not ap.exists():
            continue
        ad = json.loads(ap.read_text())
        jpgs = sorted(fd.glob("*.jpg"))
        if len(jpgs) < 2:
            continue

        frames_data = []
        for jp in jpgs:
            img_bgr = cv2.imread(str(jp))
            if img_bgr is None:
                continue
            fi = jp.stem.split("_")[-1].lstrip("0") or "0"
            ae = ad["frames"].get(fi)
            if not ae or not ae.get("objects") or not ae.get("projection_matrix"):
                continue
            gt_kp2d = np.array(ae["objects"][0]["keypoints_2d"][1:9], dtype=float)
            gt_trunc = bool(np.any((gt_kp2d < 0.01) | (gt_kp2d > 0.99)))
            blur_var = float(cv2.Laplacian(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
            rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            t_in = TF.normalize(TF.to_tensor(Image.fromarray(rgb).resize((224, 224))), core.IMAGENET_MEAN, core.IMAGENET_STD).unsqueeze(0)
            kp_p, cf_p, _, _ = model(t_in)
            kp_lrn = kp_p[0].numpy().reshape(8, 2)
            cf_lrn = cf_p[0].numpy()
            T_mat = np.array(ae["T_cam"], dtype=float).reshape(4, 4)
            rec = {
                "ae": ae,
                "kp": kp_lrn,
                "cf": cf_lrn,
                "cam_pos": T_mat[:3, 3],
                "blur_var": blur_var,
                "gt_trunc": gt_trunc,
            }
            frames_data.append(rec)
            frame_records.append(rec)

        if len(frames_data) >= 2:
            cached_videos.append({"video_id": vid_id, "category": cat, "frames": frames_data})

    # 1. Validation ROC curve for Truncation Gate (Frame-level & Video-level)
    roc_rows = []
    for thr in [0.50, 0.65, 0.75, 0.85, 0.88, 0.90, 0.91, 0.92, 0.94]:
        for bm in [0.015, 0.025]:
            tr_tot = tr_rej = vis_tot = vis_false = 0
            for r in frame_records:
                pred_t = p1.is_truncated_candidate(r["kp"], r["cf"], conf_thr=thr, border_margin=bm)
                if r["gt_trunc"]:
                    tr_tot += 1
                    if pred_t or r["blur_var"] < 100.0:
                        tr_rej += 1
                else:
                    vis_tot += 1
                    if pred_t:
                        vis_false += 1
            tr_pct = tr_rej / max(1, tr_tot) * 100.0
            fa_pct = vis_false / max(1, vis_tot) * 100.0
            roc_rows.append({"conf_thr": thr, "border": bm, "frame_trunc_pct": round(tr_pct, 2), "frame_false_pct": round(fa_pct, 2)})

    # Select best validation ROC operating point satisfying false_pct <= 10.0 and maximizing trunc_pct
    feasible = [r for r in roc_rows if r["frame_false_pct"] <= 10.0]
    best_gate = max(feasible, key=lambda r: (r["frame_trunc_pct"], -r["frame_false_pct"]))
    print("Best Validation Gate Point:", best_gate)

    # 2. Evaluate Baseline vs Phase 1 Candidate on same 400 validation videos
    def _eval_mode(mode: str):
        vid_out = []
        tr_f_tot = tr_f_rej = vis_f_tot = vis_f_false = 0
        tr_v_tot = tr_v_rej = vis_v_tot = vis_v_false = 0
        geom_times_a, geom_times_b = [], []

        for vid in cached_videos:
            frames = vid["frames"]
            sharp = []
            vid_has_gt_trunc = False
            vid_pred_trunc_all = True

            for r in frames:
                if r["gt_trunc"]:
                    vid_has_gt_trunc = True
                if mode == "baseline":
                    pred_t = bool(np.any((r["kp"] < 0.015) | (r["kp"] > 0.985)))
                else:
                    pred_t = p1.is_truncated_candidate(r["kp"], r["cf"], conf_thr=best_gate["conf_thr"], border_margin=best_gate["border"])
                if not pred_t:
                    vid_pred_trunc_all = False

                if r["gt_trunc"]:
                    tr_f_tot += 1
                    if pred_t or r["blur_var"] < 100.0:
                        tr_f_rej += 1
                else:
                    vis_f_tot += 1
                    if pred_t:
                        vis_f_false += 1

                if r["blur_var"] >= 100.0 and not pred_t:
                    sharp.append(r)

            if vid_has_gt_trunc:
                tr_v_tot += 1
                if len(sharp) < 2 or vid_pred_trunc_all:
                    tr_v_rej += 1
            else:
                vis_v_tot += 1
                if len(sharp) < 2:
                    vis_v_false += 1

            if len(sharp) < 2:
                vid_out.append({"category": vid["category"], "status": "REJECTED"})
                continue

            best_base = max(
                float(np.linalg.norm(sharp[i]["cam_pos"] - sharp[j]["cam_pos"]))
                for i in range(len(sharp)) for j in range(i + 1, len(sharp))
            )
            if best_base < 0.05:
                vid_out.append({"category": vid["category"], "status": "REJECTED"})
                continue

            # Method A
            t0 = time.perf_counter()
            if mode == "baseline":
                pts3d = core.triangulate_8_corners([s["ae"] for s in sharp], [s["kp"] for s in sharp], [s["cf"] for s in sharp], ndc_swap)
                da, fa, _ = core.fit_oriented_cuboid(pts3d)
            else:
                da, fa, _ = p1.fit_and_refine_cuboid_joint([s["ae"] for s in sharp], [s["kp"] for s in sharp], [s["cf"] for s in sharp], ndc_swap)
            geom_times_a.append(time.perf_counter() - t0)

            # Method B
            t1 = time.perf_counter()
            s0 = sharp[len(sharp) // 2]
            if mode == "baseline":
                ae0, kp0 = s0["ae"], s0["kp"]
                P_inv = np.linalg.pinv(np.array(ae0["projection_matrix"], dtype=float).reshape(4, 4))
                pn = np.array(ae0.get("plane_normal", [0.0, 1.0, 0.0]), dtype=float)
                pn = pn / (np.linalg.norm(pn) + 1e-8) if np.linalg.norm(pn) > 1e-6 else np.array([0.0, 1.0, 0.0])
                pc = np.array(ae0.get("plane_center", [0.0, -0.3, -1.0]), dtype=float)
                if np.linalg.norm(pc) < 0.1:
                    pc = np.array([0.0, -0.3, -1.0])
                rays = []
                for u, v in kp0:
                    nx_c, ny_c = (2.0 * v - 1.0, 2.0 * u - 1.0) if ndc_swap else (2.0 * u - 1.0, 1.0 - 2.0 * v)
                    pf = P_inv @ np.array([nx_c, ny_c, 1.0, 1.0])
                    pf = pf[:3] / (pf[3] if abs(pf[3]) > 1e-8 else 1e-8)
                    rays.append(pf / (np.linalg.norm(pf) + 1e-8))
                rays = np.asarray(rays)
                bot_idx, top_idx = [0, 1, 4, 5], [2, 3, 6, 7]
                if np.mean(kp0[top_idx, 1]) > np.mean(kp0[bot_idx, 1]):
                    bot_idx, top_idx = top_idx, bot_idx
                bot_3d = [rays[ib] * float(np.clip(abs(float(np.dot(pc, pn)) / (float(np.dot(rays[ib], pn)) if abs(float(np.dot(rays[ib], pn))) > 1e-4 else -0.5)), 0.25, 4.0)) for ib in bot_idx]
                bot_3d = np.asarray(bot_3d)
                L_b = 0.5 * (np.linalg.norm(bot_3d[1] - bot_3d[0]) + np.linalg.norm(bot_3d[2] - bot_3d[3]))
                W_b = 0.5 * (np.linalg.norm(bot_3d[3] - bot_3d[1]) + np.linalg.norm(bot_3d[0] - bot_3d[2]))
                h_vals = [abs(float(np.linalg.lstsq(np.column_stack([rays[ti], -pn]), bot_3d[bot_idx.index(bi)], rcond=None)[0][1])) for bi, ti in zip(bot_idx, top_idx)]
                db = np.sort(np.clip([L_b, W_b, float(np.median(h_vals))], 0.02, 1.5))[::-1]
            else:
                db = p1.measure_method_b_principled(s0["ae"], s0["kp"], ndc_swap)
            geom_times_b.append(time.perf_counter() - t1)

            obj0 = s0["ae"]["objects"][0]
            gt_sc = np.sort(np.abs(np.array(obj0["scale_3d"], dtype=float)))[::-1] * 100.0
            gt_rot = np.array(obj0["rotation_3d"], dtype=float).reshape(3, 3)
            gt_tr = np.array(obj0["translation_3d"], dtype=float)
            gt_c3d = (gt_rot @ (core.UNIT_8 * np.array(obj0["scale_3d"], dtype=float)).T).T + gt_tr

            a_cm, b_cm = da * 100.0, db * 100.0
            vol_a, vol_b, vol_g = np.prod(a_cm) / 5000.0, np.prod(b_cm) / 5000.0, np.prod(gt_sc) / 5000.0
            vid_out.append({
                "category": vid["category"],
                "status": "OK",
                "mae_a": np.abs(a_cm - gt_sc),
                "mae_b": np.abs(b_cm - gt_sc),
                "iou_a": core.approx_3d_iou(fa, gt_c3d),
                "vol_err_a": abs(vol_a - vol_g) / max(vol_g, 1e-6),
                "vol_err_b": abs(vol_b - vol_g) / max(vol_g, 1e-6),
            })

        def _agg(cat_filter=None):
            sub_all = [r for r in vid_out if cat_filter is None or r["category"] == cat_filter]
            ok = [r for r in sub_all if r["status"] == "OK"]
            if not ok:
                return {}
            ma = np.mean([r["mae_a"] for r in ok], axis=0)
            mb = np.mean([r["mae_b"] for r in ok], axis=0)
            # Rejection-inclusive VolWt accuracy (rejected counts as not within 15%)
            vol15_acc_only = float(np.mean([r["vol_err_a"] <= 0.15 for r in ok])) * 100.0
            vol15_incl = (sum(1 for r in ok if r["vol_err_a"] <= 0.15) / max(1, len(sub_all))) * 100.0
            return {
                "total": len(sub_all),
                "accepted": len(ok),
                "rejected": len(sub_all) - len(ok),
                "method_a_mae_LWH_cm": [round(float(x), 2) for x in ma],
                "method_a_mean_mae_cm": round(float(np.mean(ma)), 2),
                "method_a_iou_accepted": round(float(np.mean([r["iou_a"] for r in ok])), 3),
                "method_a_iou_rej_inclusive": round(float(sum(r["iou_a"] for r in ok) / max(1, len(sub_all))), 3),
                "method_a_vol15_accepted_pct": round(vol15_acc_only, 1),
                "method_a_vol15_rej_inclusive_pct": round(vol15_incl, 1),
                "method_b_mae_LWH_cm": [round(float(x), 2) for x in mb],
                "method_b_mean_mae_cm": round(float(np.mean(mb)), 2),
                "method_b_vol15_accepted_pct": round(float(np.mean([r["vol_err_b"] <= 0.15 for r in ok])) * 100.0, 1),
            }

        return {
            "overall": _agg(None),
            "cereal_box": _agg("cereal_box"),
            "book": _agg("book"),
            "trunc_gate": {
                "frame_trunc_reject_pct": round(tr_f_rej / max(1, tr_f_tot) * 100.0, 1),
                "frame_false_reject_pct": round(vis_f_false / max(1, vis_f_tot) * 100.0, 1),
                "video_trunc_reject_pct": round(tr_v_rej / max(1, tr_v_tot) * 100.0, 1),
                "video_false_reject_pct": round(vis_v_false / max(1, vis_v_tot) * 100.0, 1),
            },
            "mean_geom_a_s": round(float(np.mean(geom_times_a)), 4),
            "mean_geom_b_s": round(float(np.mean(geom_times_b)), 4),
        }

    base_res = _eval_mode("baseline")
    cand_res = _eval_mode("candidate")

    report = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "validation_videos": len(cached_videos),
        "checkpoint_preserved": str(CKPT_S5),
        "best_gate_params": best_gate,
        "roc_curve": roc_rows,
        "baseline_s5": base_res,
        "phase1_candidate": cand_res,
    }
    (ROOT / "reports" / "phase1_comparison_report.json").write_text(json.dumps(report, indent=2))

    # Plot ROC + MAE/IoU comparison
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    r25 = [r for r in roc_rows if r["border"] == 0.025]
    axes[0].plot([r["frame_false_pct"] for r in r25], [r["frame_trunc_pct"] for r in r25], "o-", color="royalblue")
    axes[0].axvline(10.0, color="red", ls="--", label="10% max false rej")
    axes[0].axhline(90.0, color="green", ls="--", label="90% target trunc")
    axes[0].set_title("Validation Truncation ROC"); axes[0].set_xlabel("False Reject (%)"); axes[0].set_ylabel("Truncated Reject (%)"); axes[0].legend()

    cats = ["Overall", "Cereal Box", "Book"]
    b_mae = [base_res["overall"]["method_a_mean_mae_cm"], base_res["cereal_box"]["method_a_mean_mae_cm"], base_res["book"]["method_a_mean_mae_cm"]]
    c_mae = [cand_res["overall"]["method_a_mean_mae_cm"], cand_res["cereal_box"]["method_a_mean_mae_cm"], cand_res["book"]["method_a_mean_mae_cm"]]
    x = np.arange(3)
    axes[1].bar(x - 0.18, b_mae, 0.35, label="Baseline S5", color="gray")
    axes[1].bar(x + 0.18, c_mae, 0.35, label="Phase 1 Cand", color="teal")
    axes[1].axhline(2.0, color="red", ls="--", label="2.0 cm target")
    axes[1].set_xticks(x); axes[1].set_xticklabels(cats); axes[1].set_title("Method A Mean MAE (cm)"); axes[1].legend()

    b_iou = [base_res["overall"]["method_a_iou_accepted"], base_res["cereal_box"]["method_a_iou_accepted"], base_res["book"]["method_a_iou_accepted"]]
    c_iou = [cand_res["overall"]["method_a_iou_accepted"], cand_res["cereal_box"]["method_a_iou_accepted"], cand_res["book"]["method_a_iou_accepted"]]
    axes[2].bar(x - 0.18, b_iou, 0.35, label="Baseline S5", color="gray")
    axes[2].bar(x + 0.18, c_iou, 0.35, label="Phase 1 Cand", color="darkorange")
    axes[2].axhline(0.50, color="green", ls="--", label="0.50 target")
    axes[2].set_xticks(x); axes[2].set_xticklabels(cats); axes[2].set_title("Method A 3D IoU (Accepted)"); axes[2].legend()

    plt.tight_layout()
    fig.savefig(str(ROOT / "visualizations" / "phase1_validation_comparison.png"), dpi=150)
    print(json.dumps({"baseline_s5": base_res, "phase1_candidate": cand_res}, indent=2))


if __name__ == "__main__":
    run_validation_sweep()
