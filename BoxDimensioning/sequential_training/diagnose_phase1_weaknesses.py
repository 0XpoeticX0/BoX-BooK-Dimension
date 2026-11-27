"""Diagnostic script for Phase 1 weaknesses on the 400 validation videos."""
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image

import phase1_candidate as p1
import sequential_core as core

ROOT = Path(r"E:\Compitation\Objectron_Project")


@torch.no_grad()
def main():
    manifest = json.loads((ROOT / "dataset_manifest" / "expanded_manifest.json").read_text())
    val_entries = [v for v in manifest["videos"] if v["split"] == "val"]
    frames_dir = ROOT / "processed_data" / "frames"
    anno_dir = ROOT / "processed_data" / "annotations"

    model, _ = core.load_model_strict_from_checkpoint(
        ROOT / "checkpoints" / "session_05" / "best_checkpoint.pt", "cpu"
    )
    model.eval()
    ndc_swap = core.detect_ndc_swap(val_entries, frames_dir, anno_dir)

    base_res, cand_res = {}, {}
    base_rej, cand_rej = Counter(), Counter()
    trunc_counts = []

    for entry in val_entries:
        vid_id, cat, split = entry["id"], entry["category"], entry["split"]
        safe = vid_id.replace("/", "_")
        fd = frames_dir / split / cat / safe
        ap = anno_dir / split / cat / f"{safe}.json"
        ad = json.loads(ap.read_text())
        frames_data = []
        for jp in sorted(fd.glob("*.jpg")):
            img_bgr = cv2.imread(str(jp))
            fi = jp.stem.split("_")[-1].lstrip("0") or "0"
            ae = ad["frames"].get(fi)
            if not ae or not ae.get("objects") or not ae.get("projection_matrix"):
                continue
            gt_kp2d = np.array(ae["objects"][0]["keypoints_2d"][1:9], dtype=float)
            gt_trunc = bool(np.any((gt_kp2d < 0.01) | (gt_kp2d > 0.99)))
            blur_var = float(cv2.Laplacian(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
            rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            t_in = TF.normalize(
                TF.to_tensor(Image.fromarray(rgb).resize((224, 224))),
                core.IMAGENET_MEAN,
                core.IMAGENET_STD,
            ).unsqueeze(0)
            kp_p, cf_p, _, _ = model(t_in)
            T_mat = np.array(ae["T_cam"], dtype=float).reshape(4, 4)
            frames_data.append({
                "ae": ae,
                "kp": kp_p[0].numpy().reshape(8, 2),
                "cf": cf_p[0].numpy(),
                "cam_pos": T_mat[:3, 3],
                "blur_var": blur_var,
                "gt_trunc": gt_trunc,
            })

        n_gt_t = sum(1 for r in frames_data if r["gt_trunc"])
        if n_gt_t > 0:
            trunc_counts.append((n_gt_t, len(frames_data)))

        for mode, store, rej_cnt in [("baseline", base_res, base_rej), ("cand", cand_res, cand_rej)]:
            sharp = []
            n_blur = n_trunc = 0
            for r in frames_data:
                if r["blur_var"] < 100.0:
                    n_blur += 1
                    continue
                pt = (
                    bool(np.any((r["kp"] < 0.015) | (r["kp"] > 0.985)))
                    if mode == "baseline"
                    else p1.is_truncated_candidate(r["kp"], r["cf"], 0.92, 0.015)
                )
                if pt:
                    n_trunc += 1
                    continue
                sharp.append(r)
            if len(sharp) < 2:
                reason = "TOO_FEW_FRAMES(blur>trunc)" if n_blur > n_trunc else "TOO_FEW_FRAMES(trunc>=blur)"
                rej_cnt[reason] += 1
                continue
            best_base = max(
                float(np.linalg.norm(sharp[i]["cam_pos"] - sharp[j]["cam_pos"]))
                for i in range(len(sharp))
                for j in range(i + 1, len(sharp))
            )
            if best_base < 0.05:
                rej_cnt["LOW_PARALLAX"] += 1
                continue

            if mode == "baseline":
                pts3d = core.triangulate_8_corners(
                    [s["ae"] for s in sharp], [s["kp"] for s in sharp], [s["cf"] for s in sharp], ndc_swap
                )
                da, fa, _ = core.fit_oriented_cuboid(pts3d)
            else:
                da, fa, _ = p1.fit_and_refine_cuboid_joint(
                    [s["ae"] for s in sharp], [s["kp"] for s in sharp], [s["cf"] for s in sharp], ndc_swap
                )
            s0 = sharp[len(sharp) // 2]
            obj0 = s0["ae"]["objects"][0]
            gt_sc = np.sort(np.abs(np.array(obj0["scale_3d"], dtype=float)))[::-1] * 100.0
            gt_rot = np.array(obj0["rotation_3d"], dtype=float).reshape(3, 3)
            gt_tr = np.array(obj0["translation_3d"], dtype=float)
            gt_c3d = (gt_rot @ (core.UNIT_8 * np.array(obj0["scale_3d"], dtype=float)).T).T + gt_tr
            a_cm = da * 100.0
            vol_a, vol_g = np.prod(a_cm) / 5000.0, np.prod(gt_sc) / 5000.0
            store[vid_id] = {
                "cat": cat,
                "mae_a": np.abs(a_cm - gt_sc),
                "iou_a": core.approx_3d_iou(fa, gt_c3d),
                "vol_err_a": abs(vol_a - vol_g) / max(vol_g, 1e-6),
            }

    print("Base rejected:", sum(base_rej.values()), dict(base_rej))
    print("Cand rejected:", sum(cand_rej.values()), dict(cand_rej))
    both = sorted(set(base_res) & set(cand_res))
    only_base = sorted(set(base_res) - set(cand_res))
    print(f"Accepted: Base={len(base_res)}, Cand={len(cand_res)}, Both={len(both)}, OnlyBase={len(only_base)}")
    for c in [None, "cereal_box", "book"]:
        sub = [k for k in both if c is None or base_res[k]["cat"] == c]
        bm = np.mean([base_res[k]["mae_a"] for k in sub], axis=0)
        cm = np.mean([cand_res[k]["mae_a"] for k in sub], axis=0)
        bi = np.mean([base_res[k]["iou_a"] for k in sub])
        ci = np.mean([cand_res[k]["iou_a"] for k in sub])
        bv = np.mean([base_res[k]["vol_err_a"] <= 0.15 for k in sub]) * 100.0
        cv = np.mean([cand_res[k]["vol_err_a"] <= 0.15 for k in sub]) * 100.0
        label = c or "overall"
        print(
            f"PAIRED ({label}, n={len(sub)}): Base MAE={np.round(bm,2)} ({bm.mean():.2f}) "
            f"IoU={bi:.3f} Vol15={bv:.1f}% | Cand MAE={np.round(cm,2)} ({cm.mean():.2f}) "
            f"IoU={ci:.3f} Vol15={cv:.1f}%"
        )
    if only_base:
        ob_mae = float(np.mean([base_res[k]["mae_a"] for k in only_base]))
        ob_iou = float(np.mean([base_res[k]["iou_a"] for k in only_base]))
        ob_v15 = float(np.mean([base_res[k]["vol_err_a"] <= 0.15 for k in only_base]) * 100.0)
        print(f"Newly rejected by Cand (n={len(only_base)}): Base mean MAE={ob_mae:.2f} cm, IoU={ob_iou:.3f}, Vol15={ob_v15:.1f}%")
    print(
        f"Videos w/ >=1 GT trunc frame: {len(trunc_counts)}, "
        f"avg trunc frames={np.mean([x[0] for x in trunc_counts]):.2f}/{np.mean([x[1] for x in trunc_counts]):.2f}, "
        f"videos w/ ALL frames trunc={sum(1 for a,b in trunc_counts if a==b)}"
    )


if __name__ == "__main__":
    main()
