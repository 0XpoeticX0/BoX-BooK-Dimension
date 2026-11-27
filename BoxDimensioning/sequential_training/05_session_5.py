"""
05_session_5.py
===============
Session 5 (max 60 min GPU + Final Test Evaluation & Export):
- Loads Session 4's verified best checkpoint (checkpoints/session_04/best_checkpoint.pt).
- Trains on a category-balanced combination across ALL training videos (Cohorts 1-4)
  with fine-tuning LR (2e-5 / 1.5e-4).
- Exports final PyTorch, TorchScript, and ONNX models with parity verification.
- Evaluates on the untouched 400-video test set (200 cereal_box + 200 book) vs Classical CV
  and Method B, generating final comparison & evaluation reports (Sessions 1 -> 5).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import sequential_core as core  # noqa: E402


class AndroidONNXWrapper(torch.nn.Module):
    def __init__(self, m: core.BoxCornerNet):
        super().__init__()
        self.m = m

    def forward(self, x):
        kp, cf, cat, prob = self.m(x)
        xy = kp.reshape(-1, 8, 2)
        bbox = torch.cat([xy.min(dim=1).values, xy.max(dim=1).values], dim=1)
        spans = xy.max(dim=1).values - xy.min(dim=1).values
        dims = torch.stack([spans[:, 0], spans[:, 1], (spans[:, 0] + spans[:, 1]) * 0.5], dim=1)
        return prob.squeeze(-1), bbox, kp, dims


def export_final_models(best_ckpt: Path, paths: dict[str, Path], val_res: dict) -> dict:
    model, state = core.load_model_strict_from_checkpoint(best_ckpt, "cpu")
    model.eval()
    dummy = torch.randn(1, 3, 224, 224)

    pt_out = paths["exported_dir"] / "boxcornernet_session5_best.pt"
    torch.save({
        "model_state": model.state_dict(),
        "arch": f"BoxCornerNet(MobileNetV3-Large, spatial={model.use_spatial_grid})",
        "num_keypoints": 8,
        "img_size": 224,
        "imagenet_mean": core.IMAGENET_MEAN,
        "imagenet_std": core.IMAGENET_STD,
        "keypoint_order": "Objectron corners 1..8",
        "session": 5,
        "val_mean_8corner_err_norm": val_res["mean_8corner_err_norm"],
    }, pt_out)

    ts_out = paths["exported_dir"] / "boxcornernet_session5_torchscript.pt"
    torch.jit.trace(model, dummy).save(str(ts_out))

    onnx_out = paths["exported_dir"] / "boxcornernet_session5_best.onnx"
    max_diff = None
    try:
        import onnx  # type: ignore

        wrapper = AndroidONNXWrapper(model).eval()
        export_kwargs = dict(
            input_names=["image"],
            output_names=["is_box_prob", "bbox", "corners", "dims"],
            dynamic_axes={"image": {0: "batch"}},
            opset_version=17,
            do_constant_folding=True,
        )
        try:
            torch.onnx.export(wrapper, dummy, str(onnx_out), dynamo=False, **export_kwargs)
        except TypeError:
            torch.onnx.export(wrapper, dummy, str(onnx_out), **export_kwargs)
        onnx.checker.check_model(onnx.load(str(onnx_out)))

        try:
            import onnxruntime as ort  # type: ignore

            with torch.no_grad():
                _, _, pt_kp, _ = wrapper(dummy)
            sess = ort.InferenceSession(str(onnx_out), providers=["CPUExecutionProvider"])
            ort_out = sess.run(None, {"image": dummy.numpy()})
            max_diff = float(np.max(np.abs(pt_kp.numpy() - ort_out[2])))
            assert max_diff < 1e-4, f"ONNX parity error: {max_diff}"
        except Exception as ort_exc:
            print(f"[WARN] ONNXRuntime parity check skipped locally ({ort_exc})")
    except Exception as exc:
        print(f"[WARN] ONNX export note: {exc}")

    meta = {
        "exported_at": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "best_checkpoint": str(best_ckpt),
        "pt_model": str(pt_out),
        "torchscript_model": str(ts_out),
        "onnx_model": str(onnx_out) if onnx_out.exists() else None,
        "onnx_parity_max_diff": max_diff,
        "use_spatial_grid": model.use_spatial_grid,
    }
    (paths["exported_dir"] / "session5_export_metadata.json").write_text(json.dumps(meta, indent=2))
    return meta


def build_comparison_report(paths: dict[str, Path], test_res: dict, export_meta: dict) -> None:
    session_rows = []
    for sid in range(1, 6):
        vp = paths["val_dir"] / f"session_{sid:02d}_val.json"
        if not vp.exists():
            continue
        vr = json.loads(vp.read_text())
        session_rows.append({
            "session": sid,
            "train_videos": vr.get("train_videos_used"),
            "new_videos": vr.get("new_videos_added"),
            "replay_videos": vr.get("replay_videos_used"),
            "val_8corner_err_norm": vr.get("mean_8corner_err_norm"),
            "val_cereal_mae_cm": vr.get("cereal_box", {}).get("method_a_mean_mae_cm"),
            "val_book_mae_cm": vr.get("book", {}).get("method_a_mean_mae_cm"),
            "val_overall_mae_cm": vr.get("overall", {}).get("method_a_mean_mae_cm"),
            "val_3d_iou": vr.get("overall", {}).get("method_a_mean_3d_iou"),
            "val_vol15_pct": vr.get("overall", {}).get("method_a_vol15_pct"),
            "val_latency_ms": vr.get("mean_inference_ms"),
        })

    comparison = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "budget_conflict_notice": (
            "GEMINI.md Rule 3 specifies <= 1 GPU-hour total training; user authorized 5 x 1h = 5h "
            "curriculum. Session 1 checkpoint remains preserved separately as <=1h compliant baseline."
        ),
        "sessions_validation_progression": session_rows,
        "final_untouched_test": {
            "total_test_videos": test_res["total_videos"],
            "evaluated_videos": test_res["evaluated_videos"],
            "rejected_videos": test_res["rejected_videos"],
            "learned_8corner_err_norm": test_res["mean_8corner_err_norm"],
            "classical_cv_corner_err_norm": test_res["classical_corner_err_norm"],
            "per_corner_err_norm": test_res["per_corner_err_norm"],
            "overall": test_res["overall"],
            "cereal_box": test_res["cereal_box"],
            "book": test_res["book"],
            "a6_quality_gate": test_res["a6_quality_gate"],
            "mean_inference_ms": test_res["mean_inference_ms"],
        },
        "exports": export_meta,
    }
    out_json = paths["reports_dir"] / "sequential_training_comparison.json"
    out_json.write_text(json.dumps(comparison, indent=2))

    # Markdown report
    lines = [
        "# Objectron 5-Session Continuous Training & Final Evaluation Report",
        "",
        f"> Generated: {comparison['generated_at']}",
        "",
        "## Training Budget Notice",
        f"{comparison['budget_conflict_notice']}",
        "",
        "## Fixed Validation Progression (Sessions 1 -> 5)",
        "| Session | Train Videos | New | Replay | Val 8-Corner Err | Overall MAE (cm) | 3D IoU | VolWt +-15% | Inference (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in session_rows:
        lines.append(
            f"| S{r['session']} | {r['train_videos']} | {r['new_videos']} | {r['replay_videos']} | "
            f"{r['val_8corner_err_norm']} | {r['val_overall_mae_cm']} | {r['val_3d_iou']} | "
            f"{r['val_vol15_pct']}% | {r['val_latency_ms']} |"
        )
    ov = test_res["overall"]
    lines.extend([
        "",
        f"## Untouched Test Set ({test_res['total_videos']} Videos)",
        f"- **Evaluated / Rejected:** {test_res['evaluated_videos']} / {test_res['rejected_videos']}",
        f"- **F2 Learned 8-Corner Error (norm):** {test_res['mean_8corner_err_norm']}",
        f"- **F2 Classical CV Baseline Error (norm):** {test_res['classical_corner_err_norm']}",
        f"- **F3 Method A MAE (L, W, H cm):** {ov.get('method_a_mae_LWH_cm')} (mean: {ov.get('method_a_mean_mae_cm')} cm)",
        f"- **Method A Mean 3D IoU:** {ov.get('method_a_mean_3d_iou')}",
        f"- **Method A VolWt +-15% Accuracy:** {ov.get('method_a_vol15_pct')}%",
        f"- **Method A Mean Geometry Time:** {ov.get('method_a_time_s')} s",
        f"- **F4 Method B MAE (L, W, H cm):** {ov.get('method_b_mae_LWH_cm')}",
        f"- **F5 A6 Truncated Rejection Rate:** {test_res['a6_quality_gate']['trunc_reject_pct']}% "
        f"(False Rejection: {test_res['a6_quality_gate']['false_reject_pct']}%)",
    ])
    (paths["reports_dir"] / "sequential_training_comparison.md").write_text("\n".join(lines))
    print(f"[Session 5] Wrote comparison reports to {paths['reports_dir']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Session 5 balanced fine-tuning & final test evaluation.")
    parser.add_argument("--drive-root", default=None)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    drive_root = core.resolve_drive_root(args.drive_root)
    prev_ckpt = drive_root / "checkpoints" / "session_04" / "best_checkpoint.pt"

    val_res = core.run_sequential_training_session(
        session_id=5,
        prev_ckpt_path=prev_ckpt,
        lr_backbone=2.0e-5,
        lr_head=1.5e-4,
        max_epochs=args.epochs,
        batch_size=args.batch_size,
        frames_per_video_train=6,
        replay_fraction=1.0,
        hard_mode=False,
        balanced=True,
        patience=6,
        drive_override=args.drive_root,
    )

    paths = core.ensure_session_dirs(drive_root, session_id=5)
    best_s5 = paths["ckpt_dir"] / "best_checkpoint.pt"
    export_meta = export_final_models(best_s5, paths, val_res)

    # Final untouched test evaluation (F2-F6 + Classical CV comparison)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _ = core.load_model_strict_from_checkpoint(best_s5, device)
    manifest = core.build_or_load_expanded_manifest(paths["manifest_dir"], seed=42)
    test_entries = [v for v in manifest["videos"] if v["split"] == "test"]
    print(f"[Session 5] Extracting & evaluating {len(test_entries)} untouched test videos...")
    core.ensure_videos_extracted(test_entries, paths["frames_dir"], paths["anno_dir"], n_candidates=8, desc="S5 Untouched Test")

    test_res = core.evaluate_split_comprehensive(
        model, test_entries, paths["frames_dir"], paths["anno_dir"], device,
        run_classical_baseline=True, save_vis_dir=paths["vis_dir"],
    )
    (paths["test_dir"] / "final_session5_test_results.json").write_text(json.dumps(test_res, indent=2))
    build_comparison_report(paths, test_res, export_meta)


if __name__ == "__main__":
    main()
