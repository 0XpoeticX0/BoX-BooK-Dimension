"""
01_session_1.py
===============
Session 1: Verify and preserve the currently running Colab Objectron model.

Does NOT interrupt or restart the running Session 1 Colab training.
Instead:
1. Inspects & verifies Session 1's checkpoint on Google Drive (best_model/best_checkpoint.pt
   or checkpoints/latest_checkpoint.pt).
2. Archives an immutable copy into checkpoints/session_01/ without overwriting originals.
3. Builds/loads the expanded video-level dataset manifest (1000+ train, 200+ val, 200+ test/cat).
4. Evaluates Session 1 baseline on the fixed 400-video validation set and records all metrics.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import sequential_core as core  # noqa: E402


def find_existing_session1_checkpoint(paths: dict[str, Path]) -> Path:
    candidates = [
        paths["ckpt_dir"] / "best_checkpoint.pt",
        paths["legacy_best_dir"] / "best_checkpoint.pt",
        paths["legacy_ckpt_dir"] / "latest_checkpoint.pt",
    ] + sorted(paths["legacy_ckpt_dir"].glob("ckpt_epoch_*.pt"), reverse=True)
    for c in candidates:
        if c.exists() and c.stat().st_size > 1024:
            return c
    raise FileNotFoundError(
        "No Session 1 checkpoint found in Drive (checked best_model/best_checkpoint.pt and checkpoints/). "
        "Wait for the running Colab Session 1 to complete at least 1 epoch before running 01_session_1.py."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify & preserve running Session 1 model.")
    parser.add_argument("--drive-root", default=None, help="Override Google Drive Objectron_Project path.")
    parser.add_argument("--skip-val-download", action="store_true", help="Only verify/archive checkpoint without downloading expanded val set.")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    drive_root = core.resolve_drive_root(args.drive_root)
    paths = core.ensure_session_dirs(drive_root, session_id=1)

    src_ckpt = find_existing_session1_checkpoint(paths)
    model, state = core.load_model_strict_from_checkpoint(src_ckpt, device)
    print(f"[Session 1] Verified existing checkpoint: {src_ckpt}")
    print(f"  Architecture : MobileNetV3-Large (use_spatial_grid={model.use_spatial_grid})")
    print(f"  Saved epoch  : {state.get('epoch')} | best_val_dist={state.get('best_val_metric')}")
    print(f"  MD5 digest   : {core.file_md5(src_ckpt)}")

    # Archive non-destructively into checkpoints/session_01/
    s1_best = paths["ckpt_dir"] / "best_checkpoint.pt"
    s1_latest = paths["ckpt_dir"] / "latest_checkpoint.pt"
    if src_ckpt.resolve() != s1_best.resolve():
        shutil.copy2(str(src_ckpt), str(s1_best))
        shutil.copy2(str(src_ckpt), str(s1_latest))
    (paths["ckpt_dir"] / "session_01_meta.json").write_text(json.dumps({
        "session_id": 1,
        "source_checkpoint": str(src_ckpt),
        "archived_best": str(s1_best),
        "epoch": state.get("epoch"),
        "best_val_metric": state.get("best_val_metric"),
        "use_spatial_grid": model.use_spatial_grid,
        "md5": core.file_md5(s1_best),
        "verified_at": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
    }, indent=2))
    core.log_recovery_event(paths["recovery_dir"], 1, "VERIFIED_AND_ARCHIVED", {"source": str(src_ckpt)})

    manifest = core.build_or_load_expanded_manifest(paths["manifest_dir"], seed=42)
    val_entries = [v for v in manifest["videos"] if v["split"] == "val"]

    if args.skip_val_download:
        print("[Session 1] Skipped expanded validation download (--skip-val-download). Ready for Session 2.")
        return

    print(f"[Session 1] Preparing fixed {len(val_entries)}-video validation benchmark...")
    core.ensure_videos_extracted(val_entries, paths["frames_dir"], paths["anno_dir"], n_candidates=8, desc="S1 Fixed Val")

    eval_res = core.evaluate_split_comprehensive(model, val_entries, paths["frames_dir"], paths["anno_dir"], device)
    eval_res["session_id"] = 1
    eval_res["checkpoint"] = str(s1_best)
    eval_res["train_videos_used"] = sum(1 for v in manifest["videos"] if v["split"] == "train" and v.get("cohort", 1) == 1)
    eval_res["new_videos_added"] = eval_res["train_videos_used"]
    eval_res["replay_videos_used"] = 0

    val_out = paths["val_dir"] / "session_01_val.json"
    val_out.write_text(json.dumps(eval_res, indent=2))
    print(f"[Session 1] Baseline val corner error: {eval_res['mean_8corner_err_norm']} | "
          f"Method A MAE: {eval_res['overall'].get('method_a_mae_LWH_cm')} | "
          f"3D IoU: {eval_res['overall'].get('method_a_mean_3d_iou')}")


if __name__ == "__main__":
    main()
