"""
02_session_2.py
===============
Session 2 (max 60 min GPU):
- Loads Session 1's verified best checkpoint (checkpoints/session_01/best_checkpoint.pt).
- Introduces Cohort 2 (+250 new training videos per category = ~500 new videos).
- Mixes in 25% replay samples from Cohort 1 to prevent catastrophic forgetting.
- Fine-tunes continuously with atomic Drive checkpointing & fixed-val evaluation.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import sequential_core as core  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Session 2 sequential fine-tuning.")
    parser.add_argument("--drive-root", default=None)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    drive_root = core.resolve_drive_root(args.drive_root)
    prev_ckpt = drive_root / "checkpoints" / "session_01" / "best_checkpoint.pt"
    if not prev_ckpt.exists():
        # Fall back to legacy best_model only if user ran Session 1 notebook directly without 01_session_1.py
        legacy_best = drive_root / "best_model" / "best_checkpoint.pt"
        if legacy_best.exists():
            prev_ckpt = legacy_best

    res = core.run_sequential_training_session(
        session_id=2,
        prev_ckpt_path=prev_ckpt,
        lr_backbone=1.0e-4,
        lr_head=8.0e-4,
        max_epochs=args.epochs,
        batch_size=args.batch_size,
        frames_per_video_train=6,
        replay_fraction=0.25,
        hard_mode=False,
        balanced=False,
        patience=7,
        drive_override=args.drive_root,
    )
    print(f"[Session 2 Complete] Fixed val 8-corner error={res['mean_8corner_err_norm']} | "
          f"3D IoU={res['overall'].get('method_a_mean_3d_iou')}")


if __name__ == "__main__":
    main()
