"""
04_session_4.py
===============
Session 4 (max 60 min GPU):
- Loads Session 3's verified best checkpoint (checkpoints/session_03/best_checkpoint.pt).
- Introduces Cohort 4 (remaining 1,100+ training videos across cereal_box & book).
- Enables hard-example prioritization (partial truncation, skewed viewpoints) + 30% replay.
- Fine-tunes continuously with atomic Drive checkpoints & fixed-val comparison.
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
    parser = argparse.ArgumentParser(description="Run Session 4 challenging-data fine-tuning.")
    parser.add_argument("--drive-root", default=None)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    drive_root = core.resolve_drive_root(args.drive_root)
    prev_ckpt = drive_root / "checkpoints" / "session_03" / "best_checkpoint.pt"

    res = core.run_sequential_training_session(
        session_id=4,
        prev_ckpt_path=prev_ckpt,
        lr_backbone=5.0e-5,
        lr_head=3.0e-4,
        max_epochs=args.epochs,
        batch_size=args.batch_size,
        frames_per_video_train=6,
        replay_fraction=0.30,
        hard_mode=True,
        balanced=False,
        patience=7,
        drive_override=args.drive_root,
    )
    print(f"[Session 4 Complete] Fixed val 8-corner error={res['mean_8corner_err_norm']} | "
          f"3D IoU={res['overall'].get('method_a_mean_3d_iou')}")


if __name__ == "__main__":
    main()
