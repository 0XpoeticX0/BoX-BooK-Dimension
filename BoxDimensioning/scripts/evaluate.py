"""
scripts/evaluate.py
===================
Full CLI evaluation tool for the Box Dimensioning project.

Usage
-----
python scripts/evaluate.py --results outputs/results.json --output outputs/metrics.json

The results JSON must be a list of dicts, each with:
  L_cm, W_cm, H_cm          – predicted dimensions in centimetres
  gt_L_cm, gt_W_cm, gt_H_cm – ground-truth dimensions in centimetres
  method                     – "A" or "B"
  accepted                   – bool (quality gate decision)
  gt_accepted                – bool (were these frames actually good?)

Metrics printed (A1-A6):
  A1  MAE L (cm)              ≤2.0 cm        PASS / FAIL
  A2  MAE W (cm)              ≤2.0 cm
  A3  MAE H (cm)              ≤2.0 cm
  A4  Vol Weight within 15%   ≥75%
  A5  Mean 3D IoU             ≥0.50
  A6  Reject rate             ≥90%
  A6b False reject rate       ≤10%
"""
from __future__ import annotations

import argparse
import json
import os
import sys

# Allow running from project root or scripts/ directory
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _ROOT)

from src.metrics import evaluate_test_set  # noqa: E402


# ---------------------------------------------------------------------------
# Thresholds (A1-A6)
# ---------------------------------------------------------------------------
THRESHOLDS = {
    "mae_L": ("MAE L (cm)",            "≤2.0 cm",   2.0, "le"),
    "mae_W": ("MAE W (cm)",            "≤2.0 cm",   2.0, "le"),
    "mae_H": ("MAE H (cm)",            "≤2.0 cm",   2.0, "le"),
    "vol_weight_within_15pct": ("Vol Weight ±15%", "≥75%",   0.75, "ge_pct"),
    "mean_iou_3d": ("Mean 3D IoU",          "≥0.50",  0.50, "ge"),
    "reject_rate": ("Reject rate",          "≥90%",   0.90, "ge_pct"),
    "false_reject_rate": ("False reject rate",     "≤10%",   0.10, "le_pct"),
}


def _pass_fail(value: float, threshold: float, mode: str) -> bool:
    if mode in ("le", "le_pct"):
        return value <= threshold
    if mode in ("ge", "ge_pct"):
        return value >= threshold
    return False


def _fmt_value(value: float, mode: str) -> str:
    if "pct" in mode:
        return f"{value * 100:.1f}%"
    return f"{value:.4f}"


def _fmt_threshold(threshold: float, mode: str) -> str:
    if mode == "ge_pct":
        return f"≥{threshold * 100:.0f}%"
    if mode == "le_pct":
        return f"≤{threshold * 100:.0f}%"
    if mode == "le":
        return f"≤{threshold}"
    return f"≥{threshold}"


def print_table(metrics: dict) -> None:
    col_w = [22, 10, 11, 10]
    header = (
        f"{'Metric':<{col_w[0]}} | "
        f"{'Value':>{col_w[1]}} | "
        f"{'Threshold':>{col_w[2]}} | "
        f"{'Pass/Fail':>{col_w[3]}}"
    )
    sep = "-" * len(header)
    print(sep)
    print(header)
    print(sep)

    all_pass = True
    for key, (label, _thresh_str, threshold, mode) in THRESHOLDS.items():
        value = metrics.get(key)
        if value is None:
            fmt_val = "N/A"
            fmt_thr = _fmt_threshold(threshold, mode)
            pf = "N/A"
        else:
            fmt_val = _fmt_value(value, mode)
            fmt_thr = _fmt_threshold(threshold, mode)
            passed = _pass_fail(value, threshold, mode)
            pf = "PASS" if passed else "FAIL"
            if not passed:
                all_pass = False

        print(
            f"{label:<{col_w[0]}} | "
            f"{fmt_val:>{col_w[1]}} | "
            f"{fmt_thr:>{col_w[2]}} | "
            f"{pf:>{col_w[3]}}"
        )
    print(sep)
    overall = "ALL PASS ✓" if all_pass else "SOME FAILURES ✗"
    print(f"\nOverall: {overall}")
    print()


def evaluate(results_path: str, output_path: str | None = None) -> dict:
    """Load results JSON, compute metrics, print table, optionally save JSON."""
    with open(results_path, "r", encoding="utf-8") as f:
        results = json.load(f)

    if isinstance(results, dict):
        if "per_sequence_results" in results:
            results = results["per_sequence_results"]
        elif "results" in results:
            results = results["results"]
        else:
            raise ValueError("Results JSON must be a list of dicts (or contain 'per_sequence_results').")
    elif not isinstance(results, list):
        raise ValueError("Results JSON must be a list of dicts.")

    print(f"\nLoaded {len(results)} result(s) from {results_path}")
    metrics = evaluate_test_set(results)

    # Print per-method breakdown if multiple methods present
    methods = {r.get("method", "?") for r in results}
    if len(methods) > 1:
        for method in sorted(methods):
            subset = [r for r in results if r.get("method") == method]
            print(f"\n--- Method {method} ({len(subset)} samples) ---")
            m_metrics = evaluate_test_set(subset)
            print_table(m_metrics)

    print("\n=== COMBINED METRICS ===")
    print_table(metrics)

    if output_path:
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)
        print(f"Metrics saved to {output_path}")

    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate Box Dimensioning results (A1-A6 metrics)."
    )
    parser.add_argument(
        "--results",
        required=True,
        help="Path to results JSON (list of dicts with L_cm, W_cm, H_cm, gt_* fields).",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional path to save metrics JSON.",
    )
    args = parser.parse_args()

    if not os.path.exists(args.results):
        print(f"ERROR: Results file not found: {args.results}", file=sys.stderr)
        sys.exit(1)

    evaluate(args.results, args.output)


if __name__ == "__main__":
    main()
