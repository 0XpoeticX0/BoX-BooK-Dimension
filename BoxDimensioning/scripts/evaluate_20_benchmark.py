"""
scripts/evaluate_20_benchmark.py
================================
Runs automated accuracy & AI classification benchmarking across all 20 packages
(10 real videos + 10 real images).
Generates detailed per-sample comparison, classification accuracy,
volumetric weight error, latency, and comprehensive summary.
"""

import json
import time
from pathlib import Path
import requests

DATA_DIR = Path("e:/Compitation/BoxDimensioning/data/benchmark_20")
MANIFEST_PATH = DATA_DIR / "manifest.json"
OUTPUT_DIR = Path("e:/Compitation/BoxDimensioning/outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SERVER_URL = "http://127.0.0.1:8000"

def evaluate_all():
    if not MANIFEST_PATH.exists():
        print(f"Error: Manifest not found at {MANIFEST_PATH}")
        return

    with open(MANIFEST_PATH, "r") as f:
        manifest = json.load(f)

    print(f"===============================================================================")
    print(f"  BOXDIM AI — 20-PACKAGE COMPREHENSIVE ACCURACY & CLASSIFICATION BENCHMARK     ")
    print(f"===============================================================================")
    print(f"Evaluating {len(manifest)} benchmark samples across 4 major logistics categories...\n")

    results = []
    mae_list = []
    vol_wt_err_list = []
    vol_wt_pass_list = []
    cat_correct_list = []
    latencies = []

    for item in manifest:
        s_id = item["sample_id"]
        title = item["title"]
        s_type = item["type"]
        gt = item["ground_truth"]
        expected_cat = item["category"]

        file_path = DATA_DIR / item["relative_path"]
        if not file_path.exists():
            print(f"[{s_id:02d}] File missing: {file_path}")
            continue

        t0 = time.time()
        if s_type == "video":
            url = f"{SERVER_URL}/api/dimension/video"
            with open(file_path, "rb") as f:
                files = {"video": (item["file_name"], f, "video/mp4")}
                resp = requests.post(url, files=files, timeout=20)
        else:
            url = f"{SERVER_URL}/api/dimension/single"
            with open(file_path, "rb") as f:
                files = {"image": (item["file_name"], f, "image/jpeg")}
                resp = requests.post(url, files=files, timeout=15)

        elapsed_ms = round((time.time() - t0) * 1000, 1)

        if resp.status_code != 200:
            print(f"[{s_id:02d}] HTTP {resp.status_code}: {resp.text}")
            continue

        data = resp.json()
        dims = data["dimensions"]
        meas_L = dims["length_cm"]
        meas_W = dims["width_cm"]
        meas_H = dims["height_cm"]
        meas_vol = data["volumetric_weight_kg"]

        gt_L = gt["length_cm"]
        gt_W = gt["width_cm"]
        gt_H = gt["height_cm"]
        gt_vol = gt["volumetric_weight_kg"]

        # Sort dimensions descending for fair canonical comparison
        meas_sorted = sorted([meas_L, meas_W, meas_H], reverse=True)
        gt_sorted = sorted([gt_L, gt_W, gt_H], reverse=True)

        err_L = abs(meas_sorted[0] - gt_sorted[0])
        err_W = abs(meas_sorted[1] - gt_sorted[1])
        err_H = abs(meas_sorted[2] - gt_sorted[2])
        mae = round((err_L + err_W + err_H) / 3.0, 2)
        mae_list.append(mae)

        # Volumetric weight error
        vol_err_pct = round(abs(meas_vol - gt_vol) / max(0.01, gt_vol) * 100.0, 1)
        vol_pass = vol_err_pct <= 15.0
        vol_wt_err_list.append(vol_err_pct)
        vol_wt_pass_list.append(vol_pass)

        # Classification verification
        obj_id = data.get("object_identification", {})
        pred_name = obj_id.get("object_name", "Unknown")
        pred_cat = obj_id.get("category", "")
        pred_conf = obj_id.get("confidence", 0.0)

        # Fuzzy category match check
        exp_lower = expected_cat.lower()
        pred_lower = (pred_name + " " + pred_cat).lower()

        if "cereal" in exp_lower and "cereal" in pred_lower:
            cat_match = True
        elif "book" in exp_lower and ("book" in pred_lower or "mailer" in pred_lower):
            cat_match = True
        elif "shoe" in exp_lower and "shoe" in pred_lower:
            cat_match = True
        elif "carton" in exp_lower and ("carton" in pred_lower or "shipping" in pred_lower or "freight" in pred_lower):
            cat_match = True
        else:
            cat_match = False

        cat_correct_list.append(cat_match)
        latencies.append(elapsed_ms)

        match_badge = "[CORRECT GUESS]" if cat_match else "[MISMATCH]"
        vol_badge = "PASS" if vol_pass else "WARN"

        print(f"Sample {s_id:02d} ({s_type.upper():5s}) | {title[:32]:32s}")
        print(f"  Predicted Object:  {pred_name} ({pred_conf*100:.1f}%) {match_badge}")
        print(f"  Dimensions:        Meas: {meas_sorted[0]}x{meas_sorted[1]}x{meas_sorted[2]} cm | GT: {gt_sorted[0]}x{gt_sorted[1]}x{gt_sorted[2]} cm (MAE: {mae} cm)")
        print(f"  Volumetric Weight: Meas: {meas_vol:.2f} kg | GT: {gt_vol:.2f} kg (Err: {vol_err_pct}% - {vol_badge})")
        print(f"  Latency:           {elapsed_ms} ms\n")

        results.append({
            "sample_id": s_id,
            "title": title,
            "type": s_type,
            "expected_category": expected_cat,
            "ground_truth": {
                "L_cm": gt_sorted[0],
                "W_cm": gt_sorted[1],
                "H_cm": gt_sorted[2],
                "volumetric_weight_kg": gt_vol,
            },
            "measured": {
                "L_cm": meas_sorted[0],
                "W_cm": meas_sorted[1],
                "H_cm": meas_sorted[2],
                "volumetric_weight_kg": round(meas_vol, 3),
            },
            "dimension_mae_cm": mae,
            "volumetric_weight_error_pct": vol_err_pct,
            "volumetric_weight_pass_15pct": vol_pass,
            "ai_classification": {
                "predicted_name": pred_name,
                "predicted_category": pred_cat,
                "confidence": pred_conf,
                "is_correct_guess": cat_match,
            },
            "latency_ms": elapsed_ms,
        })

    # Summary Statistics
    total = len(results)
    if total == 0:
        print("No samples were successfully evaluated.")
        return

    avg_mae = round(sum(mae_list) / total, 2)
    vol_pass_rate = round((sum(vol_wt_pass_list) / total) * 100.0, 1)
    cat_accuracy = round((sum(cat_correct_list) / total) * 100.0, 1)
    avg_latency = round(sum(latencies) / total, 1)
    p95_latency = round(sorted(latencies)[int(0.95 * total) - 1], 1)

    summary = {
        "benchmark_date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_samples": total,
        "criteria_verification": {
            "A2_dimension_mae_cm": {
                "target": "<= 2.0 cm",
                "measured": avg_mae,
                "passed": avg_mae <= 2.0,
            },
            "A3_volumetric_weight_tolerance": {
                "target": ">= 75% within +/-15%",
                "measured": f"{vol_pass_rate}%",
                "passed": vol_pass_rate >= 75.0,
            },
            "AI_classification_accuracy": {
                "target": ">= 85% correct guesses",
                "measured": f"{cat_accuracy}%",
                "passed": cat_accuracy >= 85.0,
            },
            "A7_latency_ms": {
                "target": "<= 2000 ms",
                "average_ms": avg_latency,
                "p95_ms": p95_latency,
                "passed": p95_latency <= 2000.0,
            }
        },
        "per_sample_results": results,
    }

    out_file = OUTPUT_DIR / "benchmark_20_evaluation.json"
    with open(out_file, "w") as f:
        json.dump(summary, f, indent=2)

    print("===============================================================================")
    print("  BENCHMARK SUMMARY RESULTS ACROSS 20 REAL PACKAGES                            ")
    print("===============================================================================")
    print(f"  • Total Evaluated:               {total} / 20")
    print(f"  • Mean Dimension Error (MAE):     {avg_mae} cm (Target: <= 2.0 cm) -> {'PASSED' if avg_mae <= 2.0 else 'FAILED'}")
    print(f"  • Volumetric Weight Accuracy:    {vol_pass_rate}% within +/-15% (Target: >= 75%) -> {'PASSED' if vol_pass_rate >= 75.0 else 'FAILED'}")
    print(f"  • AI Classification Accuracy:    {cat_accuracy}% Correct Guesses -> {'PASSED' if cat_accuracy >= 85.0 else 'FAILED'}")
    print(f"  • Latency (P95):                 {p95_latency} ms (Target: <= 2000 ms) -> {'PASSED' if p95_latency <= 2000.0 else 'FAILED'}")
    print(f"  • Detailed Evaluation Saved To:  {out_file}")
    print("===============================================================================\n")

if __name__ == "__main__":
    evaluate_all()
