"""
Concurrent Producer-Consumer Orchestrator for `--mode all`:
  - 5 parallel producer threads (BlenderProc synthetic, Objectron, Omni3D, Objects365, SKU-110K)
    running 256 MB sharded downloads, extraction, annotation validation, deduplication,
    and atomic versioned manifest publishing.
  - Resource-managed consumer thread training BOTH Model A (Universal YOLO11n) and
    Model B (MobileNetV3-Large Spatial DSNT) as soon as their respective gates pass,
    picking up new versioned manifests at safe epoch boundaries, with live dashboard.
"""
from __future__ import annotations

import json
import os
import shutil
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import torch

from universal_pipeline.config import check_environment
from universal_pipeline.downloader import ShardDownloader, dir_size_bytes, run_objectron_progressive
from universal_pipeline.sources_2d_and_omni3d import (
    process_objects365_sharded,
    process_omni3d_sharded,
    process_sku110k_sharded,
)
from universal_pipeline.synthetic import generate_synthetic_batch
from universal_pipeline.trainer import (
    check_training_gates,
    evaluate_baselines_and_universal,
    export_universal_models,
    train_universal_corner_model,
)
from universal_pipeline.validator import (
    Deduplicator,
    build_and_write_manifests_and_reports,
)


def _train_yolo11n_step(cfg: Dict[str, Any], samples: List[Dict[str, Any]], epochs: int = 1) -> Dict[str, Any]:
    """
    Fine-tune existing 2-class YOLO11n .pt checkpoint into Universal 2-class detector:
      0: box_like_object
      1: product_candidate
    """
    from ultralytics import YOLO

    yolo_dir = Path(cfg["paths"]["data_root"]) / "yolo_workspace"
    img_tr = yolo_dir / "images" / "train"
    lbl_tr = yolo_dir / "labels" / "train"
    img_va = yolo_dir / "images" / "val"
    lbl_va = yolo_dir / "labels" / "val"
    for d in (img_tr, lbl_tr, img_va, lbl_va):
        d.mkdir(parents=True, exist_ok=True)

    by_img: Dict[str, List[Dict[str, Any]]] = {}
    for s in samples:
        by_img.setdefault(s["image_path"], []).append(s)

    img_keys = list(by_img.keys())
    n_val = max(1, int(0.1 * len(img_keys)))
    for idx, ipath_str in enumerate(img_keys):
        ipath = Path(ipath_str)
        if not ipath.exists():
            continue
        is_val = idx < n_val
        dst_img = (img_va if is_val else img_tr) / f"{idx:06d}_{ipath.name}"
        dst_lbl = (lbl_va if is_val else lbl_tr) / f"{idx:06d}_{ipath.stem}.txt"
        if not dst_img.exists():
            shutil.copy2(ipath, dst_img)

        lines: List[str] = []
        for s in by_img[ipath_str]:
            dcls = s.get("detector_class", "box_like_object")
            if dcls == "hard_negative":
                continue
            cls_id = 0 if dcls == "box_like_object" else 1
            iw, ih = max(1, int(s["img_w"])), max(1, int(s["img_h"]))
            x1, y1, x2, y2 = [float(v) for v in s["bbox_2d_xyxy"]]
            xc = max(0.0, min(1.0, ((x1 + x2) * 0.5) / iw))
            yc = max(0.0, min(1.0, ((y1 + y2) * 0.5) / ih))
            bw = max(0.005, min(1.0, (x2 - x1) / iw))
            bh = max(0.005, min(1.0, (y2 - y1) / ih))
            lines.append(f"{cls_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
        dst_lbl.write_text("\n".join(lines), encoding="utf-8")

    yaml_path = yolo_dir / "data.yaml"
    yaml_path.write_text(
        f"path: {yolo_dir.as_posix()}\ntrain: images/train\nval: images/val\n"
        f"names:\n  0: box_like_object\n  1: product_candidate\n",
        encoding="utf-8",
    )

    ckpt_dir = Path(cfg["paths"]["checkpoints_dir"]) / "yolo11n_universal"
    last_pt = ckpt_dir / "weights" / "last.pt"
    init_pt = str(last_pt) if last_pt.exists() else cfg["paths"]["baselines"]["yolo11n_2class_pt"]

    model = YOLO(init_pt)
    init_vec = torch.cat([p.detach().flatten().cpu() for p in model.model.parameters()])
    res = model.train(
        data=str(yaml_path),
        epochs=epochs,
        imgsz=int(cfg["training"]["img_size_detector"]),
        batch=min(16, max(4, len(img_keys) // 4)),
        device="cpu",
        workers=0,
        project=str(Path(cfg["paths"]["checkpoints_dir"])),
        name="yolo11n_universal",
        exist_ok=True,
        verbose=False,
        plots=False,
    )
    post_model = YOLO(str(last_pt)) if last_pt.exists() else model
    post_vec = torch.cat([p.detach().flatten().cpu() for p in post_model.model.parameters()])
    delta_l2 = round(float(torch.norm(post_vec - init_vec).item()), 6)
    metrics = getattr(res, "results_dict", {}) if res is not None else {}
    return {
        "status": "OK",
        "init_weights": init_pt,
        "images_used": len(img_keys),
        "weight_delta_l2": delta_l2,
        "mAP50": round(float(metrics.get("metrics/mAP50(B)", 0.0)), 4),
        "mAP50_95": round(float(metrics.get("metrics/mAP50-95(B)", 0.0)), 4),
    }


class Concurrent20GBOrchestrator:
    """Coordinates 5 parallel dataset producers + progressive dual-model training."""

    def __init__(self, cfg: Dict[str, Any], smoke_test: bool = False, download_only: bool = False):
        self.cfg = cfg
        self.smoke_test = smoke_test
        self.download_only = download_only
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.download_done_event = threading.Event()

        self.records: List[Dict[str, Any]] = []
        self.seen_ids: set[str] = set()
        self.quality_stats: Dict[str, Any] = {}
        self.manifest_version = 0
        self.active_train_manifest_version = 0
        self.trained_sample_count = 0
        self.detector_status = "WAITING_FOR_GATE"
        self.geometry_status = "WAITING_FOR_GATE"
        self.detector_metrics: Dict[str, Any] = {}
        self.geometry_metrics: Dict[str, Any] = {}
        self.current_epoch = 0
        self.start_time = time.time()
        self.active_workers = 0

        # Cap PyTorch CPU threads to half of Ryzen 12 threads so downloaders never starve
        cpu_threads = max(2, (os.cpu_count() or 8) // 2)
        torch.set_num_threads(cpu_threads)

        self.downloader = ShardDownloader(cfg)
        self.dedup = Deduplicator(hamming_thresh=int(cfg["validation"]["dedup_hamming_threshold"]))
        self._bootstrap_existing_records()

    def _bootstrap_existing_records(self) -> None:
        """Reload any previously verified records on disk so nothing is lost or restarted."""
        loaded: List[Dict[str, Any]] = []
        # 1. Existing manifests
        manifests_dir = Path(self.cfg["paths"]["manifests_dir"])
        for name in ("universal_train_manifest.json", "universal_val_manifest.json", "universal_test_manifest.json"):
            p = manifests_dir / name
            if p.exists():
                try:
                    loaded.extend(json.loads(p.read_text(encoding="utf-8")).get("samples", []))
                except Exception:
                    pass
        # 2. Cached Objectron annotations
        obj_dir = Path(self.cfg["sources"]["objectron"]["output_dir"])
        for ap in obj_dir.glob("*/*/annotations.json"):
            try:
                loaded.extend(json.loads(ap.read_text(encoding="utf-8")))
            except Exception:
                pass
        # 3. Cached synthetic scene JSONs
        synth_dir = Path(self.cfg["sources"]["blenderproc_synthetic"]["output_dir"])
        for sp in synth_dir.glob("chunk_*/scene_*.json"):
            try:
                loaded.extend(json.loads(sp.read_text(encoding="utf-8")))
            except Exception:
                pass

        if loaded:
            self._publish_versioned_manifest(loaded)

    def _publish_versioned_manifest(self, new_recs: List[Dict[str, Any]]) -> None:
        if not new_recs:
            return
        with self.lock:
            added = 0
            for r in new_recs:
                iid = r.get("image_id")
                if iid and iid not in self.seen_ids and Path(r.get("image_path", "")).exists():
                    self.seen_ids.add(iid)
                    self.records.append(r)
                    added += 1
            if added == 0:
                return
            self.manifest_version += 1
            ver = self.manifest_version
            snapshot = list(self.records)
            q_snap = dict(self.quality_stats)

        dedup_stats = {
            "exact_duplicates_removed": self.dedup.exact_dups,
            "near_duplicates_removed": self.dedup.near_dups,
        }
        build_and_write_manifests_and_reports(self.cfg, snapshot, q_snap, dedup_stats)
        ver_path = Path(self.cfg["paths"]["manifests_dir"]) / f"manifest_v{ver:04d}.json"
        tmp = ver_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps({"version": ver, "count": len(snapshot), "samples": snapshot}), encoding="utf-8")
        tmp.replace(ver_path)

    def _run_blenderproc_worker(self) -> None:
        total_synth = 24 if self.smoke_test else int(self.cfg["sources"]["blenderproc_synthetic"]["target_scenes"])
        chunk_sz = 12 if self.smoke_test else 100
        for start_i in range(0, total_synth, chunk_sz):
            if self.stop_event.is_set():
                return
            n_this = min(chunk_sz, total_synth - start_i)
            recs, st = generate_synthetic_batch(self.cfg, num_scenes=n_this, start_idx=start_i)
            with self.lock:
                prev = self.quality_stats.get("blenderproc_synthetic", {"generated_scenes": 0, "accepted_objects": 0})
                prev["generated_scenes"] = prev.get("generated_scenes", 0) + st["generated_scenes"]
                prev["accepted_objects"] = prev.get("accepted_objects", 0) + st["accepted_objects"]
                self.quality_stats["blenderproc_synthetic"] = prev
            self._publish_versioned_manifest(recs)

    def _run_objectron_worker(self) -> None:
        n_vids = 1 if self.smoke_test else None
        try:
            _, obj_st = run_objectron_progressive(
                self.cfg,
                self.dedup,
                max_videos=n_vids,
                on_batch_ready=self._publish_versioned_manifest,
            )
            with self.lock:
                self.quality_stats["objectron"] = obj_st
        except Exception as exc:
            with self.lock:
                self.quality_stats["objectron"] = {"error": str(exc)}

    def _run_sharded_source_worker(self, name: str, fn: Any) -> None:
        sh_cap = 1 if self.smoke_test else None
        try:
            recs, st = fn(self.cfg, self.downloader, self.dedup, max_shards=sh_cap)
            with self.lock:
                self.quality_stats[name] = st
            self._publish_versioned_manifest(recs)
        except Exception as exc:
            with self.lock:
                self.quality_stats[name] = {"error": str(exc)}

    def _producer_supervisor(self) -> None:
        workers = [
            threading.Thread(target=self._run_blenderproc_worker, name="Prod-BlenderProc", daemon=True),
            threading.Thread(target=self._run_objectron_worker, name="Prod-Objectron", daemon=True),
            threading.Thread(target=self._run_sharded_source_worker, args=("omni3d", process_omni3d_sharded), name="Prod-Omni3D", daemon=True),
            threading.Thread(target=self._run_sharded_source_worker, args=("objects365", process_objects365_sharded), name="Prod-Objects365", daemon=True),
            threading.Thread(target=self._run_sharded_source_worker, args=("sku110k", process_sku110k_sharded), name="Prod-SKU110K", daemon=True),
        ]
        for w in workers:
            w.start()
        while any(w.is_alive() for w in workers):
            with self.lock:
                self.active_workers = sum(1 for w in workers if w.is_alive())
            time.sleep(1.0)
        with self.lock:
            self.active_workers = 0
        self.download_done_event.set()

    def _print_dashboard(self) -> None:
        env = check_environment(self.cfg)
        raw_bytes = dir_size_bytes(Path(self.cfg["paths"]["raw_shards_dir"]))
        ext_bytes = sum(dir_size_bytes(Path(sc["output_dir"])) for sc in self.cfg["sources"].values())
        dl_gb = (raw_bytes + ext_bytes) / (1024 ** 3)
        ext_gb = ext_bytes / (1024 ** 3)
        pct = min(100.0, (dl_gb / 20.0) * 100.0)
        elapsed_s = max(1.0, time.time() - self.start_time)
        rate_mb_s = ((raw_bytes + ext_bytes) / (1024 ** 2)) / elapsed_s
        eta_str = f"{((20.0 * 1024 - (dl_gb * 1024)) / max(rate_mb_s, 0.05)) / 60.0:.1f} min" if rate_mb_s > 0.05 else "calculating..."

        hw = env.budget_status.get("hardware", {})
        with self.lock:
            n_recs = len(self.records)
            ver = self.manifest_version
            det_st = self.detector_status
            geo_st = self.geometry_status
            trained_n = self.trained_sample_count
            ep = self.current_epoch
            aw = self.active_workers

        print(
            f"[DASHBOARD | {datetime.now(timezone.utc).strftime('%H:%M:%S')}] "
            f"Target=20.0GB | Downloaded={dl_gb:.3f}GB ({pct:.1f}%) | Extracted={ext_gb:.3f}GB | Workers={aw} | "
            f"VerifiedSamples={n_recs} | TrainedSamples={trained_n} | Manifest=v{ver:04d} | "
            f"Epoch={ep} | Detector={det_st} | Geometry={geo_st} | "
            f"RAM_avail={hw.get('ram_avail_gb', '?')}GB | DiskFree={env.free_disk_gb}GB | ETA={eta_str}",
            flush=True,
        )

    def run(self) -> Dict[str, Any]:
        sup = threading.Thread(target=self._producer_supervisor, name="ProducerSupervisor", daemon=True)
        sup.start()

        patience = int(self.cfg["training"]["early_stopping_patience"])
        no_improve_epochs = 0
        best_geo_err = 1e9

        while True:
            self._print_dashboard()
            if self.download_only:
                if self.download_done_event.is_set():
                    break
                time.sleep(5.0)
                continue

            with self.lock:
                snapshot = list(self.records)
                ver = self.manifest_version

            gates = check_training_gates(self.cfg, snapshot)
            can_train_det = gates["detector_ready"] or (self.smoke_test and len(snapshot) >= 12)
            can_train_geo = gates["corner_model_ready"] or (self.smoke_test and len(snapshot) >= 12)

            if can_train_det or can_train_geo:
                env = check_environment(self.cfg)
                if env.free_disk_gb < float(self.cfg["compute_budget"]["safety_limits"]["min_free_disk_gb"]):
                    print("[SAFETY] Low disk space — pausing training.", flush=True)
                    break

                self.active_train_manifest_version = ver
                train_split = snapshot[: max(1, int(0.85 * len(snapshot)))]
                val_split = snapshot[max(1, int(0.85 * len(snapshot))):] or snapshot[:2]

                if can_train_det:
                    self.detector_status = "TRAINING"
                    self.detector_metrics = _train_yolo11n_step(self.cfg, train_split, epochs=1)
                    self.detector_status = (
                        f"OK(mAP50={self.detector_metrics.get('mAP50', 0.0)},"
                        f"dW={self.detector_metrics.get('weight_delta_l2', 0.0)})"
                    )

                if can_train_geo:
                    self.geometry_status = "TRAINING"
                    res = train_universal_corner_model(
                        self.cfg,
                        train_samples=train_split,
                        val_samples=val_split,
                        epochs=1,
                        resume=(self.current_epoch > 0 or Path(self.cfg["paths"]["checkpoints_dir"], "latest_universal_ckpt.pt").exists()),
                    )
                    self.geometry_metrics = res
                    cur_err = float(res.get("best_val_corner_err", 1e9))
                    dw = res.get("weight_delta_l2", 0.0)
                    self.geometry_status = f"OK(err={cur_err:.4f},dW={dw})"
                    if cur_err < best_geo_err - 1e-4:
                        best_geo_err = cur_err
                        no_improve_epochs = 0
                    else:
                        no_improve_epochs += 1

                self.current_epoch += 1
                self.trained_sample_count = len(train_split)
                self._print_dashboard()

                if self.download_done_event.is_set():
                    if self.smoke_test and self.current_epoch >= 2:
                        break
                    if not self.smoke_test and no_improve_epochs >= patience:
                        break
            else:
                if self.download_done_event.is_set():
                    break
                time.sleep(3.0)

        sup.join(timeout=10.0)
        with self.lock:
            final_recs = list(self.records)
            q_snap = dict(self.quality_stats)
        dedup_stats = {
            "exact_duplicates_removed": self.dedup.exact_dups,
            "near_duplicates_removed": self.dedup.near_dups,
        }
        div_rep = build_and_write_manifests_and_reports(self.cfg, final_recs, q_snap, dedup_stats)
        if self.download_only:
            return {"status": "DOWNLOAD_COMPLETED", "manifest_version": self.manifest_version, "diversity": div_rep}

        exp = export_universal_models(self.cfg)
        val_recs = [r for r in final_recs[int(0.85 * len(final_recs)):] if r.get("has_3d_corners", False)]
        eval_rep = evaluate_baselines_and_universal(self.cfg, val_recs)
        (Path(self.cfg["paths"]["reports_dir"]) / "final_mode_all_report.json").write_text(
            json.dumps({
                "manifest_version": self.manifest_version,
                "total_verified_samples": len(final_recs),
                "detector_metrics": self.detector_metrics,
                "geometry_metrics": self.geometry_metrics,
                "exported_models": exp,
                "evaluation": eval_rep,
            }, indent=2),
            encoding="utf-8",
        )
        return {"status": "COMPLETED", "epochs": self.current_epoch, "manifest_version": self.manifest_version, "exports": exp}
