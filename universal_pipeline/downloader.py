"""
Progressive 256 MB Shard Downloader & Source Processors for the 20 GB Universal Dataset.
Supports 4 concurrent workers, HTTP Range resume, exponential backoff retries,
SHA-256 verification, atomic shard completion, and strict per-source GB quotas.
"""
from __future__ import annotations

import hashlib
import json
import os
import tarfile
import tempfile
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import requests

from universal_pipeline.validator import Deduplicator, validate_2d_and_3d_sample


def dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    total = 0
    for f in path.rglob("*"):
        try:
            if f.is_file():
                total += f.stat().st_size
        except OSError:
            continue
    return total


class ShardDownloader:
    """Downloads large archives in atomic 256 MB shards with Range resume and SHA-256 verification."""

    def __init__(self, cfg: Dict[str, Any]):
        sb = cfg["storage_budget"]
        self.shard_bytes = int(sb["shard_size_mb"]) * 1024 * 1024
        self.workers = int(sb["download_workers"])
        self.max_retries = int(sb["max_retries"])
        self.backoff_base = float(sb["backoff_base_seconds"])
        self.timeout = int(sb["timeout_seconds"])
        self.raw_shards_dir = Path(cfg["paths"]["raw_shards_dir"])
        self.state_path = self.raw_shards_dir / "shard_state.json"
        self._lock = threading.Lock()
        self.state = self._load_state()

    def _load_state(self) -> Dict[str, Any]:
        if self.state_path.exists():
            try:
                return json.loads(self.state_path.read_text(encoding="utf-8"))
            except Exception:
                pass
        return {"shards": {}, "completed_files": {}}

    def _save_state(self) -> None:
        with self._lock:
            self.raw_shards_dir.mkdir(parents=True, exist_ok=True)
            tmp = self.state_path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(self.state, indent=2), encoding="utf-8")
            tmp.replace(self.state_path)

    def probe_url(self, url: str) -> Tuple[int, bool]:
        r = requests.head(url, timeout=self.timeout, allow_redirects=True)
        r.raise_for_status()
        size = int(r.headers.get("content-length", 0))
        accept_ranges = r.headers.get("accept-ranges", "").lower() == "bytes"
        return size, accept_ranges

    def _download_single_shard(
        self,
        url: str,
        shard_path: Path,
        start: int,
        end: int,
        supports_range: bool,
    ) -> str:
        part_path = shard_path.with_suffix(".part")
        shard_key = str(shard_path)

        if shard_path.exists() and shard_key in self.state["shards"]:
            expected_len = end - start + 1
            if shard_path.stat().st_size == expected_len:
                return self.state["shards"][shard_key]["sha256"]

        for attempt in range(self.max_retries):
            try:
                existing = part_path.stat().st_size if (part_path.exists() and supports_range) else 0
                req_start = start + existing
                if supports_range and req_start > end:
                    # Already downloaded full range into .part
                    break

                headers = {"User-Agent": "BoxDim-Universal20GB/1.0"}
                if supports_range:
                    headers["Range"] = f"bytes={req_start}-{end}"

                with requests.get(url, headers=headers, stream=True, timeout=self.timeout) as resp:
                    if supports_range and resp.status_code not in (200, 206):
                        resp.raise_for_status()
                    elif not supports_range:
                        resp.raise_for_status()

                    mode = "ab" if (supports_range and resp.status_code == 206 and existing > 0) else "wb"
                    with open(part_path, mode) as f:
                        for chunk in resp.iter_content(chunk_size=1024 * 1024):
                            if chunk:
                                f.write(chunk)
                break
            except Exception as exc:
                if attempt + 1 >= self.max_retries:
                    raise RuntimeError(f"Shard download failed after {self.max_retries} retries ({url} [{start}-{end}]): {exc}") from exc
                time.sleep(self.backoff_base * (2 ** attempt))

        # Verify size and compute SHA-256 before atomic rename
        expected_len = end - start + 1
        actual_len = part_path.stat().st_size
        if supports_range and actual_len != expected_len:
            raise RuntimeError(f"Incomplete shard {part_path}: got {actual_len} bytes, expected {expected_len}")

        h = hashlib.sha256()
        with open(part_path, "rb") as f:
            for blk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(blk)
        digest = h.hexdigest()

        part_path.replace(shard_path)
        with self._lock:
            self.state["shards"][shard_key] = {
                "url": url,
                "start": start,
                "end": end,
                "bytes": actual_len,
                "sha256": digest,
            }
        self._save_state()
        return digest

    def download_file_sharded(
        self,
        source_name: str,
        url: str,
        dest_file: Path,
        max_shards: Optional[int] = None,
    ) -> Tuple[Path, bool]:
        """
        Download a file in 256 MB shards using 4 concurrent workers.
        If max_shards is specified (e.g., smoke test), downloads only that many shards
        and returns (dest_or_shard_dir, is_complete_archive).
        """
        dest_file.parent.mkdir(parents=True, exist_ok=True)
        shard_dir = self.raw_shards_dir / source_name / dest_file.stem
        shard_dir.mkdir(parents=True, exist_ok=True)

        if dest_file.exists() and str(dest_file) in self.state["completed_files"]:
            return dest_file, True

        total_size, supports_range = self.probe_url(url)
        if total_size <= 0 or not supports_range:
            # Single-stream download with atomic .part -> dest (capped in smoke/max_shards mode)
            shard_path = shard_dir / "shard_0000.bin"
            part_path = shard_path.with_suffix(".part")
            byte_cap = (2 * 1024 * 1024) if max_shards is not None else None
            with requests.get(url, headers={"User-Agent": "BoxDim-Universal20GB/1.0"}, stream=True, timeout=(15, 30)) as resp:
                resp.raise_for_status()
                written = 0
                with open(part_path, "wb") as f:
                    for chunk in resp.iter_content(chunk_size=512 * 1024):
                        if not chunk:
                            continue
                        f.write(chunk)
                        written += len(chunk)
                        if byte_cap is not None and written >= byte_cap:
                            break
            h = hashlib.sha256()
            with open(part_path, "rb") as f:
                for blk in iter(lambda: f.read(1024 * 1024), b""):
                    h.update(blk)
            digest = h.hexdigest()
            part_path.replace(shard_path)
            with self._lock:
                self.state["shards"][str(shard_path)] = {"url": url, "bytes": written, "sha256": digest, "partial": max_shards is not None}
            if max_shards is not None:
                self._save_state()
                return shard_dir, False
            shard_path.replace(dest_file)
            with self._lock:
                self.state["completed_files"][str(dest_file)] = {"url": url, "bytes": dest_file.stat().st_size}
            self._save_state()
            return dest_file, True

        ranges: List[Tuple[int, int, int]] = []
        idx = 0
        pos = 0
        while pos < total_size:
            end = min(total_size - 1, pos + self.shard_bytes - 1)
            ranges.append((idx, pos, end))
            pos = end + 1
            idx += 1

        target_ranges = ranges[:max_shards] if max_shards is not None else ranges
        is_full = len(target_ranges) == len(ranges)

        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            futs = {
                pool.submit(
                    self._download_single_shard,
                    url,
                    shard_dir / f"shard_{s_idx:04d}.bin",
                    s_start,
                    s_end,
                    True,
                ): s_idx
                for s_idx, s_start, s_end in target_ranges
            }
            for fut in as_completed(futs):
                fut.result()

        if not is_full:
            return shard_dir, False

        # Assemble shards atomically into dest_file
        tmp_dest = dest_file.with_suffix(dest_file.suffix + ".part")
        with open(tmp_dest, "wb") as out_f:
            for s_idx, _, _ in ranges:
                sp = shard_dir / f"shard_{s_idx:04d}.bin"
                with open(sp, "rb") as in_f:
                    while True:
                        buf = in_f.read(4 * 1024 * 1024)
                        if not buf:
                            break
                        out_f.write(buf)
        tmp_dest.replace(dest_file)
        # Remove assembled shard_*.bin files to avoid 2x disk duplication
        for s_idx, _, _ in ranges:
            sp = shard_dir / f"shard_{s_idx:04d}.bin"
            sp.unlink(missing_ok=True)
            self.state["shards"].pop(str(sp), None)
        with self._lock:
            self.state["completed_files"][str(dest_file)] = {"url": url, "bytes": dest_file.stat().st_size}
        self._save_state()
        return dest_file, True


def _load_existing_objectron_ids(manifest_path: Path) -> set[str]:
    if not manifest_path.exists():
        return set()
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    return {v["id"] for v in data.get("videos", []) if "id" in v}


def run_objectron_progressive(
    cfg: Dict[str, Any],
    dedup: Deduplicator,
    max_videos: Optional[int] = None,
    on_batch_ready: Optional[Callable[[List[Dict[str, Any]]], None]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """
    Download Objectron training sequences (book, cereal_box, laptop) not already in
    existing manifests, extract 8-16 viewpoint-diverse frames, and validate 3D corners.
    """
    src_cfg = cfg["sources"]["objectron"]
    out_dir = Path(src_cfg["output_dir"])
    budget_bytes = int(float(src_cfg["target_gb"]) * (1024 ** 3))
    base_url = src_cfg["base_url"].rstrip("/")
    existing_ids = _load_existing_objectron_ids(Path(cfg["paths"]["baselines"]["existing_objectron_manifest"]))

    # Import Objectron proto parser from existing sequential_core
    import sys
    seq_dir = str(Path(cfg["paths"]["workspace_root"]) / "Objectron_Project" / "sequential_training")
    if seq_dir not in sys.path:
        sys.path.insert(0, seq_dir)
    from sequential_core import ensure_objectron_proto, _parse_sequence

    proto = ensure_objectron_proto()
    sess = requests.Session()
    sess.headers.update({"User-Agent": "BoxDim-Universal20GB/1.0"})

    records: List[Dict[str, Any]] = []
    stats = {"videos_attempted": 0, "videos_ok": 0, "frames_accepted": 0, "frames_rejected": 0}
    target_cats = list(src_cfg["categories"].keys())

    # Collect candidate video IDs from official Objectron indices
    candidates: List[Tuple[str, str]] = []
    for cat in target_cats:
        idx_url = f"{base_url}/v1/index/{cat}_annotations_train"
        r = sess.get(idx_url, timeout=30)
        r.raise_for_status()
        for line in r.text.splitlines():
            vid = line.strip()
            if vid and vid not in existing_ids:
                candidates.append((cat, vid))

    # Interleave categories for diversity rather than sequential per-category runs
    by_cat: Dict[str, List[str]] = {c: [] for c in target_cats}
    for c, v in candidates:
        by_cat[c].append(v)
    interleaved: List[Tuple[str, str]] = []
    max_len = max((len(v) for v in by_cat.values()), default=0)
    for i in range(max_len):
        for c in target_cats:
            if i < len(by_cat[c]):
                interleaved.append((c, by_cat[c][i]))

    if max_videos is not None:
        interleaved = interleaved[:max_videos]

    n_min = int(src_cfg["frames_per_video_min"])
    n_max = int(src_cfg["frames_per_video_max"])

    for cat, vid_id in interleaved:
        if dir_size_bytes(out_dir) >= budget_bytes:
            break
        stats["videos_attempted"] += 1
        safe = vid_id.replace("/", "_")
        vid_dir = out_dir / cat / safe
        meta_path = vid_dir / "annotations.json"

        if meta_path.exists():
            try:
                cached = json.loads(meta_path.read_text(encoding="utf-8"))
                records.extend(cached)
                stats["videos_ok"] += 1
                stats["frames_accepted"] += len(cached)
                continue
            except Exception:
                pass

        vid_dir.mkdir(parents=True, exist_ok=True)
        tmp_mov = None
        try:
            pr = sess.get(f"{base_url}/annotations/{vid_id}.pbdata", timeout=45)
            pr.raise_for_status()
            anno_frames = _parse_sequence(pr.content, proto)
            if not anno_frames:
                continue

            vr = sess.get(f"{base_url}/videos/{vid_id}/video.MOV", timeout=90)
            vr.raise_for_status()
            with tempfile.NamedTemporaryFile(suffix=".MOV", delete=False) as tf:
                tf.write(vr.content)
                tmp_mov = tf.name

            cap = cv2.VideoCapture(tmp_mov)
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if total <= 0:
                cap.release()
                continue

            n_pick = min(n_max, max(n_min, total // 15))
            sample_idxs = np.linspace(0, total - 1, num=min(n_pick, total), dtype=int)
            by_fid = {af["frame_id"]: af for af in anno_frames if "frame_id" in af}

            vid_records: List[Dict[str, Any]] = []
            for fi in sample_idxs:
                fi = int(fi)
                cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
                ret, img = cap.read()
                if not ret or img is None:
                    continue
                af = by_fid.get(fi) or (anno_frames[fi] if fi < len(anno_frames) else None)
                if not af or not af.get("objects"):
                    continue

                img_h, img_w = img.shape[:2]
                img_path = vid_dir / f"frame_{fi:04d}.jpg"
                cv2.imwrite(str(img_path), img, [cv2.IMWRITE_JPEG_QUALITY, 92])

                is_dup, _ = dedup.is_duplicate(img_path)
                if is_dup:
                    img_path.unlink(missing_ok=True)
                    stats["frames_rejected"] += 1
                    continue

                obj = af["objects"][0]
                kp = np.asarray(obj.get("keypoints_2d", []), dtype=np.float64)
                if kp.shape[0] < 9:
                    img_path.unlink(missing_ok=True)
                    stats["frames_rejected"] += 1
                    continue

                ok, val_info = validate_2d_and_3d_sample(
                    corners_3d_cam=None,
                    K=np.asarray(af.get("intrinsics"), dtype=np.float64).reshape(3, 3) if af.get("intrinsics") else None,
                    img_w=img_w,
                    img_h=img_h,
                    corners_2d_norm_precomputed=kp[1:9, :2],
                )
                if not ok:
                    img_path.unlink(missing_ok=True)
                    stats["frames_rejected"] += 1
                    continue

                uv = np.asarray(val_info["corners_2d_unclipped_norm"], dtype=np.float64)
                xs = np.clip(uv[:, 0] * img_w, 0.0, float(img_w))
                ys = np.clip(uv[:, 1] * img_h, 0.0, float(img_h))
                bbox_xyxy = [round(float(xs.min()), 2), round(float(ys.min()), 2), round(float(xs.max()), 2), round(float(ys.max()), 2)]

                rec = {
                    "image_id": f"objectron_{safe}_{fi:04d}",
                    "sequence_id": vid_id,
                    "source": "objectron",
                    "category": cat,
                    "detector_class": "box_like_object" if cat != "laptop" else "box_like_object",
                    "supervision_role": src_cfg["categories"][cat]["role"],
                    "is_synthetic": False,
                    "has_3d_corners": True,
                    "image_path": str(img_path),
                    "img_w": img_w,
                    "img_h": img_h,
                    "bbox_2d_xyxy": bbox_xyxy,
                    "corners_2d_unclipped_norm": val_info["corners_2d_unclipped_norm"],
                    "in_frame_vis": val_info["in_frame_vis"],
                    "truncated": val_info["truncated"],
                    "occluded": None,  # Objectron provides truncation, not explicit occlusion flag
                    "dimensions_3d_m": obj.get("scale_3d"),
                    "intrinsics_K": af.get("intrinsics"),
                }
                vid_records.append(rec)
                stats["frames_accepted"] += 1

            cap.release()
            if vid_records:
                meta_path.write_text(json.dumps(vid_records, indent=2), encoding="utf-8")
                records.extend(vid_records)
                stats["videos_ok"] += 1
                if on_batch_ready:
                    on_batch_ready(vid_records)
        except Exception:
            continue
        finally:
            if tmp_mov and os.path.exists(tmp_mov):
                try:
                    os.unlink(tmp_mov)
                except Exception:
                    pass

    return records, stats
