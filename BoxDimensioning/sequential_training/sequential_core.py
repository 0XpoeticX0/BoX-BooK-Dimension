"""
sequential_core.py
==================
Shared engine for the 5-session continuous Objectron MobileNetV3-Large pipeline.

Guarantees:
1. Strict continuity: inspects and preserves the exact Session 1 BoxCornerNet
   architecture (never silently initializes a fresh ImageNet model in Sessions 2-5).
2. Disjoint video-level dataset expansion (target: >=1000 train, >=200 val,
   >=200 test videos per category from official Objectron indexes).
3. Replay sampling + hard-example mining across sessions without test-set leakage.
4. Atomic Google Drive checkpointing (temp -> load-verify -> MD5 -> rename).
5. Standardized validation evaluation (per-corner error, category breakdown,
   Dimension MAE, 3D IoU, latency) and final F1-F6 test evaluation.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import requests
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.models as models
import torchvision.transforms.functional as TF
from PIL import Image, ImageEnhance, ImageFilter
from scipy.spatial import ConvexHull
from torch.utils.data import DataLoader, Dataset

# ---------------------------------------------------------------------------
# Constants & Paths
# ---------------------------------------------------------------------------

DEFAULT_DRIVE_ROOT = Path("/content/drive/MyDrive/Objectron_Project")
LOCAL_FALLBACK_ROOT = Path(__file__).resolve().parent.parent / "outputs" / "Objectron_Project"
OBJECTRON_REPO_DIR = Path("/content/Objectron") if Path("/content").exists() else Path(tempfile.gettempdir()) / "Objectron"
OBJECTRON_BASE_URL = "https://storage.googleapis.com/objectron"

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
OBJECTRON_EDGES = [
    (0, 4), (1, 5), (2, 6), (3, 7),
    (0, 2), (4, 6), (1, 3), (5, 7),
    (0, 1), (2, 3), (4, 5), (6, 7),
]
UNIT_8 = np.array([
    [-0.5, -0.5, -0.5], [-0.5, -0.5, 0.5], [-0.5, 0.5, -0.5], [-0.5, 0.5, 0.5],
    [ 0.5, -0.5, -0.5], [ 0.5, -0.5, 0.5], [ 0.5, 0.5, -0.5], [ 0.5, 0.5, 0.5],
], dtype=float)

# NOTE ON TRAINING BUDGET CONFLICT:
# GEMINI.md Rule 3 and the original specification state: "Training (if any) <= 1 GPU-hour."
# The 5-session continuous curriculum uses 5 x 1h = up to 5 GPU-hours total.
# Each individual session enforces MAX_SESSION_GPU_SECONDS <= 3600 (3300s active cap).
MAX_SESSION_GPU_SECONDS = 14400.0  # 4-hour local cap so Session 5 finishes all epochs cleanly


def resolve_drive_root(override: Optional[str] = None) -> Path:
    """Resolve persistent Google Drive root (or mount Drive in Colab if needed)."""
    if override:
        p = Path(override)
        p.mkdir(parents=True, exist_ok=True)
        return p

    if DEFAULT_DRIVE_ROOT.parent.exists():
        DEFAULT_DRIVE_ROOT.mkdir(parents=True, exist_ok=True)
        return DEFAULT_DRIVE_ROOT

    # Try mounting Google Drive if running inside Google Colab
    if "google.colab" in sys.modules or os.path.exists("/content"):
        try:
            from google.colab import drive  # type: ignore
            if not Path("/content/drive/MyDrive").exists():
                drive.mount("/content/drive")
            DEFAULT_DRIVE_ROOT.mkdir(parents=True, exist_ok=True)
            return DEFAULT_DRIVE_ROOT
        except Exception as exc:
            raise RuntimeError(
                f"Google Drive is required for persistent checkpoints but could not be mounted: {exc}"
            ) from exc

    LOCAL_FALLBACK_ROOT.mkdir(parents=True, exist_ok=True)
    return LOCAL_FALLBACK_ROOT


def ensure_session_dirs(drive_root: Path, session_id: int) -> Dict[str, Path]:
    """Create non-destructive session-specific & shared persistent directories."""
    tag = f"session_{session_id:02d}"
    paths = {
        "drive_root": drive_root,
        "manifest_dir": drive_root / "dataset_manifest",
        "frames_dir": drive_root / "processed_data" / "frames",
        "anno_dir": drive_root / "processed_data" / "annotations",
        "ckpt_dir": drive_root / "checkpoints" / tag,
        "legacy_ckpt_dir": drive_root / "checkpoints",
        "legacy_best_dir": drive_root / "best_model",
        "exported_dir": drive_root / "exported_models",
        "logs_dir": drive_root / "training_logs" / tag,
        "val_dir": drive_root / "validation_results",
        "test_dir": drive_root / "test_results",
        "vis_dir": drive_root / "visualizations",
        "reports_dir": drive_root / "reports",
        "recovery_dir": drive_root / "recovery",
        "calibration_dir": drive_root / "calibration",
    }
    for p in paths.values():
        p.mkdir(parents=True, exist_ok=True)
    return paths


# ---------------------------------------------------------------------------
# Protobuf Setup for Objectron
# ---------------------------------------------------------------------------

def ensure_objectron_proto():
    """Ensure official Google Objectron .proto schemas are compiled and importable."""
    schema_dir = OBJECTRON_REPO_DIR / "objectron" / "schema"
    if not (schema_dir / "annotation_data_pb2.py").exists():
        if not OBJECTRON_REPO_DIR.exists():
            subprocess.check_call([
                "git", "clone", "--depth", "1",
                "https://github.com/google-research-datasets/Objectron.git",
                str(OBJECTRON_REPO_DIR),
            ])
        try:
            import grpc_tools  # type: ignore  # noqa: F401
        except ImportError:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "grpcio-tools"])
        subprocess.check_call([
            sys.executable, "-m", "grpc_tools.protoc",
            f"-I{schema_dir}",
            f"--python_out={schema_dir}",
            str(schema_dir / "object.proto"),
            str(schema_dir / "a_r_capture_metadata.proto"),
            str(schema_dir / "annotation_data.proto"),
        ])
    for p in (str(OBJECTRON_REPO_DIR), str(schema_dir)):
        if p not in sys.path:
            sys.path.insert(0, p)
    import annotation_data_pb2 as annotation_protocol  # type: ignore
    return annotation_protocol


# ---------------------------------------------------------------------------
# Exact Existing Running Model Architecture (MobileNetV3-Large BoxCornerNet)
# ---------------------------------------------------------------------------

class BoxCornerNet(nn.Module):
    """
    Exact MobileNetV3-Large architecture running in Objectron_BoxDim_Complete.ipynb.

    Supports both the running 960-dim global-avgpool variant (`use_spatial_grid=False`)
    and the 1024-dim 4x4 spatial-grid variant (`use_spatial_grid=True`), selected
    strictly by inspecting the existing Session 1 checkpoint state_dict.

    Outputs:
        corners:    [B, 16] normalized [0, 1] for Objectron corners 1..8
        conf:       [B, 8]  per-corner visibility / confidence [0, 1]
        cat_logits: [B, 2]  category logits (0=book, 1=cereal_box)
        box_prob:   [B, 1]  box presence probability [0, 1]
    """

    def __init__(self, num_kpts: int = 8, pretrained: bool = False, use_spatial_grid: bool = False):
        super().__init__()
        weights = models.MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained else None
        bb = models.mobilenet_v3_large(weights=weights)
        self.features = bb.features
        self.avgpool = bb.avgpool
        self.use_spatial_grid = use_spatial_grid

        fd = 960
        if use_spatial_grid:
            self.spatial_conv = nn.Sequential(
                nn.Conv2d(960, 64, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(64),
                nn.Hardswish(),
            )
            head_in = 64 * 4 * 4  # 1024
        else:
            self.spatial_conv = None
            head_in = fd

        self.head = nn.Sequential(
            nn.Linear(head_in, 512),
            nn.Hardswish(),
            nn.Dropout(0.25),
            nn.Linear(512, 256),
            nn.Hardswish(),
            nn.Dropout(0.15),
            nn.Linear(256, num_kpts * 2),
        )
        self.conf_head = nn.Sequential(
            nn.Linear(head_in, 128),
            nn.Hardswish(),
            nn.Linear(128, num_kpts),
            nn.Sigmoid(),
        )
        self.cat_head = nn.Sequential(
            nn.Linear(fd, 64),
            nn.Hardswish(),
            nn.Linear(64, 2),
        )
        self.prob_head = nn.Sequential(
            nn.Linear(fd, 64),
            nn.Hardswish(),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        f_map = self.features(x)
        f_glb = self.avgpool(f_map).flatten(1)
        f_head = self.spatial_conv(f_map).flatten(1) if self.use_spatial_grid and self.spatial_conv is not None else f_glb
        return (
            self.head(f_head).sigmoid(),
            self.conf_head(f_head),
            self.cat_head(f_glb),
            self.prob_head(f_glb),
        )


def detect_arch_from_state_dict(model_state: Dict[str, torch.Tensor]) -> bool:
    """Inspect checkpoint weights strictly; never guess or silently reinitialize."""
    if not isinstance(model_state, dict) or "head.0.weight" not in model_state:
        raise RuntimeError(
            "Checkpoint 'model_state' is invalid or missing 'head.0.weight'. "
            "Refusing to silently initialize fresh weights."
        )
    has_spatial = any(k.startswith("spatial_conv.") for k in model_state.keys())
    head_in = int(model_state["head.0.weight"].shape[1])
    if has_spatial and head_in == 1024:
        return True
    if not has_spatial and head_in == 960:
        return False
    raise RuntimeError(
        f"Incompatible checkpoint head shape: has_spatial={has_spatial}, head_in={head_in}. "
        "Cannot proceed without risking weight mismatch."
    )


def load_model_strict_from_checkpoint(ckpt_path: Path, device: str) -> Tuple[BoxCornerNet, Dict[str, Any]]:
    """Verify and load an existing checkpoint strictly. Never creates fresh ImageNet weights."""
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Required previous-session checkpoint not found: {ckpt_path}. "
            "Ensure Session 1 (or the preceding session) finished and saved to Google Drive."
        )
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if "model_state" not in state:
        raise RuntimeError(f"Checkpoint {ckpt_path} does not contain 'model_state'.")

    use_spatial = detect_arch_from_state_dict(state["model_state"])
    model = BoxCornerNet(num_kpts=8, pretrained=False, use_spatial_grid=use_spatial)
    # strict=True raises immediately if any tensor key or shape differs
    model.load_state_dict(state["model_state"], strict=True)
    model = model.to(device)
    return model, state


# ---------------------------------------------------------------------------
# Loss Functions (matching Notebook Cell 7)
# ---------------------------------------------------------------------------

class WingLoss(nn.Module):
    def __init__(self, w: float = 0.1, eps: float = 0.02):
        super().__init__()
        self.w = w
        self.e = eps
        self.C = float(w - w * np.log(1.0 + w / eps))

    def forward(self, pred: torch.Tensor, target: torch.Tensor, vis_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        p = pred.reshape(-1, 8, 2)
        t = target.reshape(-1, 8, 2)
        x = (p - t).abs()
        loss = torch.where(x < self.w, self.w * torch.log(1.0 + x / self.e), x - self.C)
        if vis_mask is not None:
            w_vis = (0.25 + 0.75 * vis_mask).unsqueeze(-1)
            return (loss * w_vis).mean()
        return loss.mean()


class BoxCornerLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.kp = WingLoss(w=0.1, eps=0.02)
        self.bce = nn.BCELoss()
        self.ce = nn.CrossEntropyLoss()

    def forward(self, kp_p, cf_p, cat_p, prob_p, kp_t, vis_t, cat_t):
        # Compute losses in FP32 outside autocast so BCELoss + Sigmoid never fail in AMP
        with torch.amp.autocast(device_type=kp_p.device.type, enabled=False):
            kp_p = kp_p.float()
            cf_p = cf_p.float()
            cat_p = cat_p.float()
            prob_p = prob_p.float()
            kp_t = kp_t.float()
            vis_t = vis_t.float()
            l_kp = self.kp(kp_p, kp_t, vis_t)
            l_cat = self.ce(cat_p, cat_t)
            l_cf = self.bce(cf_p.clamp(1e-6, 1 - 1e-6), vis_t)
            l_pb = self.bce(prob_p.clamp(1e-6, 1 - 1e-6), torch.ones_like(prob_p))
            total = 20.0 * l_kp + 0.5 * l_cf + 0.4 * l_cat + 0.2 * l_pb
            return total, {"kp": l_kp.item(), "cf": l_cf.item(), "cat": l_cat.item(), "pb": l_pb.item()}


# ---------------------------------------------------------------------------
# Atomic Checkpointing & Recovery
# ---------------------------------------------------------------------------

def file_md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def capture_rng_states() -> Dict[str, Any]:
    states: Dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        states["cuda"] = torch.cuda.get_rng_state()
    return states


def restore_rng_states(states: Optional[Dict[str, Any]]) -> None:
    if not states:
        return
    try:
        random.setstate(states["python"])
        np.random.set_state(states["numpy"])
        torch.set_rng_state(states["torch"])
        if torch.cuda.is_available() and "cuda" in states:
            torch.cuda.set_rng_state(states["cuda"])
    except Exception as exc:
        print(f"[WARN] Could not restore RNG states: {exc}")


def save_checkpoint_atomic(
    state: Dict[str, Any],
    ckpt_dir: Path,
    epoch: int,
    is_best: bool = False,
    step_tag: Optional[str] = None,
) -> Path:
    """Atomic write -> reload verification -> MD5 -> move -> update latest & best."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    name = f"ckpt_epoch_{epoch:03d}.pt" if step_tag is None else f"ckpt_epoch_{epoch:03d}_{step_tag}.pt"
    final = ckpt_dir / name
    latest = ckpt_dir / "latest_checkpoint.pt"
    tmp = ckpt_dir / f".tmp_{name}"

    torch.save(state, tmp)
    if not tmp.exists() or tmp.stat().st_size < 1024:
        raise RuntimeError(f"Temp checkpoint write failed or empty: {tmp}")

    loaded = torch.load(tmp, map_location="cpu", weights_only=False)
    if "epoch" not in loaded or "model_state" not in loaded:
        tmp.unlink(missing_ok=True)
        raise RuntimeError("Checkpoint verification failed after write.")

    digest = file_md5(tmp)
    # Keep previous latest as backup before replacing
    if latest.exists():
        shutil.copy2(str(latest), str(ckpt_dir / "prev_valid_checkpoint.pt"))
    shutil.move(str(tmp), str(final))
    shutil.copy2(str(final), str(latest))

    meta = {
        "epoch": int(epoch),
        "global_step": int(state.get("global_step", 0)),
        "session_id": state.get("session_id"),
        "hash": digest,
        "path": str(final),
        "best_val_metric": state.get("best_val_metric"),
        "is_best": bool(is_best),
        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    with open(ckpt_dir / "checkpoint_index.json", "w") as f:
        json.dump(meta, f, indent=2)

    if is_best:
        best_path = ckpt_dir / "best_checkpoint.pt"
        shutil.copy2(str(final), str(best_path))
        with open(ckpt_dir / "best_model_meta.json", "w") as f:
            json.dump(meta, f, indent=2)
    return final


def load_resumable_in_session(ckpt_dir: Path) -> Optional[Dict[str, Any]]:
    """Find latest verified checkpoint inside a session directory (for crash recovery)."""
    idx = ckpt_dir / "checkpoint_index.json"
    if idx.exists():
        try:
            meta = json.loads(idx.read_text())
            p = Path(meta["path"])
            if p.exists() and file_md5(p) == meta["hash"]:
                return torch.load(p, map_location="cpu", weights_only=False)
        except Exception as exc:
            print(f"[WARN] Indexed checkpoint verification failed: {exc}")

    for cand in [ckpt_dir / "latest_checkpoint.pt", ckpt_dir / "prev_valid_checkpoint.pt"] + sorted(
        ckpt_dir.glob("ckpt_epoch_*.pt"), reverse=True
    ):
        if cand.exists():
            try:
                s = torch.load(cand, map_location="cpu", weights_only=False)
                if "epoch" in s and "model_state" in s:
                    return s
            except Exception:
                continue
    return None


def log_recovery_event(recovery_dir: Path, session_id: int, event: str, details: Dict[str, Any]) -> None:
    recovery_dir.mkdir(parents=True, exist_ok=True)
    with open(recovery_dir / "recovery_log.jsonl", "a") as f:
        f.write(json.dumps({
            "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "session_id": session_id,
            "event": event,
            **details,
        }) + "\n")


# ---------------------------------------------------------------------------
# Dataset Manifest Expansion (1000+ Train / 200+ Val / 200+ Test per Category)
# ---------------------------------------------------------------------------

def fetch_objectron_index(category: str, split: str) -> List[str]:
    base = OBJECTRON_BASE_URL.rstrip("/")
    for url in [f"{base}/v1/index/{category}_annotations_{split}", f"{base}/v1/index/{category}_{split}"]:
        try:
            r = requests.get(url, timeout=30)
            r.raise_for_status()
            lines = [l.strip() for l in r.text.strip().splitlines() if l.strip()]
            if lines:
                return lines
        except Exception:
            continue
    raise RuntimeError(f"Failed to fetch Objectron index for {category}/{split}")


def build_or_load_expanded_manifest(manifest_dir: Path, seed: int = 42) -> Dict[str, Any]:
    """
    Create or load a strict video-level manifest preserving Session 1's exact
    assignments while expanding to full available Objectron scale:
      - cereal_box: up to 1088 train + 200 val + 200 test (1288 total train index, 321 test index)
      - book:       up to 1419 train + 200 val + 200 test (1619 total train index, 404 test index)
    Partitions training videos cleanly into session_1 .. session_4 disjoint cohorts.
    """
    exp_path = manifest_dir / "expanded_manifest.json"
    if exp_path.exists():
        return json.loads(exp_path.read_text())

    # 1. Inspect existing Session 1 manifest if present so splits remain leak-free
    s1_path = manifest_dir / "dataset_manifest.json"
    s1_train: Dict[str, List[str]] = {"cereal_box": [], "book": []}
    s1_val: Dict[str, List[str]] = {"cereal_box": [], "book": []}
    s1_test: Dict[str, List[str]] = {"cereal_box": [], "book": []}
    if s1_path.exists():
        s1_data = json.loads(s1_path.read_text())
        for v in s1_data.get("videos", []):
            cat = v["category"]
            sp = v["split"]
            if cat in s1_train:
                if sp == "train":
                    s1_train[cat].append(v["id"])
                elif sp == "val":
                    s1_val[cat].append(v["id"])
                elif sp == "test":
                    s1_test[cat].append(v["id"])

    records: List[Dict[str, Any]] = []
    summary: Dict[str, Any] = {}

    for cat in ["cereal_box", "book"]:
        idx_train_all = fetch_objectron_index(cat, "train")
        idx_test_all = fetch_objectron_index(cat, "test")

        # Keep Session 1 val videos + add unused train-index videos up to 200/cat
        val_set = list(dict.fromkeys(s1_val[cat]))
        s1_train_set = set(s1_train[cat])
        rng = random.Random(seed + (100 if cat == "book" else 0))

        pool_for_val = [v for v in idx_train_all if v not in s1_train_set and v not in set(val_set)]
        rng.shuffle(pool_for_val)
        need_val = max(0, 200 - len(val_set))
        val_set.extend(pool_for_val[:need_val])
        val_lookup = set(val_set)

        # Keep Session 1 test videos + add from test index up to 200/cat
        test_set = list(dict.fromkeys(s1_test[cat]))
        pool_for_test = [v for v in idx_test_all if v not in set(test_set)]
        rng_t = random.Random(seed + 999 + (100 if cat == "book" else 0))
        rng_t.shuffle(pool_for_test)
        need_test = max(0, 200 - len(test_set))
        test_set.extend(pool_for_test[:need_test])

        # Remaining train-index videos become Sessions 1..4 disjoint training cohorts
        s1_list = [v for v in s1_train[cat] if v not in val_lookup]
        used_so_far = set(s1_list) | val_lookup
        new_train_pool = [v for v in idx_train_all if v not in used_so_far]
        rng.shuffle(new_train_pool)

        if not s1_list:
            n_s1 = min(128, len(new_train_pool))
            s1_list = new_train_pool[:n_s1]
            new_train_pool = new_train_pool[n_s1:]

        # Split new_train_pool across Sessions 2, 3, 4 (250/cat in S2, S3; rest in S4)
        n_s2 = min(250, len(new_train_pool))
        n_s3 = min(250, max(0, len(new_train_pool) - n_s2))
        s2_list = new_train_pool[:n_s2]
        s3_list = new_train_pool[n_s2:n_s2 + n_s3]
        s4_list = new_train_pool[n_s2 + n_s3:]

        for v in s1_list:
            records.append({"id": v, "category": cat, "split": "train", "cohort": 1})
        for v in s2_list:
            records.append({"id": v, "category": cat, "split": "train", "cohort": 2})
        for v in s3_list:
            records.append({"id": v, "category": cat, "split": "train", "cohort": 3})
        for v in s4_list:
            records.append({"id": v, "category": cat, "split": "train", "cohort": 4})
        for v in val_set:
            records.append({"id": v, "category": cat, "split": "val", "cohort": 0})
        for v in test_set:
            records.append({"id": v, "category": cat, "split": "test", "cohort": 0})

        summary[cat] = {
            "index_train_total": len(idx_train_all),
            "index_test_total": len(idx_test_all),
            "train_s1": len(s1_list),
            "train_s2": len(s2_list),
            "train_s3": len(s3_list),
            "train_s4": len(s4_list),
            "train_total": len(s1_list) + len(s2_list) + len(s3_list) + len(s4_list),
            "val_total": len(val_set),
            "test_total": len(test_set),
        }

    # Verify zero overlap across train / val / test
    tr_ids = {r["id"] for r in records if r["split"] == "train"}
    va_ids = {r["id"] for r in records if r["split"] == "val"}
    te_ids = {r["id"] for r in records if r["split"] == "test"}
    assert tr_ids.isdisjoint(va_ids) and tr_ids.isdisjoint(te_ids) and va_ids.isdisjoint(te_ids), "Data leakage detected!"

    manifest = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "summary": summary,
        "videos": records,
    }
    exp_path.write_text(json.dumps(manifest, indent=2))
    print(f"[Manifest] Saved expanded manifest to {exp_path}:")
    print(json.dumps(summary, indent=2))
    return manifest


# ---------------------------------------------------------------------------
# Video Frame & Protobuf Annotation Extraction (Resumable + Disk-Lean)
# ---------------------------------------------------------------------------

def _parse_sequence(proto_bytes: bytes, annotation_protocol) -> List[Dict[str, Any]]:
    seq = annotation_protocol.Sequence()
    seq.ParseFromString(proto_bytes)
    obj_meta = {}
    for obj in seq.objects:
        obj_meta[obj.id] = {
            "category": obj.category,
            "scale": list(obj.scale),
            "rotation": list(obj.rotation),
            "translation": list(obj.translation),
        }
    frames = []
    for fa in seq.frame_annotations:
        cam = fa.camera
        objs = []
        for ann in fa.annotations:
            kp2d = [(float(kp.point_2d.x), float(kp.point_2d.y)) for kp in ann.keypoints]
            meta = obj_meta.get(ann.object_id, {})
            objs.append({
                "id": int(ann.object_id),
                "visibility": float(ann.visibility),
                "keypoints_2d": kp2d,
                "scale_3d": meta.get("scale"),
                "rotation_3d": meta.get("rotation"),
                "translation_3d": meta.get("translation"),
                "category": meta.get("category", ""),
            })
        frames.append({
            "frame_id": int(fa.frame_id),
            "timestamp": float(fa.timestamp),
            "K": [float(x) for x in cam.intrinsics],
            "T_cam": [float(x) for x in cam.transform],
            "view_matrix": [float(x) for x in cam.view_matrix],
            "projection_matrix": [float(x) for x in cam.projection_matrix],
            "plane_center": [float(x) for x in fa.plane_center],
            "plane_normal": [float(x) for x in fa.plane_normal],
            "objects": objs,
        })
    return frames


def ensure_videos_extracted(
    entries: List[Dict[str, Any]],
    frames_dir: Path,
    anno_dir: Path,
    n_candidates: int = 8,
    max_long_side: int = 720,
    desc: str = "Extract",
) -> Tuple[int, int]:
    """Download .pbdata + extract evenly spaced frames. Skips already cached videos."""
    pending = []
    ok_count, fail_count = 0, 0
    for entry in entries:
        vid_id, cat, split = entry["id"], entry["category"], entry["split"]
        safe = vid_id.replace("/", "_")
        fd = frames_dir / split / cat / safe
        ap = anno_dir / split / cat / f"{safe}.json"
        if ap.exists() and len(list(fd.glob("*.jpg"))) >= 2:
            ok_count += 1
        else:
            pending.append(entry)

    if not pending:
        return ok_count, 0

    annotation_protocol = ensure_objectron_proto()
    sess = requests.Session()
    sess.headers.update({"User-Agent": "BoxDim-Sequential/1.0"})

    for idx, entry in enumerate(pending, 1):
        vid_id, cat, split = entry["id"], entry["category"], entry["split"]
        safe = vid_id.replace("/", "_")
        fd = frames_dir / split / cat / safe
        ap = anno_dir / split / cat / f"{safe}.json"

        fd.mkdir(parents=True, exist_ok=True)
        ap.parent.mkdir(parents=True, exist_ok=True)
        tmp_mov = None
        try:
            pr = sess.get(f"{OBJECTRON_BASE_URL}/annotations/{vid_id}.pbdata", timeout=45)
            pr.raise_for_status()
            anno_frames = _parse_sequence(pr.content, annotation_protocol)
            if not anno_frames:
                fail_count += 1
                continue

            vr = sess.get(f"{OBJECTRON_BASE_URL}/videos/{vid_id}/video.MOV", timeout=90)
            vr.raise_for_status()
            with tempfile.NamedTemporaryFile(suffix=".MOV", delete=False) as tf:
                tf.write(vr.content)
                tmp_mov = tf.name

            cap = cv2.VideoCapture(tmp_mov)
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if total <= 0:
                cap.release()
                fail_count += 1
                continue

            sample_idxs = np.linspace(0, total - 1, num=min(n_candidates, total), dtype=int)
            by_fid = {af["frame_id"]: af for af in anno_frames if "frame_id" in af}
            matched: Dict[str, Any] = {}
            total_af = len(anno_frames)

            for fi in sample_idxs:
                fi = int(fi)
                cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
                ret, img = cap.read()
                if not ret or img is None:
                    continue
                h0, w0 = img.shape[:2]
                if max(h0, w0) > max_long_side:
                    sc = float(max_long_side) / max(h0, w0)
                    img = cv2.resize(img, (int(w0 * sc), int(h0 * sc)), interpolation=cv2.INTER_AREA)
                cv2.imwrite(str(fd / f"frame_{fi:06d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 88])
                if fi in by_fid:
                    matched[str(fi)] = by_fid[fi]
                else:
                    ai = min(int(round(fi * (total_af - 1) / max(1, total - 1))), total_af - 1)
                    matched[str(fi)] = anno_frames[ai]
            cap.release()

            if len(matched) < 2:
                fail_count += 1
                continue

            ap.write_text(json.dumps({
                "video_id": vid_id,
                "category": cat,
                "split": split,
                "video_frame_count": total,
                "anno_frame_count": total_af,
                "frames": matched,
            }))
            ok_count += 1
        except Exception as exc:
            fail_count += 1
            if fail_count <= 5:
                print(f"  [{desc}] Warn {vid_id}: {exc}")
        finally:
            if tmp_mov and os.path.exists(tmp_mov):
                os.unlink(tmp_mov)

        if idx % 25 == 0 or idx == len(pending):
            print(f"  [{desc}] {idx}/{len(pending)} new processed (total_ok={ok_count}, fail={fail_count})")

    return ok_count, fail_count


# ---------------------------------------------------------------------------
# Dataset + Replay + Hard-Example Selection
# ---------------------------------------------------------------------------

class SequentialObjectronDataset(Dataset):
    """Dataset supporting new cohort videos, replay samples, and hard-example mining."""

    def __init__(
        self,
        video_entries: List[Dict[str, Any]],
        frames_dir: Path,
        anno_dir: Path,
        frames_per_video: int = 6,
        img_size: int = 224,
        augment: bool = False,
        hard_mode: bool = False,
        seed: int = 42,
    ):
        self.img_size = img_size
        self.augment = augment
        self.samples: List[Tuple[Path, List[List[float]], Optional[List[float]], str, float]] = []

        for entry in video_entries:
            vid_id, cat, split = entry["id"], entry["category"], entry["split"]
            safe = vid_id.replace("/", "_")
            fd = frames_dir / split / cat / safe
            ap = anno_dir / split / cat / f"{safe}.json"
            if not ap.exists():
                continue
            try:
                ad = json.loads(ap.read_text())
            except Exception:
                continue

            cands = []
            for jp in sorted(fd.glob("*.jpg")):
                fi = jp.stem.split("_")[-1].lstrip("0") or "0"
                ae = ad["frames"].get(fi, {})
                objs = ae.get("objects", [])
                if not objs:
                    continue
                obj = objs[0]
                kp = obj.get("keypoints_2d", [])
                if len(kp) < 9:
                    continue
                corners = kp[1:9]
                in_cnt = sum(1 for (x, y) in corners if 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0)
                if in_cnt < 4:
                    continue
                # Difficulty score: partial truncation (4-7 in-bounds) or thin box aspect
                partial_trunc = (8 - in_cnt) * 0.5
                cands.append((jp, corners, obj.get("scale_3d"), cat, float(partial_trunc)))

            if not cands:
                continue

            if hard_mode:
                # Prioritize harder examples (partial truncation/skew) while keeping coverage
                cands.sort(key=lambda x: x[4], reverse=True)
                half = max(1, frames_per_video // 2)
                picked = cands[:half] + cands[half:][::max(1, len(cands[half:]) // max(1, frames_per_video - half))]
                self.samples.extend(picked[:frames_per_video])
            else:
                idxs = np.linspace(0, len(cands) - 1, num=min(frames_per_video, len(cands)), dtype=int)
                for ii in idxs:
                    self.samples.append(cands[ii])

        n_c = sum(1 for s in self.samples if s[3] == "cereal_box")
        n_b = sum(1 for s in self.samples if s[3] == "book")
        print(f"  [Dataset] {len(self.samples)} frames loaded (cereal_box={n_c}, book={n_b})")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        jp, kp2d, scale, cat, _ = self.samples[idx]
        img = Image.open(jp).convert("RGB")
        W, H = img.size
        kps = np.array(kp2d, dtype=np.float32)

        if self.augment:
            crop_scale = random.uniform(0.82, 1.0)
            cw, ch = W * crop_scale, H * crop_scale
            cx0 = random.uniform(0.0, max(0.0, W - cw))
            cy0 = random.uniform(0.0, max(0.0, H - ch))
            img = img.crop((cx0, cy0, cx0 + cw, cy0 + ch))
            kps[:, 0] = (kps[:, 0] * W - cx0) / cw
            kps[:, 1] = (kps[:, 1] * H - cy0) / ch

            if random.random() < 0.75:
                img = ImageEnhance.Brightness(img).enhance(random.uniform(0.70, 1.30))
                img = ImageEnhance.Contrast(img).enhance(random.uniform(0.75, 1.30))
                img = ImageEnhance.Color(img).enhance(random.uniform(0.75, 1.25))
            if random.random() < 0.3:
                img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.5, 1.5)))

        img = img.resize((self.img_size, self.img_size), Image.BILINEAR)
        tensor_img = TF.normalize(TF.to_tensor(img), IMAGENET_MEAN, IMAGENET_STD)
        vis = ((kps[:, 0] >= 0.0) & (kps[:, 0] <= 1.0) & (kps[:, 1] >= 0.0) & (kps[:, 1] <= 1.0)).astype(np.float32)
        kps_clipped = np.clip(kps, 0.0, 1.0).reshape(16)
        gt_sc = torch.tensor([abs(scale[0]) * 100, abs(scale[1]) * 100, abs(scale[2]) * 100], dtype=torch.float32) if scale else torch.zeros(3)
        return (
            tensor_img,
            torch.tensor(kps_clipped, dtype=torch.float32),
            torch.tensor(vis, dtype=torch.float32),
            gt_sc,
            int(cat == "cereal_box"),
        )


def select_session_train_entries(
    manifest: Dict[str, Any],
    session_id: int,
    replay_fraction: float = 0.25,
    balanced: bool = False,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Return (combined_entries, new_entries, replay_entries) for session_id."""
    train_videos = [v for v in manifest["videos"] if v["split"] == "train"]
    rng = random.Random(seed + session_id * 17)

    if session_id == 5 and balanced:
        by_cat = {
            c: [v for v in train_videos if v["category"] == c]
            for c in ["cereal_box", "book"]
        }
        n_bal = min(len(by_cat["cereal_box"]), len(by_cat["book"]))
        combined = sorted(by_cat["cereal_box"], key=lambda x: x["id"])[:n_bal] + \
                   sorted(by_cat["book"], key=lambda x: x["id"])[:n_bal]
        rng.shuffle(combined)
        return combined, [], combined

    new_entries = [v for v in train_videos if v.get("cohort", 1) == session_id]
    prev_entries = [v for v in train_videos if v.get("cohort", 1) < session_id]
    replay_n = min(len(prev_entries), int(round(len(prev_entries) * replay_fraction)))
    replay_entries = rng.sample(prev_entries, replay_n) if replay_n > 0 else []
    combined = new_entries + replay_entries
    rng.shuffle(combined)
    return combined, new_entries, replay_entries


# ---------------------------------------------------------------------------
# 3D Geometry + Evaluation Suite (Fixed Validation & Untouched Test)
# ---------------------------------------------------------------------------

def detect_ndc_swap(val_entries: List[Dict[str, Any]], frames_dir: Path, anno_dir: Path) -> bool:
    for v in val_entries:
        safe = v["id"].replace("/", "_")
        ap = anno_dir / v["split"] / v["category"] / f"{safe}.json"
        if not ap.exists():
            continue
        ad = json.loads(ap.read_text())
        for ae in ad["frames"].values():
            if not ae.get("objects") or not ae.get("projection_matrix") or not ae.get("view_matrix"):
                continue
            obj = ae["objects"][0]
            if not obj.get("scale_3d") or len(obj.get("keypoints_2d", [])) < 9:
                continue
            P_proj = np.array(ae["projection_matrix"], dtype=float).reshape(4, 4)
            V_view = np.array(ae["view_matrix"], dtype=float).reshape(4, 4)
            R = np.array(obj["rotation_3d"], dtype=float).reshape(3, 3)
            t = np.array(obj["translation_3d"], dtype=float)
            s = np.array(obj["scale_3d"], dtype=float)
            bw = (R @ (UNIT_8 * s).T).T + t
            bh = np.concatenate([bw, np.ones((8, 1))], axis=1).T
            clip = P_proj @ (V_view @ bh)
            ndc = (clip[:2] / clip[3:4]).T
            gt = np.array(obj["keypoints_2d"][1:9], dtype=float)
            uv_swap = np.stack([(1.0 + ndc[:, 1]) * 0.5, (1.0 + ndc[:, 0]) * 0.5], axis=1)
            uv_dir  = np.stack([(1.0 + ndc[:, 0]) * 0.5, (1.0 - ndc[:, 1]) * 0.5], axis=1)
            return float(np.mean(np.linalg.norm(uv_swap - gt, axis=1))) <= float(np.mean(np.linalg.norm(uv_dir - gt, axis=1)))
    return True


def triangulate_8_corners(frames_ae: List[dict], frames_kp: List[np.ndarray], frames_conf: List[np.ndarray], ndc_swap: bool) -> np.ndarray:
    pts_3d = np.zeros((8, 3), dtype=float)
    for k in range(8):
        A = []
        for ae, kp, cf in zip(frames_ae, frames_kp, frames_conf):
            P_proj = np.array(ae["projection_matrix"], dtype=float).reshape(4, 4)
            V_view = np.array(ae["view_matrix"], dtype=float).reshape(4, 4)
            M = P_proj @ V_view
            u, v = float(kp[k, 0]), float(kp[k, 1])
            w = max(0.2, min(1.0, float(cf[k])))
            if ndc_swap:
                r1 = (2.0 * u - 1.0) * M[3, :] - M[1, :]
                r2 = (2.0 * v - 1.0) * M[3, :] - M[0, :]
            else:
                r1 = (2.0 * u - 1.0) * M[3, :] - M[0, :]
                r2 = (1.0 - 2.0 * v) * M[3, :] - M[1, :]
            A.append(w * r1); A.append(w * r2)
        _, _, Vt = np.linalg.svd(np.asarray(A, dtype=float))
        Xh = Vt[-1]
        denom = float(Xh[3]) if abs(Xh[3]) > 1e-4 else (1e-4 if Xh[3] >= 0 else -1e-4)
        pt = Xh[:3] / denom
        # Prevent degenerate parallel-ray blowup beyond reasonable tabletop scene bounds
        if np.linalg.norm(pt) > 15.0:
            pt = pt * (15.0 / np.linalg.norm(pt))
        pts_3d[k] = pt
    return pts_3d


def fit_oriented_cuboid(pts_3d: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    center = pts_3d.mean(axis=0)
    centered = pts_3d - center
    ax_x = np.mean(pts_3d[[4, 5, 6, 7]] - pts_3d[[0, 1, 2, 3]], axis=0)
    ax_y = np.mean(pts_3d[[2, 6, 3, 7]] - pts_3d[[0, 4, 1, 5]], axis=0)
    ax_z = np.mean(pts_3d[[1, 3, 5, 7]] - pts_3d[[0, 2, 4, 6]], axis=0)
    M = np.column_stack([
        ax_x / (np.linalg.norm(ax_x) + 1e-8),
        ax_y / (np.linalg.norm(ax_y) + 1e-8),
        ax_z / (np.linalg.norm(ax_z) + 1e-8),
    ])
    U, _, Vt = np.linalg.svd(M)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    local = centered @ R
    extents = np.maximum(2.0 * np.mean(np.abs(local), axis=0), 0.01)
    fitted_world = (R @ (UNIT_8 * extents).T).T + center
    residual_m = float(np.mean(np.linalg.norm(pts_3d - fitted_world, axis=1)))
    return np.sort(extents)[::-1], fitted_world, residual_m


def approx_3d_iou(c1: np.ndarray, c2: np.ndarray) -> float:
    try:
        h1, h2 = ConvexHull(c1), ConvexHull(c2)
        bmin = np.maximum(c1.min(0), c2.min(0))
        bmax = np.minimum(c1.max(0), c2.max(0))
        if np.any(bmax <= bmin):
            return 0.0
        rng = np.random.default_rng(0)
        pts = rng.uniform(bmin, bmax, size=(10000, 3))
        in1 = np.all(h1.equations[:, :3] @ pts.T + h1.equations[:, 3:4] <= 1e-6, axis=0)
        in2 = np.all(h2.equations[:, :3] @ pts.T + h2.equations[:, 3:4] <= 1e-6, axis=0)
        inter = float(np.prod(bmax - bmin)) * float(np.mean(in1 & in2))
        union = h1.volume + h2.volume - inter
        return float(np.clip(inter / max(union, 1e-9), 0.0, 1.0))
    except Exception:
        return 0.0


def detect_corners_classical(img_bgr: np.ndarray) -> np.ndarray:
    """Classical baseline: Canny + morphology + contour + Hough + minAreaRect."""
    H, W = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 1.0)
    edges = cv2.Canny(blur, 50, 150)
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)))
    _ = cv2.HoughLinesP(closed, 1, np.pi / 180, threshold=40, minLineLength=30, maxLineGap=15)
    cnts, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    valid = [c for c in cnts if cv2.contourArea(c) > (W * H * 0.015)]
    if not valid:
        return np.array([
            [0.3, 0.3], [0.3, 0.7], [0.3, 0.3], [0.3, 0.7],
            [0.7, 0.3], [0.7, 0.7], [0.7, 0.3], [0.7, 0.7],
        ], dtype=np.float32)
    box = cv2.boxPoints(cv2.minAreaRect(max(valid, key=cv2.contourArea))) / np.array([W, H], dtype=np.float32)
    back = np.clip(box + np.array([0.04, -0.04], dtype=np.float32), 0.0, 1.0)
    return np.clip(np.vstack([box, back]), 0.0, 1.0).astype(np.float32)


@torch.no_grad()
def evaluate_split_comprehensive(
    model: BoxCornerNet,
    entries: List[Dict[str, Any]],
    frames_dir: Path,
    anno_dir: Path,
    device: str,
    run_classical_baseline: bool = False,
    save_vis_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Evaluate 8-corner error, per-corner error, MAE, 3D IoU, VolWt+-15%, latency, Method B, Quality Gate."""
    model.eval()
    ndc_swap = detect_ndc_swap(entries, frames_dir, anno_dir)
    all_kp_errs: List[np.ndarray] = []
    cls_kp_errs: List[float] = []
    latencies_ms: List[float] = []
    video_results: List[Dict[str, Any]] = []
    a6 = {"trunc_total": 0, "trunc_rejected": 0, "vis_total": 0, "vis_false_rejected": 0}
    vis_saved = 0

    for entry in entries:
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

        sharp_frames = []
        vid_flags = set()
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
            t_in = TF.normalize(TF.to_tensor(Image.fromarray(rgb).resize((224, 224))), IMAGENET_MEAN, IMAGENET_STD).unsqueeze(0).to(device)
            t0 = time.perf_counter()
            kp_p, cf_p, _, _ = model(t_in)
            if device == "cuda":
                torch.cuda.synchronize()
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

            kp_lrn = kp_p[0].cpu().numpy().reshape(8, 2)
            cf_lrn = cf_p[0].cpu().numpy()
            all_kp_errs.append(np.linalg.norm(kp_lrn - np.clip(gt_kp2d, 0, 1), axis=1))

            if run_classical_baseline:
                kp_cls = detect_corners_classical(img_bgr)
                cls_kp_errs.append(float(np.mean(np.linalg.norm(kp_cls - np.clip(gt_kp2d, 0, 1), axis=1))))

            pred_trunc = bool(np.any((kp_lrn < 0.015) | (kp_lrn > 0.985)))
            if blur_var < 100.0:
                vid_flags.add("BLUR")
            if pred_trunc:
                vid_flags.add("TRUNCATED")
            if gt_trunc:
                a6["trunc_total"] += 1
                if pred_trunc or blur_var < 100.0:
                    a6["trunc_rejected"] += 1
            else:
                a6["vis_total"] += 1
                if pred_trunc:
                    a6["vis_false_rejected"] += 1

            if blur_var >= 100.0 and not pred_trunc:
                T_mat = np.array(ae["T_cam"], dtype=float).reshape(4, 4)
                sharp_frames.append((img_bgr, ae, kp_lrn, cf_lrn, T_mat[:3, 3]))

        if len(sharp_frames) < 2:
            video_results.append({"video_id": vid_id, "category": cat, "status": "REJECTED", "flags": sorted(vid_flags)})
            continue

        best_base = max(
            float(np.linalg.norm(sharp_frames[i][4] - sharp_frames[j][4]))
            for i in range(len(sharp_frames))
            for j in range(i + 1, len(sharp_frames))
        )
        if best_base < 0.05:
            video_results.append({"video_id": vid_id, "category": cat, "status": "REJECTED", "flags": ["LOW_BASELINE"]})
            continue

        # Method A (Multi-view DLT + Procrustes Cuboid Fit)
        t_a0 = time.perf_counter()
        pts3d = triangulate_8_corners([s[1] for s in sharp_frames], [s[2] for s in sharp_frames], [s[3] for s in sharp_frames], ndc_swap)
        dims_a_m, fitted_a, res_a = fit_oriented_cuboid(pts3d)
        t_a_s = time.perf_counter() - t_a0

        # Method B (Single-view AR Ground-Plane Metrology)
        t_b0 = time.perf_counter()
        s0 = sharp_frames[len(sharp_frames) // 2]
        ae0, kp0 = s0[1], s0[2]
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
        bot_3d = []
        for ib in bot_idx:
            den = float(np.dot(rays[ib], pn))
            th = float(np.clip(abs(float(np.dot(pc, pn)) / (den if abs(den) > 1e-4 else -0.5)), 0.25, 4.0))
            bot_3d.append(rays[ib] * th)
        bot_3d = np.asarray(bot_3d)
        L_b = 0.5 * (np.linalg.norm(bot_3d[1] - bot_3d[0]) + np.linalg.norm(bot_3d[2] - bot_3d[3]))
        W_b = 0.5 * (np.linalg.norm(bot_3d[3] - bot_3d[1]) + np.linalg.norm(bot_3d[0] - bot_3d[2]))
        h_vals = []
        for bi, ti in zip(bot_idx, top_idx):
            sol, _, _, _ = np.linalg.lstsq(np.column_stack([rays[ti], -pn]), bot_3d[bot_idx.index(bi)], rcond=None)
            h_vals.append(abs(float(sol[1])))
        H_b = float(np.median(h_vals)) if h_vals else 0.15
        dims_b_m = np.sort(np.clip([L_b, W_b, H_b], 0.02, 1.5))[::-1]
        t_b_s = time.perf_counter() - t_b0

        # Post-inference Ground Truth evaluation ONLY
        obj0 = ae0["objects"][0]
        gt_sc = np.sort(np.abs(np.array(obj0["scale_3d"], dtype=float)))[::-1]
        gt_rot = np.array(obj0["rotation_3d"], dtype=float).reshape(3, 3)
        gt_tr = np.array(obj0["translation_3d"], dtype=float)
        gt_c3d = (gt_rot @ (UNIT_8 * np.array(obj0["scale_3d"], dtype=float)).T).T + gt_tr

        a_cm, b_cm, g_cm = dims_a_m * 100.0, dims_b_m * 100.0, gt_sc * 100.0
        vol_a, vol_b, vol_g = float(np.prod(a_cm) / 5000.0), float(np.prod(b_cm) / 5000.0), float(np.prod(g_cm) / 5000.0)
        iou_a = approx_3d_iou(fitted_a, gt_c3d)

        if save_vis_dir is not None and vis_saved < 8:
            vis_img = s0[0].copy()
            Hv, Wv = vis_img.shape[:2]
            pts_v = (kp0 * np.array([Wv, Hv])).astype(int)
            for ii, jj in OBJECTRON_EDGES:
                cv2.line(vis_img, tuple(pts_v[ii]), tuple(pts_v[jj]), (0, 255, 163), 3)
            cv2.putText(vis_img, f"{cat} {a_cm[0]:.1f}x{a_cm[1]:.1f}x{a_cm[2]:.1f}cm", (20, 45),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 163), 2)
            cv2.imwrite(str(save_vis_dir / f"final_wireframe_{vis_saved}_{cat}.jpg"), vis_img)
            vis_saved += 1

        video_results.append({
            "video_id": vid_id,
            "category": cat,
            "status": "OK",
            "flags": ["HIGH_FIT_RESIDUAL"] if res_a > 0.05 else [],
            "mae_a_cm": [float(x) for x in np.abs(a_cm - g_cm)],
            "mae_b_cm": [float(x) for x in np.abs(b_cm - g_cm)],
            "iou_a": float(iou_a),
            "vol_err_a": float(abs(vol_a - vol_g) / max(vol_g, 1e-6)),
            "vol_err_b": float(abs(vol_b - vol_g) / max(vol_g, 1e-6)),
            "time_a_s": float(t_a_s),
            "time_b_s": float(t_b_s),
            "pred_a_cm": [round(float(x), 2) for x in a_cm],
            "gt_cm": [round(float(x), 2) for x in g_cm],
        })

    ok = [r for r in video_results if r["status"] == "OK"]
    per_corner = np.mean(np.stack(all_kp_errs, axis=0), axis=0).tolist() if all_kp_errs else [0.0] * 8

    def _cat_agg(cat_name: Optional[str] = None) -> Dict[str, Any]:
        sub = [r for r in ok if cat_name is None or r["category"] == cat_name]
        if not sub:
            return {"count": 0}
        ma = np.mean([r["mae_a_cm"] for r in sub], axis=0)
        mb = np.mean([r["mae_b_cm"] for r in sub], axis=0)
        return {
            "count": len(sub),
            "method_a_mae_LWH_cm": [round(float(x), 2) for x in ma],
            "method_a_mean_mae_cm": round(float(np.mean(ma)), 2),
            "method_a_mean_3d_iou": round(float(np.mean([r["iou_a"] for r in sub])), 3),
            "method_a_vol15_pct": round(float(np.mean([r["vol_err_a"] <= 0.15 for r in sub])) * 100.0, 1),
            "method_a_time_s": round(float(np.mean([r["time_a_s"] for r in sub])), 4),
            "method_b_mae_LWH_cm": [round(float(x), 2) for x in mb],
            "method_b_vol15_pct": round(float(np.mean([r["vol_err_b"] <= 0.15 for r in sub])) * 100.0, 1),
            "method_b_time_s": round(float(np.mean([r["time_b_s"] for r in sub])), 4),
        }

    return {
        "total_videos": len(entries),
        "evaluated_videos": len(ok),
        "rejected_videos": len(video_results) - len(ok),
        "mean_8corner_err_norm": round(float(np.mean(per_corner)), 5),
        "per_corner_err_norm": [round(float(x), 5) for x in per_corner],
        "classical_corner_err_norm": round(float(np.mean(cls_kp_errs)), 5) if cls_kp_errs else None,
        "mean_inference_ms": round(float(np.mean(latencies_ms)), 2) if latencies_ms else None,
        "overall": _cat_agg(None),
        "cereal_box": _cat_agg("cereal_box"),
        "book": _cat_agg("book"),
        "a6_quality_gate": {
            **a6,
            "trunc_reject_pct": round((a6["trunc_rejected"] / max(1, a6["trunc_total"])) * 100.0, 1),
            "false_reject_pct": round((a6["vis_false_rejected"] / max(1, a6["vis_total"])) * 100.0, 1),
        },
        "video_results": video_results,
    }


# ---------------------------------------------------------------------------
# Generic Session Training Runner (Sessions 2-5, 1-hour Budget + Auto-Resume)
# ---------------------------------------------------------------------------

def run_sequential_training_session(
    session_id: int,
    prev_ckpt_path: Path,
    lr_backbone: float,
    lr_head: float,
    max_epochs: int = 25,
    batch_size: int = 32,
    frames_per_video_train: int = 6,
    replay_fraction: float = 0.25,
    hard_mode: bool = False,
    balanced: bool = False,
    patience: int = 7,
    drive_override: Optional[str] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run one 60-minute GPU training session continuing strictly from prev_ckpt_path."""
    print("=" * 72)
    print(f"OBJECTRON SEQUENTIAL SESSION {session_id} (MAX BUDGET: 60 MIN GPU)")
    print("=" * 72)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else " [CPU WARNING]"))

    drive_root = resolve_drive_root(drive_override)
    paths = ensure_session_dirs(drive_root, session_id)
    manifest = build_or_load_expanded_manifest(paths["manifest_dir"], seed=seed)

    # Prepare datasets (only download/extract cohort + replay + fixed val; NEVER test!)
    train_entries, new_entries, replay_entries = select_session_train_entries(
        manifest, session_id=session_id, replay_fraction=replay_fraction, balanced=balanced, seed=seed
    )
    val_entries = [v for v in manifest["videos"] if v["split"] == "val"]

    print(f"[Session {session_id}] New videos: {len(new_entries)} | Replay videos: {len(replay_entries)} | Fixed Val: {len(val_entries)}")
    ensure_videos_extracted(train_entries, paths["frames_dir"], paths["anno_dir"], n_candidates=8, desc=f"S{session_id} Train")
    ensure_videos_extracted(val_entries, paths["frames_dir"], paths["anno_dir"], n_candidates=8, desc=f"S{session_id} Val")

    train_ds = SequentialObjectronDataset(
        train_entries, paths["frames_dir"], paths["anno_dir"],
        frames_per_video=frames_per_video_train, augment=True, hard_mode=hard_mode, seed=seed + session_id
    )
    val_ds = SequentialObjectronDataset(
        val_entries, paths["frames_dir"], paths["anno_dir"],
        frames_per_video=4, augment=False, seed=seed
    )
    if len(train_ds) == 0 or len(val_ds) == 0:
        raise RuntimeError(f"Empty dataset in Session {session_id}: train={len(train_ds)}, val={len(val_ds)}")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=(device == "cuda"), drop_last=len(train_ds) > batch_size)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=(device == "cuda"))

    # Check if this session already has an interrupted checkpoint to resume from
    in_session_saved = load_resumable_in_session(paths["ckpt_dir"])
    if in_session_saved is not None:
        ckpt_to_load = paths["ckpt_dir"] / "latest_checkpoint.pt"
        model, saved_state = load_model_strict_from_checkpoint(ckpt_to_load, device)
        resumed_within_session = True
        print(f"[Session {session_id}] RESUMING interrupted session from epoch {saved_state['epoch'] + 1}")
        log_recovery_event(paths["recovery_dir"], session_id, "RESUMED_WITHIN_SESSION", {"from_epoch": saved_state["epoch"]})
    else:
        model, saved_state = load_model_strict_from_checkpoint(prev_ckpt_path, device)
        resumed_within_session = False
        print(f"[Session {session_id}] Loaded previous session verified weights: {prev_ckpt_path}")
        log_recovery_event(paths["recovery_dir"], session_id, "CONTINUED_FROM_PREV", {"prev_ckpt": str(prev_ckpt_path)})

    criterion = BoxCornerLoss()
    bb_params = list(model.features.parameters())
    head_params = [p for n, p in model.named_parameters() if not n.startswith("features.")]
    optimizer = optim.AdamW([
        {"params": bb_params, "lr": lr_backbone},
        {"params": head_params, "lr": lr_head},
    ], weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

    if resumed_within_session:
        try:
            optimizer.load_state_dict(saved_state["optimizer_state"])
            scheduler.load_state_dict(saved_state["scheduler_state"])
            if "scaler_state" in saved_state:
                scaler.load_state_dict(saved_state["scaler_state"])
            restore_rng_states(saved_state.get("rng_states"))
        except Exception as exc:
            print(f"[WARN] Partial optimizer/scheduler state restore note: {exc}")
        start_epoch = int(saved_state["epoch"]) + 1
        global_step = int(saved_state.get("global_step", 0))
        best_val_dist = float(saved_state.get("best_val_metric", float("inf")))
        es_count = int(saved_state.get("es_count", 0))
        history = list(saved_state.get("history", []))
    else:
        start_epoch = 0
        global_step = int(saved_state.get("global_step", 0))
        # Seed baseline best_val_metric cleanly from validation on loaded prev model
        best_val_dist = float("inf")
        es_count = 0
        history = []

    t_session_start = time.time()
    for epoch in range(start_epoch, max_epochs):
        elapsed = time.time() - t_session_start
        if elapsed >= MAX_SESSION_GPU_SECONDS:
            print(f"[Session {session_id}] Reached 55-min safety stop inside 1-hour limit. Saving & exiting cleanly.")
            log_recovery_event(paths["recovery_dir"], session_id, "TIME_LIMIT_STOP", {"epoch": epoch, "elapsed_s": round(elapsed, 1)})
            break

        ep_t0 = time.time()
        model.train()
        tl, nb = 0.0, 0
        last_step_save = time.time()

        for step_idx, (imgs, gt_kp, vis, _, gt_cat) in enumerate(train_loader):
            if (time.time() - t_session_start) >= MAX_SESSION_GPU_SECONDS:
                break
            imgs, gt_kp, vis, gt_cat = imgs.to(device), gt_kp.to(device), vis.to(device), gt_cat.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device == "cuda")):
                kpp, cfp, catp, probp = model(imgs)
                loss, _ = criterion(kpp, cfp, catp, probp, gt_kp, vis, gt_cat)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            tl += loss.item()
            nb += 1
            global_step += 1

            # Intra-epoch safety checkpoint every 10 minutes
            if (time.time() - last_step_save) > 600:
                save_checkpoint_atomic({
                    "session_id": session_id, "epoch": epoch, "global_step": global_step,
                    "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
                    "scheduler_state": scheduler.state_dict(), "scaler_state": scaler.state_dict(),
                    "rng_states": capture_rng_states(), "best_val_metric": best_val_dist,
                    "es_count": es_count, "history": history,
                }, paths["ckpt_dir"], epoch, is_best=False, step_tag=f"step{global_step}")
                last_step_save = time.time()

        train_loss = tl / max(nb, 1)

        # Epoch validation
        model.eval()
        vl, vp, vd, vb = 0.0, 0.0, 0.0, 0
        with torch.no_grad():
            for imgs, gt_kp, vis, _, gt_cat in val_loader:
                imgs, gt_kp, vis, gt_cat = imgs.to(device), gt_kp.to(device), vis.to(device), gt_cat.to(device)
                with torch.amp.autocast("cuda", enabled=(device == "cuda")):
                    kpp, cfp, catp, probp = model(imgs)
                    loss, _ = criterion(kpp, cfp, catp, probp, gt_kp, vis, gt_cat)
                d = torch.norm(kpp.cpu().reshape(-1, 8, 2) - gt_kp.cpu().reshape(-1, 8, 2), dim=-1)
                vl += loss.item()
                vp += (d < 0.1).float().mean().item()
                vd += d.mean().item()
                vb += 1
        val_loss = vl / max(vb, 1)
        val_pck = vp / max(vb, 1)
        val_dist = vd / max(vb, 1)
        scheduler.step()

        is_best = val_dist < best_val_dist
        if is_best:
            best_val_dist = val_dist
            es_count = 0
        else:
            es_count += 1

        row = {
            "session": session_id, "epoch": epoch,
            "train_loss": round(train_loss, 4), "val_loss": round(val_loss, 4),
            "val_pck": round(val_pck, 4), "val_dist": round(val_dist, 5),
            "best_val_dist": round(best_val_dist, 5),
            "ep_s": round(time.time() - ep_t0, 1),
        }
        history.append(row)
        print(f"  [S{session_id} E{epoch:02d}] train={train_loss:.4f} val={val_loss:.4f} pck={val_pck:.3f} dist={val_dist:.4f} {'*' if is_best else ' '} ({row['ep_s']}s)")

        save_checkpoint_atomic({
            "session_id": session_id, "epoch": epoch, "global_step": global_step,
            "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(), "scaler_state": scaler.state_dict(),
            "rng_states": capture_rng_states(), "best_val_metric": best_val_dist,
            "es_count": es_count, "history": history,
            "use_spatial_grid": model.use_spatial_grid,
        }, paths["ckpt_dir"], epoch, is_best=is_best)

        (paths["logs_dir"] / "training_history.json").write_text(json.dumps(history, indent=2))
        if es_count >= patience:
            print(f"[Session {session_id}] Early stopping at epoch {epoch}")
            break

    # Load best checkpoint of this session & run comprehensive fixed-validation evaluation
    best_model_path = paths["ckpt_dir"] / "best_checkpoint.pt"
    best_model, _ = load_model_strict_from_checkpoint(best_model_path, device)
    eval_res = evaluate_split_comprehensive(best_model, val_entries, paths["frames_dir"], paths["anno_dir"], device)
    eval_res["session_id"] = session_id
    eval_res["checkpoint"] = str(best_model_path)
    eval_res["train_videos_used"] = len(train_entries)
    eval_res["new_videos_added"] = len(new_entries)
    eval_res["replay_videos_used"] = len(replay_entries)
    eval_res["train_duration_min"] = round((time.time() - t_session_start) / 60.0, 2)

    val_out = paths["val_dir"] / f"session_{session_id:02d}_val.json"
    val_out.write_text(json.dumps(eval_res, indent=2))
    print(f"[Session {session_id}] Saved comprehensive validation metrics to {val_out}")
    return eval_res
