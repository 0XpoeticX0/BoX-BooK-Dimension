"""
Configuration, environment, dependency, disk space, and GPU-budget governance
for the 20 GB Universal Rectangular-Object Pipeline.
"""
from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import yaml


DEFAULT_CONFIG_PATH = Path(r"E:\Compitation\config_20gb.yaml")


@dataclass
class EnvironmentReport:
    python_version: str
    torch_version: str
    cuda_available: bool
    gpu_name: str
    free_disk_gb: float
    missing_packages: List[str]
    baseline_files_ok: Dict[str, bool]
    budget_status: Dict[str, Any]


def load_config(config_path: Path | str = DEFAULT_CONFIG_PATH) -> Dict[str, Any]:
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    _validate_config(cfg)
    return cfg


def _validate_config(cfg: Dict[str, Any]) -> None:
    required_top = [
        "paths", "storage_budget", "sources", "ontology",
        "progressive_gates", "balancing", "training", "validation", "compute_budget",
    ]
    for key in required_top:
        if key not in cfg:
            raise ValueError(f"Missing required config section: {key}")

    expected_sources = {"omni3d", "objectron", "blenderproc_synthetic", "objects365", "sku110k"}
    actual_sources = set(cfg["sources"].keys())
    if actual_sources != expected_sources:
        raise ValueError(f"Exact 5 sources required {expected_sources}, got {actual_sources}")

    total_gb = sum(float(cfg["sources"][s]["target_gb"]) for s in expected_sources)
    if abs(total_gb - 20.0) > 1e-6:
        raise ValueError(f"Total source budget must equal 20.0 GB, got {total_gb}")


def ensure_directories(cfg: Dict[str, Any]) -> None:
    paths = cfg["paths"]
    for key in ["data_root", "raw_shards_dir", "manifests_dir", "reports_dir", "checkpoints_dir", "exported_models_dir"]:
        Path(paths[key]).mkdir(parents=True, exist_ok=True)
    for src_name, src_cfg in cfg["sources"].items():
        Path(src_cfg["output_dir"]).mkdir(parents=True, exist_ok=True)
        (Path(paths["raw_shards_dir"]) / src_name).mkdir(parents=True, exist_ok=True)


def check_environment(cfg: Dict[str, Any]) -> EnvironmentReport:
    import sys
    import torch

    required_pkgs = ["torch", "torchvision", "ultralytics", "cv2", "PIL", "numpy", "scipy", "yaml", "requests", "tqdm"]
    missing: List[str] = []
    for pkg in required_pkgs:
        try:
            __import__(pkg)
        except Exception:
            missing.append(pkg)

    data_root = Path(cfg["paths"]["data_root"])
    check_path = data_root if data_root.exists() else Path(cfg["paths"]["workspace_root"])
    usage = shutil.disk_usage(check_path)
    free_gb = round(usage.free / (1024 ** 3), 2)

    baselines = cfg["paths"]["baselines"]
    baseline_ok = {k: Path(v).exists() for k, v in baselines.items()}

    budget = dict(cfg["compute_budget"])
    budget["effective_remaining_hours"] = "unlimited (continuous)" if not budget.get("enforce_legacy_one_hour_limit", False) else 0.14

    cpu_cores = os.cpu_count() or 4
    ram_total_gb = 0.0
    ram_avail_gb = 0.0
    try:
        import psutil
        vm = psutil.virtual_memory()
        ram_total_gb = round(vm.total / (1024 ** 3), 2)
        ram_avail_gb = round(vm.available / (1024 ** 3), 2)
    except Exception:
        pass

    dml_available = False
    try:
        import torch_directml  # noqa: F401
        dml_available = True
    except Exception:
        dml_available = False

    budget["hardware"] = {
        "cpu_cores": cpu_cores,
        "ram_total_gb": ram_total_gb,
        "ram_avail_gb": ram_avail_gb,
        "cuda_available": bool(torch.cuda.is_available()),
        "directml_available": dml_available,
        "active_compute_backend": "cuda" if torch.cuda.is_available() else "cpu",
    }

    return EnvironmentReport(
        python_version=sys.version.split()[0],
        torch_version=torch.__version__,
        cuda_available=bool(torch.cuda.is_available()),
        gpu_name=torch.cuda.get_device_name(0) if torch.cuda.is_available() else f"CPU-only ({cpu_cores} threads)",
        free_disk_gb=free_gb,
        missing_packages=missing,
        baseline_files_ok=baseline_ok,
        budget_status=budget,
    )


def enforce_gpu_budget_gate(cfg: Dict[str, Any], approve_flag: bool = False, requested_hours: float = 0.0) -> Tuple[bool, str]:
    """
    Check compute budget policy.
    When enforce_legacy_one_hour_limit is False (continuous mode), training is
    authorized to run across epochs without an arbitrary 1-hour stop, while
    preserving historical_prior_gpu_hours for auditability.
    """
    budget = cfg["compute_budget"]
    prior = float(budget.get("historical_prior_gpu_hours", 0.86))
    enforce_legacy = bool(budget.get("enforce_legacy_one_hour_limit", False))
    mode = budget.get("training_budget_mode", "continuous")
    max_hours = budget.get("max_training_hours")

    if not enforce_legacy and mode == "continuous" and max_hours is None:
        return True, (
            f"Continuous progressive training authorized (mode={mode}, max_training_hours=null, "
            f"historical_prior_gpu_hours={prior:.2f}h archived)."
        )

    if max_hours is not None and requested_hours > float(max_hours):
        return False, f"Requested {requested_hours:.2f}h exceeds max_training_hours={max_hours}."

    return True, f"Training authorized (mode={mode}, historical_prior_gpu_hours={prior:.2f}h)."
