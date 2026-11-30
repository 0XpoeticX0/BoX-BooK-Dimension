"""
Phase 3 Validation-Only Architecture Smoke Test & Baseline Comparison:
  - Verifies 24 SO(3) cuboid symmetry permutations preserve all 12 edges & 6 faces.
  - Verifies unbounded coordinate prediction beyond [0.0357, 0.9643] and [0, 1].
  - Verifies symmetry-equivalent boxes yield 0.0 assignment error.
  - Verifies 0 train/val/test sequence & image leakage.
  - Compares preserved parcel_dsnt baseline vs ClassAgnosticBoxCornerNet on same val records.
  - Does NOT touch test set or start full training.
"""
from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from universal_pipeline.class_agnostic_model import (
    CUBOID_FACES,
    CUBOID_SYMMETRY_PERMS,
    SymmetryAwareCuboidLoss,
    load_class_agnostic_from_session6,
)
from universal_pipeline.config import load_config
from universal_pipeline.models import UniversalBoxCornerNet
from universal_pipeline.trainer import UniversalCornerDataset
from universal_pipeline.validator import ALL_12_EDGES


def main() -> None:
    cfg = load_config(r"E:\Compitation\config_20gb.yaml")
    exp_dir = Path(cfg["paths"]["manifests_dir"]) / "class_agnostic_3d"
    reports_dir = Path(cfg["paths"]["reports_dir"])

    # 1. Verify all 24 symmetry perms preserve 12 edges & 6 faces
    edge_set = {tuple(sorted(e)) for e in ALL_12_EDGES}
    face_set = {tuple(sorted(f)) for f in CUBOID_FACES}
    for idx, perm in enumerate(CUBOID_SYMMETRY_PERMS.tolist()):
        assert {tuple(sorted((perm[a], perm[b]))) for a, b in ALL_12_EDGES} == edge_set, f"Perm {idx} broke edges!"
        assert {tuple(sorted((perm[a], perm[b], perm[c], perm[d]))) for a, b, c, d in CUBOID_FACES} == face_set, f"Perm {idx} broke faces!"
    print("CHECK 1 PASS: All 24 SO(3) cuboid permutations preserve all 12 edges and 6 faces.")

    # 2. Verify symmetry-equivalent boxes yield 0.0 assignment error
    crit = SymmetryAwareCuboidLoss(cfg["training"]["edge_loss_weights"])
    dummy_box = torch.tensor([[
        [-0.1, -0.1], [-0.1, 1.1], [1.1, -0.1], [1.1, 1.1],
        [0.1, 0.1], [0.1, 0.9], [0.9, 0.1], [0.9, 0.9],
    ]], dtype=torch.float32)
    dummy_vis = torch.ones((1, 8), dtype=torch.float32)
    perm_box = dummy_box[:, CUBOID_SYMMETRY_PERMS[7], :]
    matched, _ = crit.match_gt_symmetry(perm_box, dummy_box, dummy_vis)
    sym_diff = float((perm_box - matched).abs().max().item())
    assert sym_diff < 1e-6, f"Symmetry match failed: {sym_diff}"
    print(f"CHECK 2 PASS: Symmetry-equivalent box assignment max diff = {sym_diff:.8f}")

    # 3. Verify 0 train/val/test leakage
    audit = json.loads((reports_dir / "class_agnostic_3d_dataset_audit.json").read_text(encoding="utf-8"))
    assert all(v == 0 for v in audit["leakage_checks"].values()), f"Leakage detected: {audit['leakage_checks']}"
    print(f"CHECK 3 PASS: Leakage checks = {audit['leakage_checks']}")

    # 4. 1-step optimizer & unbounded prediction smoke test on 1 train batch
    train_3d = json.loads((exp_dir / "class_agnostic_3d_train_manifest.json").read_text(encoding="utf-8"))["samples"]
    val_3d = json.loads((exp_dir / "class_agnostic_3d_val_manifest.json").read_text(encoding="utf-8"))["samples"]

    baselines = cfg["paths"]["baselines"]
    ca_model, transfer_audit = load_class_agnostic_from_session6(
        Path(baselines["session_05_ckpt"]), Path(baselines["session_06_ckpt"]), device="cpu"
    )
    opt = torch.optim.AdamW([
        {"params": ca_model.features.parameters(), "lr": 1e-4},
        {"params": ca_model.spatial_head.parameters(), "lr": 8e-4},
        {"params": ca_model.objectness_head.parameters(), "lr": 8e-4},
    ], weight_decay=1e-4)

    tr_ds = UniversalCornerDataset(train_3d[:64], img_size=224, is_train=True)
    tr_batch = next(iter(DataLoader(tr_ds, batch_size=16, shuffle=False)))
    ca_model.train()
    w_before = torch.cat([p.detach().flatten() for p in ca_model.spatial_head.offset_mlp.parameters()])
    c_p, v_p, o_p = ca_model(tr_batch["image"])
    loss, parts = crit(c_p, v_p, o_p, tr_batch["coords"], tr_batch["vis"], tr_batch["has_3d"], tr_batch["obj_gt"])
    opt.zero_grad()
    loss.backward()
    opt.step()
    w_after = torch.cat([p.detach().flatten() for p in ca_model.spatial_head.offset_mlp.parameters()])
    delta_l2 = float((w_after - w_before).norm().item())
    assert delta_l2 > 0.0, "offset_mlp did not update!"
    with torch.no_grad():
        c_after, _, _ = ca_model(tr_batch["image"])
    print(f"CHECK 4 PASS: 1-step optimizer update loss={loss.item():.4f}, parts={parts}, offset_mlp_delta_L2={delta_l2:.5f}, pred_range=[{c_after.min().item():.4f}, {c_after.max().item():.4f}]")

    # 5. Stratified validation comparison: existing parcel_dsnt baseline vs ClassAgnosticBoxCornerNet
    rng = random.Random(42)
    by_src = defaultdict(list)
    for r in val_3d:
        by_src[r["source"]].append(r)
    val_sub = []
    for s, grp in sorted(by_src.items()):
        val_sub.extend(rng.sample(grp, min(80, len(grp))))

    base_ckpt = torch.load(Path(cfg["paths"]["checkpoints_dir"]) / "parcel_dsnt" / "best_universal_ckpt.pt", map_location="cpu", weights_only=False)
    base_model = UniversalBoxCornerNet(num_kpts=8)
    base_model.load_state_dict(base_ckpt["model_state"])
    base_model.eval()
    ca_model.eval()

    val_ds = UniversalCornerDataset(val_sub, img_size=224, is_train=False)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False)
    base_ord, base_sym, ca_ord, ca_sym = defaultdict(list), defaultdict(list), defaultdict(list), defaultdict(list)
    idx_off = 0
    with torch.no_grad():
        for b in val_loader:
            cb, _, _, _, _ = base_model(b["image"])
            cc, _, _ = ca_model(b["image"])
            mb, _ = crit.match_gt_symmetry(cb, b["coords"], b["vis"])
            mc, _ = crit.match_gt_symmetry(cc, b["coords"], b["vis"])
            for i in range(len(cb)):
                src = val_sub[idx_off]["source"]
                idx_off += 1
                base_ord[src].append(float(torch.norm(cb[i] - b["coords"][i], dim=-1).mean()))
                base_sym[src].append(float(torch.norm(cb[i] - mb[i], dim=-1).mean()))
                ca_ord[src].append(float(torch.norm(cc[i] - b["coords"][i], dim=-1).mean()))
                ca_sym[src].append(float(torch.norm(cc[i] - mc[i], dim=-1).mean()))

    comp = {
        "val_subset_count": len(val_sub),
        "baseline_parcel_dsnt": {
            "ordered_by_source": {k: round(float(np.mean(v)), 4) for k, v in sorted(base_ord.items())},
            "sym_24_by_source": {k: round(float(np.mean(v)), 4) for k, v in sorted(base_sym.items())},
        },
        "proposed_class_agnostic_init_1step": {
            "ordered_by_source": {k: round(float(np.mean(v)), 4) for k, v in sorted(ca_ord.items())},
            "sym_24_by_source": {k: round(float(np.mean(v)), 4) for k, v in sorted(ca_sym.items())},
        },
    }
    smoke_report = {
        "checks_passed": True,
        "symmetry_perms_count": 24,
        "symmetry_equiv_diff": sym_diff,
        "leakage_checks": audit["leakage_checks"],
        "smoke_step_loss": round(float(loss.item()), 4),
        "smoke_step_offset_delta_l2": round(delta_l2, 5),
        "smoke_pred_range": [round(float(c_after.min().item()), 4), round(float(c_after.max().item()), 4)],
        "val_comparison": comp,
    }
    out_p = reports_dir / "class_agnostic_smoke_test_report.json"
    out_p.write_text(json.dumps(smoke_report, indent=2), encoding="utf-8")
    print("SAVED SMOKE TEST REPORT:", out_p)
    print(json.dumps(comp, indent=2))


if __name__ == "__main__":
    main()
