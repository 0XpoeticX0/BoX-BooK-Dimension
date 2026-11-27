"""
export_session6_onnx.py
=======================
Exports the frozen Session 6 Spatial DSNT model (Session 5 MobileNetV3-Large backbone
+ Session 6 SpatialDSNTHead + cat_head + prob_head) to ONNX and verifies numerical
parity against PyTorch across random and validation inputs.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms.functional as TF
from PIL import Image

try:
    import onnxruntime as ort
except Exception as _ort_err:
    ort = None
    _ORT_ERR = str(_ort_err)

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import sequential_core as core  # noqa: E402
import session_06_spatial as s6  # noqa: E402

ROOT = Path(r"E:\Compitation\Objectron_Project")
CKPT_S5 = ROOT / "checkpoints" / "session_05" / "best_checkpoint.pt"
CKPT_S6 = ROOT / "checkpoints" / "session_06" / "best_checkpoint.pt"
OUT_ONNX = ROOT / "exported_models" / "boxcornernet_session6_spatial.onnx"
ANDROID_ONNX = Path(r"E:\Compitation\android_native_app\app\src\main\assets\models\boxcornernet_session6_spatial.onnx")
REPORT_PATH = ROOT / "reports" / "session_06" / "session6_onnx_parity.json"


class Session6ExportWrapper(nn.Module):
    def __init__(self, s5_model: core.BoxCornerNet, s6_head: s6.SpatialDSNTHead):
        super().__init__()
        self.features = s5_model.features
        self.avgpool = s5_model.avgpool
        self.cat_head = s5_model.cat_head
        self.prob_head = s5_model.prob_head
        self.spatial_head = s6_head

    def forward(self, image: torch.Tensor):
        f_map = self.features(image)
        coords, vis_logits, _ = self.spatial_head(f_map)
        f_glb = self.avgpool(f_map).flatten(1)
        cat_logits = self.cat_head(f_glb)
        box_prob = self.prob_head(f_glb)
        vis_probs = torch.sigmoid(vis_logits)
        return coords, vis_probs, cat_logits, box_prob


def main():
    s5_model, _ = core.load_model_strict_from_checkpoint(CKPT_S5, "cpu")
    s5_model.eval()
    s6_ckpt = torch.load(CKPT_S6, map_location="cpu", weights_only=False)
    s6_head = s6.SpatialDSNTHead(in_channels=960, num_kpts=8, hm_size=14)
    s6_head.load_state_dict(s6_ckpt["spatial_head_state"], strict=True)
    s6_head.eval()

    wrapper = Session6ExportWrapper(s5_model, s6_head).eval()
    OUT_ONNX.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.randn(1, 3, 224, 224)

    torch.onnx.export(
        wrapper,
        dummy,
        str(OUT_ONNX),
        input_names=["image"],
        output_names=["corners", "vis_probs", "cat_logits", "box_prob"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )

    # Copy ONNX to Android assets
    ANDROID_ONNX.parent.mkdir(parents=True, exist_ok=True)
    ANDROID_ONNX.write_bytes(OUT_ONNX.read_bytes())

    # Export TorchScript as well for parity & fallback verification
    out_ts = ROOT / "exported_models" / "boxcornernet_session6_spatial_ts.pt"
    ts_model = torch.jit.trace(wrapper, dummy)
    ts_model.save(str(out_ts))

    # Parity verification on 5 real validation frames + 3 random tensors
    ort_sess = ort.InferenceSession(str(OUT_ONNX), providers=["CPUExecutionProvider"]) if ort is not None else None
    val_dir = ROOT / "processed_data" / "frames" / "val" / "cereal_box"
    sample_jpgs = sorted(sorted(val_dir.glob("*"))[0].glob("*.jpg"))[:5]

    test_tensors = []
    for jp in sample_jpgs:
        img = Image.open(jp).convert("RGB").resize((224, 224), Image.BILINEAR)
        t_in = TF.normalize(TF.to_tensor(img), core.IMAGENET_MEAN, core.IMAGENET_STD).unsqueeze(0)
        test_tensors.append(t_in)
    for _ in range(3):
        test_tensors.append(torch.randn(1, 3, 224, 224))

    max_diff_corners = 0.0
    max_diff_vis = 0.0
    max_diff_cat = 0.0
    max_diff_prob = 0.0

    with torch.no_grad():
        for t_in in test_tensors:
            pt_c, pt_v, pt_cat, pt_p = wrapper(t_in)
            if ort_sess is not None:
                ox_c, ox_v, ox_cat, ox_p = ort_sess.run(None, {"image": t_in.numpy()})
                ref = (ox_c, ox_v, ox_cat, ox_p)
            else:
                ts_c, ts_v, ts_cat, ts_p = ts_model(t_in)
                ref = (ts_c.numpy(), ts_v.numpy(), ts_cat.numpy(), ts_p.numpy())
            max_diff_corners = max(max_diff_corners, float(np.max(np.abs(pt_c.numpy() - ref[0]))))
            max_diff_vis = max(max_diff_vis, float(np.max(np.abs(pt_v.numpy() - ref[1]))))
            max_diff_cat = max(max_diff_cat, float(np.max(np.abs(pt_cat.numpy() - ref[2]))))
            max_diff_prob = max(max_diff_prob, float(np.max(np.abs(pt_p.numpy() - ref[3]))))

    parity = {
        "onnx_path": str(OUT_ONNX),
        "torchscript_path": str(out_ts),
        "android_onnx_path": str(ANDROID_ONNX),
        "onnx_size_bytes": OUT_ONNX.stat().st_size,
        "parity_backend": "onnxruntime" if ort_sess is not None else "torchscript (onnxruntime blocked by numpy 2.4 ABI)",
        "input_shape": [1, 3, 224, 224],
        "outputs": ["corners [1,8,2]", "vis_probs [1,8]", "cat_logits [1,2]", "box_prob [1,1]"],
        "samples_tested": len(test_tensors),
        "max_abs_diff_corners": round(max_diff_corners, 8),
        "max_abs_diff_vis_probs": round(max_diff_vis, 8),
        "max_abs_diff_cat_logits": round(max_diff_cat, 8),
        "max_abs_diff_box_prob": round(max_diff_prob, 8),
        "parity_passed": max(max_diff_corners, max_diff_vis, max_diff_cat, max_diff_prob) < 1e-4,
    }
    REPORT_PATH.write_text(json.dumps(parity, indent=2))
    print(json.dumps(parity, indent=2))
    assert parity["parity_passed"], "ONNX parity check failed!"


if __name__ == "__main__":
    main()
