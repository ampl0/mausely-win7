#!/usr/bin/env python3
"""Optimize / measure MobileHand's neural part (non-MediaPipe 3D, ONNX).

Tests on the 3 test photos:
  - input size 224 (native), 160, 128 (MobileNetV3 has a global pool, so the
    input size can change),
  - INT8 dynamic quantization,
  - latency in onnxruntime (CPU) and PA-MPJPE vs WiLoR 3D (MANO from params).

Run after run_mobilehand.py (needs results/mobilehand_net.onnx and results/*.json).
"""
import json
import os
import sys
import time
import types

import cv2
import numpy as np
import onnxruntime as ort
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
RESULTS = os.path.join(EXP, "results")
MOBILEHAND = os.environ.get("MOBILEHAND_DIR", "/tmp/mobilehand")
for shim in (os.path.join(EXP, "3d_models", "wilor_shim"), os.path.join(EXP, "wilor_shim")):
    if os.path.isdir(os.path.join(shim, "chumpy")):
        sys.path.insert(0, shim)
        break
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(MOBILEHAND, "code"))
os.chdir(os.path.join(MOBILEHAND, "code"))
from utils_neural_network import HMR  # noqa: E402
from run_mobilehand import crop_hand  # noqa: E402
from common_eval import pa_mpjpe  # noqa: E402


def main():
    rt = json.load(open(os.path.join(RESULTS, "rtmpose_hand.json")))
    wl = json.load(open(os.path.join(RESULTS, "wilor_3d.json")))
    torch.set_num_threads(os.cpu_count() or 4)
    arg = types.SimpleNamespace(data="freihand", cuda=False, mode="image")
    model = HMR(arg)
    model.load_state_dict(torch.load(os.path.join(MOBILEHAND, "model", "hmr_model_freihand_auc.pth"),
                                     map_location="cpu", weights_only=False))
    model.eval()

    onnx_path = os.path.join(RESULTS, "mobilehand_net_dyn.onnx")

    class Net(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.encoder = m.encoder
            self.regressor = m.regressor

        def forward(self, img):
            return self.regressor(self.encoder(img))[-1]

    torch.onnx.export(Net(model).eval(), torch.zeros(1, 3, 224, 224), onnx_path, opset_version=17,
                      input_names=["image"], output_names=["params"],
                      dynamic_axes={"image": {0: "n", 2: "h", 3: "w"}, "params": {0: "n"}})
    from onnxruntime.quantization import QuantType, quantize_dynamic
    int8_path = os.path.join(RESULTS, "mobilehand_net_int8.onnx")
    quantize_dynamic(onnx_path, int8_path, weight_type=QuantType.QInt8)

    out = {"note": "neutral network part only (encoder + regressor); MANO layer not timed here",
           "results": {}}
    for size in (224, 160, 128):
        for tag, path in (("fp32", onnx_path), ("int8", int8_path)):
            if tag == "int8" and size != 224:
                continue
            sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
            errs, times = [], []
            for name in rt["images"]:
                kp2d = np.array(rt["images"][name]["hands"][0]["keypoints_px"], dtype=np.float64)
                img = cv2.imread(os.path.join(EXP, "..", "mausely-win7", "assets", "testimages", os.path.basename(name)))
                crop = crop_hand(img, kp2d)
                crop = cv2.resize(crop, (size, size), interpolation=cv2.INTER_LINEAR)
                x = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32).transpose(2, 0, 1)[None] / 255.0
                ts = []
                for _ in range(30):
                    t0 = time.perf_counter()
                    params = sess.run(None, {"image": x})[0]
                    ts.append((time.perf_counter() - t0) * 1000.0)
                times.append(float(np.median(ts)))
                with torch.no_grad():
                    _k, joint, _v, _a = model.compute_results(torch.from_numpy(params).float())
                j = joint[0].numpy().astype(np.float64)
                palm = float(np.linalg.norm(j[9] - j[0]))
                w3 = np.array(wl["images"][name]["hands"][0]["keypoints_3d_m"], dtype=np.float64)
                w3n = (w3 - w3[0]) / wl["images"][name]["hands"][0]["palm_len_m"]
                errs.append(pa_mpjpe(j / palm, w3n, 0.095))
            key = f"{size}_{tag}"
            out["results"][key] = {
                "onnx_bytes": os.path.getsize(path),
                "ms_net": round(float(np.mean(times)), 2),
                "pa_mpjpe_mm_vs_wilor": round(float(np.mean(errs)), 2),
            }
            print(f"{key}: {out['results'][key]['onnx_bytes'] / 1e6:.2f} MB, "
                  f"{out['results'][key]['ms_net']} ms net, PA-MPJPE {out['results'][key]['pa_mpjpe_mm_vs_wilor']} mm")
    with open(os.path.join(RESULTS, "mobilehand_optimize.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("wrote results/mobilehand_optimize.json")


if __name__ == "__main__":
    main()
