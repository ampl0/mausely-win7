#!/usr/bin/env python3
"""MobileHand (non-MediaPipe, lightweight 3D hand model) on the test photos.

MobileHand (gmntu/mobilehand, ICONIP 2020): MobileNetV3-small encoder + a
3-step iterative regressor -> MANO hand parameters (shape 10, pose 23, global
rotation 3, scale 1, translation 2) -> 21 3D joints + 778 mesh vertices.
Claimed >75 Hz on CPU. Weights: hmr_model_freihand_auc.pth (15 MB).

NOT MediaPipe. Runs in PyTorch CPU. This script:
  - crops the hand around RTMPose 2D keypoints (results/rtmpose_hand.json),
  - runs MobileHand and times it,
  - compares the 3D joints with WiLoR (results/wilor_3d.json) using PA-MPJPE,
  - exports the neural part (encoder + regressor) to ONNX and times it.

Setup:
    git clone --depth 1 https://github.com/gmntu/mobilehand /tmp/mobilehand
    cp MANO_RIGHT.pkl /tmp/mobilehand/model/   (from WiLoR or the MANO site)
    pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
    pip install onnx onnxruntime opencv-python-headless dill
    python run_mobilehand.py [--out results/mobilehand.json]
"""
import json
import os
import sys
import time
import types

import cv2
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
RESULTS = os.path.join(EXP, "results")
MOBILEHAND = os.environ.get("MOBILEHAND_DIR", "/tmp/mobilehand")

# chumpy stand-in for MANO_RIGHT.pkl (see experiments/3d_models/wilor_shim)
for shim in (os.path.join(EXP, "3d_models", "wilor_shim"), os.path.join(EXP, "wilor_shim")):
    if os.path.isdir(os.path.join(shim, "chumpy")):
        sys.path.insert(0, shim)
        break
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(MOBILEHAND, "code"))
os.chdir(os.path.join(MOBILEHAND, "code"))

from utils_neural_network import HMR  # noqa: E402
from common_eval import pa_mpjpe  # noqa: E402


def crop_hand(img, kp2d, margin=0.25):
    x1, y1 = kp2d.min(0)
    x2, y2 = kp2d.max(0)
    w, h = x2 - x1, y2 - y1
    m = margin * max(w, h)
    x1, y1, x2, y2 = x1 - m, y1 - m, x2 + m, y2 + m
    side = max(x2 - x1, y2 - y1)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    x1, y1 = int(round(cx - side / 2)), int(round(cy - side / 2))
    x2, y2 = x1 + int(round(side)), y1 + int(round(side))
    pad = max(0, -x1, -y1, x2 - img.shape[1], y2 - img.shape[0])
    if pad > 0:
        img = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT)
        x1 += pad
        y1 += pad
        x2 += pad
        y2 += pad
    crop = img[y1:y2, x1:x2]
    return cv2.resize(crop, (224, 224), interpolation=cv2.INTER_LINEAR)


def main():
    out_path = os.path.join(RESULTS, "mobilehand.json")
    args = sys.argv[1:]
    if "--out" in args:
        out_path = args[args.index("--out") + 1]
    rt = json.load(open(os.path.join(RESULTS, "rtmpose_hand.json")))
    wl = json.load(open(os.path.join(RESULTS, "wilor_3d.json")))
    torch.set_num_threads(os.cpu_count() or 4)
    arg = types.SimpleNamespace(data="freihand", cuda=False, mode="image")
    t0 = time.time()
    model = HMR(arg)
    state = torch.load(os.path.join(MOBILEHAND, "model", "hmr_model_freihand_auc.pth"),
                       map_location="cpu", weights_only=False)
    model.load_state_dict(state)
    model.eval()
    load_s = time.time() - t0
    res = {
        "model": {
            "name": "MobileHand (gmntu/mobilehand, ICONIP 2020): MobileNetV3-small + 3-step regressor + MANO",
            "weights": "hmr_model_freihand_auc.pth 15.2 MB (freihand_AUC, right hand)",
            "license": "no LICENSE file in the GitHub repo (research code); weights are not copied to this repo",
            "source": "https://github.com/gmntu/mobilehand",
        },
        "load_s": round(load_s, 1),
        "images": {},
    }
    errs, times = [], []
    for name in rt["images"]:
        kp2d = np.array(rt["images"][name]["hands"][0]["keypoints_px"], dtype=np.float64)
        img = cv2.imread(name) if os.path.exists(name) else None
        if img is None:
            img = cv2.imread(os.path.join(EXP, "..", "mausely-win7", "assets", "testimages", os.path.basename(name)))
        crop = crop_hand(img, kp2d)
        x = torch.from_numpy(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32)).permute(2, 0, 1) / 255.0
        x = x.unsqueeze(0)
        t = []
        for _ in range(3):
            ts = time.perf_counter()
            with torch.no_grad():
                keypt, joint, vert, ang, param = model(x)
            t.append((time.perf_counter() - ts) * 1000.0)
        ms = float(np.median(t))
        times.append(ms)
        j = joint[0].numpy().astype(np.float64)  # mm, relative to middle MCP
        v = vert[0].numpy().astype(np.float64)
        # Back to a wrist-relative frame (joint 9 was subtracted in compute_results).
        j = j - j[0] + j[0]  # already wrist at j[0] after subtracting j[9]? keep as is, Procrustes handles it
        palm = float(np.linalg.norm(j[9] - j[0]))
        w3 = np.array(wl["images"][name]["hands"][0]["keypoints_3d_m"], dtype=np.float64)
        w_palm = wl["images"][name]["hands"][0]["palm_len_m"]
        w3n = (w3 - w3[0]) / w_palm  # palm units
        # PA-MPJPE with palm 95 mm (both in palm units -> use palm = 1.0 * 95 mm)
        pred_n = j / max(palm, 1e-6)
        err = pa_mpjpe(pred_n, w3n, 0.095)
        errs.append(err)
        res["images"][name] = {
            "ms": round(ms, 1),
            "palm_mm": round(palm, 1),
            "pa_mpjpe_mm_vs_wilor": round(err, 2),
            "joints3d_mm": np.round(j, 1).tolist(),
            "vertices": int(len(v)),
            "keypoints2d_px": np.round(keypt[0].numpy(), 1).tolist(),
        }
        print(f"{os.path.basename(name)}: {ms:.1f} ms, palm {palm:.1f} mm, PA-MPJPE vs WiLoR {err:.2f} mm")
    res["pa_mpjpe_mm_mean"] = round(float(np.mean(errs)), 2)
    res["ms_mean"] = round(float(np.mean(times)), 1)
    print(f"mean: {res['ms_mean']} ms, PA-MPJPE {res['pa_mpjpe_mm_mean']} mm")

    # Export the neural part (encoder + iterative regressor) to ONNX.
    class Net(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.encoder = m.encoder
            self.regressor = m.regressor

        def forward(self, img):
            return self.regressor(self.encoder(img))[-1]

    try:
        net = Net(model).eval()
        onnx_path = os.path.join(RESULTS, "mobilehand_net.onnx")
        torch.onnx.export(net, torch.zeros(1, 3, 224, 224), onnx_path, opset_version=17,
                          input_names=["image"], output_names=["params"],
                          dynamic_axes={"image": {0: "n"}, "params": {0: "n"}})
        import onnxruntime as ort
        sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        t = []
        for _ in range(20):
            ts = time.perf_counter()
            sess.run(None, {"image": np.zeros((1, 3, 224, 224), np.float32)})
            t.append((time.perf_counter() - ts) * 1000.0)
        res["onnx_net"] = {"bytes": os.path.getsize(onnx_path), "ms": round(float(np.median(t)), 1)}
        print(f"ONNX net (encoder+regressor): {os.path.getsize(onnx_path) / 1e6:.1f} MB, {res['onnx_net']['ms']} ms")
    except Exception as e:  # noqa: BLE001
        print("ONNX export failed:", e)
        res["onnx_net_error"] = str(e)

    with open(out_path, "w") as f:
        json.dump(res, f, indent=1)
    print("wrote", out_path)


if __name__ == "__main__":
    main()
