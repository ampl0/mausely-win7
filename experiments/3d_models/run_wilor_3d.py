#!/usr/bin/env python3
"""Non-MediaPipe, 3D hand model: WiLoR (YOLO hand detector + ViT + MANO).

Experiment for the `experimental/3d-non-mediapipe` branch.
WiLoR (warmshao/WiLoR-mini, rolpotamias/WiLoR) is a 3D hand model: the
network gives camera-relative 3D keypoints (metres), MANO vertices and 2D
projection. It is NOT MediaPipe.

It is HEAVY: PyTorch, ~2.6 GB of weights, ~3-4 s per image on CPU.
Not for the Windows 7 EXE. This script shows the 3D output of a
non-MediaPipe model on the same test photos.

Setup (CPU):
    pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
    pip install timm einops "ultralytics==8.1.34" huggingface_hub scikit-image roma smplx==0.1.28 opencv-python-headless dill pandas
    git clone --depth 1 https://github.com/warmshao/WiLoR-mini wilor-mini
    (chumpy does not build on new Python; the small pure-NumPy shim in
     wilor_shim/chumpy replaces it - MANO_RIGHT.pkl only needs arrays.)
    python run_wilor_3d.py <image.jpg> ... [--out results/wilor_3d.json]
Weights come from Hugging Face (warmshao/WiLoR-mini) on the first run,
into $WILOR_DIR (default /tmp/wilor_pretrained, about 2.6 GB).
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for cand in ("wilor-mini", os.path.join(HERE, "wilor-mini"), "/tmp/wilor-mini-src"):
    if os.path.isdir(os.path.join(cand, "wilor_mini")):
        sys.path.insert(0, cand)
        break
# Pure-NumPy stand-in for chumpy (MANO_RIGHT.pkl stores its arrays as chumpy objects).
shim = os.path.join(HERE, "wilor_shim")
if os.path.isdir(os.path.join(shim, "chumpy")) and shim not in sys.path:
    sys.path.insert(0, shim)

import cv2  # noqa: E402
import torch  # noqa: E402
from wilor_mini.pipelines.wilor_hand_pose3d_estimation_pipeline import (  # noqa: E402
    WiLorHandPose3dEstimationPipeline,
)


def main():
    args = sys.argv[1:]
    out_path = None
    if "--out" in args:
        i = args.index("--out")
        out_path = args[i + 1]
        args = args[:i] + args[i + 2:]
    if not args:
        print(__doc__)
        return 2
    torch.set_num_threads(os.cpu_count() or 4)
    t0 = time.time()
    pipe = WiLorHandPose3dEstimationPipeline(
        device=torch.device("cpu"),
        dtype=torch.float32,
        verbose=False,
        wilor_pretrained_dir=os.environ.get("WILOR_DIR", "/tmp/wilor_pretrained"),
    )
    load_s = time.time() - t0
    results = {
        "model": {
            "name": "WiLoR (warmshao/WiLoR-mini): YOLO hand detector + ViT + MANO",
            "license": "see rolpotamias/WiLoR (MANO license applies)",
            "source": "https://github.com/rolpotamias/WiLoR",
            "tags": ["3d", "non-mediapipe", "mano", "heavy"],
        },
        "load_s": round(load_s, 1),
        "images": {},
    }
    for path in args:
        img = cv2.imread(path)
        if img is None:
            print(f"{path}: cannot read")
            continue
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        t = time.perf_counter()
        outs = pipe.predict(rgb, hand_conf=0.3)
        ms = (time.perf_counter() - t) * 1000.0
        entry = {"shape": [int(img.shape[1]), int(img.shape[0])], "ms": round(ms, 0), "hands": []}
        for o in outs:
            wp = o.get("wilor_preds", {})
            live = lambda k: wp.get(k, wp.get(k + "_obj", None))  # noqa: E731
            k3 = live("pred_keypoints_3d")
            k2 = live("pred_keypoints_2d")
            vv = live("pred_vertices")
            k3 = k3[0] if k3 is not None else None
            k2 = k2[0] if k2 is not None else None
            vv = vv[0] if vv is not None else None
            h = {
                "is_right": bool(o.get("is_right")),
                "keypoints_3d_m": np.round(k3, 4).tolist() if k3 is not None else None,
                "keypoints_2d_px": np.round(k2, 1).tolist() if k2 is not None else None,
                "vertices": int(len(vv)) if vv is not None else 0,
            }
            if k3 is not None and len(k3) >= 21:
                palm = float(np.linalg.norm(k3[9] - k3[0]))
                h["wrist3d_m"] = np.round(k3[0], 4).tolist()
                h["palm_len_m"] = round(palm, 4)
                h["index_tip3d_m"] = np.round(k3[8], 4).tolist()
                h["depth_range_m"] = round(float(k3[:, 2].max() - k3[:, 2].min()), 4)
            entry["hands"].append(h)
        results["images"][path] = entry
        if entry["hands"]:
            h = entry["hands"][0]
            print(f"{path}: {len(entry['hands'])} hand(s), {entry['ms']:.0f} ms, right={h['is_right']}, "
                  f"palm={h.get('palm_len_m')} m, depth_range={h.get('depth_range_m')} m, verts={h['vertices']}")
            print(f"  wrist3d={h.get('wrist3d_m')} index_tip3d={h.get('index_tip3d_m')}")
        else:
            print(f"{path}: no hand, {entry['ms']:.0f} ms")
    if out_path:
        with open(out_path, "w") as f:
            json.dump(results, f, indent=1)
        print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
