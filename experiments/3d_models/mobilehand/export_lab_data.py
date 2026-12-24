#!/usr/bin/env python3
"""Export data for the Rust `mausely-lab` test GUI and its parity example.

Creates (in exp/labdata/):
  mano_right.bin     - MANO_RIGHT.pkl numbers in a flat binary for Rust
                       (V, shapedirs, posedirs, J_regressor, weights, kintree,
                        Z pose-to-axis-angle matrix, fingertip verts, remap).
                       Not committed: MANO is license-gated; run this yourself.
  mobilehand_net.onnx - copy of the 5.55 MB MobileHand encoder+regressor.
  crop_<name>.f32    - 3x224x224 RGB [0,1] float32 for each test photo.
  expected.txt       - 39 params + 21x3 joints (mm) from PyTorch for parity.

Run with MOBILEHAND_DIR=/tmp/mobilehand:
    python export_lab_data.py
"""
import json
import os
import shutil
import struct
import sys
import types

import cv2
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
MOBILEHAND = os.environ.get("MOBILEHAND_DIR", "/tmp/mobilehand")
OUT = os.path.join(os.path.dirname(EXP), "labdata")
os.makedirs(OUT, exist_ok=True)
for shim in (os.path.join(EXP, "3d_models", "wilor_shim"), os.path.join(EXP, "wilor_shim")):
    if os.path.isdir(os.path.join(shim, "chumpy")):
        sys.path.insert(0, shim)
        break
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(MOBILEHAND, "code"))
os.chdir(os.path.join(MOBILEHAND, "code"))
from utils_mpi_model import MANO  # noqa: E402
from utils_neural_network import HMR  # noqa: E402
from run_mobilehand import crop_hand  # noqa: E402


def export_mano():
    m = MANO()
    V = m.V_.numpy().astype("<f4")               # (778,3)
    S = m.S_.numpy().astype("<f4")               # (778,3,10)
    P = m.P_.numpy().astype("<f4")               # (135,2334)
    J = m.J_.numpy().astype("<f4")               # (16,778)
    W = m.W_.numpy().astype("<f4")               # (778,16)
    K = m.K_.numpy().astype("<i4")               # (16)
    Z = m.Z_.numpy().astype("<f4")               # (23,45)
    ft = m.fingertip_vert.numpy().astype("<i4")  # (5)
    rm = np.array(m.remap_joint, dtype="<i4")    # (21)
    with open(os.path.join(OUT, "mano_right.bin"), "wb") as f:
        f.write(b"MNH1")
        f.write(struct.pack("<7I", 778, 16, 10, 16, 135, 23, 45))
        for a in (V, S, P, J, W, K, Z, ft, rm):
            f.write(a.tobytes())
    print("mano_right.bin", os.path.getsize(os.path.join(OUT, "mano_right.bin")), "bytes")


def export_photos():
    rt = json.load(open(os.path.join(EXP, "results", "rtmpose_hand.json")))
    arg = types.SimpleNamespace(data="freihand", cuda=False, mode="image")
    model = HMR(arg)
    model.load_state_dict(torch.load(os.path.join(MOBILEHAND, "model", "hmr_model_freihand_auc.pth"),
                                     map_location="cpu", weights_only=False))
    model.eval()
    lines = []
    for name in rt["images"]:
        kp2d = np.array(rt["images"][name]["hands"][0]["keypoints_px"], dtype=np.float64)
        base = os.path.basename(name)
        img = cv2.imread(os.path.join(os.path.dirname(EXP), "mausely-win7", "assets", "testimages", base))
        crop = crop_hand(img, kp2d)
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        chw = rgb.transpose(2, 0, 1).astype(np.float32)  # (3,224,224)
        with open(os.path.join(OUT, f"crop_{base}.f32"), "wb") as f:
            f.write(chw.tobytes())
        x = torch.from_numpy(chw)[None]
        with torch.no_grad():
            keypt, joint, vert, ang, param = model(x)
        params = param[0].numpy().astype(np.float32)
        joints = joint[0].numpy().astype(np.float32)  # mm, relative to joint 9
        lines.append(base + " " + " ".join(f"{v:.6g}" for v in params) + " "
                     + " ".join(f"{v:.4f}" for v in joints.reshape(-1)))
    with open(os.path.join(OUT, "expected.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    src = os.path.join(EXP, "results", "mobilehand_net.onnx")
    if os.path.exists(src):
        shutil.copy(src, os.path.join(OUT, "mobilehand_net.onnx"))
    print("crops + expected.txt written to", OUT)


if __name__ == "__main__":
    export_mano()
    export_photos()
