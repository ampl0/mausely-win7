#!/usr/bin/env python3
"""Train a tiny lighter 2D -> 3D hand model (non-MediaPipe experiment).

Data: synthetic hands from the mausely kinematic hand model (upstream
training/mausely_train) - 5 gesture classes plus random finger poses. Each
hand gets a random 3D rotation, mirroring, depth scale and RTMPose-like 2D
noise. Input: 42 canonical 2D features. Target: 63 canonical 3D values
(palm length = 1).

Trains two sizes (tiny: 128-128, small: 256-256), reports synthetic
PA-MPJPE, exports ONNX, and saves weights for the Rust bake step.

Run: /tmp/venv-wilor/bin/python train_lifter.py
"""
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from mausely_train import synth_gestures  # noqa: E402
from mausely_train.handmodel import (  # noqa: E402
    FINGERS, HandPose, forward, neutral_variation, random_rotation,
)
from common import axes_2d, features_2d, pa_mpjpe, target_3d  # noqa: E402


def random_poses(n, rng):
    rigid, bones = neutral_variation(n, rng)
    flex = np.radians(rng.uniform(-5, 105, size=(n, 4, 3)))
    abd = np.radians(rng.uniform(-14, 14, size=(n, 4)))
    thumb = np.radians(np.stack([
        rng.uniform(-10, 85, n), rng.uniform(-15, 95, n),
        rng.uniform(-10, 85, n), rng.uniform(-20, 95, n)], axis=1))
    return forward(HandPose(abd=abd, flex=flex, thumb=thumb,
                            rigid_jitter=rigid, bone_scale=bones))


def make_set(n_per_class, n_random, seed):
    rng = np.random.default_rng(seed)
    chunks = []
    for cls in range(5):
        have, parts = 0, []
        while have < n_per_class:
            lm = synth_gestures.sample_class(cls, max(512, int((n_per_class - have) * 1.5)), rng)
            parts.append(lm)
            have += len(lm)
        chunks.append(np.concatenate(parts)[:n_per_class])
    chunks.append(random_poses(n_random, rng))
    lm = np.concatenate(chunks)
    n = len(lm)
    # Augmentation: like MediaPipe/RTMPose errors on real hands.
    x = lm.copy()
    x[:, :, 2] *= rng.uniform(0.7, 1.3, size=(n, 1))
    sq = rng.uniform(size=n) < 0.3
    x[sq, :, 0] *= rng.uniform(0.4, 1.0, size=(int(sq.sum()), 1))
    mir = rng.uniform(size=n) < 0.5
    x[mir, :, 0] *= -1.0
    R = random_rotation(n, rng)
    x = np.einsum("nij,nkj->nki", R, x)
    xy = x[:, :, :2].copy()
    sigma = rng.uniform(0.006, 0.035, size=(n, 1, 1))
    xy += rng.normal(size=xy.shape) * sigma
    big = rng.uniform(size=(n, 21)) < 0.04
    xy += big[..., None] * rng.normal(0.0, 0.06, size=xy.shape)
    feats = np.zeros((n, 42), dtype=np.float32)
    tgts = np.zeros((n, 63), dtype=np.float32)
    for i in range(n):
        feats[i] = features_2d(xy[i])
        uv, flip = axes_2d(xy[i])
        tgts[i] = target_3d(x[i], flip).reshape(-1)
    return feats, tgts


class Net(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(42, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 63),
        )
        self.hidden = hidden

    def forward(self, x):
        return self.net(x)


def train(hidden, x, y, xv, yv, epochs=25, seed=0):
    torch.manual_seed(seed)
    net = Net(hidden)
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    w = torch.tensor([1.0, 1.0, 2.0]).repeat(21)  # depth matters more
    lossf = nn.MSELoss(reduction="none")
    bs = 512
    n = len(x)
    t0 = time.time()
    for ep in range(epochs):
        perm = torch.randperm(n)
        tot = 0.0
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            out = net(x[idx])
            loss = (lossf(out, y[idx]) * w).mean()
            loss.backward()
            opt.step()
            tot += float(loss) * len(idx)
        sched.step()
        if (ep + 1) % 5 == 0 or ep == 0:
            with torch.no_grad():
                pm = net(xv)
                err = np.mean([pa_mpjpe(pm[i].numpy().reshape(21, 3), yv[i].numpy().reshape(21, 3)) for i in range(len(xv))])
            print(f"  hidden {hidden} epoch {ep + 1:2d}: loss {tot / n:.5f}  val PA-MPJPE {err:.2f} mm  ({time.time() - t0:.1f}s)")
    return net


def export_onnx(net, path):
    net.eval()
    dummy = torch.zeros(1, 42)
    torch.onnx.export(net, dummy, path, opset_version=17,
                      input_names=["kp2d"], output_names=["kp3d"],
                      dynamic_axes={"kp2d": {0: "n"}, "kp3d": {0: "n"}})
    return os.path.getsize(path)


def save_weights(net, path):
    with open(path, "w") as f:
        for name, t in net.state_dict().items():
            a = t.detach().numpy().astype(np.float32)
            f.write(f"{name} {' '.join(str(int(d)) for d in a.shape)}\n")
            f.write(" ".join(f"{v:.7g}" for v in a.ravel()) + "\n")


def main():
    print("generating synthetic hands ...")
    t0 = time.time()
    xtr, ytr = make_set(8000, 20000, seed=1)
    xva, yva = make_set(1200, 3000, seed=2)
    print(f"  train {xtr.shape}, val {xva.shape} ({time.time() - t0:.0f}s)")
    xt = torch.from_numpy(xtr)
    yt = torch.from_numpy(ytr)
    xv = torch.from_numpy(xva)
    yv = torch.from_numpy(yva)
    out_dir = os.path.join(HERE, "out")
    os.makedirs(out_dir, exist_ok=True)
    summary = {}
    for hidden in (128, 256):
        print(f"training hidden {hidden} ...")
        net = train(hidden, xt, yt, xv, yv, epochs=25, seed=hidden)
        with torch.no_grad():
            pm = net(xv)
            errs = [pa_mpjpe(pm[i].numpy().reshape(21, 3), yva[i].reshape(21, 3)) for i in range(len(xva))]
        nparams = sum(p.numel() for p in net.parameters())
        onnx_path = os.path.join(out_dir, f"hand_lifter_{hidden}.onnx")
        size = export_onnx(net, onnx_path)
        save_weights(net, os.path.join(out_dir, f"hand_lifter_{hidden}.w.txt"))
        summary[hidden] = {"params": nparams, "val_pa_mpjpe_mm": round(float(np.mean(errs)), 2),
                           "onnx_bytes": size}
        print(f"  hidden {hidden}: params {nparams}, val PA-MPJPE {np.mean(errs):.2f} mm, onnx {size / 1024:.1f} KB")
        with open(os.path.join(out_dir, "metrics.txt"), "a") as f:
            f.write(f"hidden={hidden} params={nparams} val_pa_mpjpe_mm={np.mean(errs):.3f} onnx_bytes={size}\n")
    print("done")


if __name__ == "__main__":
    main()
