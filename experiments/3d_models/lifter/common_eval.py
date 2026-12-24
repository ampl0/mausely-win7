"""Shared helpers for the tiny 2D -> 3D hand lifter experiment.

Input: 21 2D keypoints (pixels or palm units). Output: 21 3D points in a
canonical hand frame (palm length = 1, y to the middle knuckle, x to the
index side, z = depth). Everything is mirror-invariant, so left and right
hands use the same network.
"""
import numpy as np


def axes_2d(xy):
    """Canonical 2D frame from 21 (x, y) points. Returns (uv, flip) where uv
    are coordinates in the frame (palm = 1, wrist at 0, y to joint 9, x to
    the index side) and flip = +1 / -1 used for x."""
    p = xy - xy[0]
    v = p[9]
    n = float(np.hypot(v[0], v[1]))
    if n < 1e-6:
        n = 1e-6
    ux, uy = v[0] / n, v[1] / n            # new y axis (towards middle knuckle)
    ax, ay = uy, -ux                        # new x axis (one of the two sides)
    x = p[:, 0] * ax + p[:, 1] * ay
    y = p[:, 0] * ux + p[:, 1] * uy
    # Put the index knuckle (5) on the +x side: index is next to the thumb.
    flip = 1.0 if (x[5] - x[17]) >= 0.0 else -1.0
    uv = np.stack([x * flip / n, y / n], axis=1)
    return uv.astype(np.float32), flip


def features_2d(xy):
    """42 features: canonical 2D positions (wrist at 0,0, palm = 1)."""
    uv, _ = axes_2d(np.asarray(xy, dtype=np.float64))
    return uv.reshape(-1).astype(np.float32)


def target_3d(xyz, flip):
    """Canonical 3D target (palm length = 1) using the same 2D axes as the
    input. `flip` comes from axes_2d of the 2D keypoints."""
    p = xyz - xyz[0]
    v = p[9]
    n = float(np.hypot(v[0], v[1]))
    if n < 1e-6:
        n = 1e-6
    ux, uy = v[0] / n, v[1] / n
    ax, ay = uy, -ux
    x = (p[:, 0] * ax + p[:, 1] * ay) * flip
    y = p[:, 0] * ux + p[:, 1] * uy
    palm3d = float(np.linalg.norm(p[9]))
    if palm3d < 1e-6:
        palm3d = 1e-6
    out = np.stack([x, y, p[:, 2]], axis=1) / palm3d
    return out.astype(np.float32)


def pa_mpjpe(pred, gt, palm_m=0.095):
    """Procrustes-aligned mean per-joint error in millimetres (similarity
    alignment: rotation + uniform scale + translation; pred, gt in palm units)."""
    a = np.asarray(pred, dtype=np.float64)
    b = np.asarray(gt, dtype=np.float64)
    a = a - a.mean(0)
    b = b - b.mean(0)
    sa = np.sqrt((a ** 2).sum())
    sb = np.sqrt((b ** 2).sum())
    if sa < 1e-9 or sb < 1e-9:
        return float("nan")
    a = a * (sb / sa)  # scale pred to gt size (scale-invariant)
    u, _, vt = np.linalg.svd(a.T @ b)
    d = np.sign(np.linalg.det(u @ vt))
    R = u @ np.diag([1.0, 1.0, d]) @ vt
    err = np.linalg.norm(a @ R - b, axis=1).mean()
    return float(err * palm_m / sb * 1000.0)
