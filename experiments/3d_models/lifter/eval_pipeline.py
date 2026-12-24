#!/usr/bin/env python3
"""Evaluate the tiny 2D -> 3D lifter on the 3 real test photos.

2D input: 21 keypoints from RTMPose-m hand (non-MediaPipe, results/rtmpose_hand.json).
3D reference: WiLoR-mini camera-frame 3D keypoints (results/wilor_3d.json).
Metric: Procrustes-aligned mean per-joint error in mm (palm = 0.095 m).
Also times the ONNX model and exports INT8 dynamic quantization.
"""
import json
import os
import sys
import time

import numpy as np
import onnxruntime as ort

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import features_2d, pa_mpjpe  # noqa: E402

EXP = os.path.dirname(HERE)
R = os.path.join(EXP, "results")


def canonical_from_2d(xy):
    f = features_2d(xy)
    uv = f.reshape(21, 2)
    return uv


def main():
    rt = json.load(open(os.path.join(R, "rtmpose_hand.json")))
    wl = json.load(open(os.path.join(R, "wilor_3d.json")))
    out = {"metric": "PA-MPJPE mm (palm 0.095 m), reference = WiLoR-mini 3D", "models": {}}
    names = list(rt["images"].keys())

    # Baseline: 2D keypoints with zero depth (what a 2D-only model gives).
    base_errs = []
    for name in names:
        k2 = np.array(rt["images"][name]["hands"][0]["keypoints_px"], dtype=np.float64)
        uv = canonical_from_2d(k2)
        w3 = np.array(wl["images"][name]["hands"][0]["keypoints_3d_m"], dtype=np.float64)
        palm = wl["images"][name]["hands"][0]["palm_len_m"]
        w3n = (w3 - w3[0]) / palm
        pred = np.concatenate([uv, np.zeros((21, 1))], axis=1)
        base_errs.append(pa_mpjpe(pred, w3n, 0.095))
    out["baseline_2d_zero_depth_mm"] = round(float(np.mean(base_errs)), 2)
    print(f"baseline (2D, z=0): {out['baseline_2d_zero_depth_mm']} mm")

    for hidden in (128, 256):
        path = os.path.join(HERE, "out", f"hand_lifter_{hidden}.onnx")
        sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        size = os.path.getsize(path)
        errs, preds, times = [], {}, []
        for name in names:
            k2 = np.array(rt["images"][name]["hands"][0]["keypoints_px"], dtype=np.float64)
            f = features_2d(k2)[None, :].astype(np.float32)
            t = []
            for _ in range(100):
                t0 = time.perf_counter()
                y = sess.run(None, {"kp2d": f})[0][0]
                t.append((time.perf_counter() - t0) * 1000.0)
            times.append(float(np.median(t)))
            p3 = y.reshape(21, 3).astype(np.float64)
            w3 = np.array(wl["images"][name]["hands"][0]["keypoints_3d_m"], dtype=np.float64)
            palm = wl["images"][name]["hands"][0]["palm_len_m"]
            w3n = (w3 - w3[0]) / palm
            err = pa_mpjpe(p3, w3n, 0.095)
            errs.append(err)
            depth_pred = float(p3[:, 2].max() - p3[:, 2].min())
            depth_ref = float(w3n[:, 2].max() - w3n[:, 2].min())
            preds[name] = {
                "pa_mpjpe_mm": round(err, 2),
                "pred_depth_range_palm": round(depth_pred, 3),
                "wilor_depth_range_palm": round(depth_ref, 3),
                "pred_index_palm": round(float(np.linalg.norm(p3[8] - p3[0])), 3),
                "wilor_index_palm": round(float(np.linalg.norm(w3n[8] - w3n[0])), 3),
                "kp3d_palm": np.round(p3, 4).tolist(),
            }
            print(f"hidden {hidden} {os.path.basename(name)}: PA-MPJPE {err:.2f} mm, "
                  f"depth range pred {depth_pred:.2f} vs WiLoR {depth_ref:.2f} palm, "
                  f"index palm pred {preds[name]['pred_index_palm']} vs {preds[name]['wilor_index_palm']}")
        out["models"][hidden] = {
            "onnx_bytes": size,
            "onnx_ms": round(float(np.mean(times)), 3),
            "pa_mpjpe_mm_mean": round(float(np.mean(errs)), 2),
            "images": preds,
        }
        print(f"hidden {hidden}: {size / 1024:.1f} KB, {np.mean(times):.3f} ms per call, mean PA-MPJPE {np.mean(errs):.2f} mm")

    # INT8 dynamic quantization of the 128 model (size / speed / accuracy).
    try:
        from onnxruntime.quantization import quantize_dynamic, QuantType
        qp = os.path.join(R, "hand_lifter_128_int8.onnx")
        quantize_dynamic(os.path.join(HERE, "out", "hand_lifter_128.onnx"), qp, weight_type=QuantType.QInt8)
        qsess = ort.InferenceSession(qp, providers=["CPUExecutionProvider"])
        qerrs, qtimes = [], []
        for name in names:
            k2 = np.array(rt["images"][name]["hands"][0]["keypoints_px"], dtype=np.float64)
            f = features_2d(k2)[None, :].astype(np.float32)
            t = []
            for _ in range(100):
                t0 = time.perf_counter()
                y = qsess.run(None, {"kp2d": f})[0][0]
                t.append((time.perf_counter() - t0) * 1000.0)
            qtimes.append(float(np.median(t)))
            w3 = np.array(wl["images"][name]["hands"][0]["keypoints_3d_m"], dtype=np.float64)
            palm = wl["images"][name]["hands"][0]["palm_len_m"]
            qerrs.append(pa_mpjpe(y.reshape(21, 3).astype(np.float64), (w3 - w3[0]) / palm, 0.095))
        out["int8_128"] = {"onnx_bytes": os.path.getsize(qp), "onnx_ms": round(float(np.mean(qtimes)), 3),
                           "pa_mpjpe_mm_mean": round(float(np.mean(qerrs)), 2)}
        print(f"int8 128: {os.path.getsize(qp) / 1024:.1f} KB, {np.mean(qtimes):.3f} ms, PA-MPJPE {np.mean(qerrs):.2f} mm")
    except Exception as e:  # noqa: BLE001
        print("int8 quantization skipped:", e)

    with open(os.path.join(R, "lifter_eval.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print("wrote results/lifter_eval.json")


if __name__ == "__main__":
    main()
