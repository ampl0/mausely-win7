#!/usr/bin/env python3
"""Non-MediaPipe hand keypoints: OpenMMLab RTMDet-nano hand + RTMPose-m hand5.

Experiment for the `experimental/3d-non-mediapipe` branch.
Models are NOT MediaPipe: a YOLO-style hand detector (RTMDet-nano) and a
SimCC keypoint model (RTMPose-m, trained on 5 hand datasets). 21 keypoints
in 2D image pixels. No depth (the 3D run is in run_wilor.py).

Usage:
    python run_rtmpose_hand.py <image.jpg> ... [--out results/rtmpose_hand.json]

Needs: pip install rtmlib opencv-python-headless onnxruntime numpy
The first run downloads two ONNX files into ~/.cache/rtmlib (about 60 MB).
"""
import json
import sys
import time
import numpy as np

sys.path.insert(0, ".")
from rtmlib import Hand  # noqa: E402

MODELS = {
    "detector": "rtmdet_nano_8xb32-300e_hand-267f9c8f (RTMDet-nano hand, OpenMMLab)",
    "pose": "rtmpose-m_simcc-hand5_pt-aic-coco_210e-256x256-74fb594 (RTMPose-m hand5, OpenMMLab)",
    "license": "Apache-2.0 (MMPose / OpenMMLab)",
    "source": "https://github.com/open-mmlab/mmpose (rtmlib)",
}


def dist(a, b):
    return float(np.linalg.norm(np.asarray(a, dtype=float) - np.asarray(b, dtype=float)))


def gesture_guess(k):
    """Small 2D geometry guess on the 21 keypoints (MediaPipe order) to compare
    the result with mausely's own gestures. k[i] = (x, y) in pixels."""
    w = k[0]
    fingers = [8, 12, 16, 20]
    ext = []
    for tip in fingers:
        pip = tip - 2
        mcp = tip - 3
        ext.append(dist(k[tip], w) > dist(k[pip], w) * 1.05 and dist(k[tip], k[mcp]) > dist(k[pip], k[mcp]))
    thumb_out = dist(k[4], k[5]) > dist(k[9], k[0]) * 0.8
    palm = dist(k[9], k[0])
    index, middle, ring, pinky = ext
    names = []
    if not any(ext) and not thumb_out:
        names.append("FIST")
    if thumb_out and not any(ext):
        names.append("THUMBS UP/DOWN")
    if index and not (middle or ring or pinky):
        names.append("OPEN HAND (MOVE)" if thumb_out else "POINTING")
    if index and middle and not ring and not pinky:
        names.append("SCROLL (V sign)")
    if index and middle and ring and not pinky:
        names.append("THREE")
    if index and middle and ring and pinky:
        names.append("OPEN HAND (MOVE)" if thumb_out else "FOUR")
    if index and pinky and not middle and not ring:
        names.append("ROCK")
    if thumb_out and pinky and not (index or middle or ring):
        names.append("CALL ME")
    if not names:
        names.append("PINCH / OTHER")
    return names[0], {"extended": ext, "thumb_out": bool(thumb_out), "palm_px": round(palm, 1)}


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

    t0 = time.time()
    hand = Hand(to_openpose=False, backend="onnxruntime", device="cpu")
    load_s = time.time() - t0
    results = {"model": MODELS, "load_s": round(load_s, 2), "images": {}}

    for path in args:
        import cv2
        img = cv2.imread(path)  # BGR, same as rtmlib examples
        if img is None:
            print(f"{path}: cannot read")
            continue
        times = []
        keypoints = scores = None
        for _ in range(3):
            t = time.perf_counter()
            keypoints, scores = hand(img)
            times.append((time.perf_counter() - t) * 1000.0)
        ms = float(np.median(times))
        entry = {"shape": [int(img.shape[1]), int(img.shape[0])], "ms": round(ms, 1), "hands": []}
        if keypoints is not None and len(keypoints) > 0:
            for hi in range(len(keypoints)):
                k = keypoints[hi]
                s = scores[hi]
                guess, info = gesture_guess(k)
                entry["hands"].append({
                    "score_mean": round(float(np.mean(s)), 3),
                    "score_min": round(float(np.min(s)), 3),
                    "keypoints_px": [[round(float(x), 1), round(float(y), 1)] for x, y in k],
                    "gesture_guess": guess,
                    "info": info,
                })
        results["images"][path] = entry
        h0 = entry["hands"][0] if entry["hands"] else None
        if h0:
            print(f"{path}: {len(entry['hands'])} hand(s), {entry['ms']} ms, "
                  f"mean score {h0['score_mean']:.3f}, guess {h0['gesture_guess']}")
            print("  wrist=%s index_tip=%s middle_tip=%s thumb_tip=%s pinky_tip=%s" % (
                h0["keypoints_px"][0], h0["keypoints_px"][8], h0["keypoints_px"][12],
                h0["keypoints_px"][4], h0["keypoints_px"][20]))
        else:
            print(f"{path}: no hand, {entry['ms']} ms")
    if out_path:
        with open(out_path, "w") as f:
            json.dump(results, f, indent=1)
        print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
