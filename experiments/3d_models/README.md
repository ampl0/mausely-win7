# 3D and non-MediaPipe hand models (experiment)

Branch: `experimental/3d-non-mediapipe` (NOT in `main`, NOT in the EXE).
Goal: run hand models that are not MediaPipe on the same 3 test photos and
compare them with the MediaPipe pipeline of `mausely-win7`.

| Model | Kind | Runs on | Speed here | Result on the 3 photos |
|---|---|---|---|---|
| MediaPipe palm + handpose (main app) | RGB landmarks | CPU, pure Rust tract | ~60 ms / image in the EXE | FIST 95%, OPEN HAND 96%, SCROLL 86% |
| RTMPose-m hand + RTMDet-nano hand (OpenMMLab) | RGB 2D landmarks, 21 points | CPU, ONNX (rtmlib) | 112-157 ms / image | 1 hand each; geometric guess: FIST, OPEN HAND, V sign (SCROLL) |
| WiLoR-mini (YOLO hand + ViT + MANO) | RGB 3D, 21 keypoints + 778 vertices | CPU, PyTorch, 2.6 GB weights | 2.6-3.7 s / image | 1 hand each, right=True, palm 0.095 m, depth range 0.05-0.07 m |

All three photos are right hands. RTMPose-m has no depth (2D only); it is
still ~2.5x slower than MediaPipe on this CPU. WiLoR is real 3D (metres in
the camera frame) but about 40-60x slower than MediaPipe and needs ~5 GB of
Python packages and weights.

Conclusion: neither model can replace MediaPipe in a light Windows 7 EXE.
They stay on this branch as a working comparison. Do not put them in main.

## Files

- `run_rtmpose_hand.py` — RTMPose-m hand5 + RTMDet-nano hand (ONNX Runtime).
- `run_wilor_3d.py` — WiLoR-mini 3D distance/pose (PyTorch). Uses the small
  `wilor_shim/chumpy` (pure NumPy) because the official chumpy package does
  not build on Python 3.12; MANO_RIGHT.pkl only stores arrays.
- `wilor-mini/` — copy of the WiLoR-mini Python package source (MIT/its own
  license; weights are NOT in git, they download on first run).
- `results/rtmpose_hand.json`, `results/wilor_3d.json` — recorded output.

WiLoR weights: about 2.6 GB, from Hugging Face `warmshao/WiLoR-mini`, cached
in `$WILOR_DIR` (default `/tmp/wilor_pretrained`). Never commit the weights.

## Re-run (Linux, CPU)

```
python3 -m venv /tmp/venv-exp && /tmp/venv-exp/bin/pip install rtmlib opencv-python-headless onnxruntime
/tmp/venv-exp/bin/python run_rtmpose_hand.py photos/fist.jpg --out results/rtmpose_hand.json

python3 -m venv /tmp/venv-wilor
/tmp/venv-wilor/bin/pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
/tmp/venv-wilor/bin/pip install timm einops "ultralytics==8.1.34" huggingface_hub scikit-image roma smplx==0.1.28 opencv-python-headless dill pandas
WILOR_DIR=/tmp/wilor_pretrained /tmp/venv-wilor/bin/python run_wilor_3d.py photos/fist.jpg --out results/wilor_3d.json
```

Put copies of `mausely-win7/assets/testimages/fist.jpg`, `pointing_up.jpg`
and `victory.jpg` in a `photos/` folder (they are not copied into this branch).

## Not done / limits

- The scripts only read photos. No live camera, no mouse control, no Windows 7
  build of these models.
- WiLoR's own license and the MANO model license apply to the weights.
- A light 3D model that runs well on an old Windows 7 CPU was not found.
  Next try: export WiLoR to ONNX and measure; likely still several seconds.
