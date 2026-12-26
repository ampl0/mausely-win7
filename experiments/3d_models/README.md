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

---

## Round 2: light 3D models (found one, trained one, optimized)

Goal: a 3D hand model that is light enough for old PCs (not WiLoR's 2.6 GB).

### MobileHand — found, works, best light 3D model here

[gmntu/mobilehand](https://github.com/gmntu/mobilehand) (ICONIP 2020):
MobileNetV3-small + 3-step iterative regressor -> MANO parameters -> 21 3D
joints + 778 mesh vertices. Not MediaPipe. Weights 15 MB
(`hmr_model_freihand_auc.pth`, right hand). Needs `MANO_RIGHT.pkl` (same file
as WiLoR) and the `wilor_shim/chumpy` stand-in on new Python.

| Test (CPU, this VM) | Time | Result |
|---|---|---|
| Full PyTorch forward (net + MANO mesh) | 20-30 ms / photo | palm 86-89 mm, 778 vertices |
| Neural net only, ONNX fp32 224x224 (5.55 MB) | 2.6-5.5 ms (onnxruntime) | PA-MPJPE vs WiLoR: 5.2 / 7.9 / 14.4 mm (victory / pointing / fist), mean 9.18 mm |
| Same ONNX in pure-Rust tract (Win7 path, no DLL) | 31.5 ms / frame | loads and runs, output 39 params |
| ONNX INT8 (1.68 MB) | 27 ms (slower!) | PA-MPJPE 11.98 mm |
| ONNX at 160x160 / 128x128 | 3.3 / 2.85 ms | PA-MPJPE 13.9 / 15.1 mm (worse) |

So the best model is: **MobileHand ONNX 224x224 fp32, 5.55 MB**, ~2.6-5.5 ms
for the network. INT8 and smaller inputs lose more accuracy than they save.

Still needed to put it in the EXE:
- A hand detector + crop for the 224x224 input. The RTMDet-nano hand ONNX
  from rtmlib fails in tract (`TopK_587` in its baked NMS). A detector
  without baked NMS, or using the 2D keypoints box, is the next step.
- The MANO layer (get 21 3D joints from the 39 params): plain matrix math
  (linear blend skinning), about 150 lines in Rust; no model weights needed
  beyond MANO_RIGHT.pkl (~3.8 MB).
- Left hands: run the mirrored crop (the model is trained on right hands).
- License: the MobileHand repo has NO license file. Its 15 MB weights and
  the exported ONNX are NOT in this repo; ask the authors before shipping.

### Our own tiny 2D -> 3D lifter — tried, not good enough on real photos

`lifter/train_lifter.py`: 42 canonical 2D features -> MLP -> 63 canonical 3D
values; trained only on synthetic kinematic hands (60k samples, 5 gesture
classes + random poses, random 3D rotation, mirror, noise).
- hidden 128: 30,143 params, 121 KB ONNX, 0.016 ms / call, synthetic
  validation PA-MPJPE 9.66 mm. hidden 256: 92,991 params, 364 KB, 9.56 mm.
- Real photos (2D from RTMPose-m, reference WiLoR 3D): PA-MPJPE 6.84 mm vs
  7.16 mm for flat 2D (z=0) — no real gain; predicted depth range 0.01-0.03
  palm against 0.57-0.72 palm in WiLoR. The network collapses to a flat hand
  because the 2D keypoints alone do not contain reliable depth and our
  synthetic noise does not match real 2D errors. Not usable for depth.
  To work it needs real (2D, 3D) pairs (for example RTMPose 2D + WiLoR 3D on
  many real photos); only 3 photos are available here.

### Files (round 2)

- `mobilehand/run_mobilehand.py` — MobileHand on the 3 photos, PA-MPJPE vs
  WiLoR, ONNX export of encoder + regressor.
- `mobilehand/optimize_mobilehand.py` — input sizes 224/160/128, INT8,
  timings and accuracy.
- `lifter/` — our tiny lifter: `common.py`, `train_lifter.py`,
  `eval_pipeline.py`, `out/hand_lifter_128.onnx` + weights text + metrics.
- `results/mobilehand.json`, `results/mobilehand_optimize.json`,
  `results/lifter_eval.json`.

Setup for MobileHand (weights not in git):

```
git clone --depth 1 https://github.com/gmntu/mobilehand /tmp/mobilehand
cp /path/to/MANO_RIGHT.pkl /tmp/mobilehand/model/
# /tmp/venv-wilor has torch 2.5.1 CPU, onnx, onnxruntime, opencv-headless, dill
MOBILEHAND_DIR=/tmp/mobilehand python mobilehand/run_mobilehand.py
MOBILEHAND_DIR=/tmp/mobilehand python mobilehand/optimize_mobilehand.py
python lifter/train_lifter.py && python lifter/eval_pipeline.py
```

---

## Round 3: `mausely-lab` Rust EXE with light GUI + model list checked

- `MODELS.md` — every model named in `mousemodels ideas2.html` checked one
  by one (priority, platform, license, what was tested).
- `LAB.md` — the test bench: `src/lab/{mobilehand,mano,gesture3d,labcore}.rs`
  + `src/bin/mausely_lab.rs` on this branch. Pure Rust + tract: MobileHand
  ONNX (5.55 MB) -> 39 params -> MANO joints in Rust -> 3D gesture rule.
  Parity on the 3 photos: params diff 0.00046, joints **0.000 mm** max
  diff; model 26-28 ms, MANO 0.33-0.37 ms per frame. Windows 7 EXEs built
  (x64 26.3 MB, x86 22.2 MB). Not run on real Windows.
- Gestures (round 4): the old MLP was trained on MediaPipe landmarks and
  gave wrong names on MobileHand joints (fist -> THREE, pointing -> SCROLL,
  victory -> OPEN HAND). The lab now uses `src/lab/gesture3d.rs` and the 3
  test photos give FIST / OPEN HAND / SCROLL again. Rule is not trained on a
  dataset yet.
- Round 5 (v1.1, answers the user report "points are not right, no 3D
  mesh"):
  - the lab draws the full MANO wireframe mesh (778 points, 1538 triangles)
    under the skeleton; `mano_right.bin` is now MNH2 (adds the faces);
  - the crop is larger and follows the hand better (`labcore::hand_crop`:
    centre = mean of keypoints 0..6 + 0.5 x palm length toward p2, side =
    3.6 x palm length). RTMPose 2D points as the reference: mean error
    25.7 / 24.5 / 18.2 px on fist / pointing / victory, right gesture on
    all 3;
  - `mausely-train.exe` (`src/bin/mausely_train.rs`): keys 1..9,0,- save
    samples in the palm frame (`features3d.rs`, 63 numbers), T trains a
    linear softmax (`learner.rs`) and writes `gesture_model.bin`;
    `mausely-lab` uses it when present (`--gestures FILE` also works).
    Host test `examples/lab_learn.rs`: loss 0.093, FIST 99%, OPEN HAND 86%,
    SCROLL 86% on 7 samples from the 3 photos.
  - 4 EXEs built (lab and train, x64 and x86). Not run on real Windows.
  - Zips: 64-bit (models included), 32-bit (models included), 64-bit
    without the two big models (`mobilehand_net.onnx`, `mano_right.bin`).

## Round 6 (v1.2): lab points from the MediaPipe landmark model + fitted mesh

The v1.1 lab was reported broken on a real PC ("hand not found, mesh floats
in the air"). Cause: MobileHand was fed a huge palm crop (3.6 x palm length)
and its own 2D points were used, instead of the tight crop it was trained
with and good 2D points. Now:

- 21 points + hand side: `HandTracker` (palm detector + MediaPipe hand
  landmark model, ROI tracking) — the main app's models. Good on all 3 test
  photos and on 40 of 60 real web photos; was 1 of 15 video frames with the
  palm box alone.
- MobileHand crop: box of the 21 points + 0.25 margin; left hand mirrored.
- Mesh: 778 MANO vertices moved by the similarity fit of the model's 2D
  points onto the 21 points. Residual on the 3 test photos 0.17 palm
  (about 15 mm mean) against 0.23 palm raw; gestures FIST / OPEN HAND /
  SCROLL.
- Gestures: main app classifier (world landmarks) + geometric signs; the
  old `gesture3d.rs` rule is no longer used.
- `mausely-train.exe` uses the same points/crop; `gesture_model.bin` still
  overrides all 11 names in the lab.
- Checked `svenflow/micro-handpose`: WebGPU browser port of MediaPipe Hands
  (same model family, weights from MediaPipe). No CPU path, no Windows 7 —
  not used. See `MODELS.md` row 1b.
- Zips: `mausely-lab-1.2-64bit.zip`, `mausely-lab-1.2-32bit.zip`,
  `mausely-lab-1.2-nomodel-64bit.zip` (both model zips now include
  `models/handpose_estimation_mediapipe_2023feb.onnx`).
- Not done: custom gesture training in the main app (main branch); only
  `mausely-lab.exe` has it.
