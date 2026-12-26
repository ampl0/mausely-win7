# mausely-lab — small Rust EXEs + light GUI to test the light 3D model

Two separate Win32/GDI programs for the experimental branch. They run the
whole pipeline in Rust (no Python, no DLL, Windows 7 SP1):

```
camera / --image photo.jpg
  -> MediaPipe palm detector + hand landmark model (tract, same models as
     the main mausely app, with ROI tracking) ............ 21 good 2D points
  -> gesture names: main app classifier on the landmark model's 3D world
     points (5 classes) + 6 geometric signs ............ gesture3d.rs is gone
  -> tight 224x224 crop around the 21 points (box + 0.25 margin, the crop
     MobileHand was trained with; left hand: crop of the mirrored picture)
  -> MobileHand ONNX (5.55 MB) with tract .................. 31-37 ms here
  -> 39 MANO params
  -> MANO joints + 778 mesh vertices in pure Rust (src/lab/mano.rs) .. 0.4 ms
  -> similarity fit (scale + rotation + shift) of the model's 2D points
     onto the 21 landmark points; the same transform moves the 778 mesh
     vertices, so the wireframe sits ON the hand
  -> blue wireframe mesh, 21-point skeleton (green dots, blue bones),
     gesture bars, fps in the window
```

## Why 1.2 (round 6): the user report after 1.1

> "I tested it: it does not find the hand at all, and a useless wrong mesh
> spins in the air."

What was wrong in 1.1:

1. **The 21 points came from MobileHand only.** MobileHand was made for a
   tight crop of one hand (`crop_hand`: box of the 21 hand points + 25 %
   margin). The lab cut a huge square, 3.6 x palm length (almost the whole
   photo: 400 px on a 358 px image), so the hand was tiny in the 224x224
   input. MobileHand then guessed wrong points and a wrong scale/shift.
   That is the mesh that "floats in the air". On the 3 test photos the
   MobileHand points were 25.7 / 24.5 / 18.2 px away from RTMPose GT (mean)
   in 1.1; on 60 real web photos (Wikimedia Commons, hand gestures) the raw
   MobileHand points with the tight crop were still 0.70 palm lengths off
   on average.
2. **Finding the hand used the palm detector alone** (one box, no landmark
   model, no tracking), so most frames had no hand or a box on the wrong
   spot.
3. **Left hands** were not handled (MobileHand is trained on right hands).

## What 1.2 does (verified on the host, Linux)

- The 21 points and the hand side come from the same Models as the main app
  (`HandTracker`: palm detector + `handpose_estimation_mediapipe_2023feb`
  and ROI tracking). This is the model that already works in `mausely.exe`.
- The gesture names come back to the main app classifier (81 features on the
  landmark model's world points, `gesture_net.rs`, baked in the EXE) plus
  the 6 geometric signs of `geometric.rs`. `gesture3d.rs` (the 3D rule on
  MobileHand joints) is no longer used by the EXE.
- The MobileHand crop is `labcore::crop_from_points`: box of the 21 points
  + 0.25 margin (same formula as `crop_hand` in `run_mobilehand.py`).
  For a left hand the crop is cut from the mirrored picture and the model
  output is mirrored back.
- `labcore::fit_similarity` fits the model's 2D points to the 21 landmark
  points (least squares, 4 numbers: a, b, tx, ty). The mesh vertices get
  the same transform. The mesh is no longer free-floating: it is glued to
  the hand.

### Numbers (host, CPU, this VM)

| Test | Result |
|---|---|
| 3 test photos (`examples/lab_eval`, landmark model as reference) | fist: FIST, 0.27 palm raw -> 0.18 palm after fit; pointing: OPEN HAND, 0.22 -> 0.18; victory: SCROLL, 0.21 -> 0.15. Mean 0.23 -> 0.17 palm (palm 87-89 mm, so about 15 mm mean left-over on 21 points) |
| 60 web photos (Wikimedia Commons: thumbs up/down, OK, hand gestures), 40 with a detected hand | raw 0.70 palm -> 0.45 palm after fit (many are small, side-on, partly hidden or multi-hand photos) |
| `cargo test --lib` | 12 tests pass, incl. `similarity_fits_a_rotated_scaled_shifted_copy`, `crop_box_has_the_hand_inside`, learner test |
| Windows 7 cross-build (`./build-win7.sh`) | exit 0; `mausely-lab` x64 26,260,480 B, x86 22,182,912 B; `mausely-train` x64 26,268,160 B |

The fit removes the global shift/rotation/scale error (that is what made
the mesh float). The finger shape is still MobileHand's 3D guess, so the
local shape error stays (0.17 palm on the test photos, more on hard poses).

## Checked: svenflow/micro-handpose (not used)

<https://github.com/svenflow/micro-handpose> — "tiny, fast hand landmark
detection, WebGPU-powered, 2 ms". Read on 2026-12-26:

- It is a **browser/WebGPU** re-implementation of the **MediaPipe Hands**
  pipeline (palm detector 192x192 + landmark model 224x224 EfficientNet-B0,
  ROI tracking). The README says the model architecture and weights are
  derived from MediaPipe Hands (Apache-2.0); the JS wrapper is MIT.
- Needs WebGPU (Chrome 113+, Edge 113+, Safari 18+). There is no CPU path
  and no Windows 7 / Windows 7 browser support. Our EXEs run on Windows 7
  with old CPUs and no GPU, in pure Rust (tract).
- Its accuracy is the accuracy of the MediaPipe hand landmark model, which
  our main app and the new lab pipeline already run on the CPU in pure
  Rust. So it adds no better model for us; only a faster path where WebGPU
  exists.
- Decision: **not used**. Keep the MediaPipe models in tract. If a browser
  demo is ever wanted, this is a good small library.

## Files (on this branch)

| File | What it is |
|---|---|
| `src/bin/mausely_lab.rs` | the lab GUI (Win32 + GDI only): mesh + 21-point skeleton + 11 gesture bars + fps/ms |
| `src/bin/mausely_train.rs` | the gesture trainer GUI (`mausely-train.exe`): keys 1..9,0,- save samples, T trains and writes `gesture_model.bin` |
| `src/lab/labcore.rs` | shared by lab and trainer: crop (`crop_chw_mode`, `crop_from_points`), mirror, similarity fit (`fit_similarity`, `apply_sim`), 2D point helpers |
| `src/lab/mobilehand.rs` | MobileHand ONNX runner (tract, pure Rust) |
| `src/lab/mano.rs` | MANO linear blend skinning in Rust: 39 params -> 21 joints + 778 vertices (mm); reads `mano_right.bin` (MNH2 with faces) |
| `src/lab/features3d.rs` | 63 features for learning: 21 joints in the palm frame / palm length |
| `src/lab/learner.rs` | small linear softmax (63 -> 11), full-batch gradient descent, file format `MGH1` |
| `src/lab/gesture3d.rs` | old 3D rule from 1.1; kept for reference/tests, not used by the EXE |
| `examples/lab_eval.rs` | host test: landmark model + MobileHand + fit on photos or a folder, writes overlay PNGs |
| `examples/lab_parity.rs` | host test: Rust pipeline vs PyTorch results |
| `examples/lab_learn.rs` | host test of the learning path |
| `experiments/3d_models/mobilehand/export_lab_data.py` | makes `mano_right.bin`, `mobilehand_net.onnx` copy, 3 crops, `expected.txt` |
| `experiments/3d_models/mobilehand/*.rs.txt` | copies of the lab Rust sources for reference |

## Build

`Cargo.toml` has two extra binaries: `mausely-lab` (`src/bin/mausely_lab.rs`)
and `mausely-train` (`src/bin/mausely_train.rs`). `./build-win7.sh` copies
the four EXEs to `release/`.

## Data the EXEs need (not in git: license reasons)

1. `models\palm_detection_mediapipe_2023feb.onnx` (Apache-2.0, MediaPipe)
2. `models\handpose_estimation_mediapipe_2023feb.onnx` (Apache-2.0, MediaPipe)
3. `mobilehand_net.onnx` — the 5.55 MB MobileHand encoder+regressor
4. `mano_right.bin` — from your own MANO_RIGHT.pkl (MANO license);
   `export_lab_data.py` writes it (MNH2 = MNH1 + u32 nf + faces).

Put them next to the EXEs (or pass `--models DIR --data DIR`).

## Run

```
mausely-lab.exe                         live camera 0
mausely-lab.exe --camera 1
mausely-lab.exe --image testimages\fist.jpg
mausely-lab.exe --models models --data .
mausely-lab.exe --gestures my.bin       use another learned gesture model
```

Window: left the (mirrored) picture with the yellow crop box, the blue hand
mesh and the 21-point skeleton; **under the picture all gesture bars live**
(all 11 defined gestures - 5 model classes + 6 geometric signs, or the names
from `gesture_model.bin` when the trained model is loaded, with percent);
right: fps, model ms, MANO ms, hand side, palm length in mm and a line that
says if a trained model is in use (`YOUR trained model` or `main app
classifier + geometric signs`). Window height is 812 px so all 11 bars fit
under the 640x480 picture. ESC or the close button quits.

The 3 test photos give FIST / OPEN HAND / SCROLL and palm 86-89 mm.

## Teach your own gestures

```
mausely-train.exe                       live camera
mausely-train.exe --image testimages\fist.jpg
mausely-train.exe --train               no window: learn from gesture_samples.txt
```

Keys: `1..9,0,-` = gesture 1..11; `T` = learn and write `gesture_model.bin`;
`Z` = undo; `C` twice = clear all; ESC = quit. The trainer uses the same
21 points, crop and MobileHand joints as the lab and stores the 63 palm-frame
numbers of the MobileHand joints. `mausely-lab.exe` reads
`gesture_model.bin` and then takes all 11 names from it.

## Not done / limits

- No EXE was run on a real Windows machine (no Windows/Wine here). Drawing
  of the mesh, camera, speed and the trainer GUI are untested.
- No temporal smoothing on the mesh: it can jitter from frame to frame.
- MobileHand is trained on right hands; left hands use the mirrored crop.
- The mesh shape is MobileHand's 3D guess: position and size are fitted to
  the 21 points, finger shape can still be wrong for unseen poses.
- The main app (`mausely.exe`) now has its own custom gesture trainer
  (`src/custom.rs`, 81 features -> linear softmax, files
  `custom_gestures.txt` / `custom_gestures.bin` next to `mausely.ini`) and
  lists all built-in + custom gestures live under the webcam; it lives in
  the main app GUI, not in the lab. The lab keeps its separate
  `mausely-train.exe` (63 MobileHand features -> 11 fixed names,
  `gesture_model.bin`) and lists all 11 gestures under the webcam.
