# Testing — Mausely Win7 (Rust)

Environment: Linux x86_64 container, rustc 1.100.1, no webcam, no Windows.

## Verified here

| Check | Result |
|---|---|
| `cargo test --offline` | 5 passed, 0 failed |
| `cargo run -- --selftest` | SELFTEST PASS |
| `cargo run -- --benchmark 200` | ~0.008 ms per selftest |
| features: 81 finite, translation-invariant | pass |
| cursor map mirror + clamp | pass |
| gesture pinch -> LeftDown -> LeftUp | pass |
| fist hold toggles control | pass |

## Not verified here

- Windows 7 build (`x86_64-win7-windows-msvc` is tier 3; needs nightly + `rust-src` + MSVC).
- `win7.rs` `SendInput` injection (needs Windows).
- Webcam capture and ONNX hand tracking (not ported).
- Real cursor jitter/CPU numbers (needs the original C++ benchmark on Win7 hardware).

## Windows 7 cross-build (verified in this container)

| Artifact | Result |
|---|---|
| `release/mausely-x86_64-win7.exe` | PE32+ x86-64, 398,848 B; imports KERNEL32, msvcrt, ntdll |
| `release/mausely-i686-win7.exe` | PE32 x86, 516,096 B; imports KERNEL32, msvcrt, NTDLL |
| subsystem version | 6.0 (Vista/Win7) |
| `sha256sum` | see `release/SHA256SUMS.txt` |

Build commands (nightly + rust-src + MinGW import libs; details in release/README.txt):
`cargo +nightly build --release -Z build-std=std,panic_abort --target x86_64-win7-windows-gnu`
(and `i686-win7-windows-gnu`).

Still not run on a real Windows 7 machine (no Windows here; no Wine). The EXE
has not been executed on Windows, so `SendInput` and Win7 runtime behaviour
remain unverified.

## Full Windows 7 app (camera + AI + mouse)

Added after the core-only build:
- `src/vision.rs` — port of upstream image_ops, palm detector, hand landmarker,
  hand tracker. Inference runs on **tract-onnx 0.23.12** (pure Rust ONNX), so
  no onnxruntime.dll is needed (official ORT prebuilt binaries dropped Win7
  after 1.11.1).
- `src/classifier.rs` — gesture MLP and learned smoother through tract.
- `src/camera.rs` — Media Foundation SourceReader camera (RGB32), port of
  upstream `mf_camera.cpp`.
- `src/main.rs` — live loop: camera → tracker → MLP → smoother → mapper →
  gesture engine → SendInput; Ctrl+Alt+M toggle, ESC quit, status every 2 s.
- `vendor/windows-result` — local patch: removed the only WinRT import
  (`RoOriginateErrorW`), which Windows 7 does not have. The EXE now imports
  only DLLs that exist on Windows 7 SP1.

Verified on Linux (not on a Windows 7 machine):
- `track_image` on MediaPipe test photos:
  - fist.jpg → valid, presence 0.990, palm 0.092 m, pose FIST (0.95)
  - pointing_up.jpg → valid, presence 0.995, palm 0.096 m, pose MOVE (0.96)
  - victory.jpg → valid, presence 0.996, palm 0.098 m, pose SCROLL (0.86)
  - timing on this VM CPU: palm ~40-45 ms, landmarks ~20-30 ms first frame.
- PE check of `release/mausely-x86_64-win7.exe` (26.0 MB) and
  `release/mausely-i686-win7.exe` (21.9 MB): subsystem 6.0; imports only
  kernel32, msvcrt, ntdll, advapi32, user32, ole32, oleaut32, userenv, ws2_32,
  mf, mfplat, mfreadwrite. No WinRT, no Win8+/Win10-only symbols found.
- NOT verified: camera open/RGB32 conversion on a real Win7 webcam, SendInput
  on Win7, real-time speed on the target PC.

Build: `./build-win7.sh` (needs nightly + rust-src, MinGW import libs, gcc and
binutils under ../mingw; tract-linalg compiles CPU kernels with
`x86_64-w64-mingw32-gcc` / `i686-w64-mingw32-gcc`).

## GUI (live view + instructions)

- `src/live.rs`: the live pipeline moved to a worker thread with a shared
  snapshot (camera frame, landmarks, gesture probs, engine pose, control state,
  fps, timings, fist hold progress, errors). Console mode and GUI use it.
- `src/gui.rs`: native Win32/GDI window (raw FFI to user32/gdi32, no new crate):
  - left: mirrored live camera picture (StretchDIBits, double buffered) with
    the 21 hand landmarks and bones drawn on top; "LIVE + fps" badge; error
    banner; "Show your hand to the camera" hint;
  - under it: confidence bars for the 5 gestures;
  - right: control state box (green ON / gray OFF paused / red ERROR), current
    gesture, fist-hold progress bar, hand/fps/track/camera/cursor info, full
    instructions (how to start + gesture list), buttons "Turn control ON/OFF"
    and "Exit";
  - timer refreshes at ~25 Hz; worker updates the snapshot each frame.
  - default start (no arguments) opens the GUI; `--camera N` opens the GUI on
    camera N; `--console [N]` keeps the old text mode; `--help` updated.
  - the black console window is hidden automatically only when the process is
    the sole user of its console (double-click start).
- Verified here: x64 and i686 release builds succeed; PE check shows subsystem
  6.0, added imports GDI32.dll and USER32.dll only, no WinRT / Win8+ symbols
  (no GetDpiForWindow, no api-ms-win-*).
- NOT verified here: the GUI has not been run on Windows 7 (no Windows, no
  Wine in this container). Window drawing, button clicks, webcam view and
  real mouse control still need a check on the target Windows 7 PC.

## Index-finger control, settings, calibration, test mode

- `src/settings.rs`: pointer mode (index fingertip / palm), stability
  (smoothing), speed limit, dead zone, active hand area; saved in
  `mausely.ini` next to the EXE (`MAUSELY_SETTINGS` overrides the path).
- `src/live.rs`: cursor target from the index fingertip (landmark 8) by
  default, One Euro smoothing + speed limit + dead zone per frame; active
  area clamp; calibration (two fingertip points -> area) and reset; test
  mode (fake mouse: real `SendInput` calls are skipped); gesture engine is
  paused and buttons are released while calibrating.
- `src/gui.rs`: right panel grew a SETTINGS block: pointer mode button, -/+
  buttons for stability, speed limit and dead zone, "Calibrate area" /
  "Set point 1/2" / "Reset area", "Test mode: ON/OFF (fake mouse)". Camera
  view draws the active area outline, calibration points and the fingertip.
  Test mode replaces the camera view with a fake screen: drawn pointer, LEFT /
  RIGHT rings, last action text and "real mouse is not touched" header.
- Main window style now includes WS_CLIPCHILDREN so the 40 ms repaint does not
  paint over the child buttons.
- Verified here: `cargo test --offline` 7 passed (settings round-trip and
  clamp; speed limit and dead zone); both Windows 7 targets build;
  PE check: subsystem 6.0, imports unchanged (Win7 DLLs only).
- NOT verified here: GUI has not run on Windows (no Windows/Wine). Calibration
  clicks, test mode drawing and the new settings need a real check on PC.

## More gestures, tap/dwell click, baked classifier (this round)

Changes:
- `src/geometric.rs`: 6 extra gestures from 21 landmarks (THUMBS UP, THUMBS
  DOWN, ROCK, CALL ME, THREE, FOUR). Zero inference cost; only override the
  5 model classes when the user assigned that gesture a function (not Off).
- `src/gesture.rs`: 11 assignable gestures (`POSE_NAMES`), dwell click in
  the Move branch of the gesture engine + `dwell_progress`.
- `src/tap.rs`: tap click (dip index finger: quick dip = click, hold = drag).
- `src/gesture_net.rs` + `src/classifier.rs`: the gesture MLP is baked into
  the binary (generated by `tools/export_gesture_net.py`); no
  `gesture_mlp.onnx` load and no tract call per frame (weird-silicon
  03-lop3-net idea applied to the mouse). `examples/parity.rs` compares it
  with the ONNX model through tract.
- `src/vision.rs`: `fast_search` runs the palm detector on every 2nd frame
  only while no hand is tracked (halves search cost).
- `src/settings.rs`: `tap_click`, `dwell_click`, `dwell_ms`, `fast_search`,
  func keys for all 11 gestures.
- `src/gui.rs`: 4 new settings rows (tap, dwell, dwell time, fast search),
  11 gesture rows.
- `src/live.rs`: geometric merge, tap clicker, dwell progress, fast search.

Verified on Linux (this VM, no webcam, no Windows):
- `cargo test --offline`: 14 integration tests pass; unit tests in
  `geometric` (3), `tap` (4), `gesture_net` (1) pass.
- `--selftest`: SELFTEST PASS.
- `--image` on the 3 test photos: FIST 0.95 / SCROLL 0.86 / MOVE 0.96,
  same as before, no geometric mis-fire (pointing_up = MOVE, victory =
  SCROLL, fist = FIST).
- `cargo run --release --example parity`: baked classifier vs ONNX/tract:
  max diff 0.000000 on all 3 photos; timing 4.6 us vs 8.3 us per call (VM).
- Geometric thresholds cross-checked against MediaPipe's own test landmark
  files (thumb_up_landmarks.pbtxt, pointing_up, victory, fist from
  google-ai-edge/mediapipe): thumb_up -> THUMBS UP (thumb_out 0.86,
  dy -0.59 palm), finger extension flags match the photos.
- Faster model research (onnxruntime CPU, 1 thread, this VM): current palm
  192 = 18.0 ms, current landmark 224 = 7.4 ms. GitHub
  Daming-TF/Mediapipe-hands `hand_landmark_lite.onnx` = 6.6 ms but is the
  same 1.01M-param network with NCHW input (no real accuracy/speed gain);
  `HandDet.onnx` (302k) failed to load (Add shape error) and uses different
  anchors. Not shipped; fast search + baked classifier used instead.

Not verified here:
- Windows 7 build of the new code (see build section) and running the GUI
  on Windows (tap/dwell click on a real webcam, new rows, 11 gesture list).

## Steady pointer and steady tap (this round)

Changes:
- `src/smoother.rs`: new `Stabilizer` (tremor hold). It holds the pointer on
  one spot while the filtered position shakes inside `still_px` (dead zone
  + 2 px, 8 px at the default dead zone 3), and follows at once outside it.
  Unit test: shake of 5 px stays on the hold point, a move to 10 px follows.
- `src/tap.rs`: `update` takes the pointer position and returns `freeze`
  (the spot where the dip started) while the dip is held and not a drag.
  Unit tests check the freeze is set during a dip, cleared on release, and
  cleared when the dip becomes a drag.
- `src/gesture.rs`: `clear_dwell()` clears the dwell countdown. A held dip
  is a drag, so it must not also fire a dwell click.
- `src/live.rs`: stabilizer after the One Euro filter (reset with the filter
  when the hand is lost); tap click runs before the gesture engine so the
  frozen pointer is what the engine and the click use; `last_engine_clicked`
  from the previous frame cancels the tap as before.

Verified on Linux (this VM, no webcam, no Windows):
- `cargo test --offline`: unit tests in `smoother` (1), `tap` (4),
  `geometric` (3), `gesture_net` (1) and 14 integration tests pass.
- Windows 7 EXEs rebuilt with `./build-win7.sh`; PE check unchanged.

Not verified here:
- Real feel of the tremor hold and tap freeze on a Windows 7 webcam (shake
  amplitude at the dead zone value, tap hold to drag).

## Beep on ON/OFF, hand side, all 11 gesture percents (this round, v0.3.0)

Changes:
- `src/win7.rs`: `beep(enabled)` — `Beep` from kernel32 (present on Windows 7)
  in a short helper thread, high tone (950 Hz) for ON, low tone (520 Hz) for
  OFF. Called on every control change: status box, `Ctrl+Alt+M`, gesture.
- `src/settings.rs`: `HandSide` (Either / Left / Right), `hand_side` and
  `beep` settings (ini keys `hand_side=any|left|right`, `beep=1|0`).
- `src/vision.rs`: `HandTracker.hand_side`; a hand of the other side is
  ignored (also during palm-search: the next palm of the frame is tried).
  `HandLandmarks::side()` from the model handedness score (> 0.5 = right).
- `src/live.rs`: snapshot carries `pose_probs` (all 11), `hand_side`,
  `handedness`; console prints hand side and the percent of all 11 gestures
  every 2 s; beep on every ON/OFF.
- `src/gui.rs`: bars show all 11 gestures (5 model + 6 geometry), hand line
  "Hand: RIGHT hand detected / LEFT hand detected", 2 new rows:
  "Hand to use: ANY / RIGHT / LEFT", "Beep when ON / OFF".
- `src/main.rs`: `--image` prints hand side, handedness % and the percent of
  all 11 gestures.

Verified on Linux (this VM, no webcam, no Windows):
- `cargo test --offline`: 15 integration tests + 9 unit tests pass (new:
  `hand_side_and_beep_settings_round_trip`).
- `--image` on the 3 test photos: hand RIGHT (handedness 100% / 100% / 99%),
  all 11 percents printed (fist: FIST 95%; pointing_up: OPEN HAND 96%;
  victory: SCROLL 86%).
- Windows 7 EXEs rebuilt with `./build-win7.sh` (x64 26,114,048 B,
  i686 22,032,384 B).

Not verified here:
- Beep sound on a real Windows 7 PC (Beep() goes to the default sound
  device; on some PCs with no system speaker it may be silent - the PC
  beep driver maps it to the sound card).
- Hand side detection on a real webcam with a left hand (model output only
  checked on the 3 right-hand photos).

## Experiments: non-MediaPipe and 3D hand models (branch `experimental/3d-non-mediapipe`)

Not in the EXE. Python scripts in `experiments/3d_models/` on that branch:
- RTMPose-m hand (OpenMMLab, 2D, 21 keypoints, ONNX, CPU): 112-157 ms per
  image here; gestures guessed from the keypoints match the photos
  (fist, pointing, V sign).
- WiLoR-mini 3D (YOLO hand detector + ViT + MANO, PyTorch CPU): 2.6-3.7 s
  per image, 2.6 GB weights, 778 vertices, palm 0.095 m, depth range
  0.05-0.07 m on the 3 photos.
Both are too heavy for old Windows 7 PCs; that is why they stay on the
branch.

### Lab v1.1: mesh drawing, larger crop, gesture trainer (round 5)

- Mesh: `mano_right.bin` is MNH2 (MNH1 + `u32 nf` + faces, 1485440 bytes).
  `Mano::faces()` gives 1538 triangles; `mausely-lab` draws the 778-vertex
  wireframe (blue) under the 21-point skeleton. Not seen on screen yet.
- Crop: `labcore::hand_crop` (centre = mean of palm keypoints 0..6 + 0.5 x
  palm length toward p2, side = 3.6 x palm length). Against RTMPose 2D
  points on the 3 photos: mean joint error 25.7 / 24.5 / 18.2 px (fist /
  pointing / victory), gestures FIST / OPEN HAND / SCROLL correct. Old
  smaller crops (k <= 2.4) cut the fingers and gave wrong gestures.
- Gesture trainer: `mausely-train.exe` saves samples (`gesture_samples.txt`),
  T learns a linear softmax (63 features -> 11 gestures, `learner.rs`) and
  writes `gesture_model.bin` (magic `MGH1`); `mausely-lab` then reports
  `YOUR trained model`.
- Host test `examples/lab_learn.rs` (7 samples, loss 0.093): FIST 99%,
  OPEN HAND 86%, SCROLL 86%.
- `cargo test --lib`: learner unit test passes.
- Windows 7 cross-build: 4 EXEs (`mausely-lab`, `mausely-train`; x64 and
  x86) built with `./build-win7.sh`, exit 0.
- Not tested: any GUI on real Windows; live camera; speed on old CPUs.

### Lab v1.2: landmark model points + fitted mesh (round 6)

Answer to the user report on v1.1: "hand is not found, the mesh floats in
the air". Details in `experiments/3d_models/LAB.md`.

- 21 points + hand side now come from `HandTracker` (MediaPipe palm detector
  + `handpose_estimation_mediapipe_2023feb.onnx`, ROI tracking), the same
  models as the main app. `examples/lab_eval.rs`: 40 of 60 real web photos
  (Wikimedia Commons hand gestures) and all 3 test photos find a hand.
- Crop: `labcore::crop_from_points` = box of the 21 points + 0.25 margin
  (MobileHand's training crop); left hand = crop of the mirrored picture.
- Mesh: `labcore::fit_similarity` fits the model 2D points onto the 21
  landmark points; the 778 vertices get the same transform (mesh sits on
  the hand). 3 test photos, palm lengths: raw 0.27 / 0.22 / 0.21 -> after
  fit 0.18 / 0.18 / 0.15 (mean 0.17 palm, about 15 mm); gestures FIST /
  OPEN HAND / SCROLL, palm 87-89 mm. 40 web photos: 0.70 -> 0.45 palm.
- Gestures: main app classifier (world points) + 6 geometric signs;
  `gesture3d.rs` no longer used by the EXE. `mausely-train` updated to the
  same points/crop; `gesture_model.bin` still overrides the 11 names.
- Unit tests: `cargo test --lib` 12 pass (new: similarity fit, crop box).
- `./build-win7.sh` exit 0; zips `mausely-lab-1.2-64bit.zip` (28.4 MB),
  `-32bit.zip` (27.2 MB), `-nomodel-64bit.zip` (22.0 MB); the two zips with
  models now also carry `models/handpose_estimation_mediapipe_2023feb.onnx`.
- Checked `svenflow/micro-handpose`: WebGPU browser port of MediaPipe
  Hands; not usable on Windows 7 / CPU pure Rust, and the same landmark
  model we already run. Not used.
- Not tested: any GUI on real Windows; live camera; mesh smoothing.
- Still not done: custom gesture training in the main app / main branch.

## v0.4.0: custom gestures in the main app + all gestures under the webcam (round 7)

What changed
- `src/custom.rs` (new, in the library): user-defined gestures for the main
  app. 81 hand features (`features::compute_features` on the world
  landmarks), linear softmax over the user's gesture names, full-batch GD
  (lr 0.5, L2 1e-3, 400 epochs). Files next to `mausely.ini`:
  `custom_gestures.txt` (samples, `NAME<TAB>81 numbers`) and
  `custom_gestures.bin` (model, magic `MGC1`). Names: A-Z, 0-9, space, `_`,
  `-`, up to 24 chars, up to 24 gestures, at least 2 different names to
  train. Active when the best custom confidence is >= 60% (`ACTIVE_CONF`).
- `src/live.rs`: worker loads the sample and model files at start, runs
  trainer commands from the GUI (Add sample / Undo / Train / Clear) on its
  own thread, predicts the custom gestures each frame and publishes
  `custom_names`, `custom_probs`, `custom_top`, `custom_counts`,
  `custom_samples`, `custom_msg` in the snapshot. New `LiveHandle` methods:
  `custom_add`, `custom_undo`, `custom_train`, `custom_clear`.
- `src/gui.rs` (main app, webcam window): "YOUR GESTURES - define & teach
  your own" section in the right panel: name box with keyboard typing
  (`WM_CHAR`, Backspace, Enter = Add sample), buttons Add sample / Train &
  save / Undo sample / Clear samples, status line, list of trained gestures
  with sample count and live percent. Under the webcam the bars now list all
  built-in gestures **and** all custom gestures live (title shows the total
  count); the current gesture shows `NAME (yours)` when a custom gesture is
  active. Layout grows with the number of custom gestures (scrollable).
- `src/bin/mausely_lab.rs`: all 11 gesture bars moved from the right panel
  to directly under the webcam picture; window height 640 -> 812 px so all
  11 rows fit; right panel notes where the list is and where the names come
  from.
- `Cargo.toml` version 0.3.0 -> 0.4.0.

Verified here (Linux)
- `cargo test --lib`: 14 passed (2 new tests in `custom::tests`: train 2
  custom gestures, probabilities > 0.9, best class right, save + load round
  trip; one name is rejected; names are cleaned).
- `cargo +nightly check` for `x86_64-win7-windows-gnu` of `mausely`,
  `mausely-lab`, `mausely-train`: no errors.
- `sh build-win7.sh`: exit 0, both targets (x86-64 and i686) built
  (version 0.4.0). Sizes: mausely x64 26,149,376 B (md5
  `02ab8d2ec1f5a8aebdcbb93eac0acf59`), x86 22,069,760 B; lab x64
  26,275,840 B (md5 `1eeb5e7b2bfa55f96c81d8b94e520377`).

Not verified (no Windows / Wine here)
- Typing in the name box, clicking Add sample / Train / Undo / Clear,
  the custom list under the webcam, and the lab bars under the picture were
  not seen on a real screen. Only the library learner and the builds were
  checked.
