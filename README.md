# Mausely Win7 (Rust)

A small hand-gesture mouse for **Windows 7 SP1 (32/64-bit)** and low-end PCs.
It is a Rust port of [mahdidigitalx-oss/mausely](https://github.com/mahdidigitalx-oss/mausely):
webcam in, MediaPipe hand tracking + a tiny MLP, `SendInput` mouse out.

## Download

Ready builds are on the [Releases](../../releases) page:

| File | What it is |
|---|---|
| `mausely-x86_64-win7.zip` | **64-bit Windows 7** — EXE + `models` + test photos + README |
| `mausely-win7-full.zip` | Everything: 64-bit EXE, 32-bit EXE, models, test photos, README |

No installer. No admin rights. No DLLs to copy, no Visual C++ runtime, no Python.
The EXE imports only DLLs that Windows 7 SP1 already has (kernel32, msvcrt,
ntdll, mf, mfplat, mfreadwrite, ole32, user32, ...).

## Use on Windows 7

1. Unzip to a folder, for example `C:\Mausely`. Keep `models` next to the EXE.
2. Check the camera:
   ```
   mausely-x86_64-win7.exe --camera-test
   ```
3. Start:
   ```
   mausely-x86_64-win7.exe
   ```
   A window opens (native Win32/GDI, no extra DLL):
   - the window is resizable and scrolls when the screen is small (mouse
     wheel or the scroll bar), and it opens at a size that fits the desktop;
   - left: live camera view with the hand skeleton drawn on it and an outline
     of the active hand area (in test mode: a fake desktop with a drawn
     circle - see "Settings, calibration and test mode" below);
   - below the video: a live bar and percent for **all 11 gestures** (5 model
     classes + 6 geometry gestures) and a "Pause video" button that freezes
     the camera and the preview;
   - right: a big clickable status box (green = ON, gray = OFF, amber =
     paused / calibrating), the current gesture and the function it runs,
     the side of the hand it sees (RIGHT or LEFT), fps / timing, the settings
     buttons (including the hold time of the stop/resume gesture and which
     hand to use), the gesture-to-function list and "Exit";
   - every control is drawn directly on the window page, so nothing can
     disappear when the window is resized or scrolled; on narrow screens the
     camera column shrinks and the right panel stays visible;

   It starts **paused**. Click the big status box (or press `Ctrl+Alt+M`, or
   hold the pause/resume gesture for the set time while the bar fills) to turn
   control ON. Click it again to stop. `ESC` (window in front) or the close
   button quits. A short **beep** sounds on every ON (high beep) and OFF (low
   beep); the beep can be turned off in the settings.
   When started from a command prompt, the console stays; when started by
   double-click, the black console window is hidden automatically.

Default gesture → function assignment (every row can be changed in the window):

| Gesture | Default function |
|---|---|
| OPEN HAND | Move pointer (index fingertip, or palm centre if selected) |
| PINCH INDEX | Left click; keep pinching and move to drag |
| PINCH MIDDLE | Right click |
| SCROLL (V sign) | Scroll wheel |
| FIST held (default 0.8 s) | Pause / resume control |
| THUMBS UP, THUMBS DOWN, ROCK, CALL ME, THREE, FOUR | Off (give them any function in the window) |

### Click without pinch

You do not have to pinch to click:

- **Tap click** (default ON): while the pointer is moving, dip the index finger
  like tapping a mouse button. A quick dip and release is one clean left
  click. Hold the dip to drag, release the finger to drop. No pinch needed.
- **Dwell click** (default ON, 0.9 s): park the pointer on a target and keep
  the hand still. The amber bar in the status box fills, then one left click
  fires. Move the hand away to arm the next click (resting clicks only once).
- Or assign **THUMBS UP** to Left click (and e.g. **THUMBS DOWN** to Right
  click) in the gesture list.

Both click helpers can be turned OFF in the settings; pinch clicks keep
working as before.

### Steady pointer and steady click

- **Tremor hold**: after the One Euro filter, the pointer moves freely while
the hand moves, then stays on one spot while the hand shakes inside a small
circle (dead zone + 2 px). Small shake does not move the pointer any more.
Leave the circle and the pointer follows again at once.
- **Tap click keeps its target**: while the index finger is dipped and not yet
a drag, the pointer waits on the spot where the dip started. The dip of the
finger no longer drags the cursor off the target, so the click lands where
you aimed. A held dip (drag) frees the pointer again.
- **Dwell click does not mix with a dip**: a held dip is a drag, so the dwell
countdown is cleared while the finger is dipped.

### Choose the hand and see every gesture

- **Hand to use** (default ANY HAND): set it to RIGHT HAND or LEFT HAND and
  the other hand is ignored (no cursor move, no clicks from it). The model's
  handedness score picks the hand; the panel shows "Hand: RIGHT hand detected"
  or "Hand: LEFT hand detected".
- **All gestures listed**: under the camera picture every one of the 11
  gestures has a bar and a percent (0..100%). In `--console` mode the same
  list is printed every 2 seconds, and `--image` prints it for a photo.
  The hand side and its handedness percent are printed there too.
- **Beep on ON / OFF** (default ON): short beep when control turns ON or OFF
  (high tone = ON, low tone = OFF). Works for the status box, `Ctrl+Alt+M`
  and the pause/resume gesture.

### More gestures than the 5 model classes

The AI model has 5 classes. Six more classic signs are detected from the 21
hand landmarks by fast geometry checks (no extra model, no extra cost):
THUMBS UP, THUMBS DOWN, ROCK, CALL ME (shaka), THREE, FOUR. They are listed in
the GESTURES section and start OFF; click a button to give one a function.
A geometric gesture only takes over when its function is not Off, so an open
hand stays the model's MOVE gesture.

Other commands:
```
mausely-x86_64-win7.exe --list-cameras
mausely-x86_64-win7.exe --camera 1        (GUI with camera #1)
mausely-x86_64-win7.exe --console [N]     (text-only console mode, ESC quits)
mausely-x86_64-win7.exe --image testimages\fist.jpg
mausely-x86_64-win7.exe --selftest
mausely-x86_64-win7.exe --benchmark 200
```
On 32-bit Windows use `mausely-i686-win7.exe`.

## Settings, calibration and test mode

In the window, the right panel has a "SETTINGS" section. All settings are
saved in `mausely.ini` next to the EXE and load again on the next start.

| Control | Effect |
|---|---|
| Big status box (green / gray / amber) | Click to start or stop control. When the video is paused, click to resume it. |
| Pointer: INDEX FINGERTIP / PALM CENTRE | What moves the cursor: the tip of the index finger, or the middle of the palm. |
| Stability - / + (1..10) | More = steadier pointer and slower switching between gestures. Less = quicker and more shaky. |
| Pointer speed - / + (1..10) | Fastest cursor move per second. Stops the pointer from jumping across the screen. |
| Dead zone - / + (0..10) | Ignore small hand moves (2 screen pixels per step). Higher = less shaking. |
| Fist hold to stop - / + (0.2 .. 3.0 s) | How long the stop/resume gesture must be held before control turns ON or OFF. |
| Scroll speed - / + (1..10) | Scroll wheel speed. |
| Drag start - / + (1..10) | How far the hand must move while pinching before a click becomes a drag. Higher = clicks stay still more easily. |
| Scroll check (V sign vs pinch): ON / OFF | Uses hand geometry (thumb to middle fingertip distance) to keep the V sign (scroll) and PINCH MIDDLE apart, because the AI model sometimes mixes them. |
| Calibrate area | Two points: point the index finger at one corner of your working area, click "Set point 1"; move to the opposite corner, click "Set point 2". The area is saved. |
| Reset area | Back to the default middle area of the picture. |
| Pause video (freeze) | Stops the camera and the preview, turns control off and releases every mouse button. Click again to resume. |
| Test mode: ON (fake mouse circle) | The real mouse is NOT moved. The left side shows a fake screen with a drawn circle, LEFT / RIGHT state and the last action, and a matching circle floats over the desktop at the fake pointer position. |
| Tap click: ON / OFF | Left click by dipping the index finger (quick dip = click, hold = drag). |
| Dwell click: ON / OFF | Left click by resting the pointer still for the dwell time. |
| Dwell click time - / + (0.3 .. 3.0 s) | How long the pointer must stay still before a dwell click. |
| Fast search: ON / OFF | Run the palm detector on every 2nd frame only while no hand is seen (halves the search CPU load). |
| Hand to use: ANY / RIGHT / LEFT | Which hand controls the mouse. The other hand is ignored. |
| Beep when ON / OFF: ON / OFF | Short beep when control turns ON or OFF. |
| Gesture buttons (OPEN HAND ... FOUR) | Every gesture in the list can be assigned to a function: Move pointer, Left click, Right click, Scroll wheel, Pause / resume, or Off (ignored). Click a button to cycle its function. |

The model has 5 gesture classes (OPEN HAND, PINCH INDEX, PINCH MIDDLE,
SCROLL, FIST) and geometry adds 6 signs (THUMBS UP, THUMBS DOWN, ROCK, CALL
ME, THREE, FOUR). Each of the 11 gestures can run any of 6 functions (move,
left click, right click, scroll, pause/resume, off), so there are 66
assignments to choose from.

While calibrating, gestures are paused and the pointer is frozen. The pointer
stays inside the calibrated area. The green outline on the camera picture
shows the active area. The fake-mouse circle is click-through (it does not
block the mouse) and never appears outside test mode.

## How it is built

- **Rust** (nightly, `-Z build-std`) with tier-3 targets
  `x86_64-win7-windows-gnu` and `i686-win7-windows-gnu`; `rust-lld` + MinGW
  import libraries. (Anthropic's Rattle is Linux x86-64 only, so it cannot
  target Windows 7.)
- **tract-onnx** runs the ONNX vision models in pure Rust. No `onnxruntime.dll`
  (official ORT prebuilt binaries dropped Windows 7 after 1.11.1).
  Models: MediaPipe palm detection + hand landmarks (OpenCV Zoo, Apache-2.0).
- **Gesture MLP baked into the EXE** (idea from weird-silicon `03-lop3-net`):
  the 7.4k weights of the gesture classifier are compiled into
  `src/gesture_net.rs`, so there is no `gesture_mlp.onnx` to load and no ONNX
  runtime call per frame. Regenerate with `tools/export_gesture_net.py`.
  `gesture_mlp.onnx` and `smoother.onnx` are still shipped for the parity
  check (`cargo run --example parity`).
- **6 extra gestures from hand geometry** (`src/geometric.rs`): thumbs up/down,
  rock, call me, three, four. Zero inference cost; only used when assigned.
- **Tap click** (`src/tap.rs`) and **dwell click** (`src/gesture.rs`): left
  click without a pinch (index finger dip, or rest the pointer still).
  The pointer waits on the dip spot, so the click stays on the target.
- **Hand side** (`HandSide` in `src/settings.rs`, `HandTracker.hand_side` in
  `src/vision.rs`): uses the model handedness score (above 0.5 = right hand)
  to ignore the other hand. All 11 gesture percents and the hand side are
  shown in the window, in `--console` and in `--image`.
- **Beep** (`win7::beep`): `Beep` from kernel32 in a short helper thread on
  every control ON / OFF. No extra DLL.
- **Tremor hold** (`Stabilizer` in `src/smoother.rs`): holds the pointer on
  one spot while the hand shakes inside the dead zone + 2 px.
  Gesture ideas checked from open GitHub projects: alexandriax/pawvis,
  Gymnott1/airmouse, L-ubu/Skeleton_Engine, Khansuhai/hand-gesture-control.
- **Media Foundation** SourceReader for the camera (RGB32).
- `vendor/windows-result`: small local patch so the `windows` crate does not
  import `RoOriginateErrorW` from WinRT (not present on Windows 7).
- Core logic and vision are the same as upstream: 81 hand features, gesture
  state machine (hysteresis, click rewind, drag, double-click, scroll, fist
  toggle), One Euro / learned smoother, cursor mapper.

Build script: `./build-win7.sh` (see [TESTING.md](TESTING.md) for details).
Source layout: core logic (`src/features.rs`, `src/gesture.rs`, `src/mouse.rs`,
`src/smoother.rs`, `src/mlp.rs`), `src/vision.rs`, `src/classifier.rs`,
`src/camera.rs`, `src/win7.rs`, `src/live.rs` (shared worker pipeline),
`src/gui.rs` (Win32/GDI window), `src/main.rs` (CLI modes).

## Verified / not verified

Verified on Linux:

- Hand tracking + gesture AI on MediaPipe test photos:
  - `fist.jpg` → FIST (0.95), `pointing_up.jpg` → MOVE (0.96),
    `victory.jpg` → SCROLL (0.86); presence 0.99; palm size 0.09 m.
- PE import check: both EXEs use subsystem 6.0 and only Windows 7 DLLs.
- Core logic selftest passes. `cargo test --offline`: 15 integration tests +
  unit tests in `geometric`, `tap`, `gesture_net` all pass.
- Hand side from the model on the test photos: all three are RIGHT hands
  (handedness 0.994-0.999); `--image` prints side, handedness percent and
  the percent of all 11 gestures.
- Baked classifier matches `gesture_mlp.onnx` (tract) exactly on the test
  photos (`cargo run --example parity`: max diff 0.000000); on this VM one
  call takes 4.6 µs baked vs 8.3 µs through tract.
- Experimental branch `experimental/3d-non-mediapipe` (not main): runs
  non-MediaPipe and 3D hand models on the same test photos (OpenMMLab
  RTMPose-m hand; WiLoR 3D; MobileHand 3D; our tiny 2D->3D lifter). Light 3D
  candidate found: **MobileHand** (15 MB, non-MediaPipe, 21 3D joints + 778
  vertices). Its ONNX network (5.55 MB, 224x224 fp32) runs in 2.6-5.5 ms
  (onnxruntime) or 31.5 ms in pure-Rust tract, PA-MPJPE 9.18 mm against
  WiLoR on the test photos. Not in the EXE yet: needs a non-MediaPipe hand
  crop detector, the MANO joint layer in Rust (~150 lines of matrix math), and
  the MobileHand repo has no license file. Our own synthetic-trained lifter
  (121 KB) gave no real depth on real photos. A small Rust test bench
  (`mausely-lab`, Win32 GUI) for this model is on the branch and in the
  `lab-v0.1` pre-release. Every model from the ideas file is checked one by
  one in `experiments/3d_models/MODELS.md`; lab details in `LAB.md`.
- Faster model check: the MediaPipe "hand_landmark_lite" ONNX from GitHub
  (Daming-TF/Mediapipe-hands) is the same 1.01M-parameter network with NCHW
  input (6.6 ms vs 7.4 ms in onnxruntime, same accuracy family), so it is not
  shipped; the app instead skips every 2nd palm detection while searching and
  runs the classifier without tract. `HandDet.onnx` (302k) failed to load
  (shape error) and uses a different anchor layout.

Not verified yet (no Windows 7 machine in the build environment):

- Opening a real webcam through Media Foundation on Windows 7.
- Real mouse movement / clicks through `SendInput` on Windows 7.
- Real-time frame rate on old CPUs. AI runs on the CPU with tract; the console
  shows fps. If the camera fails, run `--camera-test` and open an issue with
  the output.

## License

MIT (same as mausely). Third-party models keep their own licenses (see
upstream `cmake/Assets.cmake`).
