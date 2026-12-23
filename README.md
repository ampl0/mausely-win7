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
   - below the video: confidence bars for the 5 gestures and a "Pause video"
     button that freezes the camera and the preview;
   - right: a big clickable status box (green = ON, gray = OFF, amber =
     paused / calibrating), the current gesture and the function it runs,
     fps / timing, the settings buttons (including the hold time of the
     stop/resume gesture), the gesture-to-function list and "Exit";
   - every control is drawn directly on the window page, so nothing can
     disappear when the window is resized or scrolled; on narrow screens the
     camera column shrinks and the right panel stays visible;

   It starts **paused**. Click the big status box (or press `Ctrl+Alt+M`, or
   hold the pause/resume gesture for the set time while the bar fills) to turn
   control ON. Click it again to stop. `ESC` (window in front) or the close
   button quits.
   When started from a command prompt, the console stays; when started by
   double-click, the black console window is hidden automatically.

Default gesture → function assignment (every row can be changed in the window):

| Model gesture | Default function |
|---|---|
| OPEN HAND | Move pointer (index fingertip, or palm centre if selected) |
| PINCH INDEX | Left click; keep pinching and move to drag |
| PINCH MIDDLE | Right click |
| SCROLL | Scroll wheel |
| FIST held (default 0.8 s) | Pause / resume control |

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
| Gesture buttons (OPEN HAND ... FIST) | Every model gesture in the list can be assigned to a function: Move pointer, Left click, Right click, Scroll wheel, Pause / resume, or Off (ignored). Click a button to cycle its function. |

The model has 5 gestures (OPEN HAND, PINCH INDEX, PINCH MIDDLE, SCROLL, FIST).
Each one can run any of 6 functions (move, left click, right click, scroll,
pause/resume, off), so there are 6 x 5 = 30 assignments to choose from.

While calibrating, gestures are paused and the pointer is frozen. The pointer
stays inside the calibrated area. The green outline on the camera picture
shows the active area. The fake-mouse circle is click-through (it does not
block the mouse) and never appears outside test mode.

## How it is built

- **Rust** (nightly, `-Z build-std`) with tier-3 targets
  `x86_64-win7-windows-gnu` and `i686-win7-windows-gnu`; `rust-lld` + MinGW
  import libraries. (Anthropic's Rattle is Linux x86-64 only, so it cannot
  target Windows 7.)
- **tract-onnx** runs all ONNX models in pure Rust. No `onnxruntime.dll`
  (official ORT prebuilt binaries dropped Windows 7 after 1.11.1).
  Models: MediaPipe palm detection + hand landmarks (OpenCV Zoo, Apache-2.0),
  `gesture_mlp.onnx` and `smoother.onnx` from mausely.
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
- Core logic selftest passes.

Not verified yet (no Windows 7 machine in the build environment):

- Opening a real webcam through Media Foundation on Windows 7.
- Real mouse movement / clicks through `SendInput` on Windows 7.
- Real-time frame rate on old CPUs. AI runs on the CPU with tract; the console
  shows fps. If the camera fails, run `--camera-test` and open an issue with
  the output.

## License

MIT (same as mausely). Third-party models keep their own licenses (see
upstream `cmake/Assets.cmake`).
