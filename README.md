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
   - left: live camera view with the hand skeleton drawn on it and an outline
     of the active hand area (in test mode: a fake desktop with a drawn
     mouse pointer - see "Settings, calibration and test mode" below);
   - below: confidence bars for the 5 gestures;
   - right: control state (green = ON, gray = OFF), current gesture,
     fps / timing, the instructions, and the settings buttons;
   - buttons: "Turn control ON/OFF", "Exit" and the settings rows.

   It starts **paused**. Hold a fist for ~1 second (the green bar under
   "CURRENT GESTURE" fills) to turn control ON. `Ctrl+Alt+M` or the button
   toggles control. `ESC` (window in front) or the close button quits.
   When started from a command prompt, the console stays; when started by
   double-click, the black console window is hidden automatically.

| Gesture | Action |
|---|---|
| Index fingertip | Move the cursor (default pointer mode) |
| Open hand | Move the cursor (palm mode) |
| Thumb + index pinch | Left click; keep pinching and move to drag |
| Thumb + middle pinch | Right click |
| V sign | Scroll |
| Fist held ~1 s | Pause / resume control |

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
| Pointer: INDEX FINGERTIP / PALM CENTRE | What moves the cursor: the tip of the index finger, or the middle of the palm. |
| Stability - / + (1..10) | More = smoother and slower pointer. Less = quicker and less smooth. |
| Speed limit - / + (1..10) | Fastest cursor move per second. Stops the pointer from jumping across the screen. |
| Dead zone - / + (0..10) | Ignore small hand moves (2 screen pixels per step). |
| Calibrate area | Two points: point the index finger at one corner of your working area, click "Set point 1"; move to the opposite corner, click "Set point 2". The area is saved. |
| Reset area | Back to the default middle area of the picture. |
| Test mode: ON (fake mouse) | The left side shows a fake screen with a drawn mouse pointer, LEFT / RIGHT button state and the last action. The real mouse is NOT moved. |

While calibrating, gestures are paused and the pointer is frozen. The pointer
stays inside the calibrated area. The green outline on the camera picture
shows the active area.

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
