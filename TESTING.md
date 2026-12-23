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
