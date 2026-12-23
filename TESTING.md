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
