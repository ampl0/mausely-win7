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
