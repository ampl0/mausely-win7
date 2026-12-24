# mausely-lab — small Rust EXE + light GUI to test the light 3D model

A separate Win32/GDI program for the experimental branch. It runs the
MobileHand 3D pipeline fully in Rust (no Python, no DLL, Windows 7 SP1):

```
camera / --image photo.jpg
  -> hand box from the MediaPipe palm detector (box only, ~35 ms)
  -> 224x224 crop
  -> MobileHand ONNX (5.55 MB) with tract .................. 31-37 ms here
  -> 39 MANO params
  -> MANO joints in pure Rust (src/lab/mano.rs) ........... 0.38 ms
  -> 21 3D joints (mm) -> skeleton, gesture list, fps in the window
```

## Files (on this branch)

| File | What it is |
|---|---|
| `src/bin/mausely_lab.rs` | the GUI (Win32 + GDI only, ~500 lines): picture + 21-point skeleton + 11 gesture bars + fps/ms |
| `src/lab/mobilehand.rs` | MobileHand ONNX runner (tract, pure Rust) |
| `src/lab/mano.rs` | MANO linear blend skinning in Rust: 39 params -> 21 joints (mm); reads `mano_right.bin` |
| `examples/lab_parity.rs` | host test: Rust pipeline vs PyTorch results (no Windows needed) |
| `experiments/3d_models/mobilehand/export_lab_data.py` | makes `mano_right.bin`, `mobilehand_net.onnx` copy, 3 crops, `expected.txt` |
| `experiments/3d_models/mobilehand/mausely_lab.rs.txt` etc. | copies of the lab Rust sources for reference |

## Build

On the branch, `Cargo.toml` has a second binary:

```
[[bin]]
name = "mausely-lab"
path = "src/bin/mausely_lab.rs"
```

`./build-win7.sh` also copies `release/mausely-lab-x86_64-win7.exe` and
`release/mausely-lab-i686-win7.exe` (26.2 MB / 22.2 MB; pure Rust, same
Win7-only imports as the main EXE, no new DLL).

## Prepare the data (not in git: license reasons)

The EXE needs three files:

1. `models\palm_detection_mediapipe_2023feb.onnx` — copy from the main
   release (Apache-2.0, MediaPipe). Used only to find the hand box.
2. `mobilehand_net.onnx` — the 5.55 MB MobileHand encoder+regressor:
   run `run_mobilehand.py` (needs /tmp/mobilehand from gmntu/mobilehand + its
   15 MB weights; writes `results/mobilehand_net.onnx`).
3. `mano_right.bin` — from your own MANO_RIGHT.pkl (MANO license):
   `export_lab_data.py` writes it (1.47 MB) next to itself; the repo root
   `labdata/` was used for tests here.

Put all three next to `mausely-lab.exe` (or pass `--models DIR --data DIR`).

## Run

```
mausely-lab.exe                         live camera 0
mausely-lab.exe --camera 1
mausely-lab.exe --image testimages\fist.jpg
mausely-lab.exe --models models --data .
```
Window: left the (mirrored) picture with the crop box and the 21-point 3D
skeleton projected back onto the picture; right: fps, model ms, MANO ms,
palm length in mm, and the same 11 gestures with percent bars. ESC or the
close button quits.

## Verified here (Linux host, no Windows)

- `cargo run --release --example lab_parity -- ../labdata`:
  - Rust tract MobileHand vs PyTorch params: max abs diff 0.00046 (f32 noise).
  - Rust MANO joints vs PyTorch MobileHand joints: **max diff 0.000 mm** on
    all 3 test photos (fist, pointing_up, victory), palm 88.9 / 86.1 / 87.7 mm.
  - Timing: MobileHand 31.3 / 33.3 / 36.9 ms, MANO 0.36-0.39 ms per call.
- Windows 7 cross-build: both lab EXEs build with `./build-win7.sh`.

## Not verified / limits

- The GUI has NOT been run on Windows 7 (no Windows/Wine here). Drawing,
  click-free operation, camera and speed on the target PC are untested.
- The hand box still comes from the MediaPipe palm detector. A fully
  non-MediaPipe detector is still open (the RTMDet-nano hand ONNX fails in
  tract: `TopK` in its baked NMS). The 3D model itself is MobileHand.
- Left hands: MobileHand is trained on right hands; mirror the crop later.
- Gesture labels: the main gesture MLP was trained on MediaPipe world
  landmarks, so on MobileHand's 3D joints it gives wrong labels (fist ->
  THREE, pointing -> SCROLL, victory -> OPEN HAND). Needs a small retrain
  on MobileHand joints (same 81 features).
- Only photos tested, no webcam, no multi-frame video test yet.
