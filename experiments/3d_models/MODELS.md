# Hand / 3D models list from `mousemodels ideas2.html` — checked one by one

Date: 2026-12-24. Target for us: **Windows 7 SP1, old CPU only, no GPU, no Python,
no extra DLL, light EXE, hand control (21 joints / mesh), non-MediaPipe is a plus.**

Legend: P0 = test now, P1 = test when code/weights exist, P2 = not testable here
(platform/GPU), P3 = not useful for a hand mouse.

| # | Model (as in the file) | What it is | Public code / weights | Platform | License | Fit for us | Priority / status |
|---|---|---|---|---|---|---|---|
| 1 | **MobileHand** (found in round 2; same family as the file's "light 3D" ask) | MobileNetV3-small + 3-step regressor -> MANO -> 21 3D joints + 778 vertices | code + 15 MB weights (gmntu/mobilehand); no ONNX until we exported it (5.55 MB) | CPU, works in pure-Rust tract | **no LICENSE file** in repo (ask authors) | **best**: 20-30 ms/photo in PyTorch, 2.6-5.5 ms ONNX (onnxruntime), 31-37 ms in tract; PA-MPJPE vs WiLoR 9.18 mm mean | **P0 — TESTED, works**; Rust lab EXE built (`mausely-lab.exe`) |
| 1b | **micro-handpose** (svenflow/micro-handpose, checked 2026-12-26) | browser WebGPU port of MediaPipe Hands: palm detector 192x192 + landmark model 224x224 (EfficientNet-B0) + ROI tracking; 21 landmarks | MIT JS wrapper, weights derived from MediaPipe (Apache-2.0); ~7.7 MB weights from CDN | **WebGPU only** (Chrome/Edge 113+, Safari 18+); no CPU path | MIT | same accuracy family as the MediaPipe model we already run in pure Rust; needs WebGPU, not Windows 7 | **P2 — checked, not used** (no Windows 7 / CPU path; nothing better than our tract MediaPipe) |
| 2 | **ReJSHand** | lightweight CNN (ConvNeXt/Hiera backbones) for hand pose + mesh, paper 2026 | GitHub daishipeng/ReJSHand has **code only**; no weights, no ONNX, no license file | claims ONNX / edge | none stated | could be the right cross-platform model, but nothing to run without training on FreiHAND (large dataset, GPU) | **P1 — BLOCKED (no weights/ONNX)**; check repo again later |
| 3 | **fasthamer** | HaMeR (ViT-H + MANO) compiled to CoreML on Apple ANE; SOMA-X Apache-2.0 mesh by default | code + CoreML bundle (~470 MB) from Hugging Face; demo.mp4 in repo | **macOS Apple Silicon only** | code other/NOASSERTION; SOMA-X mesh Apache-2.0; MANO gated | ~0.6 ms mesh stage, ~30 FPS on M4 Air — great idea, cannot run on Windows/CPU | **P2 — NOT TESTABLE on Win7/CPU**; keep its demo.mp4 as test video source |
| 4 | **Fast-HaMeR** | distilled HaMeR, ~40 FPS on RTX 4060 Ti | **no public repo/weights found** (GitHub search 2026-12-24) | GPU | unknown | ViT-H class, needs GPU | **P2 — no code found; not tested** |
| 5 | **WiLoR / WiLoR-mini / wilor-mlx** | SOTA 3D reconstruction (YOLO hand + ViT + MANO) | WiLoR-mini code + 2.6 GB weights; **already tested** | CPU (slow), GPU, or Apple MLX | WiLoR repo / weights CC-BY-NC-ND (non-commercial; no derivatives per file) | accurate reference (778 verts), but 2.6-3.7 s/photo on CPU and 2.6 GB | **P3 — TESTED (reference), too heavy & license unsuitable to ship** |
| 6 | **FAH** | distillation from SAM 3D Body, ViT-S ~125 FPS on RTX 4070 Ti SUPER | preprint; **no code found** | GPU (fast) | unknown | body model, not hand; no code | **P3 — skipped (preprint, no code, body not hand)** |
| 7 | **InstantHMR** | human **body** mesh (20-32M params), ~1 ms on RTX / ~5 ms on phone NPU | GitHub Naturalpad-studio/InstantHMR (Apache-2.0), HF weights | GPU/NPU | Apache-2.0 code; SAM license per file | body only, 70 body keypoints; no hand pose/mesh. Not for a hand mouse | **P3 — examined, not for hand control** (candidate only if we ever add body gestures) |
| 8 | **FFMN** | lightweight body mesh net for power-line monitoring, 15 ms/img | GitHub search finds nothing relevant | research | unknown | body, not hand | **P3 — skipped** |
| 9 | **Human3R** | 4D human + scene + camera reconstruction, 15 FPS, 8 GB | fanegg/Human3R (NOASSERTION) | GPU, 8 GB | NOASSERTION | scene/body, heavy; not hand | **P3 — skipped** |
| 10 | **SAM3DBody-cpp** | C++/ONNX engine for SAM 3D Body (full body, 70 keypoints) | AmmarkoV/SAM3DBody-cpp (MIT) | near real-time on GPU | MIT | full-body mesh, not hand detail; GPU | **P3 — not for hand; revisit if body gestures wanted** |
| 11 | MediaPipe Face Mesh | face | — | CPU | Apache-2.0 | face, not hand | **P3 — not needed** |
| 12 | **3DDFA_V2** | dense 3D face mesh + head pose, ONNX CPU | cleardusk/3DDFA_V2 (MIT) | CPU ONNX | MIT; BFM2009 academic | face only | **P3 — not needed for hand mouse** |
| 13 | AlgoFace | low-cost SoC face mesh | no public repo found | SoC | — | face only | **P3 — skipped** |
| 14 | **StreamTAP3D** | 3D point tracking on video (256 points), 17 FPS at 384x512, 10 GB VRAM | no public repo found | GPU, 10 GB | — | point tracking, not hand landmarks; 10 GB | **P3 — skipped** |

## Why these priorities for our project

Our mouse needs: 21 hand joints (or a hand mesh), 10-30 FPS on an old CPU, a
small EXE without DLL, Windows 7. So:
1. Anything Apple-only (fasthamer, wilor-mlx) or GPU-only (Fast-HaMeR, FAH,
   Human3R, SAM3DBody) or needing 10 GB VRAM (StreamTAP3D) is out.
2. Anything for the body or face (InstantHMR, FFMN, SAM3DBody, 3DDFA, Face
   Mesh, AlgoFace) does not give hand landmarks. Out for now.
3. What is left for hands: ReJSHand (no weights yet), WiLoR (tested, too heavy
   + non-commercial license), and **MobileHand** (tested, light, 3D, runs in
   pure Rust). MobileHand is the winner so far.

## Test results on the 3 test photos (CPU, this VM)

| Model | Size | Time per photo | 3D? | Accuracy check |
|---|---|---|---|---|
| MediaPipe palm + handpose (main app) | 8 MB | ~60 ms (tract) | world landmarks | reference gestures: FIST, OPEN HAND, SCROLL |
| RTMPose-m hand (non-MediaPipe) | 55 MB | 112-157 ms (onnxruntime) | 2D only | geometry guess matches: FIST, pointing, V sign |
| WiLoR-mini (non-MediaPipe) | 2.6 GB | 2.6-3.7 s (torch CPU) | 3D + 778 verts | reference 3D (PA-MPJPE 0) |
| **MobileHand** (non-MediaPipe) | 15 MB weights; 5.55 MB ONNX net | 20-30 ms (torch incl. MANO); **2.6-5.5 ms ONNX net**; **31-37 ms in tract**; MANO in Rust 0.38 ms | 3D + 778 verts | PA-MPJPE vs WiLoR 5.2 / 7.9 / 14.4 mm (mean 9.18 mm) |
| our tiny 2D->3D lifter | 121 KB | 0.016 ms | 3D (flat in practice) | no real depth on photos (0.01-0.03 vs 0.57-0.72 palm) |

Note (fixed in round 4): feeding MobileHand's 3D joints into the old gesture
MLP gave wrong labels (fist -> THREE, pointing -> SCROLL, victory -> OPEN
HAND), because the MLP was trained on MediaPipe world landmarks. The lab no
longer uses that MLP. `src/lab/gesture3d.rs` is a small 3D rule on the
MobileHand joints (palm frame, finger bend, pinch distance, finger count).
With it the 3 test photos give FIST / OPEN HAND / SCROLL, same as the main
app. The rule is not trained on a gesture dataset; live gestures may need
tuning.

Round 5 (v1.1): `mausely-lab` now draws the full MANO wireframe mesh (778
points, 1538 faces; `mano_right.bin` is MNH2 with faces) under the
skeleton, and uses a larger palm-based crop (`labcore::hand_crop`, side
3.6 x palm length). `mausely-train.exe` is a separate trainer: keys 1..9,0,-
save samples in the palm frame, T trains a linear softmax (63 -> 11,
`learner.rs`) and writes `gesture_model.bin`; `mausely-lab` then uses that
model instead of the rule. Before using MobileHand in the mouse, a proper
retrain of the 81 feature MLP on MobileHand joints is still the better
long-term fix.

## Video sources from the file (for later multi-frame tests)

- fasthamer demo (two hands, ~26 FPS):
  https://raw.githubusercontent.com/VimalMollyn/fasterhamer/main/assets/demo.mp4
- HaMeR project page videos: https://geopavlakos.github.io/hamer/
- WiLoR project page videos: https://rolpotamias.github.io/WiLoR/
- YouTube (may be region-blocked): https://youtu.be/YolFnTtq38E ,
  https://www.youtube.com/watch?v=Wxui0JSesWU , https://youtu.be/mKtVg_gYwf8
Not downloaded in this round (no video pipeline yet). The photo tests use
`assets/testimages/{fist,pointing_up,victory}.jpg`.

Round 6 (v1.2, answers "hand not found, mesh floats in the air"):
`mausely-lab` now takes the 21 points from the same MediaPipe palm +
`handpose_estimation_mediapipe_2023feb` tracker as the main app (accurate),
cuts MobileHand's real training crop (box of the 21 points + 0.25 margin,
mirrored for left hands) and fits the MANO mesh onto the 21 points with a
similarity transform. The 2D gesture rule on MobileHand joints is gone; the
gestures are the main app classifier + geometric signs again, or a
`gesture_model.bin` from `mausely-train`. See `LAB.md` for numbers.
`svenflow/micro-handpose` was checked and is not used: it is a WebGPU
browser port of the same MediaPipe pipeline (needs Chrome 113+ / WebGPU,
no CPU, no Windows 7).
