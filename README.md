# Mausely Win7 (Rust)

A small hand-gesture mouse for **Windows 7 SP1 (32/64-bit)** and low-end PCs.
It is a Rust port of [mahdidigitalx-oss/mausely](https://github.com/mahdidigitalx-oss/mausely):
webcam in, MediaPipe hand tracking + a tiny MLP, `SendInput` mouse out.

**New in 0.5.0 (the big one):** a tabbed window where the camera picture never
scrolls out of sight, and a real gesture trainer made for people:

- **Tabs, not one long page:** `Control`, `Gestures`, `Train`, `Settings`,
  `Help` at the top. The live camera stays on the left on every tab; only the
  right panel changes. Nothing has to be scrolled to find a button.
- **Teach by key:** on the `Train` tab press `1`-`9` or `A`-`Z` (or `Space`
  for the selected one) to save a sample of the hand in the camera for that
  gesture. Works for your own new names (type a name, `Enter`) **and** for
  the built-in gestures (teach your own FIST, your own SCROLL, ...).
- **The fist can no longer start the mouse while you train:** the `Train`
  tab pauses control and ignores the fist toggle. Open it, teach, close it.
- **See what you saved before training:** every sample is shown as a small
  photo (thumbnail) under the name; click a photo to pick its gesture, `x`
  deletes one sample, `Delete its samples` removes a gesture's samples.
- **Your gestures get a key and a function:** each one has its own key badge
  and a function button on the `Gestures` tab; the training result shows its
  quality (training accuracy and held-out accuracy on a kept-back sample).
- **`--replay <photo or folder>`:** use photos as if they came from a webcam,
  so the whole app can be tried (and gestures taught) without a camera.

![Control tab](docs/ui-0.5.0-control.png)

![Train tab](docs/ui-0.5.0-train.png)

*(Screens above: the 0.5.0 window on Wine in a sandbox, started with
`--replay testimages\victory.jpg`. The first shows the Control tab with the
built-in model; the second shows the Train tab with saved samples, their
photos and the "samples changed since the last training" warning.)*

## Download

Ready builds are on the [Releases](../../releases) page:

| File | What it is |
|---|---|
| `mausely-0.5.0-64bit.zip` | **64-bit Windows 7** main app — `mausely-x86_64-win7.exe` + `models` + test photos + README |
| `mausely-0.5.0-32bit.zip` | **32-bit Windows 7** main app — `mausely-i686-win7.exe` + `models` + test photos + README |
| `mausely-0.5.0-nomodel-64bit.zip` | 64-bit EXE only, **without** the big ONNX models (use your own `models` folder) |
| `mausely-lab-1.2-64bit.zip` | Lab 1.2 (64-bit): 21 points + 3D mesh + `mausely-train.exe` + models |
| `mausely-lab-1.2-32bit.zip` | Lab 1.2 (32-bit) |
| `mausely-lab-1.2-nomodel-64bit.zip` | Lab 1.2 64-bit without the big ONNX models |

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
   A window opens (native Win32/GDI, no extra DLL). It has five tabs:
   `Control`, `Gestures`, `Train`, `Settings`, `Help` (top bar) and a status
   pill in the top right corner that is always visible:

   - **left, on every tab:** live camera view with the hand skeleton drawn
     on it and an outline of the active hand area; under it a "NOW" strip
     (current gesture, the function it runs, fps, camera) that never
     scrolls away. In test mode the fake-mouse circle and its status strip
     are drawn over it;
   - **right, one tab at a time (no page scrolling at all):**
     - `Control`: the big clickable status box (green = ON, gray = OFF,
       amber = paused / calibrating), the current gesture with a bar and
       percent for **every** gesture (11 built-in + your own), and the most
       used buttons (pointer mode, test mode, pause video, calibrate);
     - `Gestures`: every gesture - built-in and your own - with its key
       badge and a function button (Move pointer, Left click, Right click,
       Scroll wheel, Pause / resume, Off). Click to cycle;
     - `Train`: save samples, see them as photos, delete them, train;
     - `Settings`: all tuning buttons (stability, speed, dead zone, fist
       hold time, scroll speed, drag start, dwell time, scroll check, tap
       click, dwell click, fast search, hand to use, beep, test mode,
       calibrate / reset area);
     - `Help`: the short manual, keys and troubleshooting;
   - every control is drawn directly on the window, so nothing can vanish
     when the window is resized; the minimum window size keeps every tab
     fitting on screen;
   - the window has no scroll bar. The mouse wheel is never needed to reach
     a button or the camera;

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
- **All gestures listed**: on the `Control` tab every gesture (the 11
  built-in ones and your own) has a bar and a percent (0..100%). In
  `--console` mode the same list is printed every 2 seconds, and `--image`
  prints it for a photo.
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
mausely-x86_64-win7.exe --replay testimages\victory.jpg   (photos instead of the webcam)
mausely-x86_64-win7.exe --replay testimages                (the three photos one after another)
mausely-x86_64-win7.exe --selftest
mausely-x86_64-win7.exe --benchmark 200
```
On 32-bit Windows use `mausely-i686-win7.exe`.

## Settings, calibration and test mode

In the window, the `Settings` tab has the tuning buttons (the status box,
pointer mode, test mode, pause video and calibrate are on the `Control` tab
and in the top bar). All settings are saved in `mausely.ini` next to the EXE
and load again on the next start. Hand edits and comments in the file are
kept when the app saves it.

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
| Test mode: ON (fake mouse circle) | The real mouse is NOT moved. A drawn circle floats over the desktop at the fake pointer position (green = on, blue = left, red = right) and a strip under the camera shows the fake pointer position and the last action. |
| Tap click: ON / OFF | Left click by dipping the index finger (quick dip = click, hold = drag). |
| Dwell click: ON / OFF | Left click by resting the pointer still for the dwell time. |
| Dwell click time - / + (0.3 .. 3.0 s) | How long the pointer must stay still before a dwell click. |
| Fast search: ON / OFF | Run the palm detector on every 2nd frame only while no hand is seen (halves the search CPU load). |
| Hand to use: ANY / RIGHT / LEFT | Which hand controls the mouse. The other hand is ignored. |
| Beep when ON / OFF: ON / OFF | Short beep when control turns ON or OFF. |
| Gesture buttons (`Gestures` tab: OPEN HAND ... FOUR and your own) | Every gesture can be assigned to a function: Move pointer, Left click, Right click, Scroll wheel, Pause / resume, or Off (ignored). Click a button to cycle its function. |

The model has 5 gesture classes (OPEN HAND, PINCH INDEX, PINCH MIDDLE,
SCROLL, FIST) and geometry adds 6 signs (THUMBS UP, THUMBS DOWN, ROCK, CALL
ME, THREE, FOUR). Each of the 11 gestures can run any of 6 functions (move,
left click, right click, scroll, pause/resume, off), so there are 66
assignments to choose from.

## Teach your own gestures (`Train` tab)

The `Train` tab is a small gesture trainer. **While this tab is open control
is paused**: the fist does not turn the mouse ON and nothing is clicked or
scrolled, even if you are teaching a fist. The camera and hand tracking keep
running.

1. **Pick what you teach.** Either press the gesture's key (`1`-`9`, then
   `A`-`Z`: built-in gestures are `1`...`B`, your own names get the next
   letters), use the `‹` / `›` buttons, or type a new name in the name box
   and press `Enter` / `Add name` (for example `PEACE`; upper case, up to 24
   characters, up to 24 own gestures). Typing a built-in name (for example
   `FIST`) picks that built-in gesture - you can teach the model your own
   version of it, and it keeps using that gesture's function.
2. **Save samples.** Show the hand in the camera and press the gesture's key
   or `Space` (or click **Save sample for this hand**). Save 3-5 samples per
   gesture with small changes of angle and distance. Each sample stores the
   81 hand numbers the AI uses **and a small photo** of that moment.
3. **Check what you saved.** The photo grid shows every saved sample grouped
   by gesture: click a photo to select its gesture, click the `x` in its
   corner to delete that one sample, `Delete its samples` clears a whole
   gesture, and `Delete last` removes the newest sample of the selected
   gesture. The counts next to the gesture selector show how many samples
   each gesture has. The grid pages with `‹` / `›` when there are more.
4. **Train.** Press **Train now** (or just keep adding samples: once a model
   exists, every new sample retrains it). You need samples for at least 2
   different gestures. The app learns a small linear softmax model
   (81 hand features -> your gestures) in pure Rust and shows the result,
   e.g. `Model: 3 gesture(s), 15 sample(s), train 100%, held-out 93%`.
   *held-out* is the share of the newest sample of each gesture that the
   model got right when it was not allowed to learn from it - a quick
   quality check. Between 60% and 100% the model blends with the built-in
   AI: 4 or more samples of a gesture let your model take over that
   gesture, fewer samples only help it.
5. **Give your gesture a function.** On the `Gestures` tab your own gesture
   appears with its key badge (the next letter) and a function button:
   Move pointer, Left click, Right click, Scroll wheel, Pause / resume or
   Off. A new gesture starts Off; while it is Off it is ignored and the
   built-in gestures work as before. While you are on the `Train` tab the
   Gestures and Control tabs keep showing the live percents.

Files (same folder as `mausely.ini`):
- `gesture_samples.bin` - saved samples (name + 81 numbers + photo thumbnail)
- `personal_model.bin` - the trained model, with its accuracy numbers
- `gesture_funcs.txt` - your gesture names and the function each one runs

Samples from 0.4.x (`custom_gestures.txt` / `custom_gestures.bin`) are
imported automatically on the first start and the old files are renamed to
`*.old`. If a model is older than the saved samples (for example a sample was
deleted and the app closed before training), the tab says so in amber and
asks for `Train now`.

**No webcam? Try it with photos.** `mausely.exe --replay
testimages\victory.jpg` feeds that photo to the app as if it were the camera
(a folder replays all its `.jpg` files in a loop), so you can open the
`Train` tab, save samples and train without any camera. Combine it with test
mode: the real mouse is never touched.

While calibrating, gestures are paused and the pointer is frozen. The pointer
stays inside the calibrated area. The green outline on the camera picture
shows the active area. The fake-mouse circle is click-through (it does not
block the mouse) and never appears outside test mode.

## If mausely.exe stops working (log file)

Every start writes `mausely.log` next to `mausely.exe` (in the temp folder when
the EXE folder is read-only; the previous start is kept as `mausely.prev.log`).
It records the model files, the window creation, the first window paints, the
worker stages (model loading, camera), the custom gesture trainer actions,
every Rust panic, and a Windows crash (exception code and EXE offset of the
fault). Attach this file when you report a crash. Set `MAUSELY_LOG=0` to turn
it off, or `MAUSELY_LOG=C:\path\file.log` to choose another file.

Fixed in 0.4.1: Win32 class names, window titles and font faces are now
null-terminated UTF-16. Without the trailing 0, `CreateWindowExW` could fail
or read past the string and crash exactly when the window opened.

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
- Core logic selftest passes. `cargo test --lib`: 16 unit tests pass,
  including the personal gesture learner (`custom::tests`: train 3 gestures
  with a held-out sample, blend with the built-in AI, save + load samples,
  model, thumbnails and functions). `tests/core_test.rs`: 17 integration
  tests pass (also dynamic gesture slots in the engine, settings file merge).
- `tests/teach_test.rs` (real hand model, test photos): saves samples with
  thumbnails, deletes one, trains, reloads from disk, checks that the custom
  gesture VICTORY beats the built-in classes and left-clicks in the gesture
  engine, and that a personal FIST keeps the FIST function.
- GUI on Wine (64-bit EXE, Xvfb, `--replay testimages/victory.jpg`): window
  opens, all five tabs render and switch, typing a name + `Enter` adds it,
  `Space`/`1` save samples with photos, the photo grid shows them, `x`
  deletes one, `Train now` writes `personal_model.bin` and shows the
  accuracy line, clicking a function button saves `gesture_funcs.txt`, test
  mode shows the fake mouse and its strip. Not looked at on a real Windows.
- Hand side from the model on the test photos: all three are RIGHT hands
  (handedness 0.994-0.999); `--image` prints side, handedness percent and
  the percent of all 11 gestures.
- Baked classifier matches `gesture_mlp.onnx` (tract) exactly on the test
  photos (`cargo run --example parity`: max diff 0.000000); on this VM one
  call takes 4.6 µs baked vs 8.3 µs through tract.
- Experimental branch `experimental/3d-non-mediapipe` (not main): runs
  non-MediaPipe and 3D hand models on the same test photos with Python
  (OpenMMLab RTMPose-m hand ONNX; WiLoR 3D hand reconstruction). See
  `experiments/3d_models/README.md` on that branch. These models are not in
  the EXE: RTMPose is 2D only, and WiLoR needs ~2 GB of Python/PyTorch and
  about 5 s per frame on CPU.
- Lab v1.2 (experimental branch, separate EXEs `mausely-lab.exe` and
  `mausely-train.exe`, 64-bit and 32-bit): 21 hand points from the MediaPipe
  hand landmark model (same as the main app), MobileHand 3D -> MANO mesh
  wireframe (778 points) fitted onto those points, the gesture trainer, and
  all gesture bars live under the webcam. The main app has its own gesture
  trainer (`Train` tab, `src/custom.rs`, `gesture_samples.bin` /
  `personal_model.bin` / `gesture_funcs.txt`). GUI not run on real Windows
  yet; see `experiments/3d_models/LAB.md`.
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
