Mausely Win7 — full hand-gesture mouse (Rust)
=============================================

FILES
  mausely-x86_64-win7.exe   main program (64-bit Windows 7 SP1 and newer)
  mausely-i686-win7.exe     main program for 32-bit Windows 7 (old PCs)
  models\                   AI models (required, keep next to the EXE)
    palm_detection_mediapipe_2023feb.onnx
    handpose_estimation_mediapipe_2023feb.onnx
    gesture_mlp.onnx         (only for the --parity check; app has it baked in)
    smoother.onnx
  testimages\               sample photos for --image checks
  SHA256SUMS.txt            SHA-256 checksums

On 32-bit Windows use mausely-i686-win7.exe instead of mausely-x86_64-win7.exe
in all commands below.

START
  1. Unzip the files to a folder (for example C:\Mausely).
     Keep the models folder next to the EXE.
  2. Double-click mausely-x86_64-win7.exe (or run it from a command prompt).
     A window opens with the live camera view, hand skeleton, gesture
     confidence of all 11 gestures, the control state and these instructions.
     The panel shows the hand side (RIGHT or LEFT). The window can
     be resized and scrolls (mouse wheel or scroll bar); it opens at a size
     that fits the screen. On narrow screens the camera column shrinks and
     the settings panel stays visible.
  3. It starts PAUSED (gray box). Click the big status box to turn control
     ON (green box). Hold the pause/resume gesture (FIST) for the set time
     (0.8 s by default, change it in the settings), or press Ctrl+Alt+M, to
     do the same. Click the green box to stop. A short beep sounds when
     control turns ON (high beep) or OFF (low beep); turn it off with
     "Beep when ON / OFF" in the settings.
  4. Close the window, click "Exit" or press ESC to quit.

  Optional checks in a command prompt:
       mausely-x86_64-win7.exe --list-cameras
       mausely-x86_64-win7.exe --camera-test
       mausely-x86_64-win7.exe --camera 1      (use camera #1 in the GUI)
       mausely-x86_64-win7.exe --console       (old text-only mode, no window)

SETTINGS (right panel of the window, saved in mausely.ini next to the EXE)
  Big status box (green / gray / amber)
       Click to start or stop control. When the video is paused, click it to
       resume the video.
  Pause video (freeze)  (under the camera picture)
       Stops the camera and the preview, turns control off and releases every
       mouse button. Click again to resume.
  Pointer: INDEX FINGERTIP / PALM CENTRE
       What moves the cursor: the index finger tip, or the middle of the palm.
  Stability - / + (1..10)
       More = steadier pointer and slower gesture switching. Less = quicker
       and more shaky. Default 7.
  Pointer speed - / + (1..10)
       Fastest cursor move per second. Stops the pointer from jumping away.
  Dead zone - / + (0..10)
       Ignore small hand moves (2 screen pixels per step). More = less shaky.
  Fist hold to stop - / + (0.2 .. 3.0 s)
       How long the stop/resume gesture must be held before control turns ON
       or OFF.
  Scroll speed - / + (1..10)
       Scroll wheel speed.
  Drag start - / + (1..10)
       How far the hand must move while pinching before a click becomes a
       drag. More = a click stays still more easily.
  Scroll check (V sign vs pinch): ON / OFF
       Uses hand geometry to keep SCROLL (V sign) and PINCH MIDDLE apart,
       because the AI model sometimes mixes them. Keep it ON normally.
  Calibrate area
       Click it, point the index finger at one corner of your working area,
       click "Set point 1"; move to the opposite corner, click "Set point 2".
       The area is saved and the pointer stays inside it.
       Gestures are paused while calibrating.
  Reset area
       Back to the default middle area of the picture.
  Test mode: ON (fake mouse circle)
       The real mouse is NOT touched. The left side shows a fake screen with
       a drawn circle, the LEFT / RIGHT button state and the last action, and
       a matching circle floats over the desktop at the fake pointer position
       (it is click-through). Click again to return to the camera view.
  Tap click (dip index finger): ON / OFF
       Left click WITHOUT a pinch: while moving the pointer, dip the index
       finger and release quickly = one click. Hold the dip and move = drag;
       release the finger = drop. On by default.
  Dwell click (hold still to click): ON / OFF
       Park the pointer on a target and keep still. The amber bar in the
       status box fills, then one left click fires. Move away to rearm.
  Dwell click time - / + (0.3 .. 3.0 s)
       How long the pointer must stay still before a dwell click.
  Fast search (half palm checks): ON / OFF
       While no hand is seen, run the slow palm detector on every 2nd frame
       only. Same detection, less CPU. On by default.
  Hand to use: ANY HAND / RIGHT HAND / LEFT HAND
       Which hand moves the mouse. Any = both hands work (default). Choose
       RIGHT or LEFT and the other hand is ignored (no cursor move, no
       clicks from it). The panel shows the hand it sees: RIGHT or LEFT.
  Beep when ON / OFF: ON / OFF
       Short beep when control turns ON or OFF (high = ON, low = OFF).
       On by default.
  GESTURE buttons (OPEN HAND ... FOUR)
       5 AI model gestures + 6 geometry gestures (THUMBS UP, THUMBS DOWN,
       ROCK, CALL ME, THREE, FOUR). Every gesture is listed. Click a button
       to change the function of that gesture. The 6 functions are: Move
       pointer, Left click, Right click, Scroll wheel, Pause / resume, Off
       (ignored). So there are 6 x 11 = 66 assignments. The 6 geometry
       gestures start Off; set one to Left click if you prefer it over
       pinch or tap.

DEFAULT GESTURE -> FUNCTION (control must be ON)
  OPEN HAND ................ move the pointer (index fingertip, or palm
                             centre when "Pointer: PALM CENTRE" is selected)
  PINCH INDEX .............. left click; keep pinching and move to drag
  PINCH MIDDLE ............. right click
  SCROLL ................... scroll (move the hand up/down or left/right)
  FIST held (0.8 s default)  pause / resume control
  THUMBS UP / THUMBS DOWN / ROCK / CALL ME / THREE / FOUR ... Off (assign)

CLICK WITHOUT PINCH
  - Quick dip of the index finger = left click (tap click, on by default).
    The pointer waits on the spot where the dip started, so the click stays
    on the target. Hold the dip to drag.
  - Keep the pointer still for the dwell time = left click (dwell click).
  - Or give THUMBS UP the function Left click in the gesture list.

STEADY POINTER
  - Small hand shake inside the dead zone (+2 px) no longer moves the pointer.
    Move the hand further and the pointer follows at once.
  - Stability - / + changes the smoothness; Dead zone - / + changes how much
    shake is ignored.

NOTES
  - No installer, no admin rights, no DLL files to copy. The EXE imports only
    DLLs that Windows 7 SP1 already has (system DLLs and Media Foundation).
  - The camera is read with Media Foundation (RGB32). If your camera is not
    detected, try --camera 1 or --camera 2, and send the text from
    --camera-test.
  - The hand tracking AI runs on the CPU with tract (pure Rust ONNX). The
    gesture classifier is baked into the EXE (no model file, no runtime).
    On older CPUs the frame rate can be low; the window shows fps and timing
    live. Fast search halves the palm-detector work while no hand is seen.
  - The active area for the cursor is the middle of the camera picture by
    default (20%..80% wide, 15%..75% high). Use "Calibrate area" to fit it to
    your hand range. The picture is mirrored so moving your hand right moves
    the cursor right. A thin outline shows the active area on the picture.
  - The GUI is native Win32/GDI (user32 + gdi32 only). No extra DLL, no GPU.
    In console mode (--console) the status prints every 2 seconds and ESC quits.
  - All 11 gestures are listed with a live bar and percent under the camera
    picture: 5 model classes + 6 geometry gestures (THUMBS UP, THUMBS DOWN,
    ROCK, CALL ME, THREE, FOUR). In --console mode the same list is printed
    every 2 seconds, and --image prints it for a photo.
  - Run --selftest to check the logic (no camera needed).
  - --image photo.jpg runs hand tracking and gesture AI on a JPEG photo.
    Try: mausely-x86_64-win7.exe --image testimages\fist.jpg

BUILD
  Rust nightly + rust-src, targets x86_64-win7-windows-gnu, -Z build-std.
  Details: see ../TESTING.md and ../build-win7.sh.
