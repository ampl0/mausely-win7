//! Shared live pipeline (camera -> hand tracking -> gesture AI -> mouse output).
//! Runs on a worker thread so the console and the GUI use the same code.
#![cfg(windows)]

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

use mausely_core::camera::Camera;
use mausely_core::classifier::GestureClassifier;
use mausely_core::custom::{self, CustomModel, Sample};
use mausely_core::diag;
use mausely_core::features::compute_features;
use mausely_core::geometric;
use mausely_core::geometry::{Landmarks, Vec2};
use mausely_core::gesture::{EngineInput, Func, GestureEngine, Pose, PoseProbs, MODEL_POSES, NUM_POSES};
use mausely_core::mouse::{ActiveRegion, CursorMapper, MouseAction, MouseActionType, ScreenRect};
use mausely_core::settings::{self, HandSide, PointerMode, Settings};
use mausely_core::smoother::{OneEuroFilter, Stabilizer};
use mausely_core::tap::TapClicker;
use mausely_core::vision::{Frame, HandTracker, TrackerTimes};
use mausely_core::win7;

/// Display names for every gesture (5 model classes + 6 geometric ones).
pub use mausely_core::gesture::POSE_NAMES;

/// Commands from the GUI for the custom gesture trainer (run by the worker).
pub enum CustomCmd {
    Add(String),
    Undo,
    Train,
    Clear,
}

/// A copy of the live state, taken by the GUI once per paint.
#[derive(Clone)]
pub struct Snapshot {
    pub stage: String,
    pub error: Option<String>,
    pub camera_index: usize,
    pub width: i32,
    pub height: i32,
    pub frame: Option<Arc<Frame>>,
    /// Hand landmarks in camera image pixels (x, y), valid when `hand_valid`.
    pub landmarks: Option<Landmarks>,
    pub hand_valid: bool,
    pub probs: [f32; 5],
    /// Percent input of all 11 gestures (5 model + 6 geometry) for the bars.
    pub pose_probs: PoseProbs,
    /// Side of the hand that is tracked now (None = no hand).
    pub hand_side: Option<HandSide>,
    /// Model handedness score of the tracked hand (0..1, > 0.5 = right).
    pub handedness: f32,
    pub pose: Option<Pose>,
    /// Function assigned to the current gesture.
    pub func: Option<Func>,
    pub control_on: bool,
    /// Camera is paused: the preview is frozen and control is off.
    pub paused_video: bool,
    pub fps: f64,
    pub palm_ms: f64,
    pub lm_ms: f64,
    /// Pointer position in screen pixels (real cursor, or the fake one in test mode).
    pub cursor: Vec2,
    pub fist_progress: f32,
    /// Dwell click countdown 0..1.
    pub dwell_progress: f32,
    pub frames: u64,
    /// Settings active for this frame.
    pub settings: Settings,
    /// Test mode: the fake mouse is used and the real mouse is NOT moved.
    pub test_mode: bool,
    /// The hand moved faster than the speed limit (pointer was held back).
    pub speed_limited: bool,
    /// Left / right button pressed by the gesture engine.
    pub left_down: bool,
    pub right_down: bool,
    /// Index fingertip in the mirrored picture, normalized 0..1.
    pub index_tip: Option<Vec2>,
    /// Text of the last mouse action (shown in the test window).
    pub last_action: String,
    /// Screen size used for mapping (virtual desktop).
    pub screen: ScreenRect,
    /// Path of the settings file.
    pub settings_path: String,
    /// Calibration points already captured (mirrored picture coordinates 0..1).
    pub cal_first: Option<Vec2>,
    pub cal_second: Option<Vec2>,
    /// Short status / hint about calibration or the hand area.
    pub cal_hint: String,
    /// Custom gestures taught by the user (names of the loaded model).
    pub custom_names: Vec<String>,
    /// Live confidence of every custom gesture (same order as custom_names).
    pub custom_probs: Vec<f32>,
    /// Best custom gesture when its confidence is at least ACTIVE_CONF.
    pub custom_top: Option<usize>,
    /// Number of saved samples per custom gesture.
    pub custom_counts: Vec<usize>,
    /// Total saved custom samples.
    pub custom_samples: usize,
    /// Status line of the custom gesture trainer.
    pub custom_msg: String,
}

impl Default for Snapshot {
    fn default() -> Self {
        Self {
            stage: "Starting...".into(),
            error: None,
            camera_index: 0,
            width: 0,
            height: 0,
            frame: None,
            landmarks: None,
            hand_valid: false,
            probs: [0.0; 5],
            pose_probs: [0.0; NUM_POSES],
            hand_side: None,
            handedness: 0.0,
            pose: None,
            func: None,
            control_on: false,
            paused_video: false,
            fps: 0.0,
            palm_ms: 0.0,
            lm_ms: 0.0,
            cursor: Vec2::default(),
            fist_progress: 0.0,
            dwell_progress: 0.0,
            frames: 0,
            settings: Settings::default(),
            test_mode: false,
            speed_limited: false,
            left_down: false,
            right_down: false,
            index_tip: None,
            last_action: String::new(),
            screen: ScreenRect::default(),
            settings_path: String::new(),
            cal_first: None,
            cal_second: None,
            cal_hint: String::new(),
            custom_names: Vec::new(),
            custom_probs: Vec::new(),
            custom_top: None,
            custom_counts: Vec::new(),
            custom_samples: 0,
            custom_msg: String::new(),
        }
    }
}

struct Shared {
    state: Mutex<Snapshot>,
    /// New settings from the GUI. The worker applies them and writes the file.
    settings: Mutex<Option<Settings>>,
    stop: AtomicBool,
    toggle: AtomicBool,
    finished: AtomicBool,
    /// User paused the camera / preview.
    pause_video: AtomicBool,
    /// Calibration in progress: gestures pause and the pointer is frozen.
    calibrating: AtomicBool,
    /// Ask the worker to save the current index fingertip as a calibration point.
    capture_cal: AtomicBool,
    /// Ask the worker to put the hand area back to the default values.
    reset_region: AtomicBool,
    cal_first: Mutex<Option<Vec2>>,
    cal_second: Mutex<Option<Vec2>>,
    cal_hint: Mutex<String>,
    /// Custom gesture trainer commands from the GUI (in order).
    custom_cmds: Mutex<Vec<CustomCmd>>,
}

pub struct LiveHandle {
    shared: Arc<Shared>,
    join: Option<JoinHandle<()>>,
}

impl LiveHandle {
    pub fn snapshot(&self) -> Snapshot {
        // Recover from a poisoned lock so a panic elsewhere cannot kill the GUI.
        self.shared.state.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// Ask the worker to turn control ON/OFF (same as Ctrl+Alt+M).
    pub fn request_toggle(&self) {
        self.shared.toggle.store(true, Ordering::SeqCst);
    }

    pub fn is_finished(&self) -> bool {
        self.shared.finished.load(Ordering::SeqCst)
    }

    /// The GUI changed a setting. The worker applies it and saves it to the file.
    pub fn update_settings(&self, s: Settings) {
        *self.shared.settings.lock().unwrap_or_else(|e| e.into_inner()) = Some(s);
    }

    /// Enter or leave calibration mode.
    pub fn set_calibrating(&self, on: bool) {
        if on {
            *self.shared.cal_first.lock().unwrap_or_else(|e| e.into_inner()) = None;
            *self.shared.cal_second.lock().unwrap_or_else(|e| e.into_inner()) = None;
            *self.shared.cal_hint.lock().unwrap_or_else(|e| e.into_inner()) =
                "Show your index finger, then click 'Set point 1'.".into();
        } else {
            *self.shared.cal_first.lock().unwrap_or_else(|e| e.into_inner()) = None;
            *self.shared.cal_second.lock().unwrap_or_else(|e| e.into_inner()) = None;
            *self.shared.cal_hint.lock().unwrap_or_else(|e| e.into_inner()) = "Calibration cancelled.".into();
        }
        self.shared.calibrating.store(on, Ordering::SeqCst);
    }

    /// Save the current index fingertip as the next calibration point.
    pub fn capture_cal_point(&self) {
        self.shared.capture_cal.store(true, Ordering::SeqCst);
    }

    /// Put the hand area back to the default middle area.
    pub fn reset_region(&self) {
        self.shared.reset_region.store(true, Ordering::SeqCst);
    }

    /// Pause or resume the camera and the preview.
    pub fn set_paused(&self, on: bool) {
        self.shared.pause_video.store(on, Ordering::SeqCst);
    }

    /// Custom gesture trainer: add a sample of the current hand under `name`.
    pub fn custom_add(&self, name: &str) {
        self.shared.custom_cmds.lock().unwrap_or_else(|e| e.into_inner()).push(CustomCmd::Add(name.to_string()));
    }
    pub fn custom_undo(&self) {
        self.shared.custom_cmds.lock().unwrap_or_else(|e| e.into_inner()).push(CustomCmd::Undo);
    }
    pub fn custom_train(&self) {
        self.shared.custom_cmds.lock().unwrap_or_else(|e| e.into_inner()).push(CustomCmd::Train);
    }
    pub fn custom_clear(&self) {
        self.shared.custom_cmds.lock().unwrap_or_else(|e| e.into_inner()).push(CustomCmd::Clear);
    }

    /// Stop the worker and wait up to `timeout_ms` for it to release buttons and exit.
    pub fn stop_and_wait(&mut self, timeout_ms: u64) {
        self.shared.stop.store(true, Ordering::SeqCst);
        let t0 = std::time::Instant::now();
        while !self.is_finished() && t0.elapsed().as_millis() < timeout_ms as u128 {
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        if self.is_finished() {
            if let Some(j) = self.join.take() {
                let _ = j.join();
            }
        }
    }
}

/// Start the worker thread. It loads the AI models and opens the camera by itself.
pub fn spawn(models: PathBuf, camera_index: usize, console: bool) -> LiveHandle {
    let path = settings::settings_file();
    let mut saved = Settings::load(&path);
    saved.test_mode = false;
    if console {
        saved.test_mode = false;
    }
    let mut snap = Snapshot { camera_index, stage: "Starting...".into(), ..Snapshot::default() };
    snap.settings = saved;
    snap.settings_path = path.display().to_string();
    let shared = Arc::new(Shared {
        state: Mutex::new(snap),
        settings: Mutex::new(None),
        stop: AtomicBool::new(false),
        toggle: AtomicBool::new(false),
        finished: AtomicBool::new(false),
        pause_video: AtomicBool::new(false),
        calibrating: AtomicBool::new(false),
        capture_cal: AtomicBool::new(false),
        reset_region: AtomicBool::new(false),
        cal_first: Mutex::new(None),
        cal_second: Mutex::new(None),
        cal_hint: Mutex::new(String::new()),
        custom_cmds: Mutex::new(Vec::new()),
    });
    let sh = shared.clone();
    let join = std::thread::spawn(move || run_worker(sh, models, camera_index, console));
    LiveHandle { shared, join: Some(join) }
}

/// Hold radius (screen pixels) for the tremor hold: dead zone plus a small margin.
fn still_radius_px(s: &Settings) -> f32 {
    s.deadzone_px().max(4.0) + 2.0
}

fn set_stage(shared: &Shared, stage: &str) {
    diag::log(&format!("worker: stage '{stage}'"));
    if let Ok(mut s) = shared.state.lock() {
        s.stage = stage.to_string();
    }
}

fn run_worker(shared: Arc<Shared>, models: PathBuf, camera_index: usize, console: bool) {
    diag::log(&format!(
        "worker: start (camera #{camera_index}, models {}, console={console})",
        models.display()
    ));
    match session(&shared, &models, camera_index, console) {
        Err(e) => {
            diag::log(&format!("worker: stopped with ERROR: {e}"));
            if let Ok(mut s) = shared.state.lock() {
                s.error = Some(e);
                s.stage = "Error".into();
            }
        }
        Ok(()) => {
            diag::log("worker: stopped normally");
            if let Ok(mut s) = shared.state.lock() {
                s.stage = "Stopped".into();
            }
        }
    }
    shared.finished.store(true, Ordering::SeqCst);
}

/// Copy the custom gesture trainer state into the snapshot the GUI reads.
fn fill_custom(
    s: &mut Snapshot, model: &Option<CustomModel>, samples: &[Sample], msg: &str,
    probs: &[f32], top: Option<usize>,
) {
    let names: Vec<String> = model.as_ref().map(|m| m.names.clone()).unwrap_or_default();
    s.custom_counts = custom::counts(samples, &names);
    s.custom_samples = samples.len();
    s.custom_names = names;
    s.custom_probs = probs.to_vec();
    s.custom_top = top;
    s.custom_msg = msg.to_string();
}

fn session(shared: &Shared, models: &Path, camera_index: usize, console: bool) -> Result<(), String> {
    set_stage(shared, "Loading AI models...");

    let mut tracker = HandTracker::load(
        &models.join("palm_detection_mediapipe_2023feb.onnx"),
        &models.join("handpose_estimation_mediapipe_2023feb.onnx"),
    )
    .map_err(|e| format!("Cannot load hand models from {}: {e}", models.display()))?;
    let classifier = GestureClassifier::load(&models.join("gesture_mlp.onnx"))
        .map_err(|e| format!("Cannot load gesture model: {e}"))?;
    diag::log("worker: hand + gesture models loaded");

    set_stage(shared, &format!("Opening camera #{camera_index}..."));
    let mut camera = Camera::open(camera_index).map_err(|e| format!("Camera error: {e}"))?;
    diag::log(&format!("worker: camera #{camera_index} opened {}x{}", camera.width(), camera.height()));
    let screen = win7::virtual_desktop();
    {
        let mut s = shared.state.lock().unwrap_or_else(|e| e.into_inner());
        s.camera_index = camera_index;
        s.width = camera.width();
        s.height = camera.height();
        s.screen = screen;
    }
    if console {
        println!("mausely (Win7/Rust) — camera #{} {}x{}", camera_index, camera.width(), camera.height());
        println!("Open hand = move, pinch thumb+index = left click/drag, thumb+middle = right click,");
        println!("V sign = scroll, hold a fist = pause/resume (hold time is in the GUI settings).");
        println!("No pinch needed: dip the index finger (tap click) or hold still (dwell click).");
        println!("Ctrl+Alt+M toggles, ESC quits. Starts PAUSED: hold a fist, or click the status box.");
    }
    set_stage(shared, "Running");

    let path = settings::settings_file();
    let mut cur = Settings::load(&path);
    cur.test_mode = false;
    cur.sanitize();
    tracker.fast_search = cur.fast_search;
    tracker.hand_side = cur.hand_side;
    let dbl_us = win7::double_click_us();

    let mut tap_clicker = TapClicker::new();
    let mut engine = GestureEngine::new();
    engine.set_config(cur.gesture_config(dbl_us));
    let mut smooth = OneEuroFilter::new(1.0, 0.08, 1.0);
    let (mc, bt) = cur.smooth_params();
    smooth.set_params(mc, bt);
    // Hold radius for the tremor hold: dead zone plus a small margin.
    let mut stab = Stabilizer::new(still_radius_px(&cur));
    let mut mapper = CursorMapper::new(cur.region, true, screen);
    let mut times = TrackerTimes::default();
    let control_points = [0usize, 5, 9, 13, 17];
    let mut last_status = std::time::Instant::now();
    let mut fps = 30.0f64;
    let mut prev_us = 0i64;
    let mut last_t = 0i64;
    let mut frames = 0u64;
    let mut hotkey_was_down = false;
    let mut last_engine_clicked = false;
    let mut last_err: Option<String> = None;
    let mut cursor = Vec2::new(screen.width as f32 * 0.5, screen.height as f32 * 0.5);
    let mut had_hand = false;
    let mut speed_limited: bool;
    let mut test_mode = false;
    let mut calibrating = false;
    let mut paused_video = false;
    let mut last_action = String::from("none yet");
    // Custom gestures taught by the user (files next to mausely.ini).
    let ctxt = path.with_file_name("custom_gestures.txt");
    let cbin = path.with_file_name("custom_gestures.bin");
    let mut custom_samples: Vec<Sample> = custom::load_samples(&ctxt);
    let mut custom_model: Option<CustomModel> = CustomModel::load(&cbin).ok();
    let mut custom_msg = match &custom_model {
        Some(m) => format!("Loaded {} custom gesture(s), {} sample(s).", m.names.len(), custom_samples.len()),
        None => "No custom gestures yet: type a name, press 'Add sample', then 'Train & save'.".to_string(),
    };
    let mut custom_probs: Vec<f32> = Vec::new();
    let mut custom_top: Option<usize> = None;
    let mut last_world: Option<Landmarks> = None;
    diag::log(&format!(
        "worker: custom gestures: {} sample(s), model: {} (files: {}, {})",
        custom_samples.len(),
        custom_model.as_ref().map(|m| format!("{} gesture(s)", m.names.len())).unwrap_or_else(|| "none".into()),
        ctxt.display(), cbin.display()
    ));
    diag::log(&format!("worker: live loop start (settings {})", path.display()));

    while !shared.stop.load(Ordering::SeqCst) {
        // Custom gesture trainer commands from the GUI.
        let cmds: Vec<CustomCmd> = {
            let mut q = shared.custom_cmds.lock().unwrap_or_else(|e| e.into_inner());
            std::mem::take(&mut *q)
        };
        let had_cmds = !cmds.is_empty();
        for cmd in cmds {
            match cmd {
                CustomCmd::Add(raw) => {
                    let name = custom::clean_name(&raw);
                    if name.is_empty() {
                        custom_msg = "Type a gesture name first.".into();
                    } else if !custom_samples.iter().any(|s| s.name == name)
                        && custom::names_of(&custom_samples).len() >= custom::MAX_GESTURES
                    {
                        custom_msg = format!("Too many gestures (max {}).", custom::MAX_GESTURES);
                    } else if let Some(world) = &last_world {
                        if let Some(sm) = custom::sample_of(&name, world) {
                            custom_samples.push(sm);
                            custom_msg = match custom::save_samples(&ctxt, &custom_samples) {
                                Ok(()) => format!(
                                    "Sample saved for {} ({} total). Press 'Train & save'.",
                                    name, custom_samples.len()
                                ),
                                Err(e) => e,
                            };
                        }
                    } else {
                        custom_msg = "No hand seen. Show the hand, then press 'Add sample'.".into();
                    }
                }
                CustomCmd::Undo => {
                    if custom_samples.pop().is_some() {
                        let _ = custom::save_samples(&ctxt, &custom_samples);
                        custom_msg = format!("Last sample removed ({} left).", custom_samples.len());
                    } else {
                        custom_msg = "No sample to undo.".into();
                    }
                }
                CustomCmd::Train => match CustomModel::train(&custom_samples) {
                    Ok(m) => {
                        custom_msg = match m.save(&cbin) {
                            Ok(()) => format!(
                                "Trained {} custom gesture(s) from {} samples. Saved.",
                                m.names.len(), m.samples
                            ),
                            Err(e) => e,
                        };
                        custom_model = Some(m);
                    }
                    Err(e) => custom_msg = format!("Train: {e}"),
                },
                CustomCmd::Clear => {
                    custom_samples.clear();
                    let _ = custom::save_samples(&ctxt, &custom_samples);
                    custom_msg = "All custom samples cleared.".into();
                }
            }
        }
        if had_cmds {
            diag::log(&format!("worker: custom trainer -> {custom_msg}"));
        }
        // New settings from the GUI.
        if let Some(mut ns) = shared.settings.lock().unwrap_or_else(|e| e.into_inner()).take() {
            let want_test = ns.test_mode;
            ns.test_mode = false;
            // The hand area is owned by the worker (calibration), never by a GUI copy.
            ns.region = cur.region;
            ns.sanitize();
            let _ = ns.save(&path);
            cur = ns;
            tracker.fast_search = cur.fast_search;
            tracker.hand_side = cur.hand_side;
            engine.set_config(cur.gesture_config(dbl_us));
            let (c, b) = cur.smooth_params();
            smooth.set_params(c, b);
            stab.set_params(still_radius_px(&cur));
            mapper = CursorMapper::new(cur.region, true, screen);
            if want_test != test_mode {
                // Stop the gesture engine and release every real button.
                let was_real = !test_mode;
                let mut rel: Vec<MouseAction> = Vec::new();
                engine.set_enabled(false, &mut rel);
                if was_real {
                    win7::inject(&rel);
                    win7::inject(&[MouseAction::simple(MouseActionType::LeftUp), MouseAction::simple(MouseActionType::RightUp)]);
                }
                test_mode = want_test;
                last_action = if test_mode { "test mode ON".into() } else { "test mode OFF".into() };
            }
        }
        // Put the hand area back to the default middle area.
        if shared.reset_region.swap(false, Ordering::SeqCst) {
            cur.region = ActiveRegion::default();
            let _ = cur.save(&path);
            mapper = CursorMapper::new(cur.region, true, screen);
            if let Ok(mut h) = shared.cal_hint.lock() {
                *h = "Hand area reset to the default middle area.".into();
            }
        }
        // Enter or leave calibration mode. Gestures pause and the pointer waits.
        let want_cal = shared.calibrating.load(Ordering::SeqCst);
        if want_cal != calibrating {
            calibrating = want_cal;
            if calibrating {
                if test_mode {
                    // Calibration is shown on the camera picture, not on the fake screen.
                    test_mode = false;
                }
                let mut rel: Vec<MouseAction> = Vec::new();
                engine.set_enabled(false, &mut rel);
                win7::inject(&rel);
                win7::inject(&[MouseAction::simple(MouseActionType::LeftUp), MouseAction::simple(MouseActionType::RightUp)]);
            }
        }
        // Pause the camera: release every button, freeze the preview, keep the
        // worker idle until the user resumes.
        let want_pause = shared.pause_video.load(Ordering::SeqCst);
        if want_pause != paused_video {
            paused_video = want_pause;
            if paused_video {
                let mut rel: Vec<MouseAction> = Vec::new();
                engine.set_enabled(false, &mut rel);
                tap_clicker.cancel(&mut rel);
                if !test_mode {
                    win7::inject(&rel);
                    win7::inject(&[MouseAction::simple(MouseActionType::LeftUp), MouseAction::simple(MouseActionType::RightUp)]);
                }
                // Reset the gesture state so resuming starts clean.
                let _ = engine.update(&EngineInput {
                    time_us: last_t,
                    hand_present: false,
                    probs: [0.0; NUM_POSES],
                    cursor,
                });
                shared.capture_cal.store(false, Ordering::SeqCst);
                last_action = "video paused".into();
            } else {
                last_action = "video resumed".into();
            }
        }
        if paused_video {
            // Republish the state while idle so settings, test mode and
            // calibration changes are visible in the GUI.
            if let Ok(mut s) = shared.state.lock() {
                s.paused_video = true;
                s.control_on = engine.enabled();
                s.pose = engine.pose();
                s.func = engine.func();
                s.left_down = engine.left_down();
                s.right_down = engine.right_down();
                s.last_action = last_action.clone();
                s.settings = cur.clone();
                s.settings.test_mode = test_mode;
                s.settings.calibrating = calibrating;
                s.test_mode = test_mode;
                s.cal_hint = shared.cal_hint.lock().unwrap_or_else(|e| e.into_inner()).clone();
            }
            fill_custom(
                &mut shared.state.lock().unwrap_or_else(|e| e.into_inner()), &custom_model, &custom_samples, &custom_msg,
                &custom_probs, custom_top,
            );
            std::thread::sleep(std::time::Duration::from_millis(20));
            continue;
        }
        // Toggle the button in the GUI: same effect as Ctrl+Alt+M.
        if shared.toggle.swap(false, Ordering::SeqCst) {
            let mut a: Vec<MouseAction> = Vec::new();
            engine.set_enabled(!engine.enabled(), &mut a);
            if !test_mode {
                win7::inject(&a);
            }
            if cur.beep {
                win7::beep(engine.enabled());
            }
            if console {
                println!(
                    "\n[{}] control {}",
                    if engine.enabled() { "ON" } else { "OFF" },
                    if engine.enabled() { " — move your hand" } else { " — paused" }
                );
            }
        }
        if console && win7::escape_pressed() {
            break;
        }

        let raw_frame = match camera.read() {
            Ok(f) => f,
            Err(e) => {
                last_err = Some(format!("Camera read error: {e}"));
                break;
            }
        };
        let frame = Arc::new(raw_frame);
        let now_us = frame.arrival_us;
        if prev_us > 0 && now_us > prev_us {
            let dt = (now_us - prev_us) as f64 * 1e-6;
            if dt > 0.001 && dt < 0.5 {
                fps = 0.9 * fps + 0.1 * (1.0 / dt);
            }
        }
        let dt_s = if last_t > 0 && now_us > last_t {
            ((now_us - last_t) as f32 * 1e-6).clamp(0.004, 0.25)
        } else {
            1.0 / 30.0
        };
        last_t = now_us;
        prev_us = now_us;

        let fw = frame.width.max(1) as f32;
        let fh = frame.height.max(1) as f32;
        let hand = tracker.process(&frame, &mut times);
        let mut model_probs = [1.0f32, 0.0, 0.0, 0.0, 0.0];
        let mut engine_probs = [0.0f32; NUM_POSES];
        let mut hand_valid = false;
        let mut landmarks: Option<Landmarks> = None;
        let mut hand_side: Option<HandSide> = None;
        let mut handedness = 0.0f32;
        let mut index_tip: Option<Vec2> = None;
        let mut index_ratio: Option<f32> = None;
        let mut raw_target: Option<Vec2> = None;
        custom_probs.clear();
        custom_top = None;
        last_world = None;

        if let Some(lm) = &hand.lm {
            if hand.valid {
                hand_valid = true;
                landmarks = Some(lm.image);
                hand_side = Some(lm.side());
                handedness = lm.handedness;
                last_world = Some(lm.world);
                let feat = compute_features(&lm.world);
                model_probs = classifier.classify(&feat);
                // Custom gestures taught by the user (if a model is loaded).
                if let Some(m) = &custom_model {
                    let p = m.predict(&feat);
                    if let Some((ci, cf)) = m.best(&p) {
                        if cf >= custom::ACTIVE_CONF {
                            custom_top = Some(ci);
                        }
                    }
                    custom_probs = p;
                }
                if cur.smart_scroll {
                    // Hand geometry keeps the V sign (scroll) apart from pinch middle.
                    mausely_core::gesture::refine_scroll_pinch(&mut model_probs, &lm.world);
                }
                engine_probs[..MODEL_POSES].copy_from_slice(&model_probs);
                // Extra gestures from hand geometry (thumbs up, rock, ...). They
                // only take over when the user gave that gesture a function;
                // otherwise the hand shape stays with the 5 model gestures.
                let geo = geometric::classify(&lm.world);
                if let Some((gi, gconf)) = geometric::top(&geo) {
                    let idx = MODEL_POSES + gi;
                    if cur.funcs[idx] != Func::Off && gconf >= 0.5 {
                        for p in engine_probs[..MODEL_POSES].iter_mut() {
                            *p = (*p * 0.05).min(0.05);
                        }
                        engine_probs[idx] = gconf;
                    }
                }
                index_ratio = geometric::index_ratio(&lm.world);
                let tip = lm.image[8];
                let tx = (tip.x / fw).clamp(0.0, 1.0);
                let ty = (tip.y / fh).clamp(0.0, 1.0);
                index_tip = Some(Vec2::new(1.0 - tx, ty)); // mirrored picture coords
                raw_target = Some(match cur.pointer {
                    PointerMode::IndexTip => Vec2::new(tx, ty),
                    PointerMode::Palm => {
                        let mut c = Vec2::default();
                        for &i in &control_points {
                            c = c + Vec2::new(lm.image[i].x, lm.image[i].y);
                        }
                        Vec2::new((c.x / 5.0 / fw).clamp(0.0, 1.0), (c.y / 5.0 / fh).clamp(0.0, 1.0))
                    }
                });
            }
        }

        if !calibrating {
            speed_limited = false;
            if let Some(raw) = raw_target {
                let target = mapper.to_screen(raw);
                if !had_hand {
                    smooth.reset();
                    stab.reset();
                    let _ = smooth.filter(target, dt_s as f64);
                }
                let filtered = smooth.filter(target, dt_s as f64);
                // Tremor hold: no pointer motion while the hand shakes on one spot.
                let steady = stab.update(filtered);
                let next = cur.step_cursor(cursor, steady, dt_s);
                let want = (target - cursor).len();
                speed_limited = want > 4.0 && (next - cursor).len() < want * 0.75;
                cursor = next;
            } else {
                smooth.reset();
                stab.reset();
            }
        } else {
            smooth.reset();
            stab.reset();
            speed_limited = false;
        }
        had_hand = hand_valid;

        // Calibration: save the index fingertip as point 1 or point 2.
        if calibrating && shared.capture_cal.swap(false, Ordering::SeqCst) {
            match index_tip {
                None => {
                    if let Ok(mut h) = shared.cal_hint.lock() {
                        *h = "No hand seen. Show your index finger, then click again.".into();
                    }
                }
                Some(tip) => {
                    let first = *shared.cal_first.lock().unwrap_or_else(|e| e.into_inner());
                    if first.is_none() {
                        *shared.cal_first.lock().unwrap_or_else(|e| e.into_inner()) = Some(tip);
                        if let Ok(mut h) = shared.cal_hint.lock() {
                            *h = "Point 1 saved. Move your finger to the opposite corner of your area, then click 'Set point 2'.".into();
                        }
                    } else if let Some(a) = first {
                        let x0 = a.x.min(tip.x);
                        let y0 = a.y.min(tip.y);
                        let x1 = a.x.max(tip.x);
                        let y1 = a.y.max(tip.y);
                        if x1 - x0 < 0.10 || y1 - y0 < 0.10 {
                            // Too small: ask for both points again.
                            *shared.cal_first.lock().unwrap_or_else(|e| e.into_inner()) = None;
                            *shared.cal_second.lock().unwrap_or_else(|e| e.into_inner()) = None;
                            if let Ok(mut h) = shared.cal_hint.lock() {
                                *h = "Area too small. Move your finger further away and click 'Set point 1' again.".into();
                            }
                        } else {
                            *shared.cal_second.lock().unwrap_or_else(|e| e.into_inner()) = Some(tip);
                            cur.region = ActiveRegion { x0, y0, x1, y1 };
                            cur.sanitize();
                            let _ = cur.save(&path);
                            mapper = CursorMapper::new(cur.region, true, screen);
                            calibrating = false;
                            shared.calibrating.store(false, Ordering::SeqCst);
                            if let Ok(mut h) = shared.cal_hint.lock() {
                                *h = "Hand area saved. Use 'Calibrate area' again any time.".into();
                            }
                        }
                    }
                }
            }
        }

        // Tap click: dip the index finger to click (hold the dip to drag).
        // A click from the gesture engine (pinch, dwell, ...) cancels the tap.
        // It runs before the engine so the pointer can wait on the dip spot
        // and the click lands where the pointer was, not where the finger went.
        let tap_allow = cur.tap_click
            && engine.enabled()
            && !calibrating
            && hand_valid
            && (matches!(engine.func(), Some(Func::Move)) || tap_clicker.curled());
        let tap_out = tap_clicker.update(now_us, index_ratio, tap_allow, last_engine_clicked, cursor);
        let mut tap_frozen = false;
        if let Some(fp) = tap_out.freeze {
            // Hold the pointer: the dip must not drag the cursor off the target.
            cursor = fp;
            smooth.reset();
            stab.reset();
            tap_frozen = true;
        }
        let mut eo = engine.update(&EngineInput {
            time_us: now_us,
            hand_present: hand_valid && !calibrating,
            probs: engine_probs,
            cursor,
        });
        if tap_frozen || tap_clicker.curled() || tap_clicker.dragging() {
            // A held dip is a drag, not a dwell click.
            engine.clear_dwell();
            eo.dwell_progress = 0.0;
        }
        last_engine_clicked = eo.actions.iter().any(|a| {
            matches!(a.kind, MouseActionType::LeftDown | MouseActionType::LeftUp)
        });
        let mut actions = eo.actions.clone();
        actions.extend(tap_out.actions.iter().cloned());
        if test_mode {
            // Only describe the actions; the real mouse is not touched.
            for a in &actions {
                match a.kind {
                    MouseActionType::Move => {}
                    MouseActionType::LeftDown => {
                        last_action = "LEFT CLICK (hold = drag)".into();
                    }
                    MouseActionType::LeftUp => {
                        if !last_action.starts_with("LEFT") {
                            last_action = "LEFT release".into();
                        }
                    }
                    MouseActionType::RightDown => last_action = "RIGHT CLICK".into(),
                    MouseActionType::RightUp => {
                        if !last_action.starts_with("RIGHT") {
                            last_action = "RIGHT release".into();
                        }
                    }
                    MouseActionType::Wheel => {
                        last_action = if a.amount > 0 { "SCROLL UP".into() } else { "SCROLL DOWN".into() };
                    }
                    MouseActionType::HWheel => {
                        last_action = if a.amount > 0 { "SCROLL RIGHT".into() } else { "SCROLL LEFT".into() };
                    }
                }
            }
        } else if !actions.is_empty() {
            win7::inject(&actions);
        }

        // Global Ctrl+Alt+M toggle.
        let down = win7::hotkey_down();
        if down && !hotkey_was_down {
            let mut a: Vec<MouseAction> = Vec::new();
            engine.set_enabled(!engine.enabled(), &mut a);
            if !test_mode {
                win7::inject(&a);
            }
            if cur.beep {
                win7::beep(engine.enabled());
            }
            if console {
                println!(
                    "\n[{}] control {}",
                    if engine.enabled() { "ON" } else { "OFF" },
                    if engine.enabled() { " — move your hand" } else { " — paused" }
                );
            }
        }
        hotkey_was_down = down;
        if eo.toggled {
            if cur.beep {
                win7::beep(engine.enabled());
            }
            if console {
                println!("\n[{}] control (fist)", if engine.enabled() { "ON" } else { "OFF" });
            }
        }

        frames += 1;
        {
            let mut s = shared.state.lock().unwrap_or_else(|e| e.into_inner());
            s.frame = Some(frame.clone());
            s.landmarks = landmarks;
            s.hand_valid = hand_valid;
            s.probs = model_probs;
            s.pose_probs = engine_probs;
            s.hand_side = hand_side;
            s.handedness = handedness;
            s.pose = engine.pose();
            s.func = engine.func();
            s.control_on = engine.enabled();
            s.paused_video = false;
            s.fps = fps;
            s.palm_ms = times.palm_ms;
            s.lm_ms = times.landmark_ms;
            s.cursor = cursor;
            s.fist_progress = eo.fist_progress;
            s.dwell_progress = eo.dwell_progress;
            s.frames = frames;
            s.settings = cur.clone();
            s.settings.test_mode = test_mode;
            s.settings.calibrating = calibrating;
            s.test_mode = test_mode;
            s.speed_limited = speed_limited;
            s.left_down = engine.left_down();
            s.right_down = engine.right_down();
            s.index_tip = index_tip;
            s.last_action = last_action.clone();
            s.screen = screen;
            s.width = frame.width;
            s.height = frame.height;
            s.settings_path = path.display().to_string();
            s.cal_first = *shared.cal_first.lock().unwrap_or_else(|e| e.into_inner());
            s.cal_second = *shared.cal_second.lock().unwrap_or_else(|e| e.into_inner());
            s.cal_hint = shared.cal_hint.lock().unwrap_or_else(|e| e.into_inner()).clone();
            fill_custom(&mut s, &custom_model, &custom_samples, &custom_msg, &custom_probs, custom_top);
        }

        if console && last_status.elapsed().as_secs_f64() >= 2.0 {
            let pose = match engine.pose() {
                Some(p) => POSE_NAMES[p as usize],
                None => "no hand",
            };
            let hand = match (hand_valid, hand_side) {
                (true, Some(HandSide::Right)) => "RIGHT",
                (true, Some(HandSide::Left)) => "LEFT",
                (true, _) => "?",
                _ => "none",
            };
            let mut all = String::new();
            for i in 0..NUM_POSES {
                if i > 0 { all.push_str(" | "); }
                all.push_str(&format!("{} {:.0}%", POSE_NAMES[i], engine_probs[i].clamp(0.0, 1.0) * 100.0));
            }
            println!(
                "[{:.1} fps] hand={} pose={} control={} track={:.0}ms (palm {:.0}ms, lm {:.0}ms) cursor=({:.0},{:.0})",
                fps,
                hand,
                pose,
                if engine.enabled() { "ON" } else { "OFF" },
                times.palm_ms + times.landmark_ms,
                times.palm_ms,
                times.landmark_ms,
                cursor.x,
                cursor.y
            );
            println!("  gestures: {all}");
            last_status = std::time::Instant::now();
        }
    }

    // Never leave a button pressed.
    let mut release: Vec<MouseAction> = Vec::new();
    engine.set_enabled(false, &mut release);
    tap_clicker.cancel(&mut release);
    if !test_mode {
        win7::inject(&release);
        win7::inject(&[MouseAction::simple(MouseActionType::LeftUp)]);
        win7::inject(&[MouseAction::simple(MouseActionType::RightUp)]);
    }
    if console {
        println!("\nBye. {} frames processed.", frames);
    }
    diag::log(&format!("worker: live loop end ({frames} frames)"));
    if let Some(e) = last_err {
        return Err(e);
    }
    Ok(())
}
