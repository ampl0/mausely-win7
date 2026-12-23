//! Shared live pipeline (camera -> hand tracking -> gesture AI -> mouse output).
//! Runs on a worker thread so the console and the GUI use the same code.
#![cfg(windows)]

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

use mausely_core::camera::Camera;
use mausely_core::classifier::{AiSmoother, GestureClassifier};
use mausely_core::features::compute_features;
use mausely_core::geometry::{Landmarks, Vec2};
use mausely_core::gesture::{EngineInput, GestureConfig, GestureEngine, Pose};
use mausely_core::mouse::{ActiveRegion, CursorMapper, MouseAction, MouseActionType};
use mausely_core::smoother::OneEuroFilter;
use mausely_core::vision::{Frame, HandTracker, TrackerTimes};
use mausely_core::win7;

/// Display names for the 5 gesture classes (same order as the classifier).
pub const POSE_NAMES: [&str; 5] = ["OPEN HAND", "PINCH INDEX", "PINCH MIDDLE", "SCROLL", "FIST"];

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
    pub pose: Option<Pose>,
    pub control_on: bool,
    pub fps: f64,
    pub palm_ms: f64,
    pub lm_ms: f64,
    pub cursor: Vec2,
    pub fist_progress: f32,
    pub frames: u64,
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
            pose: None,
            control_on: false,
            fps: 0.0,
            palm_ms: 0.0,
            lm_ms: 0.0,
            cursor: Vec2::default(),
            fist_progress: 0.0,
            frames: 0,
        }
    }
}

struct Shared {
    state: Mutex<Snapshot>,
    stop: AtomicBool,
    toggle: AtomicBool,
    finished: AtomicBool,
}

pub struct LiveHandle {
    shared: Arc<Shared>,
    join: Option<JoinHandle<()>>,
}

impl LiveHandle {
    pub fn snapshot(&self) -> Snapshot {
        self.shared.state.lock().unwrap().clone()
    }

    /// Ask the worker to turn control ON/OFF (same as Ctrl+Alt+M).
    pub fn request_toggle(&self) {
        self.shared.toggle.store(true, Ordering::SeqCst);
    }

    pub fn is_finished(&self) -> bool {
        self.shared.finished.load(Ordering::SeqCst)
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
    let shared = Arc::new(Shared {
        state: Mutex::new(Snapshot { camera_index, stage: "Starting...".into(), ..Snapshot::default() }),
        stop: AtomicBool::new(false),
        toggle: AtomicBool::new(false),
        finished: AtomicBool::new(false),
    });
    let sh = shared.clone();
    let join = std::thread::spawn(move || run_worker(sh, models, camera_index, console));
    LiveHandle { shared, join: Some(join) }
}

fn set_stage(shared: &Shared, stage: &str) {
    if let Ok(mut s) = shared.state.lock() {
        s.stage = stage.to_string();
    }
}

fn run_worker(shared: Arc<Shared>, models: PathBuf, camera_index: usize, console: bool) {
    if let Err(e) = session(&shared, &models, camera_index, console) {
        if let Ok(mut s) = shared.state.lock() {
            s.error = Some(e);
            s.stage = "Error".into();
        }
    } else if let Ok(mut s) = shared.state.lock() {
        s.stage = "Stopped".into();
    }
    shared.finished.store(true, Ordering::SeqCst);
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
    let ai_smoother = AiSmoother::load(&models.join("smoother.onnx")).ok();
    let mut one_euro = OneEuroFilter::new(1.0, 80.0, 1.0);

    set_stage(shared, &format!("Opening camera #{camera_index}..."));
    let mut camera = Camera::open(camera_index).map_err(|e| format!("Camera error: {e}"))?;
    {
        let mut s = shared.state.lock().unwrap();
        s.camera_index = camera_index;
        s.width = camera.width();
        s.height = camera.height();
    }
    if console {
        println!("mausely (Win7/Rust) — camera #{} {}x{}", camera_index, camera.width(), camera.height());
        println!("Open hand = move, pinch thumb+index = left click/drag, thumb+middle = right click,");
        println!("V sign = scroll, hold a fist 1 s = pause/resume. Ctrl+Alt+M toggles, ESC quits.");
        println!("Starts PAUSED. Hold a fist for 1 second to start controlling the mouse.");
    }
    set_stage(shared, "Running");

    let mut engine = GestureEngine::new();
    let mut cfg = GestureConfig::default();
    cfg.double_click_us = win7::double_click_us();
    engine.set_config(cfg);
    let mapper = CursorMapper::new(ActiveRegion::default(), true, win7::virtual_desktop());
    let mut smoother = ai_smoother;
    let mut times = TrackerTimes::default();
    let control_points = [0usize, 5, 9, 13, 17];
    let mut last_status = std::time::Instant::now();
    let mut fps = 30.0f64;
    let mut prev_us = 0i64;
    let mut frames = 0u64;
    let mut hotkey_was_down = false;
    let mut last_err: Option<String> = None;

    while !shared.stop.load(Ordering::SeqCst) {
        // Button in the GUI: same effect as Ctrl+Alt+M.
        if shared.toggle.swap(false, Ordering::SeqCst) {
            let mut a: Vec<MouseAction> = Vec::new();
            engine.set_enabled(!engine.enabled(), &mut a);
            win7::inject(&a);
            if console {
                println!(
                    "\n[{}] control {}{}",
                    if engine.enabled() { "ON" } else { "OFF" },
                    if engine.enabled() { " — move your hand" } else { " — paused" },
                    ""
                );
            }
            if let Ok(mut s) = shared.state.lock() {
                s.control_on = engine.enabled();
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
        prev_us = now_us;

        let hand = tracker.process(&frame, &mut times);
        let mut probs = [1.0f32, 0.0, 0.0, 0.0, 0.0];
        let mut cursor = Vec2::default();
        let mut hand_valid = false;
        let mut landmarks: Option<Landmarks> = None;
        if let Some(lm) = &hand.lm {
            if hand.valid {
                hand_valid = true;
                landmarks = Some(lm.image);
                probs = classifier.classify(&compute_features(&lm.world));
                let mut c = Vec2::default();
                for &i in &control_points {
                    c = c + Vec2::new(lm.image[i].x, lm.image[i].y);
                }
                let h = frame.height as f32;
                let raw = Vec2::new(c.x / 5.0 / h, c.y / 5.0 / h);
                let smooth = match &mut smoother {
                    Some(s) => s.filter(raw, fps, 0.5),
                    None => one_euro.filter(raw, 1.0 / fps.max(1.0)),
                };
                let aspect = h / frame.width as f32;
                cursor = mapper.to_screen(Vec2::new(smooth.x * aspect, smooth.y));
            }
        } else {
            if let Some(s) = &mut smoother {
                s.reset();
            }
            one_euro.reset();
        }

        let eo = engine.update(&EngineInput { time_us: now_us, hand_present: hand_valid, probs, cursor });
        if !eo.actions.is_empty() {
            win7::inject(&eo.actions);
        }

        // Global Ctrl+Alt+M toggle.
        let down = win7::hotkey_down();
        if down && !hotkey_was_down {
            let mut a: Vec<MouseAction> = Vec::new();
            engine.set_enabled(!engine.enabled(), &mut a);
            win7::inject(&a);
            if console {
                println!(
                    "\n[{}] control {}",
                    if engine.enabled() { "ON" } else { "OFF" },
                    if engine.enabled() { " — move your hand" } else { " — paused" }
                );
            }
        }
        hotkey_was_down = down;
        if eo.toggled && console {
            println!("\n[{}] control (fist)", if engine.enabled() { "ON" } else { "OFF" });
        }

        frames += 1;
        {
            let mut s = shared.state.lock().unwrap();
            s.frame = Some(frame.clone());
            s.landmarks = landmarks;
            s.hand_valid = hand_valid;
            s.probs = probs;
            s.pose = engine.pose();
            s.control_on = engine.enabled();
            s.fps = fps;
            s.palm_ms = times.palm_ms;
            s.lm_ms = times.landmark_ms;
            s.cursor = cursor;
            s.fist_progress = eo.fist_progress;
            s.frames = frames;
        }

        if console && last_status.elapsed().as_secs_f64() >= 2.0 {
            let pose = match engine.pose() {
                Some(Pose::Move) => "MOVE",
                Some(Pose::PinchIndex) => "PINCH_INDEX",
                Some(Pose::PinchMiddle) => "PINCH_MIDDLE",
                Some(Pose::Scroll) => "SCROLL",
                Some(Pose::Fist) => "FIST",
                None => "no hand",
            };
            println!(
                "[{:.1} fps] hand={} pose={} control={} track={:.0}ms (palm {:.0}ms, lm {:.0}ms) cursor=({:.0},{:.0})",
                fps,
                hand_valid,
                pose,
                if engine.enabled() { "ON" } else { "OFF" },
                times.palm_ms + times.landmark_ms,
                times.palm_ms,
                times.landmark_ms,
                cursor.x,
                cursor.y
            );
            last_status = std::time::Instant::now();
        }
    }

    // Never leave a button pressed.
    let mut release: Vec<MouseAction> = Vec::new();
    engine.set_enabled(false, &mut release);
    win7::inject(&release);
    win7::inject(&[MouseAction::simple(MouseActionType::LeftUp)]);
    win7::inject(&[MouseAction::simple(MouseActionType::RightUp)]);
    if console {
        println!("\nBye. {} frames processed.", frames);
    }
    if let Some(e) = last_err {
        return Err(e);
    }
    Ok(())
}
