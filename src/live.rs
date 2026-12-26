//! Shared live pipeline (camera -> hand tracking -> gesture AI -> mouse output).
//! Runs on a worker thread so the console and the GUI use the same code.
//!
//! The personal gesture trainer (`Trainer`) is OS independent and covered by
//! the end-to-end test `tests/teach_test.rs`; only the live loop is Windows.

use std::path::{Path, PathBuf};
#[cfg(windows)]
use std::sync::atomic::{AtomicBool, Ordering};
#[cfg(windows)]
use std::sync::Mutex;
use std::sync::Arc;
#[cfg(windows)]
use std::thread::JoinHandle;

#[cfg(windows)]
use crate::camera::Camera;
#[cfg(windows)]
use crate::classifier::GestureClassifier;
use crate::custom::{self, PersonalModel, Sample};
#[cfg(windows)]
use crate::diag;
#[cfg(windows)]
use crate::features::compute_features;
#[cfg(windows)]
use crate::geometric;
#[cfg(windows)]
use crate::geometry::Vec2;
use crate::geometry::Landmarks;
#[cfg(windows)]
use crate::gesture::{EngineInput, GestureEngine, Pose, PoseProbs, MODEL_POSES};
use crate::gesture::{Func, NUM_POSES};
#[cfg(windows)]
use crate::mouse::{ActiveRegion, CursorMapper, MouseAction, MouseActionType, ScreenRect};
#[cfg(windows)]
use crate::settings::{self, PointerMode};
#[cfg(windows)]
use crate::settings::HandSide;
use crate::settings::Settings;
#[cfg(windows)]
use crate::smoother::{OneEuroFilter, Stabilizer};
#[cfg(windows)]
use crate::tap::TapClicker;
use crate::vision::Frame;
#[cfg(windows)]
use crate::vision::TrackerTimes;
#[cfg(windows)]
use crate::vision::HandTracker;
#[cfg(windows)]
use crate::win7;

/// Display names for every gesture (5 model classes + 6 geometric ones).
pub use crate::gesture::POSE_NAMES;

/// Commands from the GUI for the personal gesture trainer (run by the worker).
pub enum CustomCmd {
    /// Save a sample of the current hand. `None` = use the draft name typed in the GUI.
    Add(Option<String>),
    /// Delete one sample: (gesture name, index among that gesture's samples).
    Delete(String, usize),
    /// Delete all samples of a gesture (also removes its function entry).
    DeleteGesture(String),
    /// Delete all samples of every gesture (keeps the function entries).
    ClearAll,
    /// Train the personal model from the saved samples and save it.
    Train,
    /// Change the function of a custom gesture.
    SetFunc(String, Func),
    /// Remove the trained model (samples are kept).
    Untrain,
}

/// One saved sample as the GUI sees it (name + preview thumbnail).
#[derive(Clone)]
pub struct SampleView {
    pub name: String,
    /// Index of this sample among the samples of the same gesture.
    pub idx: usize,
    /// Mirrored thumbnail (BGRA, 84x63), empty when the sample has none.
    pub thumb: Arc<Vec<u8>>,
}

/// A copy of the live state, taken by the GUI once per paint.
#[derive(Clone)]
#[cfg(windows)]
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
    /// Names of the trained personal-model classes (built-in + custom).
    pub custom_names: Vec<String>,
    /// Live confidence of every personal gesture (same order as custom_names).
    pub custom_probs: Vec<f32>,
    /// Best personal gesture (index in custom_names) when confident enough.
    pub custom_top: Option<usize>,
    /// Number of saved samples per personal gesture.
    pub custom_counts: Vec<usize>,
    /// Total saved custom samples.
    pub custom_samples: usize,
    /// Status line of the personal gesture trainer.
    pub custom_msg: String,
    /// Custom gesture names and their functions (slots 11, 12, ... in this order).
    pub custom_list: Vec<(String, Func)>,
    /// Active gesture slot (0..11 built-in, 11+ custom_list index).
    pub slot: Option<usize>,
    /// Live probability of every custom gesture slot (same order as custom_list).
    pub slot_probs: Vec<f32>,
    /// Saved sample count of every gesture: 11 built-in, then custom_list.
    pub counts: Vec<usize>,
    /// True while the Train tab is open: control is paused and the fist
    /// cannot turn it on.
    pub suspended: bool,
    /// Saved samples (all gestures) with thumbnails, for the Samples tab.
    pub samples: Arc<Vec<SampleView>>,
    /// True when the trained model matches the saved samples.
    pub trained: bool,
    /// Summary of the trained model (accuracy), empty when none.
    pub model_summary: String,
}

#[cfg(windows)]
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
            custom_list: Vec::new(),
            slot: None,
            slot_probs: Vec::new(),
            counts: Vec::new(),
            suspended: false,
            samples: Arc::new(Vec::new()),
            trained: false,
            model_summary: String::new(),
        }
    }
}

#[cfg(windows)]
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
    /// Pause control while the Train tab is open (the fist cannot turn it on).
    suspend: AtomicBool,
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

#[cfg(windows)]
pub struct LiveHandle {
    shared: Arc<Shared>,
    join: Option<JoinHandle<()>>,
}

/// Photo replay: a small set of photos used as the camera picture, so the
/// whole app (tracking, teaching, test mode) can be tried without a webcam.
/// `mausely --replay <file or folder>`
#[cfg(windows)]
struct ReplayCam {
    frames: Vec<Frame>,
    next_idx: usize,
    next_at: std::time::Instant,
    seq: u64,
}

#[cfg(windows)]
impl ReplayCam {
    fn open(path: &Path) -> Result<Self, String> {
        let mut files: Vec<PathBuf> = if path.is_file() {
            vec![path.to_path_buf()]
        } else {
            let rd = std::fs::read_dir(path)
                .map_err(|e| format!("Replay: cannot read {}: {e}", path.display()))?;
            let mut v: Vec<PathBuf> = rd
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| {
                    matches!(
                        p.extension().and_then(|e| e.to_str()).map(|s| s.to_ascii_lowercase()).as_deref(),
                        Some("jpg") | Some("jpeg")
                    )
                })
                .collect();
            v.sort();
            v
        };
        files.truncate(60);
        if files.is_empty() {
            return Err(format!("Replay: no .jpg photos in {}", path.display()));
        }
        let mut frames = Vec::with_capacity(files.len());
        for f in &files {
            frames.push(crate::vision::load_jpeg(f)?);
        }
        Ok(Self { frames, next_idx: 0, next_at: std::time::Instant::now(), seq: 0 })
    }

    fn width(&self) -> i32 {
        self.frames.first().map(|f| f.width).unwrap_or(0)
    }
    fn height(&self) -> i32 {
        self.frames.first().map(|f| f.height).unwrap_or(0)
    }
    /// Returns the photos one after the other at about 12 frames per second.
    fn read(&mut self) -> Result<Frame, String> {
        if self.frames.is_empty() {
            return Err("Replay: no photos".into());
        }
        let now = std::time::Instant::now();
        if now < self.next_at {
            std::thread::sleep(self.next_at - now);
        }
        let mut f = self.frames[self.next_idx].clone();
        self.next_idx = (self.next_idx + 1) % self.frames.len();
        self.next_at = std::time::Instant::now() + std::time::Duration::from_millis(80);
        f.arrival_us = crate::now_us();
        f.index = self.seq;
        self.seq += 1;
        Ok(f)
    }
}

#[cfg(windows)]
enum CameraSource {
    Cam(Camera),
    Replay(ReplayCam),
}

#[cfg(windows)]
impl CameraSource {
    fn width(&self) -> i32 {
        match self {
            CameraSource::Cam(c) => c.width(),
            CameraSource::Replay(r) => r.width(),
        }
    }
    fn height(&self) -> i32 {
        match self {
            CameraSource::Cam(c) => c.height(),
            CameraSource::Replay(r) => r.height(),
        }
    }
    fn read(&mut self) -> Result<Frame, String> {
        match self {
            CameraSource::Cam(c) => c.read(),
            CameraSource::Replay(r) => r.read(),
        }
    }
}

/// Plan of the personal model classes (rebuilt when samples/training change).
fn make_plan(trainer: &Trainer) -> Vec<Option<(usize, f32)>> {
    match &trainer.model {
        Some(m) => custom::plan(&trainer.funcs, m, &trainer.samples, &POSE_NAMES, NUM_POSES),
        None => Vec::new(),
    }
}

#[cfg(windows)]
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

    /// Pause / resume control while the Train tab is open.
    pub fn set_suspended(&self, on: bool) {
        self.shared.suspend.store(on, Ordering::SeqCst);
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

    /// Custom gesture trainer: save a sample of the current hand.
    /// `None` = use the draft name typed in the GUI.
    pub fn custom_add(&self, name: Option<&str>) {
        self.shared
            .custom_cmds
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(CustomCmd::Add(name.map(|s| s.to_string())));
    }
    pub fn custom_delete(&self, name: &str, idx: usize) {
        self.shared
            .custom_cmds
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(CustomCmd::Delete(name.to_string(), idx));
    }
    pub fn custom_delete_gesture(&self, name: &str) {
        self.shared
            .custom_cmds
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(CustomCmd::DeleteGesture(name.to_string()));
    }
    pub fn custom_clear_all(&self) {
        self.shared
            .custom_cmds
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(CustomCmd::ClearAll);
    }
    pub fn custom_train(&self) {
        self.shared
            .custom_cmds
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(CustomCmd::Train);
    }
    pub fn custom_untrain(&self) {
        self.shared
            .custom_cmds
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(CustomCmd::Untrain);
    }
    pub fn custom_set_func(&self, name: &str, f: Func) {
        self.shared
            .custom_cmds
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(CustomCmd::SetFunc(name.to_string(), f));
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
#[cfg(windows)]
pub fn spawn(models: PathBuf, camera_index: usize, console: bool, replay: Option<PathBuf>) -> LiveHandle {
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
        suspend: AtomicBool::new(false),
        capture_cal: AtomicBool::new(false),
        reset_region: AtomicBool::new(false),
        cal_first: Mutex::new(None),
        cal_second: Mutex::new(None),
        cal_hint: Mutex::new(String::new()),
        custom_cmds: Mutex::new(Vec::new()),
    });
    let sh = shared.clone();
    let join = std::thread::spawn(move || run_worker(sh, models, camera_index, console, replay));
    LiveHandle { shared, join: Some(join) }
}

/// Hold radius (screen pixels) for the tremor hold: dead zone plus a small margin.
#[cfg(windows)]
fn still_radius_px(s: &Settings) -> f32 {
    s.deadzone_px().max(4.0) + 2.0
}

#[cfg(windows)]
fn set_stage(shared: &Shared, stage: &str) {
    diag::log(&format!("worker: stage '{stage}'"));
    if let Ok(mut s) = shared.state.lock() {
        s.stage = stage.to_string();
    }
}

#[cfg(windows)]
fn run_worker(shared: Arc<Shared>, models: PathBuf, camera_index: usize, console: bool, replay: Option<PathBuf>) {
    diag::log(&format!(
        "worker: start (camera #{camera_index}, models {}, console={console})",
        models.display()
    ));
    match session(&shared, &models, camera_index, console, replay.as_deref()) {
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

/// Display names of the 11 built-in gestures as `String`s (for counts).
#[cfg(windows)]
fn builtin_names() -> Vec<String> {
    POSE_NAMES.iter().map(|s| s.to_string()).collect()
}

/// Slot of a built-in gesture with this name (personal samples of a built-in
/// gesture map to its normal slot and need no custom entry).
pub fn builtin_index(name: &str) -> Option<usize> {
    POSE_NAMES.iter().position(|p| p.eq_ignore_ascii_case(name))
}

/// State of the personal gesture trainer, kept together on the worker.
pub struct Trainer {
    samples: Vec<Sample>,
    model: Option<PersonalModel>,
    /// Custom gesture names and functions (slots 11, 12, ...).
    funcs: Vec<(String, Func)>,
    msg: String,
    /// Saved sample file (`gesture_samples.bin`).
    samples_path: PathBuf,
    /// Saved personal model file (`personal_model.bin`).
    model_path: PathBuf,
    /// Function file (`gesture_funcs.txt`).
    funcs_path: PathBuf,
    /// Samples changed since the last training run.
    dirty: bool,
    /// Thumbnails for the GUI (rebuilt when samples change).
    views: Arc<Vec<SampleView>>,
    /// A sample was auto-added and a retrain failed (samples and model differ).
    add_retrain: bool,
}

impl Trainer {
    /// Open (or create) the personal gesture files next to `near`.
    pub fn open(near: &Path) -> Self {
        let samples_path = near.with_file_name("gesture_samples.bin");
        let legacy = near.with_file_name("custom_gestures.txt");
        let model_path = near.with_file_name("personal_model.bin");
        let funcs_path = near.with_file_name("gesture_funcs.txt");
        // First start after 0.4.x: import the old files.
        let old_model = near.with_file_name("custom_gestures.bin");
        let samples = custom::load_samples(&samples_path, Some(&legacy));
        let mut funcs = custom::load_funcs(&funcs_path);
        if !legacy.as_os_str().is_empty() && legacy.exists() {
            let mut dirty = false;
            // Names from old samples that have no function entry get one (Off).
            for n in custom::names_of(&samples) {
                if builtin_index(&n).is_none() && !funcs.iter().any(|(f, _)| f == &n) {
                    funcs.push((n, Func::Off));
                    dirty = true;
                }
            }
            if !samples_path.exists() && !samples.is_empty() {
                let _ = custom::save_samples(&samples_path, &samples);
                dirty = true;
            }
            for p in [&legacy, &old_model] {
                let _ = std::fs::rename(p, p.with_extension("old"));
            }
            if dirty {
                let _ = custom::save_funcs(&funcs_path, &funcs);
            }
        }
        let model = PersonalModel::load(&model_path).ok();
        // The saved model may be older than the saved samples (a sample was
        // added or deleted and the app closed before retraining).
        let stale = model.as_ref().map(|m| m.samples != samples.len()).unwrap_or(false);
        let mut t = Trainer {
            samples, model, funcs, msg: String::new(), samples_path, model_path, funcs_path,
            dirty: stale, views: Arc::new(Vec::new()), add_retrain: false,
        };
        if t.dirty {
            t.msg = format!(
                "Model trained on {} sample(s), but {} sample(s) are saved. Press 'Train now'.",
                t.model.as_ref().map(|m| m.samples).unwrap_or(0), t.samples.len()
            );
        } else if t.model.is_none() && !t.samples.is_empty() {
            t.msg = "Saved samples found. Press 'Train now' to build the personal model.".into();
        } else if t.model.is_some() {
            t.msg = t.model.as_ref().map(|m| m.summary()).unwrap_or_default();
        } else {
            t.msg = "No personal gestures yet: pick a gesture name, save samples, then Train.".into();
        }
        t.rebuild_views();
        t
    }

    /// Group the samples by gesture name (in first-use order) for the grid.
    fn rebuild_views(&mut self) {
        let names = custom::names_of(&self.samples);
        let mut views: Vec<SampleView> = Vec::with_capacity(self.samples.len());
        for n in &names {
            let mut idx = 0usize;
            for sm in self.samples.iter().filter(|s| &s.name == n) {
                let (_, _, t) = custom::thumb_dims(&sm.thumb);
                views.push(SampleView { name: sm.name.clone(), idx, thumb: Arc::new(t.to_vec()) });
                idx += 1;
            }
        }
        self.views = Arc::new(views);
    }

    #[cfg(windows)]
    fn names(&self) -> Vec<String> {
        self.model.as_ref().map(|m| m.names.clone()).unwrap_or_default()
    }

    fn save_samples(&mut self) {
        if let Err(e) = custom::save_samples(&self.samples_path, &self.samples) {
            self.msg = e;
        }
    }

    fn save_funcs(&mut self) {
        if let Err(e) = custom::save_funcs(&self.funcs_path, &self.funcs) {
            self.msg = e;
        }
    }

    /// Functions of the custom gestures (slots NUM_POSES, NUM_POSES + 1, ...).
    fn extra_funcs(&self) -> Vec<Func> {
        self.funcs.iter().map(|(_, f)| *f).collect()
    }

    /// Build the gesture config: built-in functions + custom gesture functions.
    pub fn config(&self, base: &Settings, dbl_us: i64) -> crate::gesture::GestureConfig {
        let mut c = base.gesture_config(dbl_us);
        c.extra_funcs = self.extra_funcs();
        c
    }

    /// Plan of the personal model classes. Call again after samples, training
    /// or gesture functions change.
    pub fn plan(&self) -> Vec<Option<(usize, f32)>> {
        make_plan(self)
    }

    /// Mix the personal model output into the live gesture probabilities.
    /// `engine_probs` keeps the 11 built-in classes (raised for your own
    /// versions of them); `extra` gets one value per custom gesture (order of
    /// `funcs`, the engine's slots NUM_POSES..). `custom_probs` / `top`
    /// describe the model classes (order of the trained model's names).
    #[allow(clippy::too_many_arguments)]
    pub fn blend(
        &self, engine_probs: &mut [f32; NUM_POSES], extra: &mut Vec<f32>,
        custom_probs: &mut Vec<f32>, custom_top: &mut Option<usize>,
        plan: &[Option<(usize, f32)>], feat: &crate::features::FeatureVector,
    ) {
        let Some(m) = &self.model else {
            extra.clear();
            custom_probs.clear();
            *custom_top = None;
            return;
        };
        let p = m.predict(feat);
        let mut all: Vec<f32> = Vec::with_capacity(NUM_POSES + self.funcs.len());
        all.extend_from_slice(engine_probs);
        all.resize(NUM_POSES + self.funcs.len(), 0.0);
        let mut cst: Vec<f32> = Vec::new();
        custom::blend(&mut all, NUM_POSES, &p, plan, &mut cst);
        engine_probs.copy_from_slice(&all[..NUM_POSES]);
        extra.clear();
        extra.extend_from_slice(&all[NUM_POSES..]);
        *custom_probs = p.clone();
        *custom_top = match m.best(&p) {
            Some((ci, cf)) if cf >= custom::ACTIVE_CONF => Some(ci),
            _ => None,
        };
    }

    pub fn samples(&self) -> &[Sample] {
        &self.samples
    }
    pub fn model(&self) -> Option<&PersonalModel> {
        self.model.as_ref()
    }
    pub fn funcs(&self) -> &[(String, Func)] {
        &self.funcs
    }
    pub fn msg(&self) -> &str {
        &self.msg
    }

    /// Run one trainer command. `live` is the current hand (world landmarks,
    /// frame, image landmarks) for saving a sample.
    pub fn handle(&mut self, cmd: CustomCmd, draft: &mut String, live: Option<(&Landmarks, &Frame, &Landmarks)>) {
        match cmd {
            CustomCmd::Add(given) => {
                let raw = given.unwrap_or_else(|| draft.clone());
                let name = custom::clean_name(&raw);
                if name.is_empty() {
                    self.msg = "Type a gesture name first (for example PEACE or OPEN HAND).".into();
                } else if !self.samples.iter().any(|s| s.name == name)
                    && custom::names_of(&self.samples).len() >= custom::MAX_GESTURES + NUM_POSES
                {
                    self.msg = format!("Too many gesture names (max {}).", custom::MAX_GESTURES + NUM_POSES);
                } else if let Some((world, frame, image)) = live {
                    if let Some(sm) = custom::sample_of(&name, world, frame, image) {
                        let n = self.samples.iter().filter(|s| s.name == name).count() + 1;
                        self.samples.push(sm);
                        if builtin_index(&name).is_none() && !self.funcs.iter().any(|(f, _)| f == &name) {
                            self.funcs.push((name.clone(), Func::Off));
                        }
                        self.dirty = true;
                        self.rebuild_views();
                        self.save_samples();
                        self.save_funcs();
                        self.msg = format!("Saved sample #{n} for '{name}'. Press 'Train' when all gestures have samples.");
                    }
                } else {
                    self.msg = "No hand seen. Show your hand to the camera, then press its key or 'Save sample'.".into();
                }
            }
            CustomCmd::Delete(name, idx) => {
                let mut seen = 0usize;
                let mut pos = None;
                for (i, s) in self.samples.iter().enumerate() {
                    if s.name == name {
                        if seen == idx {
                            pos = Some(i);
                            break;
                        }
                        seen += 1;
                    }
                }
                if let Some(i) = pos {
                    self.samples.remove(i);
                    self.dirty = true;
                    self.rebuild_views();
                    self.save_samples();
                    let left = self.samples.iter().filter(|s| s.name == name).count();
                    self.msg = format!("Deleted 1 sample of '{name}' ({left} left).");
                }
            }
            CustomCmd::DeleteGesture(name) => {
                let before = self.samples.len();
                self.samples.retain(|s| s.name != name);
                self.funcs.retain(|(f, _)| f != &name);
                self.dirty = true;
                self.rebuild_views();
                self.save_samples();
                self.save_funcs();
                self.msg = format!("Deleted '{name}' ({} samples removed).", before - self.samples.len());
            }
            CustomCmd::ClearAll => {
                self.samples.clear();
                self.dirty = true;
                self.rebuild_views();
                self.save_samples();
                self.msg = "All samples deleted. The trained model stays until you press 'Train'.".into();
            }
            CustomCmd::Train => {
                if let Err(e) = custom::save_samples(&self.samples_path, &self.samples) {
                    self.msg = e;
                    return;
                }
                match PersonalModel::train(&self.samples) {
                    Ok(m) => {
                        self.msg = match m.save(&self.model_path) {
                            Ok(()) => format!("{} - saved.", m.summary()),
                            Err(e) => e,
                        };
                        self.model = Some(m);
                        self.dirty = false;
                    }
                    Err(e) => self.msg = format!("Train: {e}"),
                }
            }
            CustomCmd::SetFunc(name, f) => {
                if let Some(slot) = builtin_index(&name) {
                    self.msg = format!(
                        "'{name}' is a built-in gesture: its function is changed on the Gestures tab (slot {}).",
                        slot + 1
                    );
                    return;
                }
                custom::set_func(&mut self.funcs, &name, f);
                self.save_funcs();
                self.msg = format!("'{name}' now runs: {}", f.name());
            }
            CustomCmd::Untrain => {
                let _ = std::fs::remove_file(&self.model_path);
                self.model = None;
                self.add_retrain = false;
                self.msg = "Personal model removed. Saved samples are kept.".into();
            }
        }
    }
}

/// Copy the personal gesture state into the snapshot the GUI reads.
#[cfg(windows)]
fn fill_custom(
    s: &mut Snapshot, t: &Trainer, slot: Option<usize>, probs: &[f32], top: Option<usize>,
) {
    let names = t.names();
    s.custom_counts = custom::counts(&t.samples, &names);
    s.custom_samples = t.samples.len();
    s.custom_names = names;
    s.custom_probs = probs.to_vec();
    s.custom_top = top;
    s.custom_msg = t.msg.clone();
    s.custom_list = t.funcs.clone();
    s.slot = slot;
    let mut all_counts = custom::counts(&t.samples, &builtin_names());
    all_counts.extend(t.funcs.iter().map(|(n, _)| t.samples.iter().filter(|s| &s.name == n).count()));
    s.counts = all_counts;
    s.samples = t.views.clone();
    s.trained = t.model.is_some() && !t.dirty && !t.add_retrain;
    s.model_summary = t.model.as_ref().map(|m| m.summary()).unwrap_or_default();
}

#[cfg(windows)]
fn session(shared: &Shared, models: &Path, camera_index: usize, console: bool, replay: Option<&Path>) -> Result<(), String> {
    set_stage(shared, "Loading AI models...");

    let mut tracker = HandTracker::load(
        &models.join("palm_detection_mediapipe_2023feb.onnx"),
        &models.join("handpose_estimation_mediapipe_2023feb.onnx"),
    )
    .map_err(|e| format!("Cannot load hand models from {}: {e}", models.display()))?;
    let classifier = GestureClassifier::load(&models.join("gesture_mlp.onnx"))
        .map_err(|e| format!("Cannot load gesture model: {e}"))?;
    diag::log("worker: hand + gesture models loaded");

    let mut camera = match replay {
        Some(p) => {
            set_stage(shared, "Opening replay photos...");
            diag::log(&format!("worker: replay photos from {}", p.display()));
            CameraSource::Replay(ReplayCam::open(p)?)
        }
        None => {
            set_stage(shared, &format!("Opening camera #{camera_index}..."));
            CameraSource::Cam(Camera::open(camera_index).map_err(|e| format!("Camera error: {e}"))?)
        }
    };
    diag::log(&format!("worker: camera source opened {}x{} (replay={})", camera.width(), camera.height(), replay.is_some()));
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
    let mut suspended = false;
    let mut paused_video = false;
    let mut last_action = String::from("none yet");
    // Personal gestures (files next to mausely.ini).
    let mut trainer = Trainer::open(&path);
    let mut draft_name = String::new();
    let mut last_live: Option<(Landmarks, Landmarks)> = None;
    let mut last_frame: Option<Arc<Frame>> = None;
    let mut extra_probs: Vec<f32> = Vec::new();
    let mut custom_probs: Vec<f32> = Vec::new();
    let mut custom_top: Option<usize> = None;
    let mut planner: Vec<Option<(usize, f32)>> = make_plan(&trainer);
    diag::log(&format!(
        "worker: personal gestures: {} sample(s), model: {}, {} custom name(s) (files: {}, {})",
        trainer.samples.len(),
        trainer.model.as_ref().map(|m| m.summary()).unwrap_or_else(|| "none".into()),
        trainer.funcs.len(), trainer.samples_path.display(), trainer.model_path.display()
    ));
    diag::log(&format!("worker: live loop start (settings {})", path.display()));

    while !shared.stop.load(Ordering::SeqCst) {
        // Custom gesture trainer commands from the GUI.
        let cmds: Vec<CustomCmd> = {
            let mut q = shared.custom_cmds.lock().unwrap_or_else(|e| e.into_inner());
            std::mem::take(&mut *q)
        };
        let had_cmds = !cmds.is_empty();
        if had_cmds {
            // Save samples from the last frame that had a hand.
            let live_ref = match (last_live.as_ref(), last_frame.as_ref()) {
                (Some((im, wm)), Some(f)) => Some((wm, f.as_ref(), im)),
                _ => None,
            };
            let mut saw_add = false;
            for cmd in cmds {
                if matches!(cmd, CustomCmd::Add(_)) { saw_add = true; }
                if matches!(cmd, CustomCmd::Train) && !trainer.samples.is_empty() { trainer.add_retrain = false; }
                trainer.handle(cmd, &mut draft_name, live_ref);
            }
            if saw_add && trainer.model.is_some() && !trainer.samples.is_empty() {
                // A trained model is in use: retrain right away so the new
                // sample takes effect (and the samples stay in sync).
                trainer.add_retrain = true;
                trainer.handle(CustomCmd::Train, &mut draft_name, None);
            }
            custom_probs.clear();
            custom_top = None;
            diag::log(&format!("worker: personal trainer -> {}", trainer.msg));
            planner = make_plan(&trainer);
            engine.set_config(trainer.config(&cur, dbl_us));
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
            engine.set_config(trainer.config(&cur, dbl_us));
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
        // The Train tab is open: pause control and ignore the fist toggle so
        // teaching a gesture (even a fist) never starts the real mouse.
        let want_suspend = shared.suspend.load(Ordering::SeqCst);
        if want_suspend != suspended {
            suspended = want_suspend;
            if suspended {
                let mut rel: Vec<MouseAction> = Vec::new();
                engine.set_enabled(false, &mut rel);
                tap_clicker.cancel(&mut rel);
                if !test_mode {
                    win7::inject(&rel);
                    win7::inject(&[MouseAction::simple(MouseActionType::LeftUp), MouseAction::simple(MouseActionType::RightUp)]);
                }
                last_action = "control paused (training tab)".into();
            } else {
                last_action = "control ready".into();
            }
        }
        // Toggle commands (button, Ctrl+Alt+M, fist) do nothing while suspended.
        if suspended {
            shared.toggle.store(false, Ordering::SeqCst);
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
                s.suspended = suspended;
                s.cal_hint = shared.cal_hint.lock().unwrap_or_else(|e| e.into_inner()).clone();
                s.slot = engine.slot();
                s.custom_list = trainer.funcs.clone();
                s.trained = trainer.model.is_some() && !trainer.dirty && !trainer.add_retrain;
                s.model_summary = trainer.model.as_ref().map(|m| m.summary()).unwrap_or_default();
            }
            fill_custom(
                &mut shared.state.lock().unwrap_or_else(|e| e.into_inner()), &trainer, engine.slot(),
                &custom_probs, custom_top,
            );
            std::thread::sleep(std::time::Duration::from_millis(20));
            continue;
        }
        // Toggle the button in the GUI: same effect as Ctrl+Alt+M.
        if shared.toggle.swap(false, Ordering::SeqCst) && !suspended {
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
        last_live = None;
        last_frame = None;

        if let Some(lm) = &hand.lm {
            if hand.valid {
                hand_valid = true;
                landmarks = Some(lm.image);
                hand_side = Some(lm.side());
                handedness = lm.handedness;
                last_live = Some((lm.image, lm.world));
                last_frame = Some(frame.clone());
                let feat = compute_features(&lm.world);
                model_probs = classifier.classify(&feat);
                if cur.smart_scroll {
                    // Hand geometry keeps the V sign (scroll) apart from pinch middle.
                    crate::gesture::refine_scroll_pinch(&mut model_probs, &lm.world);
                }
                engine_probs[..MODEL_POSES].copy_from_slice(&model_probs);
                // Extra gestures from hand geometry (thumbs up, rock, ...). They
                // only take over when the user gave that gesture a function;
                // otherwise the hand shape stays with the 5 model gestures.
                let geo_out = geometric::classify(&lm.world);
                if let Some((gi, gconf)) = geometric::top(&geo_out) {
                    let idx = MODEL_POSES + gi;
                    if cur.funcs[idx] != Func::Off && gconf >= 0.5 && !suspended {
                        for p in engine_probs[..MODEL_POSES].iter_mut() {
                            *p = (*p * 0.05).min(0.05);
                        }
                        engine_probs[idx] = gconf;
                    }
                }
                // Personal model: your own gestures and your own versions of
                // the built-in ones. Blended with the baseline above.
                trainer.blend(
                    &mut engine_probs, &mut extra_probs, &mut custom_probs, &mut custom_top,
                    &planner, &feat,
                );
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
            && !suspended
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
        let mut eo = engine.update_with(
            &EngineInput {
                time_us: now_us,
                // While the Train tab is open the gestures are paused: no
                // clicks, no pointer moves and no fist toggle.
                hand_present: hand_valid && !calibrating && !suspended,
                probs: engine_probs,
                cursor,
            },
            &extra_probs,
        );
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
        if down && !hotkey_was_down && !suspended {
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
            s.slot = engine.slot();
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
            s.suspended = suspended;
            s.speed_limited = speed_limited;
            s.left_down = engine.left_down();
            s.right_down = engine.right_down();
            s.index_tip = index_tip;
            s.slot_probs = extra_probs.clone();
            s.hand_valid = hand_valid;
            s.last_action = last_action.clone();
            s.screen = screen;
            s.width = frame.width;
            s.height = frame.height;
            s.settings_path = path.display().to_string();
            s.cal_first = *shared.cal_first.lock().unwrap_or_else(|e| e.into_inner());
            s.cal_second = *shared.cal_second.lock().unwrap_or_else(|e| e.into_inner());
            s.cal_hint = shared.cal_hint.lock().unwrap_or_else(|e| e.into_inner()).clone();
            fill_custom(&mut s, &trainer, engine.slot(), &custom_probs, custom_top);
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
