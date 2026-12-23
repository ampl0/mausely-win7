//! User settings: pointer mode, smoothing stability, speed limit, dead zone
//! and the calibrated hand area. Saved as a small text file (`mausely.ini`).

use std::path::{Path, PathBuf};

use crate::geometry::Vec2;
use crate::gesture::{Func, GestureConfig, DEFAULT_FUNCS, NUM_POSES};
use crate::mouse::ActiveRegion;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PointerMode {
    /// Index fingertip (landmark 8).
    IndexTip,
    /// Average of the five palm points.
    Palm,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Settings {
    pub pointer: PointerMode,
    /// 1 = light smoothing / quick, 10 = very steady / slow.
    pub stability: u8,
    /// 1..=10 cursor speed limit (250 px/s per step).
    pub speed: u8,
    /// 0..=10 dead zone (2 screen pixels per step).
    pub deadzone: u8,
    /// Working area of the picture in mirrored normalized coordinates.
    pub region: ActiveRegion,
    /// Function assigned to each of the 5 gesture classes of the model
    /// (OPEN HAND, PINCH INDEX, PINCH MIDDLE, SCROLL, FIST).
    pub funcs: [Func; NUM_POSES],
    /// Fake mouse test mode. Never saved to the file.
    pub test_mode: bool,
    /// Calibration in progress: gestures paused, pointer frozen. Never saved.
    pub calibrating: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            pointer: PointerMode::IndexTip,
            stability: 5,
            speed: 6,
            deadzone: 2,
            region: ActiveRegion::default(),
            funcs: DEFAULT_FUNCS,
            test_mode: false,
            calibrating: false,
        }
    }
}

impl Settings {
    /// Keep all values inside their allowed range and keep the area sane.
    pub fn sanitize(&mut self) {
        self.stability = self.stability.clamp(1, 10);
        self.speed = self.speed.clamp(1, 10);
        self.deadzone = self.deadzone.min(10);
        let r = &mut self.region;
        r.x0 = r.x0.clamp(0.0, 0.9);
        r.y0 = r.y0.clamp(0.0, 0.9);
        r.x1 = r.x1.clamp(r.x0 + 0.08, 1.0);
        r.y1 = r.y1.clamp(r.y0 + 0.08, 1.0);
    }

    /// Maximum cursor speed in screen pixels per second.
    pub fn max_speed_px_s(&self) -> f32 {
        250.0 * self.speed as f32
    }

    /// Dead zone in screen pixels.
    pub fn deadzone_px(&self) -> f32 {
        self.deadzone as f32 * 2.0
    }

    /// One Euro filter (min_cutoff, beta) for the chosen stability.
    /// The input is in screen pixels, so speed is in pixels per second.
    pub fn smooth_params(&self) -> (f64, f64) {
        let inv = (10 - self.stability) as f64;
        (0.3 + 0.25 * inv, 0.015 + 0.012 * inv)
    }

    /// Gesture state machine tuning for the chosen stability.
    /// Stability 5 gives the upstream defaults (alpha 0.6, enter 0.6, exit 0.35,
    /// one frame); lower is quicker and more eager, higher is stricter.
    pub fn gesture_config(&self, double_click_us: i64) -> GestureConfig {
        let s = self.stability as i32;
        GestureConfig {
            ema_alpha: 0.45 + 0.03 * s as f32,
            enter_prob: 0.40 + 0.04 * s as f32,
            exit_prob: 0.50 - 0.03 * s as f32,
            enter_frames: 1 + s / 6,
            fist_hold_us: 1_000_000,
            fist_rearm_us: 400_000,
            double_click_us,
            drag_threshold_px: 12.0 + 1.5 * s as f32,
            funcs: self.funcs,
            ..GestureConfig::default()
        }
    }

    /// One step of the pointer in screen pixels: dead zone + speed limit.
    pub fn step_cursor(&self, cur: Vec2, target: Vec2, dt_s: f32) -> Vec2 {
        let d = target - cur;
        let len = d.len();
        if len < self.deadzone_px() {
            return cur;
        }
        let max_step = self.max_speed_px_s() * dt_s.clamp(0.001, 0.25);
        let scale = if len > max_step { max_step / len } else { 1.0 };
        cur + d * scale
    }

    pub fn from_ini(text: &str) -> Self {
        let mut s = Settings::default();
        for line in text.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') || line.starts_with(';') {
                continue;
            }
            let Some((k, v)) = line.split_once('=') else { continue };
            let k = k.trim();
            let v = v.trim();
            match k {
                "pointer" => {
                    s.pointer = if v.eq_ignore_ascii_case("palm") {
                        PointerMode::Palm
                    } else {
                        PointerMode::IndexTip
                    };
                }
                "func_open" | "func_pinch_index" | "func_pinch_middle" | "func_scroll" | "func_fist" => {
                    if let Some(f) = Func::from_key(v) {
                        let i = match k {
                            "func_open" => 0,
                            "func_pinch_index" => 1,
                            "func_pinch_middle" => 2,
                            "func_scroll" => 3,
                            _ => 4,
                        };
                        s.funcs[i] = f;
                    }
                }
                "stability" | "speed" => {
                    if let Ok(n) = v.parse::<i32>() {
                        let n = n.clamp(1, 10) as u8;
                        if k == "stability" { s.stability = n; } else { s.speed = n; }
                    }
                }
                "deadzone" => {
                    if let Ok(n) = v.parse::<i32>() {
                        s.deadzone = n.clamp(0, 10) as u8;
                    }
                }
                "region_x0" => { if let Ok(x) = v.parse::<f32>() { s.region.x0 = x; } }
                "region_y0" => { if let Ok(y) = v.parse::<f32>() { s.region.y0 = y; } }
                "region_x1" => { if let Ok(x) = v.parse::<f32>() { s.region.x1 = x; } }
                "region_y1" => { if let Ok(y) = v.parse::<f32>() { s.region.y1 = y; } }
                _ => {}
            }
        }
        s.sanitize();
        s
    }

    pub fn to_ini(&self) -> String {
        format!(
            "pointer={}\nstability={}\nspeed={}\ndeadzone={}\nregion_x0={:.4}\nregion_y0={:.4}\nregion_x1={:.4}\nregion_y1={:.4}\nfunc_open={}\nfunc_pinch_index={}\nfunc_pinch_middle={}\nfunc_scroll={}\nfunc_fist={}\n",
            match self.pointer {
                PointerMode::IndexTip => "index",
                PointerMode::Palm => "palm",
            },
            self.stability,
            self.speed,
            self.deadzone,
            self.region.x0,
            self.region.y0,
            self.region.x1,
            self.region.y1,
            self.funcs[0].key(),
            self.funcs[1].key(),
            self.funcs[2].key(),
            self.funcs[3].key(),
            self.funcs[4].key()
        )
    }

    pub fn load(path: &Path) -> Self {
        match std::fs::read_to_string(path) {
            Ok(t) => Self::from_ini(&t),
            Err(_) => Self::default(),
        }
    }

    pub fn save(&self, path: &Path) -> std::io::Result<()> {
        std::fs::write(path, self.to_ini())
    }
}

/// Default settings file: next to the EXE (or `MAUSELY_SETTINGS`).
pub fn settings_file() -> PathBuf {
    if let Ok(p) = std::env::var("MAUSELY_SETTINGS") {
        if !p.is_empty() {
            return PathBuf::from(p);
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            return dir.join("mausely.ini");
        }
    }
    PathBuf::from("mausely.ini")
}
