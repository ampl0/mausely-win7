//! User settings: pointer mode, smoothing stability, speed limit, dead zone
//! and the calibrated hand area. Saved as a small text file (`mausely.ini`).

use std::path::{Path, PathBuf};

use crate::geometry::Vec2;
use crate::gesture::{Func, GestureConfig, DEFAULT_FUNCS, NUM_POSES};
use crate::mouse::ActiveRegion;

/// Keys in `mausely.ini` for the function assigned to each gesture.
pub const FUNC_INI_KEYS: [&str; NUM_POSES] = [
    "func_open", "func_pinch_index", "func_pinch_middle", "func_scroll", "func_fist",
    "func_thumb_up", "func_thumb_down", "func_rock", "func_call_me", "func_three", "func_four",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PointerMode {
    /// Index fingertip (landmark 8).
    IndexTip,
    /// Average of the five palm points.
    Palm,
}

/// Which hand controls the mouse. The other hand is ignored.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HandSide {
    /// Right or left hand (whichever is seen).
    #[default]
    Either,
    Left,
    Right,
}

impl HandSide {
    pub fn next(self) -> HandSide {
        match self {
            HandSide::Either => HandSide::Right,
            HandSide::Right => HandSide::Left,
            HandSide::Left => HandSide::Either,
        }
    }
    pub fn key(self) -> &'static str {
        match self {
            HandSide::Either => "any",
            HandSide::Left => "left",
            HandSide::Right => "right",
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            HandSide::Either => "ANY HAND",
            HandSide::Left => "LEFT HAND",
            HandSide::Right => "RIGHT HAND",
        }
    }
    pub fn from_key(s: &str) -> Option<HandSide> {
        match s.trim().to_ascii_lowercase().as_str() {
            "any" | "either" | "both" => Some(HandSide::Either),
            "left" => Some(HandSide::Left),
            "right" => Some(HandSide::Right),
            _ => None,
        }
    }
    /// Hand side from the model handedness score (above 0.5 = right hand).
    pub fn from_score(score: f32) -> HandSide {
        if score > 0.5 { HandSide::Right } else { HandSide::Left }
    }
    /// True when a hand with this handedness score is the chosen hand.
    pub fn allows(self, score: f32) -> bool {
        self == HandSide::Either || self == HandSide::from_score(score)
    }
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
    /// How long the stop/resume gesture must be held, in milliseconds.
    pub fist_hold_ms: u16,
    /// 1..=10 scroll wheel speed.
    pub scroll_speed: u8,
    /// 1..=10 how far the hand must move before a click becomes a drag.
    pub drag_level: u8,
    /// Use hand geometry to tell SCROLL (V sign) from PINCH MIDDLE.
    pub smart_scroll: bool,
    /// Click by dipping the index finger (no pinch needed).
    pub tap_click: bool,
    /// Click by resting the pointer still for `dwell_ms`.
    pub dwell_click: bool,
    /// Dwell click time in milliseconds (300..3000).
    pub dwell_ms: u16,
    /// Fast search: run the palm detector on every 2nd frame when no hand is seen.
    pub fast_search: bool,
    /// Which hand to use (the other hand is ignored).
    pub hand_side: HandSide,
    /// Beep when control turns ON or OFF.
    pub beep: bool,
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
            stability: 7,
            speed: 6,
            deadzone: 3,
            fist_hold_ms: 800,
            scroll_speed: 5,
            drag_level: 5,
            smart_scroll: true,
            tap_click: true,
            dwell_click: true,
            dwell_ms: 900,
            fast_search: true,
            hand_side: HandSide::Either,
            beep: true,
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
        self.fist_hold_ms = self.fist_hold_ms.clamp(200, 3000);
        self.scroll_speed = self.scroll_speed.clamp(1, 10);
        self.drag_level = self.drag_level.clamp(1, 10);
        self.dwell_ms = self.dwell_ms.clamp(300, 3000);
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
    /// Low stability = quick but more shaky; high stability = steady.
    pub fn smooth_params(&self) -> (f64, f64) {
        let t = (self.stability.clamp(1, 10) - 1) as f64 / 9.0;
        let min_cutoff = 1.6 * 0.14f64.powf(t);
        let beta = 0.08 * 0.10f64.powf(t);
        (min_cutoff, beta)
    }

    /// Scroll wheel speed in notches per screen pixel.
    pub fn scroll_gain(&self) -> f32 {
        self.scroll_speed.clamp(1, 10) as f32 / 80.0
    }

    /// Hand movement (screen pixels) that turns a click into a drag.
    pub fn drag_threshold_px(&self) -> f32 {
        10.0 + 4.0 * self.drag_level.clamp(1, 10) as f32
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
            fist_hold_us: self.fist_hold_ms as i64 * 1000,
            fist_rearm_us: 400_000,
            double_click_us,
            drag_threshold_px: self.drag_threshold_px(),
            click_rewind_us: 80_000,
            scroll_gain: self.scroll_gain(),
            dwell_click: self.dwell_click,
            dwell_us: self.dwell_ms as i64 * 1000,
            dwell_radius_px: 10.0,
            dwell_rearm_px: 28.0,
            funcs: self.funcs,
            extra_funcs: Vec::new(),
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
                "test_mode" => {}
                _ => s.parse_key(k, v),
            }
        }
        s.sanitize();
        s
    }

    fn parse_key(&mut self, k: &str, v: &str) {
        let s = self;
        match k {
                "pointer" => {
                    s.pointer = if v.eq_ignore_ascii_case("palm") {
                        PointerMode::Palm
                    } else {
                        PointerMode::IndexTip
                    };
                }
                _ if FUNC_INI_KEYS.iter().any(|key| *key == k) => {
                    if let (Some(i), Some(f)) = (
                        FUNC_INI_KEYS.iter().position(|key| *key == k),
                        Func::from_key(v),
                    ) {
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
                "fist_hold_ms" => {
                    if let Ok(n) = v.parse::<i32>() {
                        s.fist_hold_ms = n.clamp(200, 3000) as u16;
                    }
                }
                "scroll_speed" => {
                    if let Ok(n) = v.parse::<i32>() {
                        s.scroll_speed = n.clamp(1, 10) as u8;
                    }
                }
                "drag_level" => {
                    if let Ok(n) = v.parse::<i32>() {
                        s.drag_level = n.clamp(1, 10) as u8;
                    }
                }
                "smart_scroll" => {
                    s.smart_scroll = matches!(v.to_ascii_lowercase().as_str(), "1" | "true" | "on" | "yes");
                }
                "tap_click" => {
                    s.tap_click = matches!(v.to_ascii_lowercase().as_str(), "1" | "true" | "on" | "yes");
                }
                "dwell_click" => {
                    s.dwell_click = matches!(v.to_ascii_lowercase().as_str(), "1" | "true" | "on" | "yes");
                }
                "dwell_ms" => {
                    if let Ok(n) = v.parse::<i32>() {
                        s.dwell_ms = n.clamp(300, 3000) as u16;
                    }
                }
                "fast_search" => {
                    s.fast_search = matches!(v.to_ascii_lowercase().as_str(), "1" | "true" | "on" | "yes");
                }
                "hand_side" => {
                    if let Some(h) = HandSide::from_key(v) {
                        s.hand_side = h;
                    }
                }
                "beep" => {
                    s.beep = matches!(v.to_ascii_lowercase().as_str(), "1" | "true" | "on" | "yes");
                }
                "region_x0" => { if let Ok(x) = v.parse::<f32>() { s.region.x0 = x; } }
                "region_y0" => { if let Ok(y) = v.parse::<f32>() { s.region.y0 = y; } }
                "region_x1" => { if let Ok(x) = v.parse::<f32>() { s.region.x1 = x; } }
                "region_y1" => { if let Ok(y) = v.parse::<f32>() { s.region.y1 = y; } }
                _ => {}
        }
    }

    /// True when a key in mausely.ini belongs to this app (used to keep
    /// unknown lines when the user edits the file by hand).
    fn is_known_key(k: &str) -> bool {
        matches!(
            k,
            "pointer" | "stability" | "speed" | "deadzone" | "fist_hold_ms" | "scroll_speed"
                | "drag_level" | "smart_scroll" | "tap_click" | "dwell_click" | "dwell_ms"
                | "fast_search" | "hand_side" | "beep" | "region_x0" | "region_y0" | "region_x1"
                | "region_y1"
        ) || FUNC_INI_KEYS.iter().any(|key| *key == k)
    }

    /// Apply a hand-edited text: only the keys given there change.
    pub fn apply_ini(&mut self, text: &str) {
        for line in text.lines() {
            let line = line.trim();
            let Some((k, v)) = line.split_once('=') else { continue };
            let (k, v) = (k.trim(), v.trim());
            if Self::is_known_key(k) {
                self.parse_key(k, v);
            }
        }
        self.sanitize();
    }

    /// Save the settings, keeping comments and keys the user added by hand.
    pub fn save_merged(&self, path: &Path) -> std::io::Result<()> {
        let own = self.to_ini();
        let mut own_lines: Vec<&str> = own.lines().collect();
        let mut out = String::new();
        out.push_str(&format!("# mausely settings (version {})\n", env!("CARGO_PKG_VERSION")));
        if let Ok(old) = std::fs::read_to_string(path) {
            for line in old.lines() {
                let t = line.trim();
                if t.is_empty() {
                    continue;
                }
                if t.starts_with("# mausely settings") {
                    continue;
                }
                let Some((k, _)) = t.split_once('=') else {
                    out.push_str(line);
                    out.push('\n');
                    continue;
                };
                let k = k.trim();
                if let Some(rest) = own_lines.iter().position(|l| l.split_once('=').map(|(a, _)| a == k).unwrap_or(false)) {
                    out.push_str(own_lines[rest]);
                    out.push('\n');
                    own_lines.remove(rest);
                } else if !Self::is_known_key(k) {
                    out.push_str(line);
                    out.push('\n');
                }
            }
        }
        for l in own_lines {
            out.push_str(l);
            out.push('\n');
        }
        let p = path.to_path_buf();
        if let Some(name) = p.file_name() {
            let tmp = path.with_file_name(format!("{}.tmp", name.to_string_lossy()));
            if std::fs::write(&tmp, &out).is_ok() && std::fs::rename(&tmp, path).is_ok() {
                return Ok(());
            }
        }
        std::fs::write(path, out)
    }

    pub fn to_ini(&self) -> String {
        let mut out = format!("# mausely settings (version {})\n", env!("CARGO_PKG_VERSION"));
        out.push_str(&format!(
            "pointer={}\nstability={}\nspeed={}\ndeadzone={}\nfist_hold_ms={}\nscroll_speed={}\ndrag_level={}\nsmart_scroll={}\ntap_click={}\ndwell_click={}\ndwell_ms={}\nfast_search={}\nhand_side={}\nbeep={}\nregion_x0={:.4}\nregion_y0={:.4}\nregion_x1={:.4}\nregion_y1={:.4}\n",
            match self.pointer {
                PointerMode::IndexTip => "index",
                PointerMode::Palm => "palm",
            },
            self.stability,
            self.speed,
            self.deadzone,
            self.fist_hold_ms,
            self.scroll_speed,
            self.drag_level,
            if self.smart_scroll { 1 } else { 0 },
            if self.tap_click { 1 } else { 0 },
            if self.dwell_click { 1 } else { 0 },
            self.dwell_ms,
            if self.fast_search { 1 } else { 0 },
            self.hand_side.key(),
            if self.beep { 1 } else { 0 },
            self.region.x0,
            self.region.y0,
            self.region.x1,
            self.region.y1,
        ));
        for i in 0..NUM_POSES {
            out.push_str(&format!("{}={}\n", FUNC_INI_KEYS[i], self.funcs[i].key()));
        }
        out
    }

    pub fn load(path: &Path) -> Self {
        match std::fs::read_to_string(path) {
            Ok(t) => Self::from_ini(&t),
            Err(_) => Self::default(),
        }
    }

    pub fn save(&self, path: &Path) -> std::io::Result<()> {
        self.save_merged(path)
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
