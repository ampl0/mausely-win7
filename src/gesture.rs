//! Gesture state machine, ported from upstream control/gesture_engine.cpp.
//! Pure logic (no OS calls) so it can be unit tested.

use std::collections::VecDeque;
use crate::geometry::{Landmarks, Vec2, Vec3};
use crate::mouse::{MouseAction, MouseActionType, MouseActions};

/// Gestures of the upstream AI model (first 5 classes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pose {
    Move = 0,
    PinchIndex = 1,
    PinchMiddle = 2,
    Scroll = 3,
    Fist = 4,
    // Extra gestures from hand geometry (see geometric.rs).
    ThumbUp = 5,
    ThumbDown = 6,
    Rock = 7,
    CallMe = 8,
    Three = 9,
    Four = 10,
}
/// Classes of the gesture MLP.
pub const MODEL_POSES: usize = 5;
pub type ModelProbs = [f32; MODEL_POSES];
/// All gestures the user can assign to a function (5 model + 6 geometric).
pub const NUM_POSES: usize = 11;
pub type PoseProbs = [f32; NUM_POSES];
pub const NO_HAND: u8 = 255;
/// Display names in the same order as `Pose` / the probability arrays.
pub const POSE_NAMES: [&str; NUM_POSES] = [
    "OPEN HAND", "PINCH INDEX", "PINCH MIDDLE", "SCROLL", "FIST",
    "THUMBS UP", "THUMBS DOWN", "ROCK", "CALL ME", "THREE", "FOUR",
];

impl Pose {
    pub fn from_index(i: usize) -> Option<Pose> {
        match i {
            0 => Some(Pose::Move),
            1 => Some(Pose::PinchIndex),
            2 => Some(Pose::PinchMiddle),
            3 => Some(Pose::Scroll),
            4 => Some(Pose::Fist),
            5 => Some(Pose::ThumbUp),
            6 => Some(Pose::ThumbDown),
            7 => Some(Pose::Rock),
            8 => Some(Pose::CallMe),
            9 => Some(Pose::Three),
            10 => Some(Pose::Four),
            _ => None,
        }
    }
}

/// Function that a model gesture is assigned to. The user can change the
/// assignment of every pose (OPEN HAND, PINCH INDEX, ...) in the GUI.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Func { Move = 0, LeftClick = 1, RightClick = 2, Scroll = 3, Toggle = 4, Off = 5 }
pub const NUM_FUNCS: usize = 6;
pub const FUNC_NAMES: [&str; NUM_FUNCS] = [
    "Move pointer",
    "Left click",
    "Right click",
    "Scroll wheel",
    "Pause / resume",
    "Off (ignored)",
];
pub const FUNC_KEYS: [&str; NUM_FUNCS] = ["move", "left", "right", "scroll", "toggle", "off"];
/// Default assignment: each model gesture does its natural job; the extra
/// geometric gestures start OFF until the user gives them a function.
pub const DEFAULT_FUNCS: [Func; NUM_POSES] = [
    Func::Move,
    Func::LeftClick,
    Func::RightClick,
    Func::Scroll,
    Func::Toggle,
    Func::Off,
    Func::Off,
    Func::Off,
    Func::Off,
    Func::Off,
    Func::Off,
];

impl Func {
    /// Next function in the cycle (used by the GUI buttons).
    pub fn next(self) -> Func {
        match self {
            Func::Move => Func::LeftClick,
            Func::LeftClick => Func::RightClick,
            Func::RightClick => Func::Scroll,
            Func::Scroll => Func::Toggle,
            Func::Toggle => Func::Off,
            Func::Off => Func::Move,
        }
    }
    pub fn from_key(s: &str) -> Option<Func> {
        FUNC_KEYS.iter().position(|k| s.eq_ignore_ascii_case(k)).map(|i| match i {
            0 => Func::Move,
            1 => Func::LeftClick,
            2 => Func::RightClick,
            3 => Func::Scroll,
            4 => Func::Toggle,
            _ => Func::Off,
        })
    }
    pub fn key(self) -> &'static str { FUNC_KEYS[self as usize] }
    pub fn name(self) -> &'static str { FUNC_NAMES[self as usize] }
    fn is_click(self) -> bool { matches!(self, Func::LeftClick | Func::RightClick) }
}
/// Windows wheel delta per notch.
pub const WHEEL_DELTA: f32 = 120.0;

/// Whole wheel notches inside an accumulator (round toward zero).
fn whole_notches(v: f32) -> f32 {
    if v >= 1.0 { v.floor() } else if v <= -1.0 { v.ceil() } else { 0.0 }
}

fn dist3(a: Vec3, b: Vec3) -> f32 {
    let dx = a.x - b.x;
    let dy = a.y - b.y;
    let dz = a.z - b.z;
    (dx * dx + dy * dy + dz * dz).sqrt()
}

/// Tell SCROLL (V sign) from PINCH MIDDLE with quick hand geometry.
/// In PINCH MIDDLE the thumb tip touches the middle fingertip. In the V sign
/// the thumb stays away from the middle fingertip. The AI model sometimes
/// mixes the two, so the distance fixes the winner of these two classes.
/// Returns true when the top class is one of the two and was adjusted.
pub fn refine_scroll_pinch(probs: &mut ModelProbs, world: &Landmarks) -> bool {
    let best = argmax(probs);
    let (pi, ps) = (Pose::PinchMiddle as usize, Pose::Scroll as usize);
    if best != pi && best != ps {
        return false;
    }
    let palm = dist3(world[0], world[9]);
    if palm < 1e-5 {
        return false;
    }
    let thumb_middle = dist3(world[4], world[12]) / palm;
    let want = if thumb_middle < 0.55 { pi } else { ps };
    let sum = (probs[pi] + probs[ps]).clamp(0.4, 1.0);
    let win = (sum * 0.88).max(probs[want]).min(1.0);
    let lose = (sum * 0.12).min(1.0 - win);
    probs[pi] = if want == pi { win } else { lose };
    probs[ps] = if want == ps { win } else { lose };
    true
}

fn argmax(p: &[f32]) -> usize {
    let mut best = 0;
    for i in 1..p.len() { if p[i] > p[best] { best = i; } }
    best
}

#[derive(Clone, Debug)]
pub struct GestureConfig {
    pub ema_alpha: f32,
    pub enter_prob: f32,
    pub exit_prob: f32,
    pub enter_frames: i32,
    pub click_rewind_us: i64,
    pub drag_threshold_px: f32,
    pub double_click_us: i64,
    pub double_click_snap_px: f32,
    pub scroll_gain: f32,
    pub scroll_deadzone_px: f32,
    pub fist_hold_us: i64,
    pub fist_rearm_us: i64,
    pub offset_decay: f32,
    /// Click by resting the pointer still for `dwell_us` (0 = off).
    pub dwell_click: bool,
    pub dwell_us: i64,
    /// How far the pointer may drift and still count as "still".
    pub dwell_radius_px: f32,
    /// After a dwell click, move farther than this to arm the next click.
    pub dwell_rearm_px: f32,
    /// Function assigned to each gesture.
    pub funcs: [Func; NUM_POSES],
    /// Function of each personal gesture class (after the 11 built-in ones).
    pub extra_funcs: Vec<Func>,
}
impl Default for GestureConfig {
    fn default() -> Self {
        Self {
            ema_alpha: 0.6, enter_prob: 0.6, exit_prob: 0.35, enter_frames: 1,
            click_rewind_us: 100_000, drag_threshold_px: 18.0, double_click_us: 500_000,
            double_click_snap_px: 20.0, scroll_gain: 1.5, scroll_deadzone_px: 1.5,
            fist_hold_us: 800_000, fist_rearm_us: 300_000, offset_decay: 0.85,
            dwell_click: true, dwell_us: 900_000, dwell_radius_px: 10.0, dwell_rearm_px: 28.0,
            funcs: DEFAULT_FUNCS,
            extra_funcs: Vec::new(),
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct GestureCounters {
    pub left_clicks: i32, pub double_clicks: i32, pub right_clicks: i32,
    pub drags: i32, pub toggles: i32, pub scroll_units: i64,
}

#[derive(Clone, Copy, Debug)]
pub struct EngineInput {
    pub time_us: i64,
    pub hand_present: bool,
    pub probs: PoseProbs,
    pub cursor: Vec2,
}

#[derive(Clone, Debug, Default)]
pub struct EngineOutput {
    pub actions: MouseActions,
    pub toggled: bool,
    pub fist_progress: f32,
    /// 0..1 countdown of the dwell click (click when it reaches 1).
    pub dwell_progress: f32,
}

pub struct GestureEngine {
    cfg: GestureConfig,
    enabled: bool,
    /// Current gesture slot: 0..NUM_POSES built-in, NUM_POSES.. personal.
    slot: Option<usize>,
    pose: Option<Pose>, // built-in gesture of the current slot (None = personal / no hand)
    func: Option<Func>, // None = no hand (active function)
    ema: Vec<f32>,
    probs: Vec<f32>,
    ema_init: bool,
    candidate: Option<usize>,
    candidate_frames: i32,
    need_move_first: bool,
    left_down: bool,
    right_down: bool,
    frozen: bool,
    freeze_pos: Vec2,
    freeze_anchor: Vec2,
    offset: Vec2,
    cursor_out: Vec2,
    history: VecDeque<(i64, Vec2)>,
    last_click_us: i64,
    last_click_pos: Vec2,
    scroll_last: Vec2,
    scroll_acc_x: f32,
    scroll_acc_y: f32,
    fist_start_us: i64,
    fist_end_us: i64,
    fist_armed: bool,
    dwell_anchor: Vec2,
    dwell_start_us: i64,
    dwell_started: bool,
    dwell_armed: bool,
    counters: GestureCounters,
}

impl Default for GestureEngine {
    fn default() -> Self { Self::new() }
}

impl GestureEngine {
    pub fn new() -> Self {
        Self {
            cfg: GestureConfig::default(), enabled: false, slot: None, pose: None, func: None,
            ema: Vec::new(), probs: Vec::new(), ema_init: false, candidate: None, candidate_frames: 0,
            need_move_first: false, left_down: false, right_down: false, frozen: false,
            freeze_pos: Vec2::default(), freeze_anchor: Vec2::default(), offset: Vec2::default(),
            cursor_out: Vec2::default(), history: VecDeque::new(), last_click_us: -1_000_000_000,
            last_click_pos: Vec2::default(), scroll_last: Vec2::default(),
            scroll_acc_x: 0.0, scroll_acc_y: 0.0, fist_start_us: 0, fist_end_us: 0,
            fist_armed: true, dwell_anchor: Vec2::default(), dwell_start_us: 0, dwell_started: false,
            dwell_armed: true, counters: GestureCounters::default(),
        }
    }
    fn reset_dwell(&mut self) {
        self.dwell_start_us = 0;
        self.dwell_started = false;
        self.dwell_armed = true;
        self.dwell_anchor = Vec2::default();
    }
    /// Clear the dwell countdown without arming changes (for example while a
    /// tap dip is in progress, which must not turn into a dwell click).
    pub fn clear_dwell(&mut self) {
        self.dwell_started = false;
        self.dwell_start_us = 0;
    }
    pub fn set_config(&mut self, c: GestureConfig) { self.cfg = c; }
    pub fn config(&self) -> GestureConfig { self.cfg.clone() }
    fn total_slots(&self) -> usize { NUM_POSES + self.cfg.extra_funcs.len() }
    /// Function assigned to a gesture slot.
    pub fn func_of(&self, slot: usize) -> Func {
        if slot < NUM_POSES {
            self.cfg.funcs[slot]
        } else {
            self.cfg.extra_funcs.get(slot - NUM_POSES).copied().unwrap_or(Func::Off)
        }
    }
    pub fn set_enabled(&mut self, on: bool, out: &mut MouseActions) {
        if !on { self.release_buttons(out); }
        if on != self.enabled { self.reset_dwell(); }
        self.enabled = on;
    }
    pub fn enabled(&self) -> bool { self.enabled }
    /// Built-in gesture that is active now (None for a personal gesture or no hand).
    pub fn pose(&self) -> Option<Pose> { self.pose }
    /// Gesture slot that is active now (0..NUM_POSES built-in, then personal ones).
    pub fn slot(&self) -> Option<usize> { self.slot }
    /// Function that the current gesture is assigned to.
    pub fn func(&self) -> Option<Func> { self.func }
    pub fn smoothed_probs(&self) -> Vec<f32> { self.ema.clone() }
    pub fn counters(&self) -> &GestureCounters { &self.counters }
    pub fn frozen(&self) -> bool { self.frozen }
    pub fn cursor(&self) -> Vec2 { self.cursor_out }
    /// True while the left button is held down by the gesture engine.
    pub fn left_down(&self) -> bool { self.left_down }
    /// True while the right button is held down by the gesture engine.
    pub fn right_down(&self) -> bool { self.right_down }

    fn release_buttons(&mut self, out: &mut MouseActions) {
        if self.left_down { out.push(MouseAction::simple(MouseActionType::LeftUp)); }
        if self.right_down { out.push(MouseAction::simple(MouseActionType::RightUp)); }
        self.left_down = false;
        self.right_down = false;
    }
    fn emit_move(&mut self, p: Vec2, out: &mut MouseActions) {
        self.cursor_out = p;
        out.push(MouseAction { kind: MouseActionType::Move, x: p.x.round() as i32, y: p.y.round() as i32, amount: 0 });
    }
    fn rewound_cursor(&self, now_us: i64) -> Vec2 {
        let mut best = self.cursor_out;
        for &(t, pos) in self.history.iter().rev() {
            best = pos;
            if t <= now_us - self.cfg.click_rewind_us { break; }
        }
        best
    }
    fn exit_func(&mut self, from: Func, inp: &EngineInput, out: &mut MouseActions) {
        if from == Func::LeftClick && self.left_down {
            out.push(MouseAction::simple(MouseActionType::LeftUp));
            self.left_down = false;
        }
        if from == Func::RightClick && self.right_down {
            out.push(MouseAction::simple(MouseActionType::RightUp));
            self.right_down = false;
        }
        if from == Func::Toggle { self.fist_end_us = inp.time_us; }
        if self.frozen || from.is_click() || from == Func::Scroll || from == Func::Toggle {
            self.offset = self.cursor_out - inp.cursor;
        }
        self.frozen = false;
        self.reset_dwell();
    }
    fn enter_func(&mut self, to: Func, inp: &EngineInput, out: &mut MouseActions) {
        if to.is_click() {
            let mut at = self.rewound_cursor(inp.time_us);
            if to == Func::LeftClick {
                let quick = inp.time_us - self.last_click_us <= self.cfg.double_click_us;
                if quick && (at - self.last_click_pos).len() <= self.cfg.double_click_snap_px {
                    at = self.last_click_pos;
                    self.counters.double_clicks += 1;
                }
                self.last_click_us = inp.time_us;
                self.last_click_pos = at;
            }
            if self.enabled {
                self.emit_move(at, out);
                out.push(MouseAction::simple(if to == Func::LeftClick { MouseActionType::LeftDown } else { MouseActionType::RightDown }));
                if to == Func::LeftClick { self.left_down = true; self.counters.left_clicks += 1; }
                else { self.right_down = true; self.counters.right_clicks += 1; }
            }
            self.cursor_out = at;
            self.frozen = true;
            self.freeze_pos = at;
            self.freeze_anchor = inp.cursor;
        } else if to == Func::Scroll {
            self.frozen = true;
            self.freeze_pos = self.cursor_out;
            self.scroll_last = inp.cursor;
            self.scroll_acc_x = 0.0;
            self.scroll_acc_y = 0.0;
        } else if to == Func::Toggle {
            self.fist_start_us = inp.time_us;
        }
    }

    pub fn update(&mut self, inp: &EngineInput) -> EngineOutput {
        self.update_with(inp, &[])
    }

    /// Update with the probabilities of the personal gesture classes
    /// (in the same order as `GestureConfig::extra_funcs`). Their slots are
    /// NUM_POSES, NUM_POSES + 1, ...
    pub fn update_with(&mut self, inp: &EngineInput, extra: &[f32]) -> EngineOutput {
        let mut res = EngineOutput::default();
        let out = &mut res.actions;
        let n = self.total_slots();
        if self.ema.len() != n {
            self.ema = vec![0.0; n];
            self.probs = vec![0.0; n];
            self.ema_init = false;
            if self.slot.map(|s| s >= n).unwrap_or(false) {
                // The active personal gesture was removed: let go of every button.
                self.release_buttons(out);
                self.slot = None;
                self.pose = None;
                self.func = None;
                self.frozen = false;
                self.offset = Vec2::default();
                self.candidate_frames = 0;
                self.reset_dwell();
            }
        }

        if !inp.hand_present {
            self.release_buttons(out);
            if self.func == Some(Func::Toggle) { self.fist_end_us = inp.time_us; }
            self.pose = None;
            self.slot = None;
            self.func = None;
            self.ema_init = false;
            self.candidate_frames = 0;
            self.frozen = false;
            self.offset = Vec2::default();
            self.history.clear();
            self.reset_dwell();
            return res;
        }

        self.probs[..NUM_POSES].copy_from_slice(&inp.probs);
        for i in NUM_POSES..n {
            self.probs[i] = extra.get(i - NUM_POSES).copied().unwrap_or(0.0).max(0.0);
        }
        if !self.ema_init {
            self.ema.copy_from_slice(&self.probs);
            self.ema_init = true;
        } else {
            for i in 0..n {
                self.ema[i] = self.cfg.ema_alpha * self.probs[i] + (1.0 - self.cfg.ema_alpha) * self.ema[i];
            }
        }
        let best = argmax(&self.ema[..n]);

        if self.slot.is_none() {
            self.slot = Some(0);
            self.pose = Some(Pose::Move);
            let f0 = self.func_of(0);
            self.need_move_first = f0.is_click();
            self.func = Some(f0);
            self.enter_func(f0, inp, out);
        }
        if self.need_move_first && best == 0 && self.ema[0] >= self.cfg.enter_prob {
            self.need_move_first = false;
        }

        let best_func = self.func_of(best);
        let allowed = !(self.need_move_first && best_func.is_click());
        // Click gestures start a little easier so quick pinches are not lost.
        let enter = if best_func.is_click() {
            (self.cfg.enter_prob - 0.12).max(0.30)
        } else {
            self.cfg.enter_prob
        };
        let cur = self.slot.unwrap_or(0);
        if best != cur && allowed && self.ema[best] >= enter && self.ema[cur] <= self.cfg.exit_prob {
            if self.candidate == Some(best) { self.candidate_frames += 1; } else { self.candidate_frames = 1; }
            self.candidate = Some(best);
        } else {
            self.candidate_frames = 0;
            self.candidate = None;
        }
        if self.candidate_frames >= self.cfg.enter_frames {
            self.slot = Some(best);
            self.pose = if best < NUM_POSES { Pose::from_index(best) } else { None };
            self.candidate_frames = 0;
            if Some(best_func) != self.func {
                if let Some(old) = self.func { self.exit_func(old, inp, out); }
                self.func = Some(best_func);
                self.enter_func(best_func, inp, out);
            }
        }

        match self.func.unwrap_or(Func::Off) {
            Func::Move => {
                self.offset = self.offset * self.cfg.offset_decay;
                if self.offset.len() < 0.5 { self.offset = Vec2::default(); }
                if self.enabled { self.emit_move(inp.cursor + self.offset, out); }
                else { self.cursor_out = inp.cursor + self.offset; }
                // Dwell click: rest the pointer on a target and wait.
                if self.cfg.dwell_click && self.enabled && self.cfg.dwell_us > 0 {
                    if !self.dwell_armed {
                        // Wait until the hand moves away, so resting clicks once.
                        if (inp.cursor - self.dwell_anchor).len() > self.cfg.dwell_rearm_px {
                            self.dwell_armed = true;
                            self.dwell_anchor = inp.cursor;
                            self.dwell_start_us = inp.time_us;
                            self.dwell_started = true;
                        }
                    } else if !self.dwell_started {
                        self.dwell_anchor = inp.cursor;
                        self.dwell_start_us = inp.time_us;
                        self.dwell_started = true;
                    } else if (inp.cursor - self.dwell_anchor).len() > self.cfg.dwell_radius_px {
                        // Moved: restart the countdown at the new place.
                        self.dwell_anchor = inp.cursor;
                        self.dwell_start_us = inp.time_us;
                    }
                    if self.dwell_armed {
                        let held = inp.time_us - self.dwell_start_us;
                        res.dwell_progress = (held as f32 / self.cfg.dwell_us as f32).clamp(0.0, 1.0);
                        if held >= self.cfg.dwell_us {
                            out.push(MouseAction::simple(MouseActionType::LeftDown));
                            out.push(MouseAction::simple(MouseActionType::LeftUp));
                            self.counters.left_clicks += 1;
                            self.dwell_armed = false;
                            res.dwell_progress = 0.0;
                        }
                    }
                }
            }
            Func::LeftClick | Func::RightClick => {
                if self.frozen && (inp.cursor - self.freeze_anchor).len() > self.cfg.drag_threshold_px {
                    self.frozen = false;
                    self.offset = self.freeze_pos - inp.cursor;
                    if self.func == Some(Func::LeftClick) && self.left_down { self.counters.drags += 1; }
                }
                if !self.frozen {
                    if self.enabled { self.emit_move(inp.cursor + self.offset, out); }
                    else { self.cursor_out = inp.cursor + self.offset; }
                }
            }
            Func::Scroll => {
                let d = inp.cursor - self.scroll_last;
                self.scroll_last = inp.cursor;
                if d.len() >= self.cfg.scroll_deadzone_px {
                    // scroll_gain is in wheel notches per pixel.
                    self.scroll_acc_y += -d.y * self.cfg.scroll_gain;
                    self.scroll_acc_x += d.x * self.cfg.scroll_gain;
                }
                // Windows wheel messages use WHEEL_DELTA (120) units per notch.
                let ny = whole_notches(self.scroll_acc_y);
                let nx = whole_notches(self.scroll_acc_x);
                self.scroll_acc_y -= ny;
                self.scroll_acc_x -= nx;
                let wy = (ny * WHEEL_DELTA) as i32;
                let wx = (nx * WHEEL_DELTA) as i32;
                if self.enabled && wy != 0 { out.push(MouseAction { kind: MouseActionType::Wheel, x: 0, y: 0, amount: wy }); }
                if self.enabled && wx != 0 { out.push(MouseAction { kind: MouseActionType::HWheel, x: 0, y: 0, amount: wx }); }
                if self.enabled { self.counters.scroll_units += (ny.abs() + nx.abs()) as i64; }
            }
            Func::Toggle => {
                if self.fist_armed {
                    res.fist_progress = (((inp.time_us - self.fist_start_us) as f32) / (self.cfg.fist_hold_us as f32)).clamp(0.0, 1.0);
                    if inp.time_us - self.fist_start_us >= self.cfg.fist_hold_us {
                        self.fist_armed = false;
                        self.set_enabled(!self.enabled, out);
                        res.toggled = true;
                        self.counters.toggles += 1;
                    }
                }
            }
            Func::Off => {}
        }
        if self.func != Some(Func::Toggle) && !self.fist_armed && inp.time_us - self.fist_end_us >= self.cfg.fist_rearm_us {
            self.fist_armed = true;
        }

        self.history.push_back((inp.time_us, self.cursor_out));
        while let Some(&(t, _)) = self.history.front() {
            if t < inp.time_us - 1_000_000 { self.history.pop_front(); } else { break; }
        }
        res
    }
}
