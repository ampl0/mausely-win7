//! Gesture state machine, ported from upstream control/gesture_engine.cpp.
//! Pure logic (no OS calls) so it can be unit tested.

use std::collections::VecDeque;
use crate::geometry::Vec2;
use crate::mouse::{MouseAction, MouseActionType, MouseActions};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pose { Move = 0, PinchIndex = 1, PinchMiddle = 2, Scroll = 3, Fist = 4 }
pub const NUM_POSES: usize = 5;
pub type PoseProbs = [f32; NUM_POSES];
pub const NO_HAND: u8 = 255;

fn is_pinch(p: Pose) -> bool { matches!(p, Pose::PinchIndex | Pose::PinchMiddle) }
fn argmax(p: &PoseProbs) -> usize {
    let mut best = 0;
    for i in 1..NUM_POSES { if p[i] > p[best] { best = i; } }
    best
}

#[derive(Clone, Copy, Debug)]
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
}
impl Default for GestureConfig {
    fn default() -> Self {
        Self {
            ema_alpha: 0.6, enter_prob: 0.6, exit_prob: 0.35, enter_frames: 1,
            click_rewind_us: 100_000, drag_threshold_px: 18.0, double_click_us: 500_000,
            double_click_snap_px: 20.0, scroll_gain: 1.5, scroll_deadzone_px: 1.5,
            fist_hold_us: 800_000, fist_rearm_us: 300_000, offset_decay: 0.85,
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
}

pub struct GestureEngine {
    cfg: GestureConfig,
    enabled: bool,
    pose: Option<Pose>, // None = no hand
    ema: PoseProbs,
    ema_init: bool,
    candidate: Option<Pose>,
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
    counters: GestureCounters,
}

impl Default for GestureEngine {
    fn default() -> Self { Self::new() }
}

impl GestureEngine {
    pub fn new() -> Self {
        Self {
            cfg: GestureConfig::default(), enabled: false, pose: None,
            ema: [0.0; NUM_POSES], ema_init: false, candidate: None, candidate_frames: 0,
            need_move_first: false, left_down: false, right_down: false, frozen: false,
            freeze_pos: Vec2::default(), freeze_anchor: Vec2::default(), offset: Vec2::default(),
            cursor_out: Vec2::default(), history: VecDeque::new(), last_click_us: -1_000_000_000,
            last_click_pos: Vec2::default(), scroll_last: Vec2::default(),
            scroll_acc_x: 0.0, scroll_acc_y: 0.0, fist_start_us: 0, fist_end_us: 0,
            fist_armed: true, counters: GestureCounters::default(),
        }
    }
    pub fn set_config(&mut self, c: GestureConfig) { self.cfg = c; }
    pub fn config(&self) -> GestureConfig { self.cfg }
    pub fn set_enabled(&mut self, on: bool, out: &mut MouseActions) {
        if !on { self.release_buttons(out); }
        self.enabled = on;
    }
    pub fn enabled(&self) -> bool { self.enabled }
    pub fn pose(&self) -> Option<Pose> { self.pose }
    pub fn smoothed_probs(&self) -> PoseProbs { self.ema }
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
    fn exit_pose(&mut self, from: Pose, inp: &EngineInput, out: &mut MouseActions) {
        if from == Pose::PinchIndex && self.left_down {
            out.push(MouseAction::simple(MouseActionType::LeftUp));
            self.left_down = false;
        }
        if from == Pose::PinchMiddle && self.right_down {
            out.push(MouseAction::simple(MouseActionType::RightUp));
            self.right_down = false;
        }
        if from == Pose::Fist { self.fist_end_us = inp.time_us; }
        if self.frozen || is_pinch(from) || from == Pose::Scroll || from == Pose::Fist {
            self.offset = self.cursor_out - inp.cursor;
        }
        self.frozen = false;
    }
    fn enter_pose(&mut self, to: Pose, inp: &EngineInput, out: &mut MouseActions) {
        if is_pinch(to) {
            let mut at = self.rewound_cursor(inp.time_us);
            if to == Pose::PinchIndex {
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
                out.push(MouseAction::simple(if to == Pose::PinchIndex { MouseActionType::LeftDown } else { MouseActionType::RightDown }));
                if to == Pose::PinchIndex { self.left_down = true; self.counters.left_clicks += 1; }
                else { self.right_down = true; self.counters.right_clicks += 1; }
            }
            self.cursor_out = at;
            self.frozen = true;
            self.freeze_pos = at;
            self.freeze_anchor = inp.cursor;
        } else if to == Pose::Scroll {
            self.frozen = true;
            self.freeze_pos = self.cursor_out;
            self.scroll_last = inp.cursor;
            self.scroll_acc_x = 0.0;
            self.scroll_acc_y = 0.0;
        } else if to == Pose::Fist {
            self.fist_start_us = inp.time_us;
        }
    }

    pub fn update(&mut self, inp: &EngineInput) -> EngineOutput {
        let mut res = EngineOutput::default();
        let out = &mut res.actions;

        if !inp.hand_present {
            self.release_buttons(out);
            if self.pose == Some(Pose::Fist) { self.fist_end_us = inp.time_us; }
            self.pose = None;
            self.ema_init = false;
            self.candidate_frames = 0;
            self.frozen = false;
            self.offset = Vec2::default();
            self.history.clear();
            return res;
        }

        if !self.ema_init { self.ema = inp.probs; self.ema_init = true; }
        else {
            for i in 0..NUM_POSES {
                self.ema[i] = self.cfg.ema_alpha * inp.probs[i] + (1.0 - self.cfg.ema_alpha) * self.ema[i];
            }
        }
        let best = match argmax(&self.ema) {
            0 => Pose::Move, 1 => Pose::PinchIndex, 2 => Pose::PinchMiddle, 3 => Pose::Scroll, _ => Pose::Fist,
        };

        if self.pose.is_none() {
            self.pose = Some(Pose::Move);
            self.need_move_first = is_pinch(best);
        }
        if self.need_move_first && best == Pose::Move && self.ema[0] >= self.cfg.enter_prob {
            self.need_move_first = false;
        }

        let allowed = !(self.need_move_first && is_pinch(best));
        let cur = self.pose.unwrap();
        if best != cur && allowed && self.ema[best as usize] >= self.cfg.enter_prob && self.ema[cur as usize] <= self.cfg.exit_prob {
            if self.candidate == Some(best) { self.candidate_frames += 1; } else { self.candidate_frames = 1; }
            self.candidate = Some(best);
        } else {
            self.candidate_frames = 0;
            self.candidate = None;
        }
        if self.candidate_frames >= self.cfg.enter_frames {
            self.exit_pose(cur, inp, out);
            self.pose = Some(best);
            self.candidate_frames = 0;
            self.enter_pose(best, inp, out);
        }

        match self.pose.unwrap() {
            Pose::Move => {
                self.offset = self.offset * self.cfg.offset_decay;
                if self.offset.len() < 0.5 { self.offset = Vec2::default(); }
                if self.enabled { self.emit_move(inp.cursor + self.offset, out); }
                else { self.cursor_out = inp.cursor + self.offset; }
            }
            Pose::PinchIndex | Pose::PinchMiddle => {
                if self.frozen && (inp.cursor - self.freeze_anchor).len() > self.cfg.drag_threshold_px {
                    self.frozen = false;
                    self.offset = self.freeze_pos - inp.cursor;
                    if self.pose == Some(Pose::PinchIndex) && self.left_down { self.counters.drags += 1; }
                }
                if !self.frozen {
                    if self.enabled { self.emit_move(inp.cursor + self.offset, out); }
                    else { self.cursor_out = inp.cursor + self.offset; }
                }
            }
            Pose::Scroll => {
                let d = inp.cursor - self.scroll_last;
                self.scroll_last = inp.cursor;
                if d.len() >= self.cfg.scroll_deadzone_px {
                    self.scroll_acc_y += -d.y * self.cfg.scroll_gain;
                    self.scroll_acc_x += d.x * self.cfg.scroll_gain;
                }
                let wy = self.scroll_acc_y as i32;
                let wx = self.scroll_acc_x as i32;
                self.scroll_acc_y -= wy as f32;
                self.scroll_acc_x -= wx as f32;
                if self.enabled && wy != 0 { out.push(MouseAction { kind: MouseActionType::Wheel, x: 0, y: 0, amount: wy }); }
                if self.enabled && wx != 0 { out.push(MouseAction { kind: MouseActionType::HWheel, x: 0, y: 0, amount: wx }); }
                if self.enabled { self.counters.scroll_units += (wy.abs() + wx.abs()) as i64; }
            }
            Pose::Fist => {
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
        }
        if self.pose != Some(Pose::Fist) && !self.fist_armed && inp.time_us - self.fist_end_us >= self.cfg.fist_rearm_us {
            self.fist_armed = true;
        }

        self.history.push_back((inp.time_us, self.cursor_out));
        while let Some(&(t, _)) = self.history.front() {
            if t < inp.time_us - 1_000_000 { self.history.pop_front(); } else { break; }
        }
        res
    }
}
