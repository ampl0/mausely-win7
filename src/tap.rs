//! Tap click: press the left button by dipping the index finger, like tapping
//! a mouse button. No pinch needed.
//!
//! The idea comes from open GitHub projects that fight "pinch fatigue":
//! - alexandriax/pawvis: "dip your index finger, like tapping a mouse button"
//!   and a quick release is always a clean click.
//! - L-ubu/Skeleton_Engine: "index finger tap down = left click".
//!
//! A quick dip and release is a click. Hold the dip and the button goes down
//! (drag), release the finger and it goes up. The caller must only allow a tap
//! while the pointer is in Move mode, and must tell us when another gesture
//! (for example a pinch) already clicked on this frame.

use crate::geometry::Vec2;
use crate::mouse::{MouseAction, MouseActionType};

#[derive(Clone, Copy, Debug)]
pub struct TapConfig {
    /// Index tip / palm length below this = dipped.
    pub down_ratio: f32,
    /// Index tip / palm length above this = extended again.
    pub up_ratio: f32,
    /// Hold the dip longer than this = drag (left button stays down).
    pub hold_us: i64,
    /// A dip shorter than this (release to release) is a click.
    pub tap_max_us: i64,
}

impl Default for TapConfig {
    fn default() -> Self {
        Self { down_ratio: 1.42, up_ratio: 1.58, hold_us: 300_000, tap_max_us: 350_000 }
    }
}

#[derive(Clone, Debug, Default)]
pub struct TapOutput {
    pub actions: Vec<MouseAction>,
    pub curled: bool,
    pub tapped: bool,
    /// While a dip waits for release, the pointer must stay on this spot, so
    /// the dip of the finger does not drag the cursor off the target.
    pub freeze: Option<Vec2>,
}

#[derive(Clone, Debug)]
pub struct TapClicker {
    cfg: TapConfig,
    curled: bool,
    down_us: i64,
    dragging: bool,
    dip_pos: Vec2,
}

impl Default for TapClicker {
    fn default() -> Self {
        Self::new()
    }
}

impl TapClicker {
    pub fn new() -> Self {
        Self { cfg: TapConfig::default(), curled: false, down_us: 0, dragging: false, dip_pos: Vec2::default() }
    }
    /// Spot where the pointer waits during a dip.
    pub fn dip_pos(&self) -> Vec2 { self.dip_pos }
    pub fn set_config(&mut self, c: TapConfig) {
        self.cfg = c;
    }
    /// True while the index finger is dipped (used to keep tracking the tap
    /// even when the gesture model changes its mind mid-tap).
    pub fn curled(&self) -> bool {
        self.curled
    }
    /// True while our own drag holds the left button down.
    pub fn dragging(&self) -> bool {
        self.dragging
    }
    /// Safety release when control stops, the camera pauses or test mode changes.
    pub fn cancel(&mut self, out: &mut Vec<MouseAction>) {
        if self.dragging {
            out.push(MouseAction::simple(MouseActionType::LeftUp));
        }
        self.curled = false;
        self.dragging = false;
        self.down_us = 0;
    }
    fn reset(&mut self, out: &mut TapOutput) {
        if self.dragging {
            out.actions.push(MouseAction::simple(MouseActionType::LeftUp));
        }
        self.curled = false;
        self.dragging = false;
        self.down_us = 0;
    }
    /// One frame. `ratio` is `geometric::index_ratio(&world)`, `allow` is true
    /// when a tap may start now, `clicking_elsewhere` is true when the gesture
    /// engine sent a click on the last frame (then the tap is cancelled),
    /// `cursor` is the pointer position in screen pixels.
    pub fn update(
        &mut self,
        now_us: i64,
        ratio: Option<f32>,
        allow: bool,
        clicking_elsewhere: bool,
        cursor: Vec2,
    ) -> TapOutput {
        let mut out = TapOutput::default();
        if clicking_elsewhere || !allow {
            self.reset(&mut out);
            out.curled = self.curled;
            return out;
        }
        let Some(r) = ratio else {
            self.reset(&mut out);
            return out;
        };
        let was = self.curled;
        let curled = if was { r <= self.cfg.up_ratio } else { r < self.cfg.down_ratio };
        if curled && !was {
            // Dip starts: remember the pointer spot, so the click lands there.
            self.curled = true;
            self.down_us = now_us;
            self.dragging = false;
            self.dip_pos = cursor;
        } else if !curled && was {
            // Finger is extended again: release.
            self.curled = false;
            let held = now_us - self.down_us;
            if self.dragging {
                out.actions.push(MouseAction::simple(MouseActionType::LeftUp));
                self.dragging = false;
            } else if held <= self.cfg.tap_max_us {
                // Quick tap: one clean click at the current cursor position.
                out.actions.push(MouseAction::simple(MouseActionType::LeftDown));
                out.actions.push(MouseAction::simple(MouseActionType::LeftUp));
                out.tapped = true;
            }
        } else if curled && !self.dragging && now_us - self.down_us >= self.cfg.hold_us {
            // Held dip: start a drag.
            self.dragging = true;
            out.actions.push(MouseAction::simple(MouseActionType::LeftDown));
        }
        out.curled = self.curled;
        out.freeze = if self.curled && !self.dragging { Some(self.dip_pos) } else { None };
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mouse::MouseActionType;

    fn kinds(o: &TapOutput) -> Vec<MouseActionType> {
        o.actions.iter().map(|a| a.kind).collect()
    }

    fn at(x: f32, y: f32) -> Vec2 {
        Vec2::new(x, y)
    }

    #[test]
    fn quick_dip_is_a_click() {
        let mut t = TapClicker::new();
        assert!(t.update(0, Some(1.8), true, false, at(10.0, 20.0)).actions.is_empty());
        let dip = t.update(33_000, Some(1.20), true, false, at(10.0, 20.0)); // dip
        assert!(t.curled());
        // The pointer waits on the spot while the dip is held.
        assert!(dip.freeze.is_some());
        let o = t.update(120_000, Some(1.80), true, false, at(50.0, 60.0)); // release
        assert_eq!(kinds(&o), vec![MouseActionType::LeftDown, MouseActionType::LeftUp]);
        assert!(o.tapped);
        assert!(!t.curled());
        assert!(o.freeze.is_none());
    }

    #[test]
    fn held_dip_is_a_drag_and_frees_the_pointer() {
        let mut t = TapClicker::new();
        let _ = t.update(0, Some(1.8), true, false, at(10.0, 20.0));
        let _ = t.update(33_000, Some(1.20), true, false, at(10.0, 20.0));
        let still = t.update(200_000, Some(1.20), true, false, at(10.0, 20.0));
        assert!(still.actions.is_empty());
        assert!(still.freeze.is_some());
        let hold = t.update(400_000, Some(1.20), true, false, at(10.0, 20.0));
        assert_eq!(kinds(&hold), vec![MouseActionType::LeftDown]);
        assert!(t.dragging());
        // A drag follows the hand again.
        assert!(hold.freeze.is_none());
        let rel = t.update(500_000, Some(1.80), true, false, at(10.0, 20.0));
        assert_eq!(kinds(&rel), vec![MouseActionType::LeftUp]);
        assert!(!rel.tapped);
    }

    #[test]
    fn other_click_or_disabled_cancels_the_tap() {
        let mut t = TapClicker::new();
        let _ = t.update(0, Some(1.8), true, false, at(10.0, 20.0));
        let _ = t.update(33_000, Some(1.20), true, false, at(10.0, 20.0));
        // The pinch gesture already clicked on this frame.
        let o = t.update(66_000, Some(1.20), true, true, at(10.0, 20.0));
        assert!(o.actions.is_empty());
        assert!(!t.curled());
        // Leaving Move mode cancels a held drag safely.
        let _ = t.update(100_000, Some(1.20), true, false, at(10.0, 20.0));
        let hold = t.update(500_000, Some(1.20), true, false, at(10.0, 20.0));
        assert_eq!(kinds(&hold), vec![MouseActionType::LeftDown]);
        let o = t.update(530_000, Some(1.20), false, false, at(10.0, 20.0));
        assert_eq!(kinds(&o), vec![MouseActionType::LeftUp]);
        assert!(!t.dragging());
    }

    #[test]
    fn slow_release_without_drag_is_not_a_click() {
        let mut t = TapClicker::new();
        let _ = t.update(0, Some(1.8), true, false, at(10.0, 20.0));
        let _ = t.update(33_000, Some(1.20), true, false, at(10.0, 20.0));
        let _ = t.update(280_000, Some(1.20), true, false, at(10.0, 20.0));
        let o = t.update(420_000, Some(1.20), true, false, at(10.0, 20.0));
        // At 267 ms it is still below hold_us (300 ms); at 420 ms it becomes a drag.
        assert_eq!(kinds(&o), vec![MouseActionType::LeftDown]);
        let rel = t.update(450_000, Some(1.80), true, false, at(10.0, 20.0));
        assert_eq!(kinds(&rel), vec![MouseActionType::LeftUp]);
    }
}
