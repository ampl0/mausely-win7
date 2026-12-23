//! Mouse action types and cursor mapping, ported from upstream control/*.

use crate::geometry::Vec2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MouseActionType { Move, LeftDown, LeftUp, RightDown, RightUp, Wheel, HWheel }

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MouseAction {
    pub kind: MouseActionType,
    pub x: i32,
    pub y: i32,
    pub amount: i32,
}

impl MouseAction {
    pub fn simple(kind: MouseActionType) -> Self { Self { kind, x: 0, y: 0, amount: 0 } }
}

pub type MouseActions = Vec<MouseAction>;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ActiveRegion {
    pub x0: f32, pub y0: f32, pub x1: f32, pub y1: f32,
}
impl Default for ActiveRegion {
    fn default() -> Self { Self { x0: 0.20, y0: 0.15, x1: 0.80, y1: 0.75 } }
}

#[derive(Clone, Copy, Debug)]
pub struct ScreenRect {
    pub left: i32, pub top: i32, pub width: i32, pub height: i32,
}
impl Default for ScreenRect {
    fn default() -> Self { Self { left: 0, top: 0, width: 1920, height: 1080 } }
}

#[derive(Clone, Copy, Debug)]
pub struct CursorMapper {
    region: ActiveRegion,
    mirror: bool,
    screen: ScreenRect,
}

impl CursorMapper {
    pub fn new(region: ActiveRegion, mirror: bool, screen: ScreenRect) -> Self {
        let mut region = region;
        region.x1 = region.x1.max(region.x0 + 0.05);
        region.y1 = region.y1.max(region.y0 + 0.05);
        Self { region, mirror, screen }
    }
    pub fn to_screen(&self, frame_norm: Vec2) -> Vec2 {
        let x = if self.mirror { 1.0 - frame_norm.x } else { frame_norm.x };
        let u = ((x - self.region.x0) / (self.region.x1 - self.region.x0)).clamp(0.0, 1.0);
        let v = ((frame_norm.y - self.region.y0) / (self.region.y1 - self.region.y0)).clamp(0.0, 1.0);
        Vec2::new(
            self.screen.left as f32 + u * (self.screen.width - 1) as f32,
            self.screen.top as f32 + v * (self.screen.height - 1) as f32,
        )
    }
    pub fn screen(&self) -> ScreenRect { self.screen }
}
