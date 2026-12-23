//! Basic 2D/3D vector types, ported from upstream core/geometry.h.

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Vec2 {
    pub x: f32,
    pub y: f32,
}

impl Vec2 {
    pub fn new(x: f32, y: f32) -> Self { Self { x, y } }
    pub fn len(self) -> f32 { (self.x * self.x + self.y * self.y).sqrt() }
}

impl core::ops::Add for Vec2 {
    type Output = Vec2;
    fn add(self, b: Vec2) -> Vec2 { Vec2::new(self.x + b.x, self.y + b.y) }
}
impl core::ops::Sub for Vec2 {
    type Output = Vec2;
    fn sub(self, b: Vec2) -> Vec2 { Vec2::new(self.x - b.x, self.y - b.y) }
}
impl core::ops::Mul<f32> for Vec2 {
    type Output = Vec2;
    fn mul(self, s: f32) -> Vec2 { Vec2::new(self.x * s, self.y * s) }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Vec3 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

impl Vec3 {
    pub fn new(x: f32, y: f32, z: f32) -> Self { Self { x, y, z } }
    pub fn len(self) -> f32 { (self.x * self.x + self.y * self.y + self.z * self.z).sqrt() }
}

impl core::ops::Sub for Vec3 {
    type Output = Vec3;
    fn sub(self, b: Vec3) -> Vec3 { Vec3::new(self.x - b.x, self.y - b.y, self.z - b.z) }
}

pub const NUM_LANDMARKS: usize = 21;
pub type Landmarks = [Vec3; NUM_LANDMARKS];

/// Wraps an angle into [-pi, pi).
pub fn normalize_radians(a: f32) -> f32 {
    a - 2.0 * std::f32::consts::PI * ((a + std::f32::consts::PI) / (2.0 * std::f32::consts::PI)).floor()
}

/// A square region of the image rotated by `angle` (screen-clockwise).
#[derive(Clone, Copy, Debug, Default)]
pub struct RotatedRect {
    pub cx: f32,
    pub cy: f32,
    pub size: f32,
    pub angle: f32,
}
