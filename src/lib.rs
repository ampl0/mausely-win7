//! mausely-win7 core: a lightweight Rust port of the pure logic from
//! https://github.com/mahdidigitalx-oss/mausely.
//!
//! Everything here is OS-independent and unit tested on any platform.
//! Windows-only input injection lives in `win7` (compiled with `cfg(windows)`).

pub mod classifier;
pub mod custom;
pub mod features;
pub mod geometric;
pub mod geometry;
pub mod gesture;
pub mod gesture_net;
pub mod mouse;
pub mod settings;
pub mod smoother;
pub mod tap;
pub mod vision;
extern crate self as mausely_core;

#[cfg(test)]
#[path = "lab/features3d.rs"]
pub mod features3d;
#[cfg(test)]
#[path = "lab/labcore.rs"]
pub mod lab_labcore;
#[cfg(test)]
#[path = "lab/learner.rs"]
pub mod lab_learner;
#[cfg(windows)]
pub mod camera;
#[cfg(windows)]
pub mod win7;

/// Monotonic clock in microseconds (shared by camera timestamps and gesture logic).
pub fn now_us() -> i64 {
    use std::sync::OnceLock;
    use std::time::Instant;
    static BASE: OnceLock<Instant> = OnceLock::new();
    BASE.get_or_init(Instant::now).elapsed().as_micros() as i64
}

/// A tiny MLP classifier (81 -> hidden -> 5 classes) with linear layers and ReLU.
/// Weights can be loaded from a flat binary exported from the upstream ONNX model.
pub mod mlp {
    use crate::features::{FeatureVector, NUM_FEATURES};
    use crate::gesture::{ModelProbs, MODEL_POSES};

    #[derive(Clone, Debug, Default)]
    pub struct Mlp {
        pub in_dim: usize,
        pub hidden: usize,
        pub out_dim: usize,
        pub w1: Vec<f32>, // hidden x in
        pub b1: Vec<f32>,
        pub w2: Vec<f32>, // out x hidden
        pub b2: Vec<f32>,
    }

    impl Mlp {
        pub fn load(path: &std::path::Path) -> std::io::Result<Self> {
            let bytes = std::fs::read(path)?;
            if bytes.len() < 16 { return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "short model")); }
            let f = |o: usize| f32::from_le_bytes([bytes[o], bytes[o+1], bytes[o+2], bytes[o+3]]);
            let in_dim = f(0) as usize;
            let hidden = f(4) as usize;
            let out_dim = f(8) as usize;
            let _version = f(12) as u32;
            let mut off = 16;
            let take = |n: usize, off: &mut usize| -> Vec<f32> {
                let mut v = Vec::with_capacity(n);
                for _ in 0..n { v.push(f(*off)); *off += 4; }
                v
            };
            let w1 = take(hidden * in_dim, &mut off);
            let b1 = take(hidden, &mut off);
            let w2 = take(out_dim * hidden, &mut off);
            let b2 = take(out_dim, &mut off);
            Ok(Self { in_dim, hidden, out_dim, w1, b1, w2, b2 })
        }

        pub fn classify(&self, features: &FeatureVector) -> ModelProbs {
            let mut probs = [0.0f32; MODEL_POSES];
            let mut h = vec![0.0f32; self.hidden];
            for j in 0..self.hidden {
                let mut s = self.b1[j];
                for i in 0..NUM_FEATURES.min(self.in_dim) {
                    s += self.w1[j * self.in_dim + i] * features[i];
                }
                h[j] = s.max(0.0);
            }
            for k in 0..self.out_dim.min(MODEL_POSES) {
                let mut s = self.b2[k];
                for j in 0..self.hidden {
                    s += self.w2[k * self.hidden + j] * h[j];
                }
                probs[k] = s;
            }
            let max = probs.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0;
            for p in probs.iter_mut() { *p = (*p - max).exp(); sum += *p; }
            if sum > 0.0 { for p in probs.iter_mut() { *p /= sum; } }
            probs
        }
    }
}

/// Scripted self-test used by `mausely --selftest` on any OS.
pub fn selftest() -> Result<(), String> {
    use crate::geometry::{Landmarks, Vec2, Vec3};
    use crate::gesture::{EngineInput, GestureEngine, Pose};
    use crate::mouse::{ActiveRegion, CursorMapper, MouseActionType, ScreenRect};
    use crate::smoother::OneEuroFilter;

    // 1. Features: 81 finite values, invariant to translation.
    let mut lm: Landmarks = [Vec3::default(); 21];
    for (i, p) in lm.iter_mut().enumerate() {
        *p = Vec3::new(i as f32 * 0.05, (i as f32 * 0.1).sin() * 0.2, (i as f32 * 0.1).cos() * 0.1);
    }
    let f1 = features::compute_features(&lm);
    for p in lm.iter_mut() { *p = Vec3::new(p.x + 3.0, p.y - 2.0, p.z + 0.5); }
    let f2 = features::compute_features(&lm);
    let diff = f1.iter().zip(f2.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    if !(diff < 1e-4) { return Err(format!("features not translation invariant: {diff}")); }

    // 2. Cursor mapper: left region edge -> screen left, right edge -> screen right.
    let m = CursorMapper::new(ActiveRegion::default(), true, ScreenRect::default());
    let l = m.to_screen(Vec2::new(0.80, 0.45));
    let r = m.to_screen(Vec2::new(0.20, 0.45));
    if (l.x - 0.0).abs() > 1.0 || (r.x - 1919.0).abs() > 1.0 { return Err("cursor map wrong".into()); }

    // 3. One Euro filter moves toward the target and stays finite.
    let mut f = OneEuroFilter::new(1.0, 80.0, 1.0);
    let _ = f.filter(Vec2::new(0.0, 0.0), 1.0 / 30.0);
    let out = f.filter(Vec2::new(100.0, 0.0), 1.0 / 30.0);
    if !out.x.is_finite() || out.x <= 0.0 || out.x > 100.0 { return Err("one euro wrong".into()); }

    // 4. Gesture engine: pinch emits LeftDown, release emits LeftUp, click rewinds.
    let p5 = |a: [f32; 5]| -> crate::gesture::PoseProbs {
        let mut p = [0.0f32; crate::gesture::NUM_POSES];
        p[..5].copy_from_slice(&a);
        p
    };
    let mut e = GestureEngine::new();
    e.set_config(crate::gesture::GestureConfig { dwell_click: false, ..Default::default() });
    let mut dummy = Vec::new();
    e.set_enabled(true, &mut dummy);
    let move_in = |t: i64, x: f32| EngineInput { time_us: t, hand_present: true, probs: p5([0.95, 0.02, 0.01, 0.01, 0.01]), cursor: Vec2::new(x, 100.0) };
    e.update(&move_in(0, 100.0));
    e.update(&move_in(33_000, 200.0));
    let pinch_in = EngineInput { time_us: 66_000, hand_present: true, probs: p5([0.02, 0.95, 0.01, 0.01, 0.01]), cursor: Vec2::new(400.0, 100.0) };
    e.update(&pinch_in);
    let o = e.update(&EngineInput { time_us: 70_000, ..pinch_in });
    if e.pose() != Some(Pose::PinchIndex) { return Err("pinch not entered".into()); }
    if !o.actions.iter().any(|a| a.kind == MouseActionType::LeftDown) { return Err("no LeftDown".into()); }
    let rel = EngineInput { time_us: 99_000, hand_present: true, probs: p5([0.95, 0.02, 0.01, 0.01, 0.01]), cursor: Vec2::new(400.0, 100.0) };
    let mut released = e.update(&rel).actions;
    released.extend(e.update(&EngineInput { time_us: 105_000, ..rel }).actions);
    if !released.iter().any(|a| a.kind == MouseActionType::LeftUp) { return Err("no LeftUp".into()); }

    Ok(())
}
