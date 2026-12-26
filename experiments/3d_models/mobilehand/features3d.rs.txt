//! Gesture features from MobileHand's 21 3D joints (millimetres, right hand).
//!
//! 63 numbers = 21 joints x (x, y, z) in the palm frame, divided by the palm
//! length (wrist -> middle knuckle). The palm frame removes the hand position
//! and rotation, so the same gesture with the hand turned gives almost the
//! same numbers:
//!   y = wrist -> middle knuckle
//!   x = across the knuckles (towards the index finger)
//!   z = x cross y (out of the palm)
//! Used by `mausely-train` (learning) and `mausely-lab` (use the learned
//! model). Same layout as the 3D rule in gesture3d.rs.

pub const NUM_FEATURES: usize = 63;

type P3 = [f32; 3];

fn sub(a: P3, b: P3) -> P3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn dot(a: P3, b: P3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: P3, b: P3) -> P3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
fn norm(a: P3) -> f32 {
    dot(a, a).sqrt()
}
fn unit(a: P3) -> P3 {
    let n = norm(a).max(1e-9);
    [a[0] / n, a[1] / n, a[2] / n]
}

/// 63 features, or None when the palm is too short (bad hand).
pub fn features(joints: &[[f32; 3]; 21]) -> Option<[f32; NUM_FEATURES]> {
    let palm = norm(sub(joints[9], joints[0]));
    if !palm.is_finite() || palm < 1.0 {
        return None;
    }
    let y = unit(sub(joints[9], joints[0]));
    let across = sub(joints[5], joints[17]);
    let x = unit(sub(across, [y[0] * dot(across, y), y[1] * dot(across, y), y[2] * dot(across, y)]));
    let z = cross(x, y);
    let o = joints[0];
    let mut f = [0.0f32; NUM_FEATURES];
    for i in 0..21 {
        let d = sub(joints[i], o);
        f[i * 3] = dot(d, x) / palm;
        f[i * 3 + 1] = dot(d, y) / palm;
        f[i * 3 + 2] = dot(d, z) / palm;
    }
    for v in f.iter() {
        if !v.is_finite() {
            return None;
        }
    }
    Some(f)
}
