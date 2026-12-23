//! Invariant hand features (81 floats), ported from upstream ai/features.cpp.
//! Must stay identical to the Python training reference.

use crate::geometry::Landmarks;

pub const FEATURE_VERSION: u32 = 1;
pub const NUM_FEATURES: usize = 81;
pub type FeatureVector = [f32; NUM_FEATURES];

const TIPS: [usize; 5] = [4, 8, 12, 16, 20];
const CHAINS: [[usize; 5]; 5] = [
    [0, 1, 2, 3, 4],
    [0, 5, 6, 7, 8],
    [0, 9, 10, 11, 12],
    [0, 13, 14, 15, 16],
    [0, 17, 18, 19, 20],
];
const DIRECTIONS: [[usize; 2]; 5] = [[1, 4], [5, 8], [9, 12], [13, 16], [17, 20]];
const PALM_POINTS: [usize; 5] = [0, 5, 9, 13, 17];

#[derive(Clone, Copy)]
struct D3 { x: f64, y: f64, z: f64 }
impl D3 {
    fn sub(self, b: D3) -> D3 { D3 { x: self.x - b.x, y: self.y - b.y, z: self.z - b.z } }
    fn dot(self, b: D3) -> f64 { self.x * b.x + self.y * b.y + self.z * b.z }
    fn norm(self) -> f64 { self.dot(self).sqrt() }
}
fn angle(a: D3, b: D3) -> f64 {
    let c = a.dot(b) / (a.norm() * b.norm()).max(1e-12);
    c.clamp(-1.0, 1.0).acos()
}

pub fn compute_features(world: &Landmarks) -> FeatureVector {
    let mut p = [D3 { x: 0.0, y: 0.0, z: 0.0 }; 21];
    for i in 0..21 {
        p[i] = D3 { x: world[i].x as f64, y: world[i].y as f64, z: world[i].z as f64 };
    }
    let wrist = p[0];
    let palm = p[9].sub(wrist).norm().max(1e-9);
    let mut f = [0.0f32; NUM_FEATURES];
    let mut k = 0usize;

    for chain in &CHAINS {
        for j in 1..4 {
            let a = p[chain[j]].sub(p[chain[j - 1]]);
            let b = p[chain[j + 1]].sub(p[chain[j]]);
            f[k] = angle(a, b) as f32;
            k += 1;
        }
    }
    for i in 0..5 {
        for j in (i + 1)..5 {
            f[k] = (p[TIPS[i]].sub(p[TIPS[j]]).norm() / palm) as f32;
            k += 1;
        }
    }
    for &t in &TIPS {
        f[k] = (p[t].sub(wrist).norm() / palm) as f32;
        k += 1;
    }
    let mut centre = D3 { x: 0.0, y: 0.0, z: 0.0 };
    for &i in &PALM_POINTS {
        centre = D3 { x: centre.x + p[i].x / 5.0, y: centre.y + p[i].y / 5.0, z: centre.z + p[i].z / 5.0 };
    }
    for &t in &TIPS {
        f[k] = (p[t].sub(centre).norm() / palm) as f32;
        k += 1;
    }
    for i in 0..4 {
        let a = p[DIRECTIONS[i][1]].sub(p[DIRECTIONS[i][0]]);
        let b = p[DIRECTIONS[i + 1][1]].sub(p[DIRECTIONS[i + 1][0]]);
        f[k] = angle(a, b) as f32;
        k += 1;
    }

    // Anatomical frame, independent of left/right hand.
    let mut y = p[9].sub(wrist);
    y = D3 { x: y.x / palm, y: y.y / palm, z: y.z / palm };
    let across = p[5].sub(p[17]);
    let ay = across.dot(y);
    let mut x = D3 { x: across.x - ay * y.x, y: across.y - ay * y.y, z: across.z - ay * y.z };
    let nx = x.norm().max(1e-12);
    x = D3 { x: x.x / nx, y: x.y / nx, z: x.z / nx };
    for i in 0..21 {
        let rel = p[i].sub(wrist);
        f[k] = (rel.dot(x) / palm) as f32;
        k += 1;
        f[k] = (rel.dot(y) / palm) as f32;
        k += 1;
    }
    debug_assert_eq!(k, NUM_FEATURES);
    f
}
