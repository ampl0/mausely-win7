//! Shared picture helpers for mausely-lab and mausely-train (pure Rust).
//!
//! Both programs must cut the same 224x224 square and use the same 21 points,
//! because mausely-train learns the gesture model from the same features that
//! mausely-lab computes.
//!
//! Version 1.2 (round 6): the 21 hand points come from the MediaPipe hand
//! landmark model (the same model as the main mausely app, it is accurate).
//! The crop for MobileHand is the tight box around those 21 points plus a
//! margin, like the crop that MobileHand was trained with (`crop_hand` in
//! experiments/3d_models/mobilehand/run_mobilehand.py). Left hands are cut
//! from the mirrored picture, because MobileHand knows right hands only.

use mausely_core::vision::{Frame, HandLandmarks};

pub const SIZE: usize = 224;

/// Tight square around the 21 2D points of the hand:
///   box of all 21 points, margin = 0.25 x the longer side of the box.
/// This is the crop used for MobileHand training (crop_hand).
pub fn crop_from_points(kp: &[[f32; 2]; 21], margin: f32) -> (f32, f32, f32) {
    let mut mn = [f32::MAX; 2];
    let mut mx = [f32::MIN; 2];
    for p in kp {
        mn[0] = mn[0].min(p[0]);
        mn[1] = mn[1].min(p[1]);
        mx[0] = mx[0].max(p[0]);
        mx[1] = mx[1].max(p[1]);
    }
    let w = (mx[0] - mn[0]).max(0.0);
    let h = (mx[1] - mn[1]).max(0.0);
    let m = margin * w.max(h);
    let side = (w.max(h) + 2.0 * m).max(16.0);
    let cx = (mn[0] + mx[0]) * 0.5;
    let cy = (mn[1] + mx[1]) * 0.5;
    (cx - side * 0.5, cy - side * 0.5, side)
}

/// The 21 2D points of the landmark model, in picture pixels.
pub fn points_2d(lm: &HandLandmarks) -> [[f32; 2]; 21] {
    let mut kp = [[0.0f32; 2]; 21];
    for i in 0..21 {
        kp[i] = [lm.image[i].x, lm.image[i].y];
    }
    kp
}

/// Mirror points for a left hand: x -> width - 1 - x.
pub fn mirror_points(kp: &[[f32; 2]; 21], fw: f32) -> [[f32; 2]; 21] {
    let mut out = *kp;
    for p in out.iter_mut() {
        p[0] = fw - 1.0 - p[0];
    }
    out
}

/// 224x224 RGB crop, channel first, /255. Out-of-picture pixels are 0 (black).
/// `flip` = true reads the mirrored picture (for left hands).
pub fn crop_chw_mode(frame: &Frame, x0: f32, y0: f32, side: f32, flip: bool) -> Vec<f32> {
    let fw = frame.width.max(1) as i32;
    let fh = frame.height.max(1) as i32;
    let mut chw = vec![0.0f32; 3 * SIZE * SIZE];
    let inv = side / SIZE as f32;
    for v in 0..SIZE {
        let sy = y0 + (v as f32 + 0.5) * inv - 0.5;
        let y_a = sy.floor() as i32;
        let fy = sy - y_a as f32;
        for u in 0..SIZE {
            let sx = x0 + (u as f32 + 0.5) * inv - 0.5;
            let x_a = sx.floor() as i32;
            let fx = sx - x_a as f32;
            let mut acc = [0.0f32; 3];
            for (dy, wy) in [(0, 1.0 - fy), (1, fy)] {
                for (dx, wx) in [(0, 1.0 - fx), (1, fx)] {
                    let mut px = x_a + dx;
                    let py = y_a + dy;
                    if px < 0 || py < 0 || px >= fw || py >= fh {
                        continue;
                    }
                    if flip {
                        px = fw - 1 - px;
                    }
                    let p = (py as usize * fw as usize + px as usize) * 4;
                    if p + 2 >= frame.bgra.len() {
                        continue;
                    }
                    let wgt = wx * wy;
                    acc[0] += wgt * frame.bgra[p + 2] as f32;
                    acc[1] += wgt * frame.bgra[p + 1] as f32;
                    acc[2] += wgt * frame.bgra[p] as f32;
                }
            }
            let o = v * SIZE + u;
            chw[o] = acc[0] / 255.0;
            chw[SIZE * SIZE + o] = acc[1] / 255.0;
            chw[2 * SIZE * SIZE + o] = acc[2] / 255.0;
        }
    }
    chw
}

pub fn crop_chw(frame: &Frame, x0: f32, y0: f32, side: f32) -> Vec<f32> {
    crop_chw_mode(frame, x0, y0, side, false)
}

/// A point on the 224x224 crop -> picture pixels.
pub fn to_image(crop: (f32, f32, f32), x: f32, y: f32, fw: f32, flip: bool) -> [f32; 2] {
    let px = crop.0 + x / SIZE as f32 * crop.2;
    let py = crop.1 + y / SIZE as f32 * crop.2;
    if flip {
        [fw - 1.0 - px, py]
    } else {
        [px, py]
    }
}

/// 4-parameter similarity transform (scale, rotation, shift), fit by least
/// squares: src points -> dst points.
/// Returns [a, b, tx, ty]:
///   x' = a*x - b*y + tx
///   y' = b*x + a*y + ty
/// Used to put the MobileHand mesh exactly on the 21 accurate points.
pub fn fit_similarity(src: &[[f32; 2]; 21], dst: &[[f32; 2]; 21]) -> [f32; 4] {
    let n = 21.0f32;
    let (mut sx, mut sy, mut dx, mut dy) = (0.0f32, 0.0, 0.0, 0.0);
    for i in 0..21 {
        sx += src[i][0];
        sy += src[i][1];
        dx += dst[i][0];
        dy += dst[i][1];
    }
    let (mx, my, qx, qy) = (sx / n, sy / n, dx / n, dy / n);
    let (mut na, mut nb, mut den) = (0.0f32, 0.0, 0.0);
    for i in 0..21 {
        let (u, v) = (src[i][0] - mx, src[i][1] - my);
        let (p, q) = (dst[i][0] - qx, dst[i][1] - qy);
        na += u * p + v * q;
        nb += u * q - v * p;
        den += u * u + v * v;
    }
    let den = den.max(1e-6);
    let a = (na / den).clamp(-8.0, 8.0);
    let b = (nb / den).clamp(-8.0, 8.0);
    [a, b, qx - (a * mx - b * my), qy - (b * mx + a * my)]
}

pub fn apply_sim(sim: [f32; 4], p: [f32; 2]) -> [f32; 2] {
    [
        sim[0] * p[0] - sim[1] * p[1] + sim[2],
        sim[1] * p[0] + sim[0] * p[1] + sim[3],
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn similarity_fits_a_rotated_scaled_shifted_copy() {
        let mut src = [[0.0f32; 2]; 21];
        for (i, p) in src.iter_mut().enumerate() {
            *p = [(i as f32 * 7.0) % 40.0, (i as f32 * 11.0) % 50.0];
        }
        // dst = src rotated by 30 deg, scaled 2.5, shifted (100, -20)
        let (s, c) = (2.5f32, 0.5f32);
        let mut dst = [[0.0f32; 2]; 21];
        for i in 0..21 {
            dst[i] = [
                s * (src[i][0] * c - src[i][1] * s) + 100.0,
                s * (src[i][0] * s + src[i][1] * c) - 20.0,
            ];
        }
        let t = fit_similarity(&src, &dst);
        for i in 0..21 {
            let q = apply_sim(t, src[i]);
            assert!((q[0] - dst[i][0]).abs() < 1e-2 && (q[1] - dst[i][1]).abs() < 1e-2);
        }
    }

    #[test]
    fn crop_box_has_the_hand_inside() {
        let mut kp = [[0.0f32; 2]; 21];
        for (i, p) in kp.iter_mut().enumerate() {
            *p = [100.0 + (i as f32 % 5.0) * 10.0, 200.0 + (i as f32 / 5.0) * 20.0];
        }
        let (x0, y0, side) = crop_from_points(&kp, 0.25);
        for p in &kp {
            assert!(p[0] > x0 && p[0] < x0 + side && p[1] > y0 && p[1] < y0 + side);
        }
        // 21 points span 40 x 80 -> margin 20 -> side 120
        assert!((side - 120.0).abs() < 1e-3);
    }
}
