//! Gesture names from MobileHand's 3D joints (millimetres, right hand).
//!
//! The main app's gesture MLP and MediaPipe geometric rules were tuned for
//! MediaPipe world landmarks. On MobileHand joints they give wrong names
//! (fist -> THREE, pointing -> SCROLL, victory -> OPEN HAND), so this lab
//! uses one small 3D rule of its own:
//!
//! 1. Build the palm frame: y = wrist -> middle knuckle, x = across the
//!    knuckles (index side), z = x cross y (out of the palm).
//! 2. A finger is extended when the PIP and DIP joints bend less than about
//!    50 degrees out of the palm plane (toward the palm).
//! 3. A pinch is a fingertip close to the thumb tip (in palm lengths).
//! 4. Everything else is the finger count and the thumb position.
//!
//! Thresholds were picked from the 3 test photos and the MobileHand hand
//! model; they are NOT trained on a gesture dataset yet. A pinch with the
//! thumb tucked under the palm (as in victory.jpg) is not a pinch.

use mausely_core::gesture::{NUM_POSES, Pose};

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
fn dist(a: P3, b: P3) -> f32 {
    norm(sub(a, b))
}

/// Classify MobileHand 3D joints (mm) into the 11 gesture classes of the lab.
/// Returns probabilities (0.9 for the winner, 0 for the rest) and its index.
pub fn classify(joints: &[P3; 21]) -> ([f32; NUM_POSES], Option<usize>) {
    let mut out = [0.0f32; NUM_POSES];
    let palm = dist(joints[9], joints[0]);
    if !palm.is_finite() || palm < 1.0 {
        return (out, None);
    }
    let y = unit(sub(joints[9], joints[0]));
    let across = sub(joints[5], joints[17]);
    let x = unit(sub(across, [y[0] * dot(across, y), y[1] * dot(across, y), y[2] * dot(across, y)]));
    let z = cross(x, y);

    // Bend of a phalanx (from joint a to joint b), relative to the palm:
    // 0 = flat along the palm, 90 = folded into the palm, negative = bent back.
    let bend = |a: usize, b: usize| -> f32 {
        let d = unit(sub(joints[b], joints[a]));
        dot(d, z).atan2(dot(d, y)).to_degrees()
    };
    let extended = |pip: usize, dip: usize, tip: usize| -> bool {
        bend(pip, dip) < 48.0 && bend(dip, tip) < 52.0
    };
    let index = extended(6, 7, 8);
    let middle = extended(10, 11, 12);
    let ring = extended(14, 15, 16);
    let pinky = extended(18, 19, 20);
    let tip_palm = |a: usize, b: usize| dist(joints[a], joints[b]) / palm;
    let pinch_index = tip_palm(4, 8);
    let pinch_middle = tip_palm(4, 12);
    let thumb_out = tip_palm(4, 5) > 0.80;
    let count = index as u8 + middle as u8 + ring as u8 + pinky as u8;

    let pick = if pinch_index < 0.28 && pinch_middle > 0.35 {
        Pose::PinchIndex
    } else if pinch_middle < 0.28 && pinch_index > 0.35 {
        Pose::PinchMiddle
    } else if count == 0 {
        Pose::Fist
    } else if index && middle && !ring && !pinky {
        Pose::Scroll
    } else if count >= 3 && thumb_out {
        Pose::Move
    } else if count == 3 {
        Pose::Three
    } else if count == 4 {
        Pose::Four
    } else if index && pinky && !middle && !ring {
        Pose::Rock
    } else if thumb_out && pinky && !index && !middle && !ring {
        Pose::CallMe
    } else {
        Pose::Move
    };
    let i = pick as usize;
    out[i] = 0.9;
    (out, Some(i))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn palm_frame_is_right_handed() {
        let mut j = [[0.0f32; 3]; 21];
        j[9] = [0.0, 100.0, 0.0];
        j[5] = [30.0, 90.0, 0.0];
        j[17] = [-30.0, 80.0, 0.0];
        let y = unit(sub(j[9], j[0]));
        let across = sub(j[5], j[17]);
        let x = unit(sub(across, [y[0] * dot(across, y), y[1] * dot(across, y), y[2] * dot(across, y)]));
        let z = cross(x, y);
        assert!(x[0] > 0.9, "x points to the index side");
        assert!(z[2] > 0.9, "z points out of the palm");
    }

    /// Straight fingers flat in the palm plane and curled fingers folded
    /// into the palm give the expected names.
    fn hand(ext: [bool; 4], thumb_tip: P3) -> [P3; 21] {
        let mut j = [[0.0f32; 3]; 21];
        j[0] = [0.0, 0.0, 0.0];
        j[9] = [0.0, 1.0, 0.0];
        j[5] = [0.30, 0.95, 0.0];
        j[17] = [-0.30, 0.80, 0.0];
        let bases = [5usize, 9, 13, 17];
        for (k, &b) in bases.iter().enumerate() {
            let mcp = j[b];
            let e = ext[k];
            let (dx, dy, dz) = if e { (0.0, 0.3, 0.0) } else { (0.0, 0.0, 0.3) };
            for t in 1..=3 {
                j[b + t] = [mcp[0] + dx * t as f32, mcp[1] + dy * t as f32, mcp[2] + dz * t as f32];
            }
        }
        j[1] = [0.3, 0.25, 0.0];
        j[2] = [0.4, 0.45, 0.0];
        j[3] = [0.45, 0.60, 0.0];
        j[4] = thumb_tip;
        j
    }

    #[test]
    fn names_from_3d_joints() {
        // Open hand: four fingers out, thumb out.
        let open = hand([true; 4], [1.0, 1.6, 0.2]);
        assert_eq!(classify(&open).1, Some(Pose::Move as usize));
        // Fist: four fingers curled, thumb folded across the palm.
        let fist = hand([false; 4], [0.15, 0.85, 0.30]);
        assert_eq!(classify(&fist).1, Some(Pose::Fist as usize));
        // Three fingers out, thumb tucked.
        let three = hand([true, true, true, false], [0.15, 0.85, 0.30]);
        assert_eq!(classify(&three).1, Some(Pose::Three as usize));
        // Index pinch: index tip at the thumb tip, other fingers far.
        let mut pinch = hand([true, true, true, true], [0.33, 1.55, 0.05]);
        pinch[8] = [0.34, 1.56, 0.05];
        assert_eq!(classify(&pinch).1, Some(Pose::PinchIndex as usize));
    }
}
