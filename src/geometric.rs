//! Extra gestures from hand geometry: no AI model and no extra cost.
//!
//! The 5 classes of the upstream MLP (open hand, pinch index, pinch middle,
//! V sign, fist) are extended with 6 classic hand signs that a few distance
//! checks on the 21 landmarks can tell apart. They are invariant to hand
//! size, position and rotation because every length is divided by the palm
//! length and the world landmarks are already in hand-relative 3D.
//!
//! Gesture ideas checked from open projects on GitHub:
//! - Gymnott1/airmouse (thumbs up, peace, trigger)
//! - L-ubu/Skeleton_Engine (thumbs up, rock, three fingers)
//! - Khansuhai/hand-gesture-control (thumbs up, rock, pinky)

use crate::geometry::{Landmarks, Vec3};

/// Number of geometric gestures (after the 5 model classes).
pub const NUM_GEOS: usize = 6;
/// Display names, same order as the returned array.
pub const GEO_NAMES: [&str; NUM_GEOS] = [
    "THUMBS UP",
    "THUMBS DOWN",
    "ROCK",
    "CALL ME",
    "THREE",
    "FOUR",
];

fn dist(a: Vec3, b: Vec3) -> f32 {
    let dx = a.x - b.x;
    let dy = a.y - b.y;
    let dz = a.z - b.z;
    (dx * dx + dy * dy + dz * dz).sqrt()
}

/// True when a fingertip is clearly farther from the wrist than a curled
/// finger could be. Measured on MediaPipe world landmarks: extended fingers
/// are about 0.75-0.96 palm lengths past the wrist, curled ones 0.6-0.9, and
/// the PIP joint of an extended finger sits near 1.3-1.4.
pub fn extended(world: &Landmarks, tip: usize, palm: f32) -> bool {
    palm > 1e-4 && dist(world[tip], world[0]) / palm > 1.45
}

/// Index fingertip distance from the wrist, in palm lengths.
/// Used by tap click: a pointing finger is about 1.8, a dipped finger below 1.4.
pub fn index_ratio(world: &Landmarks) -> Option<f32> {
    let palm = dist(world[9], world[0]);
    if palm < 1e-4 {
        None
    } else {
        Some(dist(world[8], world[0]) / palm)
    }
}

/// Classify the hand shape into the 6 geometric gestures.
/// The winning entry is 0.95, all others 0.0; all 0.0 when nothing matches.
pub fn classify(world: &Landmarks) -> [f32; NUM_GEOS] {
    let mut out = [0.0f32; NUM_GEOS];
    let palm = dist(world[9], world[0]);
    if palm < 1e-4 {
        return out;
    }
    // Thumb is out when its tip is far from the index knuckle (curled thumb
    // lies across the palm: 0.3-0.6 palm lengths; out thumb: > 0.8).
    let thumb_out = dist(world[4], world[5]) / palm > 0.80;
    let index = extended(world, 8, palm);
    let middle = extended(world, 12, palm);
    let ring = extended(world, 16, palm);
    let pinky = extended(world, 20, palm);

    // Thumbs up / down: only the thumb is out, and it points up or down.
    if thumb_out && !index && !middle && !ring && !pinky {
        let dy = world[4].y - world[2].y; // world y grows downward, like the image
        if dy < -0.30 * palm {
            out[0] = 0.95;
        } else if dy > 0.30 * palm {
            out[1] = 0.95;
        }
    }
    // Rock: index + pinky out, middle + ring curled (thumb free).
    if index && pinky && !middle && !ring {
        out[2] = 0.95;
    }
    // Call me (shaka): thumb + pinky out, the other three curled.
    if thumb_out && pinky && !index && !middle && !ring {
        out[3] = 0.95;
    }
    // Three: index + middle + ring out, pinky curled.
    if index && middle && ring && !pinky {
        out[4] = 0.95;
    }
    // Four: four fingers out with the thumb tucked. (Thumb out = open hand,
    // which is the model's MOVE class.)
    if index && middle && ring && pinky && !thumb_out {
        out[5] = 0.95;
    }
    out
}

/// Best geometric gesture, if any (index in 0..NUM_GEOS, confidence).
pub fn top(geo: &[f32; NUM_GEOS]) -> Option<(usize, f32)> {
    let mut best = 0usize;
    for i in 1..NUM_GEOS {
        if geo[i] > geo[best] {
            best = i;
        }
    }
    if geo[best] > 0.0 {
        Some((best, geo[best]))
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::Vec3;

    /// Build a hand where each finger is straight (extended) or folded.
    fn hand(thumb: bool, f: [bool; 4]) -> Landmarks {
        let mut w = [Vec3::default(); 21];
        let palm = 0.09f32;
        w[0] = Vec3::new(0.0, 0.0, 0.0); // wrist
        let tips = [4usize, 8, 12, 16, 20];
        let mcps = [1usize, 5, 9, 13, 17];
        for k in 0..5 {
            let on = if k == 0 { thumb } else { f[k - 1] };
            let mcp = Vec3::new(0.02 * k as f32, palm, 0.0);
            w[mcps[k]] = mcp;
            // tip: far along +y if extended, folded back toward the wrist if not
            let (y, x) = if on { (palm * 2.0, 0.0) } else { (palm * 0.45, 0.01) };
            w[tips[k]] = Vec3::new(mcp.x + x, y, 0.0);
        }
        // thumb joints used for the up/down test
        w[2] = w[1];
        w
    }

    #[test]
    fn detects_thumb_up_and_down() {
        let mut up = hand(true, [false; 4]);
        up[4] = Vec3::new(0.05, -0.10, 0.0);
        let g = classify(&up);
        assert_eq!(top(&g), Some((0, 0.95)), "thumbs up");
        let mut down = hand(true, [false; 4]);
        down[4] = Vec3::new(0.05, 0.22, 0.0);
        let g = classify(&down);
        assert_eq!(top(&g), Some((1, 0.95)), "thumbs down");
        // Extended thumb check: tip must be far from index knuckle.
        down[4] = Vec3::new(0.03, 0.13, 0.0);
        assert!(classify(&down).iter().all(|v| *v == 0.0));
    }

    #[test]
    fn detects_rock_callme_three_four() {
        // Rock: index + pinky, thumb free.
        let g = classify(&hand(true, [true, false, false, true]));
        assert_eq!(top(&g), Some((2, 0.95)), "rock");
        // Call me: thumb + pinky only.
        let mut c = hand(true, [false, false, false, true]);
        c[4] = Vec3::new(0.10, 0.12, 0.0);
        assert_eq!(top(&classify(&c)), Some((3, 0.95)), "call me");
        // Three: index + middle + ring.
        let g = classify(&hand(false, [true, true, true, false]));
        assert_eq!(top(&g), Some((4, 0.95)), "three");
        // Four: all fingers, thumb tucked.
        let g = classify(&hand(false, [true, true, true, true]));
        assert_eq!(top(&g), Some((5, 0.95)), "four");
        // Open hand (thumb out) must not become FOUR: it stays the model's MOVE.
        let mut open = hand(true, [true, true, true, true]);
        open[4] = Vec3::new(0.10, 0.12, 0.0);
        assert!(classify(&open).iter().all(|v| *v == 0.0));
    }

    #[test]
    fn index_ratio_tracks_a_tap() {
        let ext = hand(false, [true, false, false, false]);
        let r = index_ratio(&ext).unwrap();
        assert!(r > 1.7, "extended index ratio {r}");
        let mut dip = ext;
        dip[8] = Vec3::new(0.05, 0.09, 0.0);
        let r = index_ratio(&dip).unwrap();
        assert!(r < 1.2, "dipped index ratio {r}");
    }
}
