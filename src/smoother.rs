//! One Euro filter, ported from upstream ai/one_euro.h.

use crate::geometry::Vec2;

#[derive(Clone, Debug)]
pub struct OneEuroFilter {
    min_cutoff: f64,
    beta: f64,
    d_cutoff: f64,
    init: bool,
    x: (f64, f64),
    dx: (f64, f64),
}

impl OneEuroFilter {
    pub fn new(min_cutoff: f64, beta: f64, d_cutoff: f64) -> Self {
        Self { min_cutoff, beta, d_cutoff, init: false, x: (0.0, 0.0), dx: (0.0, 0.0) }
    }
    pub fn set_params(&mut self, min_cutoff: f64, beta: f64) {
        self.min_cutoff = min_cutoff;
        self.beta = beta;
    }
    pub fn reset(&mut self) { self.init = false; }
    fn alpha(cutoff: f64, dt: f64) -> f64 {
        let tau = 1.0 / (2.0 * std::f64::consts::PI * cutoff);
        1.0 / (1.0 + tau / dt)
    }
    pub fn filter(&mut self, p: Vec2, dt: f64) -> Vec2 {
        if !self.init || dt <= 0.0 {
            self.init = true;
            self.x = (p.x as f64, p.y as f64);
            self.dx = (0.0, 0.0);
            return p;
        }
        let ad = Self::alpha(self.d_cutoff, dt);
        self.dx.0 = ad * (p.x as f64 - self.x.0) / dt + (1.0 - ad) * self.dx.0;
        self.dx.1 = ad * (p.y as f64 - self.x.1) / dt + (1.0 - ad) * self.dx.1;
        let cutoff = self.min_cutoff + self.beta * (self.dx.0 * self.dx.0 + self.dx.1 * self.dx.1).sqrt();
        let a = Self::alpha(cutoff, dt);
        self.x.0 = a * p.x as f64 + (1.0 - a) * self.x.0;
        self.x.1 = a * p.y as f64 + (1.0 - a) * self.x.1;
        Vec2::new(self.x.0 as f32, self.x.1 as f32)
    }
}

/// Tremor hold after the One Euro filter. The pointer moves freely while the
/// hand moves, then stays on one spot while the hand shakes inside `still_px`.
/// This stops the last few pixels of shake and keeps a click on its target.
/// When the hand leaves the spot, the pointer moves again at once.
#[derive(Clone, Debug)]
pub struct Stabilizer {
    still_px: f32,
    init: bool,
    hold: Vec2,
}

impl Stabilizer {
    pub fn new(still_px: f32) -> Self {
        Self { still_px: still_px.max(0.0), init: false, hold: Vec2::default() }
    }
    pub fn set_params(&mut self, still_px: f32) {
        self.still_px = still_px.max(0.0);
    }
    pub fn reset(&mut self) { self.init = false; }
    /// One frame. `p` is the filtered pointer in screen pixels.
    pub fn update(&mut self, p: Vec2) -> Vec2 {
        if !self.init {
            self.init = true;
            self.hold = p;
            return p;
        }
        if (p - self.hold).len() <= self.still_px {
            return self.hold;
        }
        self.hold = p;
        p
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stabilizer_holds_inside_radius_and_follows_outside() {
        let mut s = Stabilizer::new(6.0);
        let p = Vec2::new(100.0, 100.0);
        assert_eq!(s.update(p), p);
        // Shake of 5 px stays on the hold point.
        for i in 0..20 {
            let d = if i % 2 == 0 { 5.0 } else { -5.0 };
            assert_eq!(s.update(Vec2::new(100.0 + d, 100.0)), p);
        }
        // A real move leaves the radius and is followed.
        let q = Vec2::new(110.0, 100.0);
        assert_eq!(s.update(q), q);
        // Reset starts fresh.
        s.reset();
        let r = Vec2::new(0.0, 0.0);
        assert_eq!(s.update(r), r);
    }
}
