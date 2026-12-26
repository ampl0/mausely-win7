//! Small softmax (linear) gesture classifier that the user trains on their
//! own hand samples with `mausely-train`.
//!
//! Features: 63 numbers from `features3d::features`. Classes: the 11 gesture
//! names of the lab (`mausely_core::gesture::POSE_NAMES`). Training is plain
//! gradient descent with L2, done in the EXE (no Python, no PyTorch).
//! File format `MGH1`:
//!   magic 4 bytes "MGH1"
//!   u32 features, u32 classes, u32 samples used
//!   f32 bias[classes], f32 weights[classes * features] (row per class)

use std::path::Path;

use mausely_core::gesture::NUM_POSES;

pub const NUM_FEATURES: usize = crate::features3d::NUM_FEATURES;

#[derive(Clone)]
pub struct Softmax {
    pub nfeat: usize,
    pub ncls: usize,
    pub samples: u32,
    pub w: Vec<f32>, // ncls * nfeat
    pub b: Vec<f32>, // ncls
}

impl Softmax {
    pub fn new(nfeat: usize, ncls: usize) -> Softmax {
        Softmax { nfeat, ncls, samples: 0, w: vec![0.0; ncls * nfeat], b: vec![0.0; ncls] }
    }

    /// Class probabilities (softmax over the linear scores).
    pub fn predict(&self, f: &[f32]) -> Vec<f32> {
        let mut s = vec![0.0f32; self.ncls];
        for c in 0..self.ncls {
            let row = &self.w[c * self.nfeat..(c + 1) * self.nfeat];
            let mut acc = self.b[c];
            for i in 0..self.nfeat.min(f.len()) {
                acc += row[i] * f[i];
            }
            s[c] = acc;
        }
        let mx = s.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0f32;
        for v in s.iter_mut() {
            *v = (*v - mx).exp();
            sum += *v;
        }
        if sum > 0.0 {
            for v in s.iter_mut() {
                *v /= sum;
            }
        }
        s
    }

    pub fn best(&self, probs: &[f32]) -> Option<usize> {
        let mut bi = None;
        let mut bv = 0.0f32;
        for (i, &p) in probs.iter().enumerate() {
            if p > bv {
                bv = p;
                bi = Some(i);
            }
        }
        bi
    }

    /// Full-batch gradient descent with L2 (lambda 1e-3), lr 0.5, `epochs`
    /// passes. Samples: (features, class index). Returns the mean loss of the
    /// last pass. Classes with no samples keep zero weights (never win).
    pub fn train(&mut self, samples: &[([f32; NUM_FEATURES], usize)], epochs: usize) -> f32 {
        self.samples = samples.len() as u32;
        self.w = vec![0.0; self.ncls * self.nfeat];
        self.b = vec![0.0; self.ncls];
        if samples.is_empty() {
            return 0.0;
        }
        let n = samples.len() as f32;
        let mut loss = 0.0f32;
        for _ in 0..epochs {
            let mut gw = vec![0.0f32; self.ncls * self.nfeat];
            let mut gb = vec![0.0f32; self.ncls];
            loss = 0.0;
            for (f, y) in samples {
                let p = self.predict(f);
                loss += -(p[*y].max(1e-9)).ln();
                for c in 0..self.ncls {
                    let d = p[c] - if c == *y { 1.0 } else { 0.0 };
                    gb[c] += d;
                    let row = &mut gw[c * self.nfeat..(c + 1) * self.nfeat];
                    for i in 0..self.nfeat {
                        row[i] += d * f[i];
                    }
                }
            }
            let lr = 0.5f32;
            let lambda = 1e-3f32;
            for c in 0..self.ncls {
                self.b[c] -= lr * gb[c] / n;
                for i in 0..self.nfeat {
                    let idx = c * self.nfeat + i;
                    self.w[idx] -= lr * (gw[idx] / n + lambda * self.w[idx]);
                }
            }
        }
        loss / n
    }

    pub fn save(&self, path: &Path) -> Result<(), String> {
        let mut out = Vec::with_capacity(16 + (self.w.len() + self.b.len()) * 4);
        out.extend_from_slice(b"MGH1");
        out.extend_from_slice(&(self.nfeat as u32).to_le_bytes());
        out.extend_from_slice(&(self.ncls as u32).to_le_bytes());
        out.extend_from_slice(&self.samples.to_le_bytes());
        for v in &self.b {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for v in &self.w {
            out.extend_from_slice(&v.to_le_bytes());
        }
        std::fs::write(path, out).map_err(|e| format!("write {}: {e}", path.display()))
    }

    pub fn load(path: &Path) -> Result<Softmax, String> {
        let d = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        if d.len() < 16 || &d[..4] != b"MGH1" {
            return Err("bad gesture_model.bin (train it with mausely-train)".into());
        }
        let g = |o: usize| u32::from_le_bytes([d[o], d[o + 1], d[o + 2], d[o + 3]]) as usize;
        let (nfeat, ncls, samples) = (g(4), g(8), g(12));
        if nfeat != NUM_FEATURES || ncls != NUM_POSES || d.len() != 16 + (nfeat * ncls + ncls) * 4 {
            return Err("gesture_model.bin has another layout; train it again".into());
        }
        let f = |o: usize| f32::from_le_bytes([d[o], d[o + 1], d[o + 2], d[o + 3]]);
        let mut o = 16;
        let mut b = vec![0.0f32; ncls];
        for v in b.iter_mut() {
            *v = f(o);
            o += 4;
        }
        let mut w = vec![0.0f32; ncls * nfeat];
        for v in w.iter_mut() {
            *v = f(o);
            o += 4;
        }
        Ok(Softmax { nfeat, ncls, samples: samples as u32, w, b })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn learns_two_clusters() {
        let mut a = [0.0f32; NUM_FEATURES];
        let mut b = [0.0f32; NUM_FEATURES];
        for i in 0..NUM_FEATURES {
            a[i] = if i % 2 == 0 { 1.0 } else { 0.0 };
            b[i] = if i % 2 == 0 { 0.0 } else { 1.0 };
        }
        let mut s = vec![];
        for k in 0..20 {
            let n = k as f32 * 0.01;
            let mut x = a;
            x[0] += n;
            s.push((x, 4usize));
            let mut y = b;
            y[1] += n;
            s.push((y, 3usize));
        }
        let mut m = Softmax::new(NUM_FEATURES, NUM_POSES);
        let loss = m.train(&s, 100);
        assert!(loss < 0.05, "loss {loss}");
        assert_eq!(m.best(&m.predict(&a)), Some(4));
        assert_eq!(m.best(&m.predict(&b)), Some(3));
        let p = std::env::temp_dir().join("mausely_learner_test.bin");
        m.save(&p).unwrap();
        let m2 = Softmax::load(&p).unwrap();
        let _ = std::fs::remove_file(&p);
        assert_eq!(m2.best(&m2.predict(&a)), Some(4));
        assert_eq!(m2.samples, 40);
    }
}
