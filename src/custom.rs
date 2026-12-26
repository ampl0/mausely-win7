//! Custom gestures: teach the main app your own hand signs.
//!
//! Features: the 81 hand features of the main classifier (`features::compute_features`
//! on the MediaPipe world landmarks: finger angles, fingertip distances and
//! fingertip-to-wrist distances, all in palm units). Same numbers as the AI
//! gesture network uses, so the features are stable and pose invariant.
//!
//! Model: linear softmax over the user's gesture names (81 -> K), trained
//! with full-batch gradient descent + L2. Pure Rust, no Python.
//!
//! Files (same folder as mausely.ini):
//!   custom_gestures.txt  samples: one line per sample: NAME<TAB>81 numbers
//!   custom_gestures.bin  model, magic "MGC1"

use std::path::Path;

use crate::features::{compute_features, FeatureVector, NUM_FEATURES};
use crate::geometry::Landmarks;

pub const MODEL_MAGIC: &[u8; 4] = b"MGC1";
/// Confidence at or above this value counts as "the hand shows this gesture".
pub const ACTIVE_CONF: f32 = 0.60;
pub const MAX_NAME_LEN: usize = 24;
pub const MAX_GESTURES: usize = 24;

#[derive(Clone, Debug)]
pub struct Sample {
    pub name: String,
    pub f: FeatureVector,
}

#[derive(Clone, Debug)]
pub struct CustomModel {
    pub names: Vec<String>,
    pub b: Vec<f32>,
    pub w: Vec<f32>, // row per class, NUM_FEATURES each
    pub samples: usize,
}

/// Keep a user typed name clean: upper case, letters/digits/space/_/-, short.
pub fn clean_name(raw: &str) -> String {
    let mut out = String::new();
    for c in raw.chars() {
        let c = c.to_ascii_uppercase();
        if c.is_ascii_alphanumeric() || c == ' ' || c == '_' || c == '-' {
            out.push(c);
        }
        if out.len() >= MAX_NAME_LEN {
            break;
        }
    }
    out.trim().to_string()
}

/// Samples of the hand right now.
pub fn sample_of(name: &str, world: &Landmarks) -> Option<Sample> {
    let name = clean_name(name);
    if name.is_empty() {
        return None;
    }
    Some(Sample { name, f: compute_features(world) })
}

pub fn load_samples(path: &Path) -> Vec<Sample> {
    let Ok(text) = std::fs::read_to_string(path) else { return Vec::new() };
    let mut out = Vec::new();
    for line in text.lines() {
        let Some((name, rest)) = line.split_once('\t') else { continue };
        let name = clean_name(name);
        if name.is_empty() {
            continue;
        }
        let mut f = [0.0f32; NUM_FEATURES];
        let mut n = 0;
        let mut ok = true;
        for v in rest.split_whitespace() {
            if n >= NUM_FEATURES {
                ok = false;
                break;
            }
            match v.parse::<f32>() {
                Ok(x) if x.is_finite() => {
                    f[n] = x;
                    n += 1;
                }
                _ => {
                    ok = false;
                    break;
                }
            }
        }
        if ok && n == NUM_FEATURES {
            out.push(Sample { name, f });
        }
    }
    out
}

pub fn save_samples(path: &Path, samples: &[Sample]) -> Result<(), String> {
    let mut s = String::new();
    for sm in samples {
        s.push_str(&sm.name);
        s.push('\t');
        for (i, v) in sm.f.iter().enumerate() {
            if i > 0 {
                s.push(' ');
            }
            s.push_str(&format!("{v:.6}"));
        }
        s.push('\n');
    }
    std::fs::write(path, s).map_err(|e| format!("write {}: {e}", path.display()))
}

fn softmax(z: &[f32]) -> Vec<f32> {
    let m = z.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut out: Vec<f32> = z.iter().map(|v| (v - m).exp()).collect();
    let s: f32 = out.iter().sum();
    if s > 0.0 {
        for v in out.iter_mut() {
            *v /= s;
        }
    }
    out
}

pub fn counts(samples: &[Sample], names: &[String]) -> Vec<usize> {
    names
        .iter()
        .map(|n| samples.iter().filter(|s| &s.name == n).count())
        .collect()
}

/// Unique gesture names in the order they were first used.
pub fn names_of(samples: &[Sample]) -> Vec<String> {
    let mut names: Vec<String> = Vec::new();
    for s in samples {
        if !names.iter().any(|n| n == &s.name) {
            names.push(s.name.clone());
        }
    }
    names
}

impl CustomModel {
    /// Train from the samples. Needs at least 2 different gesture names.
    pub fn train(samples: &[Sample]) -> Result<CustomModel, String> {
        let names = names_of(samples);
        if names.len() < 2 {
            return Err("add samples for at least 2 different gesture names".into());
        }
        if names.len() > MAX_GESTURES {
            return Err(format!("too many gestures (max {MAX_GESTURES})"));
        }
        let k = names.len();
        let mut w = vec![0.0f32; k * NUM_FEATURES];
        let mut b = vec![0.0f32; k];
        let lr = 0.5f32;
        let lambda = 1e-3f32;
        let epochs = 400;
        let n = samples.len() as f32;
        let mut gw = vec![0.0f32; k * NUM_FEATURES];
        let mut gb = vec![0.0f32; k];
        for _ in 0..epochs {
            gw.iter_mut().for_each(|v| *v = 0.0);
            gb.iter_mut().for_each(|v| *v = 0.0);
            for sm in samples {
                let ci = names.iter().position(|n| n == &sm.name).unwrap_or(0);
                let mut z = vec![0.0f32; k];
                for c in 0..k {
                    let mut acc = b[c];
                    for j in 0..NUM_FEATURES {
                        acc += w[c * NUM_FEATURES + j] * sm.f[j];
                    }
                    z[c] = acc;
                }
                let p = softmax(&z);
                for c in 0..k {
                    let d = p[c] - if c == ci { 1.0 } else { 0.0 };
                    gb[c] += d;
                    for j in 0..NUM_FEATURES {
                        gw[c * NUM_FEATURES + j] += d * sm.f[j];
                    }
                }
            }
            for c in 0..k {
                b[c] -= lr * gb[c] / n;
                for j in 0..NUM_FEATURES {
                    let idx = c * NUM_FEATURES + j;
                    w[idx] -= lr * (gw[idx] / n + lambda * w[idx]);
                }
            }
        }
        Ok(CustomModel { names, b, w, samples: samples.len() })
    }

    pub fn predict(&self, f: &FeatureVector) -> Vec<f32> {
        let k = self.names.len();
        let mut z = vec![0.0f32; k];
        for c in 0..k {
            let mut acc = self.b[c];
            for j in 0..NUM_FEATURES {
                acc += self.w[c * NUM_FEATURES + j] * f[j];
            }
            z[c] = acc;
        }
        softmax(&z)
    }

    /// Best class and its probability.
    pub fn best(&self, p: &[f32]) -> Option<(usize, f32)> {
        let mut best: Option<(usize, f32)> = None;
        for (i, &v) in p.iter().enumerate() {
            if best.map(|(_, bv)| v > bv).unwrap_or(true) {
                best = Some((i, v));
            }
        }
        best
    }

    pub fn save(&self, path: &Path) -> Result<(), String> {
        let mut out: Vec<u8> = Vec::new();
        out.extend_from_slice(MODEL_MAGIC);
        out.extend_from_slice(&(NUM_FEATURES as u32).to_le_bytes());
        out.extend_from_slice(&(self.names.len() as u32).to_le_bytes());
        out.extend_from_slice(&(self.samples as u32).to_le_bytes());
        for v in &self.b {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for v in &self.w {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for n in &self.names {
            out.extend_from_slice(&(n.len() as u32).to_le_bytes());
            out.extend_from_slice(n.as_bytes());
        }
        std::fs::write(path, out).map_err(|e| format!("write {}: {e}", path.display()))
    }

    pub fn load(path: &Path) -> Result<CustomModel, String> {
        let d = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let u32_at = |o: usize| -> Result<u32, String> {
            d.get(o..o + 4)
                .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .ok_or_else(|| "custom model: short file".to_string())
        };
        let f32_at = |o: usize| -> Result<f32, String> {
            d.get(o..o + 4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .ok_or_else(|| "custom model: short file".to_string())
        };
        if d.len() < 16 || &d[..4] != MODEL_MAGIC {
            return Err("custom model: bad file (run Train & save again)".into());
        }
        let nfeat = u32_at(4)? as usize;
        let ncls = u32_at(8)? as usize;
        let samples = u32_at(12)? as usize;
        if nfeat != NUM_FEATURES || ncls == 0 || ncls > MAX_GESTURES {
            return Err("custom model: wrong shape".into());
        }
        let mut o = 16usize;
        let mut b = Vec::with_capacity(ncls);
        for _ in 0..ncls {
            b.push(f32_at(o)?);
            o += 4;
        }
        let mut w = Vec::with_capacity(ncls * nfeat);
        for _ in 0..ncls * nfeat {
            w.push(f32_at(o)?);
            o += 4;
        }
        let mut names = Vec::with_capacity(ncls);
        for _ in 0..ncls {
            let len = u32_at(o)? as usize;
            o += 4;
            let s = d.get(o..o + len).ok_or_else(|| "custom model: short names".to_string())?;
            let name = clean_name(&String::from_utf8_lossy(s));
            if name.is_empty() {
                return Err("custom model: empty gesture name".into());
            }
            names.push(name);
            o += len;
        }
        Ok(CustomModel { names, b, w, samples })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(name: &str, base: f32) -> Sample {
        let mut f = [0.0f32; NUM_FEATURES];
        for (i, v) in f.iter_mut().enumerate() {
            *v = base + (i as f32) * 0.01;
        }
        Sample { name: name.into(), f }
    }

    #[test]
    fn learns_two_custom_gestures_and_round_trips() {
        let mut samples = Vec::new();
        for i in 0..6 {
            let mut a = sample("A", 0.1 + i as f32 * 0.02);
            a.name = "PEACE".into();
            samples.push(a);
            let mut b = sample("B", 0.9 - i as f32 * 0.02);
            b.name = "HOOK".into();
            samples.push(b);
        }
        let m = CustomModel::train(&samples).unwrap();
        assert_eq!(m.names, vec!["PEACE".to_string(), "HOOK".to_string()]);
        let p = m.predict(&sample("PEACE", 0.12).f);
        assert_eq!(m.best(&p).unwrap().0, 0);
        assert!(p[0] > 0.9, "prob {}", p[0]);
        let p = m.predict(&sample("HOOK", 0.88).f);
        assert_eq!(m.best(&p).unwrap().0, 1);
        assert!(p[1] > 0.9, "prob {}", p[1]);
        // save + load
        let path = std::env::temp_dir().join("mausely_custom_test.bin");
        m.save(&path).unwrap();
        let m2 = CustomModel::load(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(m2.names, m.names);
        assert_eq!(m2.samples, 12);
        let p2 = m2.predict(&sample("PEACE", 0.12).f);
        assert_eq!(m2.best(&p2).unwrap().0, 0);
    }

    #[test]
    fn one_name_is_not_enough_and_names_are_cleaned() {
        assert!(CustomModel::train(&[sample("X", 0.1)]).is_err());
        assert_eq!(clean_name(" my  gesture!! "), "MY  GESTURE");
    }
}
