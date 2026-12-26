//! Personal gesture model: teach the app your own gestures AND your own
//! versions of the built-in gestures (samples with a preview thumbnail).
//!
//! * Samples: `gesture_samples.bin` next to `mausely.ini`. Each sample holds the
//!   81 hand features (same as the AI gesture network uses), the gesture name
//!   and a small mirrored thumbnail of the hand so the GUI can show what was
//!   saved before training.
//! * Model: linear softmax over the 81 standardized features (81 -> K), trained
//!   with full-batch gradient descent + L2. Pure Rust, no Python.
//!   Saved as `personal_model.bin` (magic "MGP1") with train / held-out accuracy.
//! * Function per gesture: `gesture_funcs.txt` (`NAME=func` lines) holds both
//!   the list of custom gesture names and the function each one runs.
//!
//! Legacy `custom_gestures.txt` (text samples, no thumbnails) is imported when
//! no `gesture_samples.bin` exists yet.

use std::path::Path;

use crate::features::{compute_features, FeatureVector, NUM_FEATURES};
use crate::geometry::Landmarks;
use crate::gesture::Func;
use crate::vision::Frame;

pub const SAMPLE_MAGIC: &[u8; 4] = b"MGS1";
pub const MODEL_MAGIC: &[u8; 4] = b"MGP1";
/// Confidence (personal model) at or above which a custom gesture counts.
pub const ACTIVE_CONF: f32 = 0.60;
pub const MAX_NAME_LEN: usize = 24;
pub const MAX_GESTURES: usize = 24;
/// Thumbnail size in pixels (4:3, mirrored, BGRA).
pub const THUMB_W: i32 = 84;
pub const THUMB_H: i32 = 63;
/// Hotkeys for gesture slots: digit 1-9 first, then letters A-Z (35 keys:
/// 11 built-in gestures + 24 custom gestures).
pub const KEY_POOL: &[u8] = b"123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ";

/// Key badge of a gesture slot (0..=10 built-in, 11+ custom).
pub fn slot_key(slot: usize) -> Option<char> {
    KEY_POOL.get(slot).map(|&b| b as char)
}

#[derive(Clone, Debug)]
pub struct Sample {
    pub name: String,
    pub f: FeatureVector,
    /// Mirrored thumbnail (THUMB_W * THUMB_H * 4 bytes, BGRA), empty = none.
    pub thumb: Vec<u8>,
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

/// Make a small mirrored thumbnail of the hand from the camera frame.
/// `image` are the 21 landmarks in camera pixels.
pub fn make_thumb(frame: &Frame, image: &Landmarks) -> Vec<u8> {
    let (tw, th) = (THUMB_W as usize, THUMB_H as usize);
    let mut out = vec![0u8; tw * th * 4];
    let (fw, fh) = (frame.width, frame.height);
    if fw <= 2 || fh <= 2 || frame.bgra.len() < (fw as usize) * (fh as usize) * 4 {
        return out;
    }
    let (mut x0, mut y0, mut x1, mut y1) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
    for p in image.iter() {
        if p.x.is_finite() && p.y.is_finite() {
            x0 = x0.min(p.x);
            y0 = y0.min(p.y);
            x1 = x1.max(p.x);
            y1 = y1.max(p.y);
        }
    }
    if x0 > x1 {
        return out;
    }
    let cx = (x0 + x1) * 0.5;
    let cy = (y0 + y1) * 0.5;
    let side = (x1 - x0).max(y1 - y0) * 1.5 + 24.0;
    let side = side.max(48.0);
    for ty in 0..th {
        for tx in 0..tw {
            let u = (tx as f32 + 0.5) / tw as f32 - 0.5;
            let v = (ty as f32 + 0.5) / th as f32 - 0.5;
            let sx = (cx + u * side).round() as i32;
            let sy = (cy + v * side).round() as i32;
            // Mirror horizontally, like the live preview.
            let mx = (fw - 1 - sx.clamp(0, fw - 1)).clamp(0, fw - 1) as usize;
            let my = sy.clamp(0, fh - 1) as usize;
            let s = (my * fw as usize + mx) * 4;
            let d = (ty * tw + tx) * 4;
            out[d..d + 4].copy_from_slice(&frame.bgra[s..s + 4]);
        }
    }
    out
}

/// Samples of the hand right now (thumbnail cropped around the hand).
pub fn sample_of(
    name: &str, world: &Landmarks, frame: &Frame, image: &Landmarks,
) -> Option<Sample> {
    let name = clean_name(name);
    if name.is_empty() {
        return None;
    }
    Some(Sample { name, f: compute_features(world), thumb: make_thumb(frame, image) })
}

fn put_u16(out: &mut Vec<u8>, v: u16) { out.extend_from_slice(&v.to_le_bytes()); }
fn put_u32(out: &mut Vec<u8>, v: u32) { out.extend_from_slice(&v.to_le_bytes()); }
fn put_f32(out: &mut Vec<u8>, v: f32) { out.extend_from_slice(&v.to_le_bytes()); }

struct Cur<'a> { d: &'a [u8], o: usize }
impl<'a> Cur<'a> {
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let end = self.o.checked_add(n)?;
        let s = self.d.get(self.o..end)?;
        self.o = end;
        Some(s)
    }
    fn u16(&mut self) -> Option<u16> {
        let s = self.take(2)?;
        Some(u16::from_le_bytes([s[0], s[1]]))
    }
    fn u32(&mut self) -> Option<u32> {
        let s = self.take(4)?;
        Some(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }
    fn f32(&mut self) -> Option<f32> {
        let s = self.take(4)?;
        Some(f32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }
}

pub fn save_samples(path: &Path, samples: &[Sample]) -> Result<(), String> {
    let mut out: Vec<u8> = Vec::new();
    out.extend_from_slice(SAMPLE_MAGIC);
    put_u32(&mut out, samples.len() as u32);
    for s in samples {
        let name = s.name.as_bytes();
        put_u16(&mut out, name.len().min(u16::MAX as usize) as u16);
        out.extend_from_slice(&name[..name.len().min(u16::MAX as usize)]);
        for v in s.f.iter() {
            put_f32(&mut out, *v);
        }
        let (tw, th, thumb) = thumb_dims(&s.thumb);
        put_u16(&mut out, tw as u16);
        put_u16(&mut out, th as u16);
        out.extend_from_slice(&thumb);
    }
    std::fs::write(path, out).map_err(|e| format!("write {}: {e}", path.display()))
}

/// Valid thumbnail (tw, th, bytes) or zeros when the sample has no thumbnail.
pub fn thumb_dims(thumb: &[u8]) -> (i32, i32, &[u8]) {
    let want = (THUMB_W * THUMB_H * 4) as usize;
    if thumb.len() == want {
        (THUMB_W, THUMB_H, thumb)
    } else {
        (0, 0, &[])
    }
}

pub fn load_samples(path: &Path, legacy_txt: Option<&Path>) -> Vec<Sample> {
    if let Ok(d) = std::fs::read(path) {
        if d.len() >= 8 && &d[..4] == SAMPLE_MAGIC {
            let mut c = Cur { d: &d, o: 8 };
            let n = u32::from_le_bytes([d[4], d[5], d[6], d[7]]) as usize;
            let mut out = Vec::new();
            for _ in 0..n {
                let Some(nl) = c.u16() else { break };
                let Some(nb) = c.take(nl as usize) else { break };
                let name = clean_name(&String::from_utf8_lossy(nb));
                let mut f = [0.0f32; NUM_FEATURES];
                let mut ok = !name.is_empty();
                for v in f.iter_mut() {
                    match c.f32() {
                        Some(x) if x.is_finite() => *v = x,
                        _ => { ok = false; break; }
                    }
                }
                if !ok { break; }
                let mut thumb: Vec<u8> = Vec::new();
                if let (Some(w), Some(h)) = (c.u16(), c.u16()) {
                    let tw = w as usize;
                    let th = h as usize;
                    if tw == THUMB_W as usize && th == THUMB_H as usize {
                        if let Some(b) = c.take(tw * th * 4) {
                            thumb = b.to_vec();
                        }
                    }
                }
                out.push(Sample { name, f, thumb });
            }
            return out;
        }
    }
    if let Some(p) = legacy_txt {
        return load_legacy(p);
    }
    Vec::new()
}

/// Old text format: `NAME<TAB>81 numbers` (no thumbnails).
fn load_legacy(path: &Path) -> Vec<Sample> {
    let Ok(text) = std::fs::read_to_string(path) else { return Vec::new() };
    let mut out = Vec::new();
    for line in text.lines() {
        let Some((name, rest)) = line.split_once('\t') else { continue };
        let name = clean_name(name);
        if name.is_empty() { continue; }
        let mut f = [0.0f32; NUM_FEATURES];
        let mut n = 0;
        let mut ok = true;
        for v in rest.split_whitespace() {
            if n >= NUM_FEATURES { ok = false; break; }
            match v.parse::<f32>() {
                Ok(x) if x.is_finite() => { f[n] = x; n += 1; }
                _ => { ok = false; break; }
            }
        }
        if ok && n == NUM_FEATURES {
            out.push(Sample { name, f, thumb: Vec::new() });
        }
    }
    out
}

/// Sample counts per slot name (same order as `names`).
pub fn counts(samples: &[Sample], names: &[String]) -> Vec<usize> {
    names.iter().map(|n| samples.iter().filter(|s| &s.name == n).count()).collect()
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

fn softmax(z: &[f32]) -> Vec<f32> {
    let m = z.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut out: Vec<f32> = z.iter().map(|v| (v - m).exp()).collect();
    let s: f32 = out.iter().sum();
    if s > 0.0 {
        for v in out.iter_mut() { *v /= s; }
    }
    out
}

#[derive(Clone, Debug)]
pub struct PersonalModel {
    pub names: Vec<String>,
    pub b: Vec<f32>,
    pub w: Vec<f32>, // row per class, NUM_FEATURES each
    pub mean: Vec<f32>,
    pub std: Vec<f32>,
    pub samples: usize,
    pub train_acc: f32,
    pub holdout_acc: Option<f32>,
}

fn stats(samples: &[Sample]) -> (Vec<f32>, Vec<f32>) {
    let n = samples.len().max(1) as f32;
    let mut mean = vec![0.0f32; NUM_FEATURES];
    for s in samples {
        for j in 0..NUM_FEATURES { mean[j] += s.f[j]; }
    }
    for m in mean.iter_mut() { *m /= n; }
    let mut var = vec![0.0f32; NUM_FEATURES];
    for s in samples {
        for j in 0..NUM_FEATURES {
            let d = s.f[j] - mean[j];
            var[j] += d * d;
        }
    }
    let mut std = vec![0.0f32; NUM_FEATURES];
    for j in 0..NUM_FEATURES {
        std[j] = (var[j] / n).sqrt().max(1e-3);
    }
    (mean, std)
}

fn norm_sample(sm: &Sample, mean: &[f32], std: &[f32]) -> Vec<f32> {
    (0..NUM_FEATURES).map(|j| (sm.f[j] - mean[j]) / std[j]).collect()
}

/// Full-batch gradient descent on the linear softmax.
fn fit(
    samples: &[Sample], names: &[String], mean: &[f32], std: &[f32],
) -> (Vec<f32>, Vec<f32>) {
    let k = names.len();
    let mut w = vec![0.0f32; k * NUM_FEATURES];
    let mut b = vec![0.0f32; k];
    let ci_of: Vec<usize> = samples
        .iter()
        .map(|s| names.iter().position(|n| n == &s.name).unwrap_or(0))
        .collect();
    let xs: Vec<Vec<f32>> = samples.iter().map(|s| norm_sample(s, mean, std)).collect();
    let n = samples.len().max(1) as f32;
    let epochs = if k * samples.len() > 25_000 { 200 } else { 400 };
    let lr = 0.5f32;
    let lambda = 1e-3f32;
    let mut gw = vec![0.0f32; k * NUM_FEATURES];
    let mut gb = vec![0.0f32; k];
    let mut z = vec![0.0f32; k];
    for _ in 0..epochs {
        gw.iter_mut().for_each(|v| *v = 0.0);
        gb.iter_mut().for_each(|v| *v = 0.0);
        for (si, x) in xs.iter().enumerate() {
            for c in 0..k {
                let mut acc = b[c];
                let row = &w[c * NUM_FEATURES..(c + 1) * NUM_FEATURES];
                for j in 0..NUM_FEATURES { acc += row[j] * x[j]; }
                z[c] = acc;
            }
            let p = softmax(&z);
            for c in 0..k {
                let d = p[c] - if c == ci_of[si] { 1.0 } else { 0.0 };
                gb[c] += d;
                let row = &mut gw[c * NUM_FEATURES..(c + 1) * NUM_FEATURES];
                for j in 0..NUM_FEATURES { row[j] += d * x[j]; }
            }
        }
        for c in 0..k {
            b[c] -= lr * gb[c] / n;
            let row = &mut w[c * NUM_FEATURES..(c + 1) * NUM_FEATURES];
            let g = &gw[c * NUM_FEATURES..(c + 1) * NUM_FEATURES];
            for j in 0..NUM_FEATURES {
                row[j] -= lr * (g[j] / n + lambda * row[j]);
            }
        }
    }
    (b, w)
}

fn predict_raw(w: &[f32], b: &[f32], x: &[f32]) -> Vec<f32> {
    let k = b.len();
    let mut z = vec![0.0f32; k];
    for c in 0..k {
        let mut acc = b[c];
        let row = &w[c * NUM_FEATURES..(c + 1) * NUM_FEATURES];
        for j in 0..NUM_FEATURES { acc += row[j] * x[j]; }
        z[c] = acc;
    }
    softmax(&z)
}

impl PersonalModel {
    /// Train from the samples. Needs at least 2 different gesture names.
    /// Every name should have several samples; the report shows training
    /// accuracy and (when each gesture has >= 3 samples) held-out accuracy.
    pub fn train(samples: &[Sample]) -> Result<PersonalModel, String> {
        let names = names_of(samples);
        if names.len() < 2 {
            return Err("need samples of at least 2 different gestures".into());
        }
        if names.len() > MAX_GESTURES + 11 {
            return Err("too many gestures".into());
        }
        let (mean, std) = stats(samples);
        let mut holdout: Option<f32> = None;
        if names.iter().all(|n| samples.iter().filter(|s| &s.name == n).count() >= 3) {
            // Hold out the newest sample of every gesture, train on the rest.
            let mut train_set: Vec<Sample> = Vec::new();
            let mut test_set: Vec<Sample> = Vec::new();
            let mut held: Vec<String> = Vec::new();
            for s in samples.iter().rev() {
                if !held.contains(&s.name) {
                    held.push(s.name.clone());
                    test_set.push(s.clone());
                } else {
                    train_set.push(s.clone());
                }
            }
            let (hm, hs) = stats(&train_set);
            let (hb, hw) = fit(&train_set, &names, &hm, &hs);
            let mut right = 0usize;
            for t in &test_set {
                let x = norm_sample(t, &hm, &hs);
                let p = predict_raw(&hw, &hb, &x);
                let arg = argmax(&p);
                if p.get(arg).copied().unwrap_or(0.0) >= ACTIVE_CONF && names.get(arg) == Some(&t.name) {
                    right += 1;
                }
            }
            holdout = Some(right as f32 / test_set.len().max(1) as f32);
        }
        let (b, w) = fit(samples, &names, &mean, &std);
        // Training accuracy with the final weights.
        let mut right = 0usize;
        for s in samples {
            let x = norm_sample(s, &mean, &std);
            let p = predict_raw(&w, &b, &x);
            let arg = argmax(&p);
            if p.get(arg).copied().unwrap_or(0.0) >= ACTIVE_CONF && names.get(arg) == Some(&s.name) {
                right += 1;
            }
        }
        let train_acc = right as f32 / samples.len().max(1) as f32;
        Ok(PersonalModel { names, b, w, mean, std, samples: samples.len(), train_acc, holdout_acc: holdout })
    }

    pub fn predict(&self, f: &FeatureVector) -> Vec<f32> {
        let x: Vec<f32> = (0..NUM_FEATURES).map(|j| (f[j] - self.mean[j]) / self.std[j]).collect();
        predict_raw(&self.w, &self.b, &x)
    }

    /// Best class and its probability.
    pub fn best(&self, p: &[f32]) -> Option<(usize, f32)> {
        if p.is_empty() { return None; }
        let i = argmax(p);
        Some((i, p[i]))
    }

    /// One line summary for the GUI and the log.
    pub fn summary(&self) -> String {
        let held = match self.holdout_acc {
            Some(a) => format!(", held-out {:.0}%", a * 100.0),
            None => String::new(),
        };
        format!(
            "Model: {} gesture(s), {} sample(s), train {:.0}%{}",
            self.names.len(), self.samples, self.train_acc * 100.0, held
        )
    }

    pub fn save(&self, path: &Path) -> Result<(), String> {
        let mut out: Vec<u8> = Vec::new();
        out.extend_from_slice(MODEL_MAGIC);
        put_u32(&mut out, NUM_FEATURES as u32);
        put_u32(&mut out, self.names.len() as u32);
        put_u32(&mut out, self.samples as u32);
        put_f32(&mut out, self.train_acc);
        put_f32(&mut out, self.holdout_acc.unwrap_or(-1.0));
        for v in self.mean.iter().chain(self.std.iter()).chain(self.b.iter()).chain(self.w.iter()) {
            put_f32(&mut out, *v);
        }
        for n in &self.names {
            let b = n.as_bytes();
            put_u16(&mut out, b.len() as u16);
            out.extend_from_slice(b);
        }
        std::fs::write(path, out).map_err(|e| format!("write {}: {e}", path.display()))
    }

    pub fn load(path: &Path) -> Result<PersonalModel, String> {
        let d = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        if d.len() < 24 || &d[..4] != MODEL_MAGIC {
            return Err("personal model: bad file".into());
        }
        let mut c = Cur { d: &d, o: 4 };
        let nfeat = c.u32().ok_or("personal model: short file")? as usize;
        let ncls = c.u32().ok_or("personal model: short file")? as usize;
        let samples = c.u32().ok_or("personal model: short file")? as usize;
        let train_acc = c.f32().ok_or("personal model: short file")?;
        let hraw = c.f32().ok_or("personal model: short file")?;
        if nfeat != NUM_FEATURES || ncls == 0 || ncls > MAX_GESTURES + 11 {
            return Err("personal model: wrong shape".into());
        }
        let mut vecs: Vec<Vec<f32>> = Vec::with_capacity(4);
        for len in [nfeat, nfeat, ncls, ncls * nfeat] {
            let mut v = Vec::with_capacity(len);
            for _ in 0..len {
                v.push(c.f32().ok_or("personal model: short file")?);
            }
            vecs.push(v);
        }
        let mut it = vecs.into_iter();
        let mean = it.next().unwrap_or_default();
        let std = it.next().unwrap_or_default();
        let b = it.next().unwrap_or_default();
        let w = it.next().unwrap_or_default();
        let mut names = Vec::with_capacity(ncls);
        for _ in 0..ncls {
            let len = c.u16().ok_or("personal model: short names")? as usize;
            let s = c.take(len).ok_or("personal model: short names")?;
            let name = clean_name(&String::from_utf8_lossy(s));
            if name.is_empty() {
                return Err("personal model: empty gesture name".into());
            }
            names.push(name);
        }
        let holdout_acc = if hraw >= 0.0 { Some(hraw) } else { None };
        Ok(PersonalModel { names, b, w, mean, std, samples, train_acc, holdout_acc })
    }
}

fn argmax(p: &[f32]) -> usize {
    let mut best = 0;
    for i in 1..p.len() {
        if p[i] > p[best] { best = i; }
    }
    best
}

// ------------------------------------------------------------------ blending

/// Plan entry for one personal-model class: target slot + blend weight.
/// Slots 0..NUM_POSES are the built-in gestures; NUM_POSES + k are the
/// custom gesture entries (`funcs`, in file order). A custom gesture that
/// is assigned "Off" is not used, so it cannot block the built-in gestures.
pub fn plan(
    funcs: &[(String, Func)], model: &PersonalModel, samples: &[Sample], builtin: &[&str],
    num_poses: usize,
) -> Vec<Option<(usize, f32)>> {
    model
        .names
        .iter()
        .map(|n| {
            let slot = if let Some(i) = builtin.iter().position(|b| b.eq_ignore_ascii_case(n)) {
                i
            } else {
                let k = funcs.iter().position(|(c, _)| c == n)?;
                if funcs[k].1 == Func::Off {
                    return None;
                }
                num_poses + k
            };
            let cnt = samples.iter().filter(|s| &s.name == n).count();
            if cnt == 0 { return None; }
            // 4+ samples of a gesture: the personal model dominates it.
            let w = (cnt as f32 / 4.0).min(1.0) * 0.85;
            Some((slot, w))
        })
        .collect()
}

/// Mix the baseline gesture probabilities with the personal model output.
/// `all` is extended to `num_poses + custom.len()`; `custom` gets the blended
/// probability of every custom gesture. A confident custom gesture damps the
/// built-in classes so it can win.
pub fn blend(
    all: &mut Vec<f32>, num_poses: usize, model_probs: &[f32],
    plan: &[Option<(usize, f32)>], custom_out: &mut Vec<f32>,
) {
    let ncustom = all.len().saturating_sub(num_poses);
    custom_out.clear();
    custom_out.resize(ncustom, 0.0);
    if model_probs.len() != plan.len() {
        return;
    }
    for (ci, entry) in plan.iter().enumerate() {
        let Some((slot, w)) = *entry else { continue };
        let p = model_probs.get(ci).copied().unwrap_or(0.0) * w;
        if slot < num_poses {
            if let Some(base) = all.get_mut(slot) {
                *base = *base * (1.0 - w) + p;
            }
        } else {
            let k = slot - num_poses;
            if k < custom_out.len() {
                custom_out[k] = p;
            }
        }
    }
    let cmax = custom_out.iter().cloned().fold(0.0f32, f32::max);
    if cmax > 0.0 {
        let damp = (1.0 - cmax).clamp(0.0, 1.0);
        let n = num_poses.min(all.len());
        for p in all.iter_mut().take(n) {
            *p *= damp;
        }
    }
    for (k, p) in custom_out.iter().enumerate() {
        if num_poses + k < all.len() {
            all[num_poses + k] = *p;
        }
    }
}

// ------------------------------------------------------------------ functions

/// Load `gesture_funcs.txt`: every line is `NAME=func`. This file also holds
/// the list of custom gesture names the user created.
pub fn load_funcs(path: &Path) -> Vec<(String, Func)> {
    let Ok(text) = std::fs::read_to_string(path) else { return Vec::new() };
    let mut out: Vec<(String, Func)> = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') { continue; }
        let Some((name, val)) = line.split_once('=') else { continue };
        let name = clean_name(name);
        if name.is_empty() || out.iter().any(|(n, _)| n == &name) { continue; }
        let f = Func::from_key(val.trim()).unwrap_or(Func::Off);
        out.push((name, f));
    }
    out
}

pub fn save_funcs(path: &Path, funcs: &[(String, Func)]) -> Result<(), String> {
    let mut s = String::from("# Custom gesture names and the function each one runs (NAME=func).\n");
    for (n, f) in funcs {
        s.push_str(&format!("{n}={}\n", f.key()));
    }
    std::fs::write(path, s).map_err(|e| format!("write {}: {e}", path.display()))
}

/// Function assigned to a custom name (Off when not listed).
pub fn func_for(funcs: &[(String, Func)], name: &str) -> Func {
    funcs.iter().find(|(n, _)| n == name).map(|(_, f)| *f).unwrap_or(Func::Off)
}

/// Set the function of a custom gesture (creates the entry when missing).
pub fn set_func(funcs: &mut Vec<(String, Func)>, name: &str, f: Func) {
    if let Some(e) = funcs.iter_mut().find(|(n, _)| n == name) {
        e.1 = f;
    } else {
        funcs.push((name.to_string(), f));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::Vec3;
    use crate::gesture::POSE_NAMES;

    fn sample(name: &str, base: f32) -> Sample {
        let mut f = [0.0f32; NUM_FEATURES];
        for (i, v) in f.iter_mut().enumerate() {
            *v = base + (i as f32) * 0.01;
        }
        Sample { name: name.into(), f, thumb: vec![] }
    }

    #[test]
    fn trains_personal_gestures_with_holdout_and_round_trips() {
        let mut samples = Vec::new();
        for i in 0..6 {
            samples.push(sample("PEACE", 0.05 + i as f32 * 0.005));
            samples.push(sample("HOOK", 0.95 - i as f32 * 0.005));
            samples.push(sample("FIST", 2.2 + i as f32 * 0.003));
        }
        let m = PersonalModel::train(&samples).unwrap();
        assert_eq!(m.names, vec!["PEACE".to_string(), "HOOK".to_string(), "FIST".to_string()]);
        assert!(m.train_acc > 0.95, "train acc {}", m.train_acc);
        let held = m.holdout_acc.expect("holdout should run with 6 samples per class");
        assert!(held >= 0.6, "holdout acc {held}");
        let p = m.predict(&sample("PEACE", 0.07).f);
        assert_eq!(m.best(&p).unwrap().0, 0);
        assert_eq!(m.best(&m.predict(&sample("HOOK", 0.92).f)).unwrap().0, 1);
        assert_eq!(m.best(&m.predict(&sample("FIST", 2.21).f)).unwrap().0, 2);

        let path = std::env::temp_dir().join("mausely_personal_model_test.bin");
        m.save(&path).unwrap();
        let m2 = PersonalModel::load(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(m2.names, m.names);
        assert_eq!(m2.samples, 18);
        assert_eq!(m2.best(&m2.predict(&sample("PEACE", 0.07).f)).unwrap().0, 0);
        assert!(m2.holdout_acc.is_some());
    }

    #[test]
    fn one_name_is_not_enough_and_names_are_cleaned() {
        assert!(PersonalModel::train(&[sample("X", 0.1), sample("X", 0.2)]).is_err());
        assert_eq!(clean_name(" my  gesture!! "), "MY  GESTURE");
        assert_eq!(clean_name(&"a".repeat(40)).len(), MAX_NAME_LEN);
    }

    #[test]
    fn samples_round_trip_with_thumbnails() {
        let mut a = sample("PEACE", 0.1);
        a.thumb = vec![7u8; (THUMB_W * THUMB_H * 4) as usize];
        let b = sample("OPEN HAND", 0.5);
        let path = std::env::temp_dir().join("mausely_samples_test.bin");
        save_samples(&path, &[a.clone(), b.clone()]).unwrap();
        let back = load_samples(&path, None);
        let _ = std::fs::remove_file(&path);
        assert_eq!(back.len(), 2);
        assert_eq!(back[0].name, "PEACE");
        assert_eq!(back[0].f, a.f);
        assert_eq!(back[0].thumb.len(), a.thumb.len());
        assert!(back[1].thumb.is_empty());
        assert_eq!(back[1].name, "OPEN HAND");
        // A truncated/hostile file must not panic.
        let bad = std::env::temp_dir().join("mausely_samples_bad.bin");
        std::fs::write(&bad, b"MGS1\x05\x00\x00\x00PEA").unwrap();
        assert!(load_samples(&bad, None).is_empty());
        let _ = std::fs::remove_file(&bad);
    }

    #[test]
    fn legacy_text_samples_are_imported() {
        let path = std::env::temp_dir().join("mausely_legacy_samples_test.txt");
        let mut line = String::from("PEACE\t");
        let vals: Vec<String> = (0..NUM_FEATURES).map(|i| format!("{:.4}", i as f32 * 0.1)).collect();
        line.push_str(&vals.join(" "));
        line.push('\n');
        std::fs::write(&path, line).unwrap();
        let s = load_samples(std::path::Path::new("/nonexistent-mausely-samples.bin"), Some(&path));
        let _ = std::fs::remove_file(&path);
        assert_eq!(s.len(), 1);
        assert_eq!(s[0].name, "PEACE");
        assert!(s[0].thumb.is_empty());
    }

    #[test]
    fn funcs_file_round_trips_and_updates() {
        let path = std::env::temp_dir().join("mausely_funcs_test.txt");
        let mut f = Vec::new();
        set_func(&mut f, "MY SIGN", Func::LeftClick);
        set_func(&mut f, "PEACE", Func::Off);
        set_func(&mut f, "MY SIGN", Func::Scroll);
        save_funcs(&path, &f).unwrap();
        let back = load_funcs(&path);
        let _ = std::fs::remove_file(&path);
        assert_eq!(back, vec![("MY SIGN".to_string(), Func::Scroll), ("PEACE".to_string(), Func::Off)]);
        assert_eq!(func_for(&back, "PEACE"), Func::Off);
        assert_eq!(func_for(&back, "NOPE"), Func::Off);
    }

    #[test]
    fn blend_lets_confident_personal_gesture_win_and_damps_builtins() {
        let model = PersonalModel::train(&[
            sample("PEACE", 0.05), sample("PEACE", 0.06), sample("PEACE", 0.07), sample("PEACE", 0.08),
            sample("FIST", 0.95), sample("FIST", 0.96), sample("FIST", 0.97), sample("FIST", 0.98),
        ]).unwrap();
        let samples = vec![
            sample("PEACE", 0.05), sample("PEACE", 0.06), sample("PEACE", 0.07), sample("PEACE", 0.08),
            sample("FIST", 0.95), sample("FIST", 0.96), sample("FIST", 0.97), sample("FIST", 0.98),
        ];
        let funcs = vec![("PEACE".to_string(), Func::LeftClick)];
        let pl = plan(&funcs, &model, &samples, &POSE_NAMES, 11);
        // FIST is a built-in slot (4); PEACE is custom slot 11.
        assert!(matches!(pl[0], Some((11, w)) if (w - 0.85).abs() < 1e-4));
        assert!(matches!(pl[1], Some((4, w)) if (w - 0.85).abs() < 1e-4));
        let q = model.predict(&sample("PEACE", 0.06).f);
        let mut all = vec![0.0f32; 12];
        all[0] = 0.95; // the built-in model thinks "open hand"
        let mut custom = Vec::new();
        blend(&mut all, 11, &q, &pl, &mut custom);
        assert!(custom[0] > 0.6, "custom prob {}", custom[0]);
        assert!(all[11] > all[0], "custom gesture must beat the built-in: {:?}", all);
        // A custom gesture that is assigned Off is not used at all.
        let off = vec![("PEACE".to_string(), Func::Off)];
        let pl_off = plan(&off, &model, &samples, &POSE_NAMES, 11);
        assert!(pl_off[0].is_none());
        // When FIST is shown, the personal FIST probability boosts slot 4.
        let q2 = model.predict(&sample("FIST", 0.96).f);
        let mut all2 = vec![0.0f32; 12];
        all2[0] = 0.9;
        let mut custom2 = Vec::new();
        blend(&mut all2, 11, &q2, &pl, &mut custom2);
        assert!(all2[4] > 0.6, "fist prob {}", all2[4]);
        // Without a model, blend leaves the baseline alone.
        let mut all3 = vec![0.8f32; 11];
        let mut c3 = Vec::new();
        blend(&mut all3, 11, &[], &[], &mut c3);
        assert!(all3.iter().all(|p| (*p - 0.8).abs() < 1e-6));
        assert!(c3.is_empty());
    }

    #[test]
    fn thumbnail_is_mirrored_and_sized() {
        // 100x80 frame: left half red, right half blue.
        let mut frame = Frame::new(100, 80);
        for y in 0..80usize {
            for x in 0..100usize {
                let i = (y * 100 + x) * 4;
                if x < 50 { frame.bgra[i..i + 4].copy_from_slice(&[0, 0, 255, 255]); }
                else { frame.bgra[i..i + 4].copy_from_slice(&[255, 0, 0, 255]); }
            }
        }
        let mut lm: Landmarks = [Vec3::default(); 21];
        for (i, p) in lm.iter_mut().enumerate() {
            *p = Vec3::new(40.0 + i as f32 * 0.5, 35.0 + i as f32 * 0.3, 0.0);
        }
        let t = make_thumb(&frame, &lm);
        assert_eq!(t.len(), (THUMB_W * THUMB_H * 4) as usize);
        // Landmarks sit on the red (left) half -> mirrored thumbnail shows blue on the right... 
        // Compute: source x=40 (red: b=0,g=0,r=255) maps to mx = 99-40 = 59 (blue: b=255).
        let d = (((THUMB_H / 2) * THUMB_W + THUMB_W / 2) * 4) as usize;
        assert_eq!(t[d + 0], 255, "red frame pixel must appear blue after the flip");
    }
}
