//! Hand tracking pipeline: ported from upstream vision/image_ops.cpp,
//! palm_detector.cpp, hand_landmarker.cpp and hand_tracker.cpp.
//! Inference runs through tract (pure Rust ONNX), so the same code runs on
//! Windows 7 without any DLL.

use std::path::Path;
use tract_onnx::prelude::*;
use tract_onnx::tract_core::model::TypedRunnableModel;

use crate::geometry::{normalize_radians, Landmarks, RotatedRect, Vec2, Vec3, NUM_LANDMARKS};
use crate::settings::HandSide;

pub type Plan = std::sync::Arc<TypedRunnableModel>;

#[derive(Clone, Default)]
pub struct Frame {
    pub width: i32,
    pub height: i32,
    pub bgra: Vec<u8>,
    pub arrival_us: i64,
    pub index: u64,
}

impl Frame {
    pub fn new(width: i32, height: i32) -> Self {
        Self { width, height, bgra: vec![0; (width as usize) * (height as usize) * 4], arrival_us: 0, index: 0 }
    }
    pub fn from_rgb(width: usize, height: usize, rgb: &[u8]) -> Self {
        let mut f = Frame { width: width as i32, height: height as i32, bgra: vec![0; width * height * 4], arrival_us: 0, index: 0 };
        for i in 0..width * height {
            f.bgra[i * 4] = rgb[i * 3 + 2];
            f.bgra[i * 4 + 1] = rgb[i * 3 + 1];
            f.bgra[i * 4 + 2] = rgb[i * 3];
            f.bgra[i * 4 + 3] = 255;
        }
        f
    }
    pub fn empty(&self) -> bool { self.width <= 0 || self.height <= 0 || self.bgra.is_empty() }
}

fn load_model(path: &Path) -> Result<Plan, String> {
    let plan = tract_onnx::onnx()
        .model_for_path(path)
        .map_err(|e| format!("load {}: {e}", path.display()))?
        .into_optimized()
        .map_err(|e| format!("optimize: {e}"))?
        .into_runnable()
        .map_err(|e| format!("plan: {e}"))?;
    Ok(plan)
}

fn run_model(plan: &Plan, data: &[f32], h: usize, w: usize) -> Result<TVec<TValue>, String> {
    let arr = tract_ndarray::Array4::<f32>::from_shape_vec((1, h, w, 3), data.to_vec())
        .map_err(|e| format!("input shape: {e}"))?;
    let input: Tensor = arr.into();
    let outputs = plan.run(tvec!(input.into())).map_err(|e| format!("run: {e}"))?;
    Ok(outputs)
}

// ---------------------------------------------------------------- image ops

/// Bilinear BGRA sample at continuous pixel position (x, y), pixel i covers [i, i+1).
pub fn sample_rgb(frame: &Frame, x: f32, y: f32) -> [f32; 3] {
    let fx = x - 0.5;
    let fy = y - 0.5;
    let x0 = fx.floor() as i32;
    let y0 = fy.floor() as i32;
    let ax = fx - x0 as f32;
    let ay = fy - y0 as f32;
    let w = [(1.0 - ax) * (1.0 - ay), ax * (1.0 - ay), (1.0 - ax) * ay, ax * ay];
    let xs = [x0, x0 + 1, x0, x0 + 1];
    let ys = [y0, y0, y0 + 1, y0 + 1];
    let mut acc = [0.0f32; 3];
    for k in 0..4 {
        if xs[k] < 0 || ys[k] < 0 || xs[k] >= frame.width || ys[k] >= frame.height { continue; }
        let p = ((ys[k] as usize) * (frame.width as usize) + xs[k] as usize) * 4;
        acc[0] += w[k] * frame.bgra[p + 2] as f32; // R
        acc[1] += w[k] * frame.bgra[p + 1] as f32; // G
        acc[2] += w[k] * frame.bgra[p] as f32;     // B
    }
    let inv = 1.0 / 255.0;
    [acc[0] * inv, acc[1] * inv, acc[2] * inv]
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Letterbox { pub scale: f32, pub pad_x: f32, pub pad_y: f32 }
impl Letterbox {
    pub fn to_image(&self, tensor_px: Vec2) -> Vec2 {
        Vec2::new((tensor_px.x - self.pad_x) / self.scale, (tensor_px.y - self.pad_y) / self.scale)
    }
}

pub fn letterbox_to_tensor(frame: &Frame, dst: i32, out: &mut [f32]) -> Letterbox {
    let mut lb = Letterbox::default();
    lb.scale = (dst as f32 / frame.width as f32).min(dst as f32 / frame.height as f32);
    lb.pad_x = (dst as f32 - frame.width as f32 * lb.scale) * 0.5;
    lb.pad_y = (dst as f32 - frame.height as f32 * lb.scale) * 0.5;
    let step = 1.0 / lb.scale;
    let taps = ((step * 0.5).ceil() as i32).clamp(1, 3);
    for v in 0..dst {
        for u in 0..dst {
            let o = ((v * dst + u) * 3) as usize;
            let cx = (u as f32 + 0.5 - lb.pad_x) / lb.scale;
            let cy = (v as f32 + 0.5 - lb.pad_y) / lb.scale;
            if cx < 0.0 || cy < 0.0 || cx > frame.width as f32 || cy > frame.height as f32 {
                out[o] = 0.0; out[o + 1] = 0.0; out[o + 2] = 0.0;
                continue;
            }
            let mut acc = [0.0f32; 3];
            for j in 0..taps {
                for i in 0..taps {
                    let sx = cx + ((i as f32 + 0.5) / taps as f32 - 0.5) * step;
                    let sy = cy + ((j as f32 + 0.5) / taps as f32 - 0.5) * step;
                    let rgb = sample_rgb(frame, sx, sy);
                    for c in 0..3 { acc[c] += rgb[c]; }
                }
            }
            let n = 1.0 / (taps * taps) as f32;
            out[o] = acc[0] * n;
            out[o + 1] = acc[1] * n;
            out[o + 2] = acc[2] * n;
        }
    }
    lb
}

pub fn crop_to_image(roi: &RotatedRect, dst: i32, p: Vec2) -> Vec2 {
    let lx = (p.x / dst as f32 - 0.5) * roi.size;
    let ly = (p.y / dst as f32 - 0.5) * roi.size;
    let (c, s) = (roi.angle.cos(), roi.angle.sin());
    Vec2::new(roi.cx + c * lx - s * ly, roi.cy + s * lx + c * ly)
}

pub fn crop_to_tensor(frame: &Frame, roi: &RotatedRect, dst: i32, out: &mut [f32]) {
    let (c, s) = (roi.angle.cos(), roi.angle.sin());
    let step = roi.size / dst as f32;
    let lx0 = (0.5 / dst as f32 - 0.5) * roi.size;
    for v in 0..dst {
        let ly = ((v as f32 + 0.5) / dst as f32 - 0.5) * roi.size;
        let mut x = roi.cx + c * lx0 - s * ly;
        let mut y = roi.cy + s * lx0 + c * ly;
        let mut o = (v * dst * 3) as usize;
        for _ in 0..dst {
            let rgb = sample_rgb(frame, x, y);
            out[o] = rgb[0]; out[o + 1] = rgb[1]; out[o + 2] = rgb[2];
            o += 3;
            x += c * step;
            y += s * step;
        }
    }
}

// -------------------------------------------------------------- palm detector

#[derive(Clone, Copy, Debug, Default)]
pub struct PalmDetection {
    pub score: f32,
    pub x1: f32, pub y1: f32, pub x2: f32, pub y2: f32,
    pub kp: [Vec2; 7],
}

pub fn generate_palm_anchors() -> Vec<Vec2> {
    let mut anchors = Vec::with_capacity(2016);
    let mut grid = |n: i32, per_cell: i32| {
        for y in 0..n {
            for x in 0..n {
                for _ in 0..per_cell {
                    anchors.push(Vec2::new((x as f32 + 0.5) / n as f32, (y as f32 + 0.5) / n as f32));
                }
            }
        }
    };
    grid(24, 2);
    grid(12, 6);
    anchors
}

pub fn iou(a: &PalmDetection, b: &PalmDetection) -> f32 {
    let ix = (a.x2.min(b.x2) - a.x1.max(b.x1)).max(0.0);
    let iy = (a.y2.min(b.y2) - a.y1.max(b.y1)).max(0.0);
    let inter = ix * iy;
    let uni = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter;
    if uni > 0.0 { inter / uni } else { 0.0 }
}

pub fn weighted_nms(mut dets: Vec<PalmDetection>, iou_threshold: f32) -> Vec<PalmDetection> {
    dets.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
    let mut result = Vec::new();
    let mut used = vec![false; dets.len()];
    for i in 0..dets.len() {
        if used[i] { continue; }
        let mut merged = PalmDetection::default();
        let mut wsum = 0.0f32;
        for j in i..dets.len() {
            if used[j] || iou(&dets[i], &dets[j]) <= iou_threshold { continue; }
            used[j] = true;
            let w = dets[j].score;
            wsum += w;
            let d = dets[j];
            merged.x1 += d.x1 * w; merged.y1 += d.y1 * w; merged.x2 += d.x2 * w; merged.y2 += d.y2 * w;
            for k in 0..7 {
                merged.kp[k] = merged.kp[k] + d.kp[k] * w;
            }
        }
        if wsum > 0.0 {
            let inv = 1.0 / wsum;
            merged.x1 *= inv; merged.y1 *= inv; merged.x2 *= inv; merged.y2 *= inv;
            for k in 0..7 { merged.kp[k] = merged.kp[k] * inv; }
        }
        merged.score = dets[i].score;
        result.push(merged);
    }
    result
}

pub fn palm_to_roi(palm: &PalmDetection) -> RotatedRect {
    let p0 = palm.kp[0];
    let p2 = palm.kp[2];
    let angle = normalize_radians(std::f32::consts::FRAC_PI_2 - (-(p2.y - p0.y)).atan2(p2.x - p0.x));
    let w = palm.x2 - palm.x1;
    let h = palm.y2 - palm.y1;
    let mut cx = (palm.x1 + palm.x2) * 0.5;
    let mut cy = (palm.y1 + palm.y2) * 0.5;
    let shift_y = -0.5f32;
    cx += -h * shift_y * angle.sin();
    cy += h * shift_y * angle.cos();
    RotatedRect { cx, cy, size: w.max(h) * 2.6, angle }
}

pub struct PalmDetector {
    plan: Plan,
    anchors: Vec<Vec2>,
    input: Vec<f32>,
    reg_index: usize,
    score_index: usize,
}
impl PalmDetector {
    pub const INPUT_SIZE: i32 = 192;
    pub fn load(path: &Path) -> Result<Self, String> {
        let plan = load_model(path)?;
        let mut det = Self {
            plan, anchors: generate_palm_anchors(),
            input: vec![0.0; (Self::INPUT_SIZE * Self::INPUT_SIZE * 3) as usize],
            reg_index: 0, score_index: 1,
        };
        // Identify outputs by shape: [1,2016,18] regressors and [1,2016,1] scores.
        let info = det.describe_outputs()?;
        if info.len() != 2 { return Err("palm model: expected 2 outputs".into()); }
        det.reg_index = if info[0].last() == Some(&18) { 0 } else { 1 };
        det.score_index = 1 - det.reg_index;
        Ok(det)
    }
    fn describe_outputs(&self) -> Result<Vec<Vec<usize>>, String> {
        let t = Tensor::from(tract_ndarray::Array4::<f32>::zeros((1, 192, 192, 3)));
        let outs = self.plan.run(tvec!(t.into())).map_err(|e| format!("palm dry run: {e}"))?;
        Ok(outs.iter().map(|o| o.shape().to_vec()).collect())
    }
    pub fn detect(&mut self, frame: &Frame, score_threshold: f32, iou_threshold: f32) -> Vec<PalmDetection> {
        if frame.empty() { return Vec::new(); }
        let size = Self::INPUT_SIZE;
        let lb = letterbox_to_tensor(frame, size, &mut self.input);
        let outs = match run_model(&self.plan, &self.input, size as usize, size as usize) {
            Ok(o) => o,
            Err(_) => return Vec::new(),
        };
        let reg = match outs[self.reg_index].to_plain_array_view::<f32>() { Ok(a) => a, Err(_) => return Vec::new() };
        let scores = match outs[self.score_index].to_plain_array_view::<f32>() { Ok(a) => a, Err(_) => return Vec::new() };
        let reg_flat: Vec<f32> = reg.iter().cloned().collect();
        let score_flat: Vec<f32> = scores.iter().cloned().collect();
        let logit_threshold = (score_threshold / (1.0 - score_threshold)).ln();
        let inv = 1.0 / size as f32;
        let mut dets = Vec::new();
        for (i, a) in self.anchors.iter().enumerate() {
            let logit = score_flat[i];
            if logit < logit_threshold { continue; }
            let r = &reg_flat[i * 18..i * 18 + 18];
            let cx = r[0] * inv + a.x;
            let cy = r[1] * inv + a.y;
            let w = r[2] * inv;
            let h = r[3] * inv;
            let to_image = |nx: f32, ny: f32| lb.to_image(Vec2::new(nx * size as f32, ny * size as f32));
            let mut d = PalmDetection::default();
            d.score = 1.0 / (1.0 + (-logit.clamp(-80.0, 80.0)).exp());
            let tl = to_image(cx - w * 0.5, cy - h * 0.5);
            let br = to_image(cx + w * 0.5, cy + h * 0.5);
            d.x1 = tl.x; d.y1 = tl.y; d.x2 = br.x; d.y2 = br.y;
            for k in 0..7 {
                d.kp[k] = to_image(r[4 + 2 * k] * inv + a.x, r[5 + 2 * k] * inv + a.y);
            }
            dets.push(d);
        }
        weighted_nms(dets, iou_threshold)
    }
}

// -------------------------------------------------------------- hand landmarker

#[derive(Clone, Debug)]
pub struct HandLandmarks {
    pub presence: f32,
    pub handedness: f32,
    pub image: Landmarks,
    pub world: Landmarks,
}

impl HandLandmarks {
    /// Hand side from the model handedness score (above 0.5 = right hand).
    pub fn side(&self) -> HandSide {
        HandSide::from_score(self.handedness)
    }
}

pub fn landmarks_to_roi(lm: &Landmarks) -> RotatedRect {
    const PARTIAL: [usize; 12] = [0, 1, 2, 3, 5, 6, 9, 10, 13, 14, 17, 18];
    let p0 = Vec2::new(lm[0].x, lm[0].y);
    let mut p1 = Vec2::new((lm[5].x + lm[13].x) * 0.5, (lm[5].y + lm[13].y) * 0.5);
    p1 = Vec2::new((p1.x + lm[9].x) * 0.5, (p1.y + lm[9].y) * 0.5);
    let angle = normalize_radians(std::f32::consts::FRAC_PI_2 - (-(p1.y - p0.y)).atan2(p1.x - p0.x));

    let mut min_x = f32::MAX; let mut min_y = f32::MAX; let mut max_x = f32::MIN; let mut max_y = f32::MIN;
    for &i in &PARTIAL {
        min_x = min_x.min(lm[i].x); max_x = max_x.max(lm[i].x);
        min_y = min_y.min(lm[i].y); max_y = max_y.max(lm[i].y);
    }
    let acx = (min_x + max_x) * 0.5;
    let acy = (min_y + max_y) * 0.5;
    let (c, s) = ((-angle).cos(), (-angle).sin());
    let mut pmin_x = f32::MAX; let mut pmin_y = f32::MAX; let mut pmax_x = f32::MIN; let mut pmax_y = f32::MIN;
    for &i in &PARTIAL {
        let ox = lm[i].x - acx;
        let oy = lm[i].y - acy;
        let px = ox * c - oy * s;
        let py = ox * s + oy * c;
        pmin_x = pmin_x.min(px); pmax_x = pmax_x.max(px);
        pmin_y = pmin_y.min(py); pmax_y = pmax_y.max(py);
    }
    let pcx = (pmin_x + pmax_x) * 0.5;
    let pcy = (pmin_y + pmax_y) * 0.5;
    let (cr, sr) = (angle.cos(), angle.sin());
    let mut cx = pcx * cr - pcy * sr + acx;
    let mut cy = pcx * sr + pcy * cr + acy;
    let w = pmax_x - pmin_x;
    let h = pmax_y - pmin_y;
    let shift_y = -0.1f32;
    cx += -h * shift_y * sr;
    cy += h * shift_y * cr;
    RotatedRect { cx, cy, size: w.max(h) * 2.0, angle }
}

pub struct HandLandmarker {
    plan: Plan,
    input: Vec<f32>,
    idx_landmarks: usize,
    idx_presence: usize,
    idx_handedness: usize,
    idx_world: usize,
}
impl HandLandmarker {
    pub const INPUT_SIZE: i32 = 224;
    pub fn load(path: &Path) -> Result<Self, String> {
        let plan = load_model(path)?;
        let mut lm = Self {
            plan, input: vec![0.0; (Self::INPUT_SIZE * Self::INPUT_SIZE * 3) as usize],
            idx_landmarks: 0, idx_presence: 1, idx_handedness: 2, idx_world: 3,
        };
        let t = Tensor::from(tract_ndarray::Array4::<f32>::zeros((1, 224, 224, 3)));
        let outs = lm.plan.run(tvec!(t.into())).map_err(|e| format!("landmark dry run: {e}"))?;
        if outs.len() != 4 { return Err("landmark model: expected 4 outputs".into()); }
        // Identify outputs by shape: landmarks [1,21,3], presence [1,1] or [1],
        // handedness [1,1], world [1,21,3]. OpenCV Zoo order is Identity..Identity_3.
        Ok(lm)
    }
    pub fn run(&mut self, frame: &Frame, roi: &RotatedRect) -> Option<HandLandmarks> {
        if frame.empty() || roi.size < 8.0 { return None; }
        let size = Self::INPUT_SIZE;
        crop_to_tensor(frame, roi, size, &mut self.input);
        let outs = run_model(&self.plan, &self.input, size as usize, size as usize).ok()?;
        if outs.len() != 4 { return None; }
        let lm = outs[self.idx_landmarks].to_plain_array_view::<f32>().ok()?;
        let world = outs[self.idx_world].to_plain_array_view::<f32>().ok()?;
        let presence = outs[self.idx_presence].to_plain_array_view::<f32>().ok()?;
        let handedness = outs[self.idx_handedness].to_plain_array_view::<f32>().ok()?;
        let mut out = HandLandmarks {
            presence: *presence.iter().next().unwrap_or(&0.0),
            handedness: *handedness.iter().next().unwrap_or(&0.0),
            image: [Vec3::default(); NUM_LANDMARKS],
            world: [Vec3::default(); NUM_LANDMARKS],
        };
        let lm_flat: Vec<f32> = lm.iter().cloned().collect();
        let world_flat: Vec<f32> = world.iter().cloned().collect();
        let z_scale = roi.size / size as f32;
        for i in 0..NUM_LANDMARKS {
            let p = crop_to_image(roi, size, Vec2::new(lm_flat[i * 3], lm_flat[i * 3 + 1]));
            out.image[i] = Vec3::new(p.x, p.y, lm_flat[i * 3 + 2] * z_scale);
            let wx = world_flat[i * 3];
            let wy = world_flat[i * 3 + 1];
            let (c, s) = (roi.angle.cos(), roi.angle.sin());
            out.world[i] = Vec3::new(c * wx - s * wy, s * wx + c * wy, world_flat[i * 3 + 2]);
        }
        Some(out)
    }
}

// -------------------------------------------------------------- hand tracker

#[derive(Clone, Default)]
pub struct TrackerTimes { pub palm_ms: f64, pub landmark_ms: f64, pub ran_palm: bool }

#[derive(Clone)]
pub struct HandResult {
    pub valid: bool,
    pub tracked: bool,
    pub lm: Option<HandLandmarks>,
    pub roi: RotatedRect,
}

pub struct HandTracker {
    palm: PalmDetector,
    landmarker: HandLandmarker,
    tracking: bool,
    roi: RotatedRect,
    pub presence_threshold: f32,
    pub palm_score_threshold: f32,
    /// Fast search: when no hand is tracked, run the (expensive) palm detector
    /// only on every 2nd frame. Cuts the CPU load while searching in half.
    pub fast_search: bool,
    /// Which hand to use. When set, a hand of the other side is ignored.
    pub hand_side: HandSide,
    lost_frames: u32,
}
impl HandTracker {
    pub fn load(palm_path: &Path, landmark_path: &Path) -> Result<Self, String> {
        Ok(Self {
            palm: PalmDetector::load(palm_path)?,
            landmarker: HandLandmarker::load(landmark_path)?,
            tracking: false, roi: RotatedRect::default(),
            presence_threshold: 0.5, palm_score_threshold: 0.5,
            fast_search: true, hand_side: HandSide::Either, lost_frames: 0,
        })
    }
    pub fn reset(&mut self) { self.tracking = false; self.lost_frames = 0; }
    fn detect_and_landmark(&mut self, frame: &Frame, times: &mut TrackerTimes) -> Option<HandResult> {
        let t0 = std::time::Instant::now();
        let palms = self.palm.detect(frame, self.palm_score_threshold, 0.3);
        times.palm_ms += t0.elapsed().as_secs_f64() * 1000.0;
        times.ran_palm = true;
        // Try each palm (best score first) until one is the chosen hand.
        for palm in &palms {
            let roi = palm_to_roi(palm);
            let t1 = std::time::Instant::now();
            let lm = self.landmarker.run(frame, &roi);
            times.landmark_ms += t1.elapsed().as_secs_f64() * 1000.0;
            if let Some(lm) = lm {
                if lm.presence >= self.presence_threshold && self.hand_side.allows(lm.handedness) {
                    return Some(HandResult { valid: true, tracked: false, lm: Some(lm), roi });
                }
            }
        }
        None
    }
    pub fn process(&mut self, frame: &Frame, times: &mut TrackerTimes) -> HandResult {
        *times = TrackerTimes::default();
        let mut r = HandResult { valid: false, tracked: false, lm: None, roi: self.roi };
        if self.tracking {
            let t0 = std::time::Instant::now();
            let lm = self.landmarker.run(frame, &self.roi);
            times.landmark_ms = t0.elapsed().as_secs_f64() * 1000.0;
            if let Some(lm) = lm {
                if lm.presence >= self.presence_threshold && self.hand_side.allows(lm.handedness) {
                    r.valid = true;
                    r.tracked = true;
                    r.lm = Some(lm);
                }
            }
        }
        if !r.valid {
            // Fast search: the palm detector is the slowest model (~40 ms), so
            // search on every 2nd frame only while the hand is gone.
            let skip = self.fast_search && self.lost_frames % 2 == 1;
            self.lost_frames = self.lost_frames.wrapping_add(1);
            if !skip {
                if let Some(found) = self.detect_and_landmark(frame, times) {
                    let mut found = found;
                    found.tracked = false;
                    r = found;
                }
            }
        }
        if r.valid { self.lost_frames = 0; }
        self.tracking = r.valid;
        if let Some(lm) = &r.lm {
            self.roi = landmarks_to_roi(&lm.image);
        }
        r
    }
}

/// Decode a JPEG file into a BGRA frame.
pub fn load_jpeg(path: &Path) -> Result<Frame, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let mut dec = jpeg_decoder::Decoder::new(std::io::Cursor::new(bytes));
    let pixels = dec.decode().map_err(|e| format!("jpeg: {e}"))?;
    let info = dec.info().ok_or("jpeg info")?;
    let (w, h) = (info.width as usize, info.height as usize);
    let rgb = match info.pixel_format {
        jpeg_decoder::PixelFormat::RGB24 => pixels,
        jpeg_decoder::PixelFormat::L8 => pixels.iter().flat_map(|&v| [v, v, v]).collect(),
        _ => return Err("unsupported jpeg pixel format".into()),
    };
    Ok(Frame::from_rgb(w, h, &rgb))
}
