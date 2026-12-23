//! Tiny gesture MLP and learned smoother, both run through tract.
//! Ported from upstream ai/gesture_classifier.cpp and ai/ai_smoother.cpp.

use std::path::Path;
use tract_onnx::prelude::*;
use tract_onnx::tract_core::model::TypedRunnableModel;

use crate::features::{FeatureVector, NUM_FEATURES};
use crate::geometry::Vec2;
use crate::gesture::PoseProbs;

type Plan = std::sync::Arc<TypedRunnableModel>;

fn load_plan(path: &Path) -> Result<Plan, String> {
    let plan = tract_onnx::onnx()
        .model_for_path(path)
        .map_err(|e| format!("load {}: {e}", path.display()))?
        .into_optimized()
        .map_err(|e| format!("optimize: {e}"))?
        .into_runnable()
        .map_err(|e| format!("plan: {e}"))?;
    Ok(plan)
}

pub struct GestureClassifier {
    plan: Plan,
}

impl GestureClassifier {
    pub fn load(path: &Path) -> Result<Self, String> {
        Ok(Self { plan: load_plan(path)? })
    }
    /// Returns class probabilities. Falls back to "Move" if inference fails.
    pub fn classify(&self, features: &FeatureVector) -> PoseProbs {
        let mut probs = [0.0f32; 5];
        let arr = match tract_ndarray::Array2::<f32>::from_shape_vec((1, NUM_FEATURES), features.to_vec()) {
            Ok(a) => a,
            Err(_) => return [1.0, 0.0, 0.0, 0.0, 0.0],
        };
        let input: Tensor = arr.into();
        match self.plan.run(tvec!(input.into())) {
            Ok(outs) => {
                if let Ok(view) = outs[0].to_plain_array_view::<f32>() {
                    for (i, v) in view.iter().take(5).enumerate() {
                        probs[i] = *v;
                    }
                }
            }
            Err(_) => {}
        }
        if probs.iter().sum::<f32>() <= 0.0 {
            [1.0, 0.0, 0.0, 0.0, 0.0]
        } else {
            probs
        }
    }
}

/// Learned pointer smoother: last 16 raw positions -> denoised + one-frame-ahead.
pub struct AiSmoother {
    plan: Plan,
    history: [Vec2; 16],
    count: usize,
    input: [f32; 33],
}

impl AiSmoother {
    pub const WINDOW: usize = 16;
    pub const SCALE: f32 = 20.0;
    pub fn load(path: &Path) -> Result<Self, String> {
        Ok(Self {
            plan: load_plan(path)?,
            history: [Vec2::default(); 16],
            count: 0,
            input: [0.0; 33],
        })
    }
    pub fn reset(&mut self) { self.count = 0; }
    pub fn filter(&mut self, p: Vec2, fps: f64, predict_strength: f32) -> Vec2 {
        if self.count == 0 {
            self.history = [p; 16];
        }
        self.history.rotate_left(1);
        self.history[15] = p;
        self.count = (self.count + 1).min(16);
        for i in 0..16 {
            self.input[i * 2] = (self.history[i].x - p.x) * Self::SCALE;
            self.input[i * 2 + 1] = (self.history[i].y - p.y) * Self::SCALE;
        }
        self.input[32] = (fps.clamp(10.0, 60.0) / 30.0) as f32;
        let arr = match tract_ndarray::Array2::<f32>::from_shape_vec((1, 33), self.input.to_vec()) {
            Ok(a) => a,
            Err(_) => return p,
        };
        let input: Tensor = arr.into();
        match self.plan.run(tvec!(input.into())) {
            Ok(outs) => {
                if let Ok(o) = outs[0].to_plain_array_view::<f32>() {
                    let o: Vec<f32> = o.iter().cloned().collect();
                    if o.len() >= 4 {
                        let s = predict_strength.clamp(0.0, 1.0);
                        let dx = o[0] + s * (o[2] - o[0]);
                        let dy = o[1] + s * (o[3] - o[1]);
                        return Vec2::new(p.x + dx / Self::SCALE, p.y + dy / Self::SCALE);
                    }
                }
                p
            }
            Err(_) => p,
        }
    }
}
