//! MobileHand neural network (MobileNetV3-small + 3-step regressor) in
//! pure Rust with tract (ONNX). Input: 3 x 224 x 224 RGB floats in 0..1
//! (channel first). Output: 39 parameters for the MANO layer in mano.rs.
//! Not MediaPipe. Runs without any DLL, also on Windows 7.

use std::path::Path;
use tract_onnx::prelude::*;
use tract_onnx::tract_core::model::TypedRunnableModel;

pub const SIZE: usize = 224;

pub struct MobileHand {
    plan: std::sync::Arc<TypedRunnableModel>,
}

impl MobileHand {
    pub fn load(path: &Path) -> Result<Self, String> {
        let plan = tract_onnx::onnx()
            .model_for_path(path)
            .map_err(|e| format!("load {}: {e}", path.display()))?
            .into_optimized()
            .map_err(|e| format!("optimize: {e}"))?
            .into_runnable()
            .map_err(|e| format!("plan: {e}"))?;
        Ok(Self { plan })
    }

    /// chw: 3 * 224 * 224 floats, RGB, 0..1.
    pub fn run(&mut self, chw: &[f32]) -> Result<[f32; 39], String> {
        if chw.len() != 3 * SIZE * SIZE {
            return Err("bad input size".into());
        }
        let arr = tract_ndarray::Array4::<f32>::from_shape_vec((1, 3, SIZE, SIZE), chw.to_vec())
            .map_err(|e| format!("input shape: {e}"))?;
        let input: Tensor = arr.into();
        let outs = self.plan.run(tvec!(input.into())).map_err(|e| format!("run: {e}"))?;
        let v = outs[0].to_plain_array_view::<f32>().map_err(|e| format!("output: {e}"))?;
        let mut p = [0.0f32; 39];
        for (i, slot) in p.iter_mut().enumerate() {
            *slot = *v.iter().nth(i).unwrap_or(&0.0);
        }
        Ok(p)
    }
}
