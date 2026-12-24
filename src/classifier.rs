//! Gesture classifier: the upstream gesture MLP (81 -> 64 -> 32 -> 5) is
//! baked into the program as plain Rust code (`gesture_net.rs`), so there is
//! no `gesture_mlp.onnx` to load and no ONNX runtime call per frame.
//! Idea from weird-silicon `03-lop3-net`: put the weights in the program
//! itself instead of a model file (there: in GPU instructions, here: in the
//! executable).

use std::path::Path;

use crate::features::FeatureVector;
use crate::gesture::ModelProbs;
use crate::gesture_net;

pub struct GestureClassifier;

impl GestureClassifier {
    /// Kept for compatibility: the classifier needs no file. The argument is
    /// ignored (the weights are compiled into the binary).
    pub fn load(_path: &Path) -> Result<Self, String> {
        Ok(Self)
    }
    /// Returns class probabilities for the 5 model gestures
    /// (OPEN HAND, PINCH INDEX, PINCH MIDDLE, SCROLL, FIST).
    pub fn classify(&self, features: &FeatureVector) -> ModelProbs {
        gesture_net::classify(features)
    }
}
