//! Check that the baked gesture network (src/gesture_net.rs) matches the
//! ONNX model (models/gesture_mlp.onnx, run through tract) on test photos.
use mausely_core::features::compute_features;
use mausely_core::vision::{load_jpeg, HandTracker, TrackerTimes};
use tract_onnx::prelude::*;

fn main() {
    let dir = std::path::PathBuf::from("models");
    let mut tracker = HandTracker::load(
        &dir.join("palm_detection_mediapipe_2023feb.onnx"),
        &dir.join("handpose_estimation_mediapipe_2023feb.onnx"),
    ).unwrap();
    let plan = tract_onnx::onnx().model_for_path(dir.join("gesture_mlp.onnx")).unwrap()
        .into_optimized().unwrap().into_runnable().unwrap();
    let clf = mausely_core::classifier::GestureClassifier::load(std::path::Path::new("")).unwrap();
    let mut worst = 0.0f32;
    for img in std::env::args().skip(1) {
        let frame = load_jpeg(std::path::Path::new(&img)).unwrap();
        tracker.reset();
        let mut times = TrackerTimes::default();
        let r = tracker.process(&frame, &mut times);
        let Some(lm) = r.lm else { println!("{img}: no hand"); continue };
        let f = compute_features(&lm.world);
        let arr = tract_ndarray::Array2::<f32>::from_shape_vec((1, 81), f.to_vec()).unwrap();
        let input: Tensor = arr.into();
        let outs = plan.run(tvec!(input.into())).unwrap();
        let onnx: Vec<f32> = outs[0].to_plain_array_view::<f32>().unwrap().iter().cloned().collect();
        let baked = clf.classify(&f);
        let mut max = 0.0f32;
        for i in 0..5 { max = max.max((onnx[i] - baked[i]).abs()); }
        worst = worst.max(max);
        println!("{img}: onnx=[{:.4} {:.4} {:.4} {:.4} {:.4}] baked=[{:.4} {:.4} {:.4} {:.4} {:.4}] max_diff={:.5}",
            onnx[0], onnx[1], onnx[2], onnx[3], onnx[4],
            baked[0], baked[1], baked[2], baked[3], baked[4], max);
    }
    println!("WORST max_diff = {worst:.6}");
    // Quick timing: baked Rust vs ONNX through tract (same feature vector).
    let frame = load_jpeg(std::path::Path::new(&std::env::args().nth(1).unwrap())).unwrap();
    tracker.reset();
    let mut times = TrackerTimes::default();
    let r = tracker.process(&frame, &mut times);
    if let Some(lm) = r.lm {
        let f = compute_features(&lm.world);
        let arr = tract_ndarray::Array2::<f32>::from_shape_vec((1, 81), f.to_vec()).unwrap();
        let input: Tensor = arr.into();
        let n = 500;
        let t0 = std::time::Instant::now();
        for _ in 0..n { let _ = plan.run(tvec!(input.clone().into())).unwrap(); }
        let onnx_us = t0.elapsed().as_secs_f64() * 1e6 / n as f64;
        let t0 = std::time::Instant::now();
        let mut acc = 0.0f32;
        for _ in 0..n { acc += clf.classify(&f)[0]; }
        let baked_us = t0.elapsed().as_secs_f64() * 1e6 / n as f64;
        println!("timing: ONNX+tract {onnx_us:.1} us/call, baked Rust {baked_us:.2} us/call (acc {acc:.0})");
    }
    if worst > 1e-3 { std::process::exit(1); }
}
