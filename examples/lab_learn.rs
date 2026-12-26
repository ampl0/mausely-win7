//! Host check for the learn path of mausely-train / mausely-lab:
//! landmark model points -> tight crop -> MobileHand -> MANO -> features3d ->
//! samples -> Softmax train -> save/load -> predict the 3 test photos.
//! usage: lab_learn <labdata> <models_dir> <image.jpg> <class> ...
#[path = "../src/lab/mano.rs"]
mod mano;
#[path = "../src/lab/mobilehand.rs"]
mod mobilehand;
#[path = "../src/lab/features3d.rs"]
mod features3d;
#[path = "../src/lab/learner.rs"]
mod learner;
#[path = "../src/lab/labcore.rs"]
mod labcore;

use mausely_core::gesture::{NUM_POSES, POSE_NAMES};
use mausely_core::vision::{load_jpeg, HandTracker, TrackerTimes};

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let data = std::path::PathBuf::from(&a[0]);
    let mh = mano::Mano::load(&data.join("mano_right.bin")).unwrap();
    let mut net = mobilehand::MobileHand::load(&data.join("mobilehand_net.onnx")).unwrap();
    let models = std::path::PathBuf::from(&a[1]);
    let mut tracker = HandTracker::load(
        &models.join("palm_detection_mediapipe_2023feb.onnx"),
        &models.join("handpose_estimation_mediapipe_2023feb.onnx"),
    ).unwrap();
    let mut samples: Vec<([f32; learner::NUM_FEATURES], usize)> = Vec::new();
    let mut photos = Vec::new();
    let mut i = 2;
    while i + 1 < a.len() {
        let (path, cls) = (&a[i], a[i + 1].parse::<usize>().unwrap());
        i += 2;
        let frame = load_jpeg(std::path::Path::new(path)).unwrap();
        tracker.reset();
        let mut times = TrackerTimes::default();
        let trk = tracker.process(&frame, &mut times);
        let lm = trk.lm.as_ref().filter(|_| trk.valid).expect("no hand found");
        let mp = labcore::points_2d(lm);
        let flip = lm.handedness < 0.5;
        let pts = if flip { labcore::mirror_points(&mp, frame.width as f32) } else { mp };
        let c = labcore::crop_from_points(&pts, 0.25);
        let chw = labcore::crop_chw_mode(&frame, c.0, c.1, c.2, flip);
        let params = net.run(&chw).unwrap();
        let (joints, verts) = mh.solve(&params);
        let f = features3d::features(&joints).unwrap();
        println!("{path}: crop ({:.0},{:.0},{:.0}) palm {:.1} mm mesh {} verts; label {}",
            c.0, c.1, c.2, mano::palm_mm(&joints), verts.len(), POSE_NAMES[cls]);
        samples.push((f, cls));
        photos.push((path.to_string(), joints));
    }
    let mut m = learner::Softmax::new(learner::NUM_FEATURES, NUM_POSES);
    let loss = m.train(&samples, 400);
    let tmp = std::env::temp_dir().join("mausely_lab_learn_check.bin");
    m.save(&tmp).unwrap();
    let m2 = learner::Softmax::load(&tmp).unwrap();
    let _ = std::fs::remove_file(&tmp);
    println!("trained: loss {loss:.4}, {} samples -> saved/loaded", m2.samples);
    for (path, joints) in &photos {
        let f = features3d::features(joints).unwrap();
        let p = m2.predict(&f);
        let best = m2.best(&p).unwrap();
        println!("  {path}: learned model -> {} ({:.0}%)  all {:?}",
            POSE_NAMES[best], p[best] * 100.0, p.iter().map(|v| (v * 100.0).round()).collect::<Vec<_>>());
    }
}
