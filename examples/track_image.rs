//! Run the hand tracker on a JPEG photo (works on any OS).
fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 4 {
        eprintln!("usage: track_image <models_dir> <palm.onnx> <handpose.onnx> <image.jpg> ...");
        std::process::exit(2);
    }
    let dir = std::path::PathBuf::from(&args[0]);
    let mut tracker = match mausely_core::vision::HandTracker::load(
        &dir.join(&args[1]),
        &dir.join(&args[2]),
    ) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("load error: {e}");
            std::process::exit(1);
        }
    };
    let classifier = mausely_core::classifier::GestureClassifier::load(&dir.join("gesture_mlp.onnx")).ok();
    let mut ok = true;
    for img in &args[3..] {
        let frame = match mausely_core::vision::load_jpeg(std::path::Path::new(img)) {
            Ok(f) => f,
            Err(e) => {
                eprintln!("{img}: {e}");
                ok = false;
                continue;
            }
        };
        tracker.reset();
        let mut times = mausely_core::vision::TrackerTimes::default();
        let t0 = std::time::Instant::now();
        let r = tracker.process(&frame, &mut times);
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        match &r.lm {
            Some(lm) if r.valid => {
                let palm = {
                    let a = lm.world[9];
                    let b = lm.world[0];
                    ((a.x - b.x).powi(2) + (a.y - b.y).powi(2) + (a.z - b.z).powi(2)).sqrt()
                };
                let probs = classifier.as_ref().map(|c| c.classify(&mausely_core::features::compute_features(&lm.world)));
                let pose = match &probs {
                    Some(p) => {
                        const NAMES: [&str; 5] = ["MOVE", "PINCH_INDEX", "PINCH_MIDDLE", "SCROLL", "FIST"];
                        let best = (0..5).max_by(|&a, &b| p[a].partial_cmp(&p[b]).unwrap()).unwrap();
                        format!("{} [{:.2} {:.2} {:.2} {:.2} {:.2}]", NAMES[best], p[0], p[1], p[2], p[3], p[4])
                    }
                    None => "?".into(),
                };
                println!(
                    "{}: valid={} tracked={} presence={:.3} palm={:.3}m total={:.1}ms (palm {:.1}ms, lm {:.1}ms) wrist=({:.0},{:.0}) tip=({:.0},{:.0}) pose={}",
                    img, r.valid, r.tracked, lm.presence, palm, ms, times.palm_ms, times.landmark_ms,
                    lm.image[0].x, lm.image[0].y, lm.image[8].x, lm.image[8].y, pose
                );
            }
            _ => {
                println!("{img}: NO HAND (total {:.1}ms)", ms);
                ok = false;
            }
        }
    }
    if !ok {
        std::process::exit(1);
    }
}
