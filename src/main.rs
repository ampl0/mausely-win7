//! mausely (Windows 7 edition) — lightweight hand-gesture mouse.
//!
//! Modes:
//!   mausely                       run the live gesture mouse (default)
//!   mausely --camera N            live, using camera index N
//!   mausely --list-cameras        list detected cameras
//!   mausely --camera-test [N]     open camera N, read one frame, print info
//!   mausely --image photo.jpg     run tracking + gesture AI on a photo
//!   mausely --selftest            run the pure logic self-test
//!   mausely --benchmark [N]       time the self-test
//!
//! Gestures: open hand = move, thumb+index = left click/drag,
//! thumb+middle = right click, V sign = scroll, hold fist 1 s = pause/resume.
//! Ctrl+Alt+M also pauses/resumes. ESC quits.

use std::path::{Path, PathBuf};

fn model_dir() -> PathBuf {
    if let Ok(p) = std::env::var("MAUSELY_MODELS") {
        let p = PathBuf::from(p);
        if p.is_dir() { return p; }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let p = dir.join("models");
            if p.is_dir() { return p; }
            if let Some(parent) = dir.parent() {
                let p = parent.join("models");
                if p.is_dir() { return p; }
            }
        }
    }
    PathBuf::from("models")
}

fn run_image(models: &Path, image: &str) {
    use mausely_core::classifier::GestureClassifier;
    use mausely_core::features::compute_features;
    use mausely_core::vision::{load_jpeg, HandTracker, TrackerTimes};

    let frame = match load_jpeg(Path::new(image)) {
        Ok(f) => f,
        Err(e) => { eprintln!("image: {e}"); std::process::exit(1); }
    };
    let mut tracker = match HandTracker::load(
        &models.join("palm_detection_mediapipe_2023feb.onnx"),
        &models.join("handpose_estimation_mediapipe_2023feb.onnx"),
    ) {
        Ok(t) => t,
        Err(e) => { eprintln!("hand models: {e}"); std::process::exit(1); }
    };
    let classifier = GestureClassifier::load(&models.join("gesture_mlp.onnx")).ok();
    let mut times = TrackerTimes::default();
    let t0 = std::time::Instant::now();
    let r = tracker.process(&frame, &mut times);
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    match &r.lm {
        Some(lm) if r.valid => {
            let names = ["MOVE", "PINCH_INDEX", "PINCH_MIDDLE", "SCROLL", "FIST"];
            let probs = classifier.as_ref().map(|c| c.classify(&compute_features(&lm.world)));
            let pose = match &probs {
                Some(p) => {
                    let best = (0..5).max_by(|&a, &b| p[a].partial_cmp(&p[b]).unwrap()).unwrap();
                    names[best]
                }
                None => "?",
            };
            println!(
                "{}: valid={} presence={:.3} palm_m={:.3} pose={} total={:.1}ms (palm {:.1}ms, lm {:.1}ms)",
                image, r.valid, lm.presence,
                (lm.world[9] - lm.world[0]).len(), pose, ms, times.palm_ms, times.landmark_ms
            );
        }
        _ => { println!("{image}: NO HAND ({ms:.1}ms)"); std::process::exit(1); }
    }
}

#[cfg(windows)]
fn run_live(models: &Path, camera_index: usize) {
    use mausely_core::camera::Camera;
    use mausely_core::classifier::{AiSmoother, GestureClassifier};
    use mausely_core::features::compute_features;
    use mausely_core::geometry::Vec2;
    use mausely_core::gesture::{EngineInput, GestureEngine, GestureConfig};
    use mausely_core::mouse::{ActiveRegion, CursorMapper};
    use mausely_core::smoother::OneEuroFilter;
    use mausely_core::vision::{HandTracker, TrackerTimes};
    use mausely_core::win7;

    let mut tracker = match HandTracker::load(
        &models.join("palm_detection_mediapipe_2023feb.onnx"),
        &models.join("handpose_estimation_mediapipe_2023feb.onnx"),
    ) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("Cannot load hand models from {}: {e}", models.display());
            std::process::exit(1);
        }
    };
    let classifier = match GestureClassifier::load(&models.join("gesture_mlp.onnx")) {
        Ok(c) => c,
        Err(e) => { eprintln!("Cannot load gesture model: {e}"); std::process::exit(1); }
    };
    let ai_smoother = AiSmoother::load(&models.join("smoother.onnx")).ok();
    let mut one_euro = OneEuroFilter::new(1.0, 80.0, 1.0);

    let mut camera = match Camera::open(camera_index) {
        Ok(c) => c,
        Err(e) => { eprintln!("Camera error: {e}"); std::process::exit(1); }
    };
    println!("mausely (Win7/Rust) — camera #{} {}x{}", camera_index, camera.width(), camera.height());
    println!("Open hand = move, pinch thumb+index = left click/drag, thumb+middle = right click,");
    println!("V sign = scroll, hold a fist 1 s = pause/resume. Ctrl+Alt+M toggles, ESC quits.");
    println!("Starts PAUSED. Hold a fist for 1 second to start controlling the mouse.");

    let mut engine = GestureEngine::new();
    let mut cfg = GestureConfig::default();
    cfg.double_click_us = win7::double_click_us();
    engine.set_config(cfg);
    let mapper = CursorMapper::new(ActiveRegion::default(), true, win7::virtual_desktop());
    let mut smoother = ai_smoother;
    let mut times = TrackerTimes::default();
    let control_points = [0usize, 5, 9, 13, 17];
    let mut last_status = std::time::Instant::now();
    let mut fps = 30.0f64;
    let mut prev_us = 0i64;
    let mut frames = 0u64;
    let mut hotkey_was_down = false;

    loop {
        if win7::escape_pressed() { break; }
        let frame = match camera.read() {
            Ok(f) => f,
            Err(e) => { eprintln!("Camera read error: {e}"); break; }
        };
        let now_us = frame.arrival_us;
        if prev_us > 0 && now_us > prev_us {
            let dt = (now_us - prev_us) as f64 * 1e-6;
            if dt > 0.001 && dt < 0.5 { fps = 0.9 * fps + 0.1 * (1.0 / dt); }
        }
        prev_us = now_us;

        let hand = tracker.process(&frame, &mut times);
        let mut probs = [1.0f32, 0.0, 0.0, 0.0, 0.0];
        let mut cursor = Vec2::default();
        let mut hand_valid = false;
        if let Some(lm) = &hand.lm {
            if hand.valid {
                hand_valid = true;
                probs = classifier.classify(&compute_features(&lm.world));
                let mut c = Vec2::default();
                for &i in &control_points {
                    c = c + Vec2::new(lm.image[i].x, lm.image[i].y);
                }
                let h = frame.height as f32;
                let raw = Vec2::new(c.x / 5.0 / h, c.y / 5.0 / h);
                let smooth = match &mut smoother {
                    Some(s) => s.filter(raw, fps, 0.5),
                    None => one_euro.filter(raw, 1.0 / fps.max(1.0)),
                };
                let aspect = h / frame.width as f32;
                cursor = mapper.to_screen(Vec2::new(smooth.x * aspect, smooth.y));
            }
        } else {
            if let Some(s) = &mut smoother { s.reset(); }
            one_euro.reset();
        }

        let eo = engine.update(&EngineInput { time_us: now_us, hand_present: hand_valid, probs, cursor });
        if !eo.actions.is_empty() { win7::inject(&eo.actions); }

        // Global Ctrl+Alt+M toggle.
        let down = win7::hotkey_down();
        if down && !hotkey_was_down {
            let mut a = Vec::new();
            engine.set_enabled(!engine.enabled(), &mut a);
            win7::inject(&a);
            println!("\n[{}] control {}", if engine.enabled() { "ON" } else { "OFF" }, if engine.enabled() { "— move your hand" } else { "— paused" });
        }
        hotkey_was_down = down;
        if eo.toggled {
            println!("\n[{}] control (fist)", if engine.enabled() { "ON" } else { "OFF" });
        }

        frames += 1;
        if last_status.elapsed().as_secs_f64() >= 2.0 {
            let pose = match engine.pose() {
                Some(mausely_core::gesture::Pose::Move) => "MOVE",
                Some(mausely_core::gesture::Pose::PinchIndex) => "PINCH_INDEX",
                Some(mausely_core::gesture::Pose::PinchMiddle) => "PINCH_MIDDLE",
                Some(mausely_core::gesture::Pose::Scroll) => "SCROLL",
                Some(mausely_core::gesture::Pose::Fist) => "FIST",
                None => "no hand",
            };
            println!(
                "[{:.1} fps] hand={} pose={} control={} track={:.0}ms (palm {:.0}ms, lm {:.0}ms) cursor=({:.0},{:.0})",
                fps, hand_valid, pose, if engine.enabled() { "ON" } else { "OFF" },
                times.palm_ms + times.landmark_ms, times.palm_ms, times.landmark_ms,
                cursor.x, cursor.y
            );
            last_status = std::time::Instant::now();
        }
        frames = frames; // keep counter for future stats
    }

    // Never leave a button pressed.
    let mut release = Vec::new();
    engine.set_enabled(false, &mut release);
    win7::inject(&release);
    win7::inject(&[mausely_core::mouse::MouseAction::simple(mausely_core::mouse::MouseActionType::LeftUp)]);
    win7::inject(&[mausely_core::mouse::MouseAction::simple(mausely_core::mouse::MouseActionType::RightUp)]);
    println!("\nBye. {} frames processed.", frames);
}

#[cfg(not(windows))]
fn run_live(_models: &Path, _camera_index: usize) {
    eprintln!("Live mode needs Windows (webcam + mouse injection).");
    std::process::exit(1);
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let models = model_dir();
    match args.first().map(String::as_str) {
        Some("--selftest") | Some("selftest") => match mausely_core::selftest() {
            Ok(()) => println!("SELFTEST PASS"),
            Err(e) => { eprintln!("SELFTEST FAIL: {e}"); std::process::exit(1); }
        },
        Some("--benchmark") => {
            let n: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(300);
            let t0 = std::time::Instant::now();
            for _ in 0..n { let _ = mausely_core::selftest(); }
            let ms = t0.elapsed().as_secs_f64() * 1000.0 / n as f64;
            println!("benchmark: {n} iterations, {ms:.3} ms per full selftest");
        }
        Some("--image") => {
            let Some(path) = args.get(1) else { eprintln!("usage: mausely --image <photo.jpg>"); std::process::exit(2); };
            run_image(&models, path);
        }
        Some("--list-cameras") => {
            #[cfg(windows)]
            match mausely_core::camera::enumerate_count() {
                Ok(n) => {
                    println!("{n} camera(s) found");
                    for i in 0..n { println!("  camera #{i}"); }
                }
                Err(e) => { eprintln!("camera error: {e}"); std::process::exit(1); }
            }
            #[cfg(not(windows))]
            eprintln!("only on Windows");
        }
        Some("--camera-test") => {
            #[cfg(windows)]
            {
                let idx: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(0);
                match mausely_core::camera::Camera::open(idx) {
                    Ok(mut cam) => {
                        println!("opened camera #{idx}: {}x{}", cam.width(), cam.height());
                        match cam.read() {
                            Ok(f) => {
                                let sum: u64 = f.bgra.chunks(4).map(|p| p[1] as u64 + p[2] as u64 + p[3] as u64).sum();
                                let avg = sum as f64 / (f.width as f64 * f.height as f64 * 3.0);
                                println!("first frame ok: {}x{} brightness={avg:.1}/255", f.width, f.height);
                            }
                            Err(e) => { eprintln!("frame error: {e}"); std::process::exit(1); }
                        }
                    }
                    Err(e) => { eprintln!("open error: {e}"); std::process::exit(1); }
                }
            }
            #[cfg(not(windows))]
            eprintln!("only on Windows");
        }
        Some("--camera") => {
            let idx: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(0);
            run_live(&models, idx);
        }
        None => run_live(&models, 0),
        Some("-h") | Some("--help") | Some("help") => {
            println!("mausely (win7) — rust hand-gesture mouse");
            println!("Usage:");
            println!("  mausely                     run the gesture mouse (camera #0)");
            println!("  mausely --camera N          run with camera N");
            println!("  mausely --list-cameras      list cameras");
            println!("  mausely --camera-test [N]   grab one frame and print its info");
            println!("  mausely --image photo.jpg   test tracking + gestures on a photo");
            println!("  mausely --selftest | --benchmark [N]");
            println!("  mausely --help              show this help");
        }
        Some(other) => { eprintln!("unknown option: {other} (try --help)"); std::process::exit(2); }
    }
}
