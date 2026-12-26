//! mausely (Windows 7 edition) — lightweight hand-gesture mouse.
//!
//! Modes:
//!   mausely                       open the GUI (camera #0) — default
//!   mausely --camera N            open the GUI with camera index N
//!   mausely --console [N]         console-only live mode, no window (ESC quits)
//!   mausely --list-cameras        list detected cameras
//!   mausely --camera-test [N]     open camera N, read one frame, print info
//!   mausely --image photo.jpg     run tracking + gesture AI on a photo
//!   mausely --selftest            run the pure logic self-test
//!   mausely --benchmark [N]       time the self-test
//!
//! Gestures: open hand = move, thumb+index = left click/drag,
//! thumb+middle = right click, V sign = scroll, hold fist 1 s = pause/resume.
//! No pinch needed: dip the index finger (tap click) or rest the pointer
//! still (dwell click) to left click.
//! Extra gestures (thumbs up, thumbs down, rock, call me, three, four) can be
//! assigned to any function in the GUI. Ctrl+Alt+M also pauses/resumes.

use std::path::{Path, PathBuf};

#[cfg(windows)]
mod gui;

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
            let geo = mausely_core::geometric::classify(&lm.world);
            let side = if lm.handedness > 0.5 { "RIGHT" } else { "LEFT" };
            let geo_txt = match mausely_core::geometric::top(&geo) {
                Some((i, c)) if c >= 0.5 => {
                    format!(" geo={} ({:.2})", mausely_core::geometric::GEO_NAMES[i], c)
                }
                _ => String::new(),
            };
            println!(
                "{}: valid={} hand={} ({:.0}%) presence={:.3} palm_m={:.3} pose={}{} total={:.1}ms (palm {:.1}ms, lm {:.1}ms)",
                image, r.valid, side, lm.handedness * 100.0, lm.presence,
                (lm.world[9] - lm.world[0]).len(), pose, geo_txt, ms, times.palm_ms, times.landmark_ms
            );
            // List and percent of every gesture the program can recognise.
            let mut line = format!("  {}: {:.0}%", mausely_core::gesture::POSE_NAMES[0],
                probs.as_ref().map(|p| p[0]).unwrap_or(0.0) * 100.0);
            for i in 1..mausely_core::gesture::NUM_POSES {
                let p = if i < 5 {
                    probs.as_ref().map(|p| p[i]).unwrap_or(0.0)
                } else {
                    geo[i - 5]
                };
                line.push_str(&format!(" | {} {:.0}%", mausely_core::gesture::POSE_NAMES[i], p * 100.0));
            }
            println!("{line}");
        }
        _ => { println!("{image}: NO HAND ({ms:.1}ms)"); std::process::exit(1); }
    }
}

#[cfg(windows)]
fn run_gui(models: &Path, camera_index: usize, replay: Option<PathBuf>) {
    gui::run(models, camera_index, replay);
}

#[cfg(not(windows))]
fn run_gui(_models: &Path, _camera_index: usize, _replay: Option<PathBuf>) {
    eprintln!("The live GUI needs Windows (webcam + mouse injection).");
    std::process::exit(1);
}

#[cfg(windows)]
fn run_console(models: &Path, camera_index: usize, replay: Option<PathBuf>) {
    let mut handle = mausely_core::live::spawn(models.to_path_buf(), camera_index, true, replay);
    while !handle.is_finished() {
        if mausely_core::win7::escape_pressed() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(30));
    }
    handle.stop_and_wait(1500);
    if let Some(e) = handle.snapshot().error {
        eprintln!("{e}");
        std::process::exit(1);
    }
}

#[cfg(not(windows))]
fn run_console(_models: &Path, _camera_index: usize, _replay: Option<PathBuf>) {
    run_gui(_models, _camera_index, _replay);
}

fn main() {
    mausely_core::diag::init();
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    // --replay <photo or folder>: use photos instead of the webcam (testing,
    // demos and teaching without a camera).
    let mut replay: Option<PathBuf> = None;
    if let Some(i) = args.iter().position(|a| a == "--replay") {
        if let Some(p) = args.get(i + 1) {
            replay = Some(PathBuf::from(p));
        }
        args.drain(i..(i + 2).min(args.len()));
    }
    let models = model_dir();
    mausely_core::diag::log(&format!("models folder: {}", models.display()));
    if let Some(p) = mausely_core::diag::log_path() {
        mausely_core::diag::log(&format!("log file: {}", p.display()));
    }
    for name in [
        "palm_detection_mediapipe_2023feb.onnx",
        "handpose_estimation_mediapipe_2023feb.onnx",
        "gesture_mlp.onnx",
    ] {
        let p = models.join(name);
        match std::fs::metadata(&p) {
            Ok(m) => mausely_core::diag::log(&format!("model {name}: {} bytes", m.len())),
            Err(e) => mausely_core::diag::log(&format!("model {name}: MISSING ({e})")),
        }
    }
    match args.first().map(String::as_str) {
        Some("--selftest") | Some("selftest") => {
            mausely_core::diag::log("mode: selftest");
            match mausely_core::selftest() {
                Ok(()) => println!("SELFTEST PASS"),
                Err(e) => {
                    mausely_core::diag::log(&format!("selftest failed: {e}"));
                    eprintln!("SELFTEST FAIL: {e}");
                    std::process::exit(1);
                }
            }
        }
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
        Some("--camera") | Some("--gui") => {
            let idx: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(0);
            run_gui(&models, idx, replay);
        }
        Some("--console") => {
            let idx: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(0);
            run_console(&models, idx, replay);
        }
        None => run_gui(&models, 0, replay),
        Some("-h") | Some("--help") | Some("help") => {
            println!("mausely (win7) — rust hand-gesture mouse");
            println!("Usage:");
            println!("  mausely                     open the GUI (camera #0)");
            println!("  mausely --camera N          open the GUI with camera N");
            println!("  mausely --console [N]       console mode, no window (camera N or #0)");
            println!("  mausely --list-cameras      list cameras");
            println!("  mausely --camera-test [N]   grab one frame and print its info");
            println!("  mausely --image photo.jpg   test tracking + gestures on a photo");
            println!("  mausely --replay <photo|dir>  use photos instead of the webcam (try or teach without a camera)");
            println!("  mausely --selftest | --benchmark [N]");
            println!("  mausely --help              show this help");
            println!();
            println!("Gestures: 5 AI model classes + 6 geometry classes (thumbs up/down, rock,");
            println!("call me, three, four). Click without pinch: dip the index finger, or rest");
            println!("the pointer still (dwell click). Both can be changed in the GUI.");
        }
        Some(other) => { eprintln!("unknown option: {other} (try --help)"); std::process::exit(2); }
    }
}
