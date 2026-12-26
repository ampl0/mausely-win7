//! End-to-end check of the "own gestures" feature with the real hand model:
//! photos -> tracking -> samples (with thumbnails) -> saved files -> reload ->
//! train -> live probabilities -> gesture engine runs the assigned function.

use std::path::PathBuf;

use mausely_core::classifier::GestureClassifier;
use mausely_core::features::compute_features;
use mausely_core::geometry::{Landmarks, Vec2};
use mausely_core::gesture::{EngineInput, Func, GestureEngine, Pose, PoseProbs, NUM_POSES};
use mausely_core::live::{CustomCmd, Trainer, POSE_NAMES};
use mausely_core::mouse::MouseActionType;
use mausely_core::settings::Settings;
use mausely_core::vision::{load_jpeg, Frame, HandTracker, TrackerTimes};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

struct Photo {
    frame: Frame,
    world: Landmarks,
    image: Landmarks,
}

fn photo(tracker: &mut HandTracker, name: &str) -> Photo {
    let path = root().join("assets/testimages").join(name);
    let frame = load_jpeg(&path).expect("load test photo");
    let mut times = TrackerTimes::default();
    let r = tracker.process(&frame, &mut times);
    let lm = match r.lm {
        Some(lm) if r.valid => lm,
        _ => panic!("no hand in {name}"),
    };
    Photo { frame, world: lm.world, image: lm.image }
}

#[test]
fn teach_personal_gestures_and_run_them() {
    let models = root().join("models");
    let mut tracker = HandTracker::load(
        &models.join("palm_detection_mediapipe_2023feb.onnx"),
        &models.join("handpose_estimation_mediapipe_2023feb.onnx"),
    )
    .expect("load hand models");
    let classifier = GestureClassifier::load(&models.join("gesture_mlp.onnx")).expect("classifier");

    let open = photo(&mut tracker, "pointing_up.jpg"); // model says OPEN HAND (move)
    let fist = photo(&mut tracker, "fist.jpg"); // model says FIST
    let victory = photo(&mut tracker, "victory.jpg"); // model says SCROLL (V sign)

    // Fresh folder: the trainer writes its three files here.
    let dir = std::env::temp_dir().join(format!("mausely_teach_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let ini = dir.join("mausely.ini");

    let mut tr = Trainer::open(&ini);
    assert!(tr.samples().is_empty());
    assert!(tr.model().is_none());
    let mut draft = String::new();
    fn live_of(p: &Photo) -> Option<(&Landmarks, &Frame, &Landmarks)> {
        Some((&p.world, &p.frame, &p.image))
    }

    // No hand yet: nothing is saved and the message explains why.
    tr.handle(CustomCmd::Add(Some("VICTORY".into())), &mut draft, None);
    assert!(tr.samples().is_empty());
    assert!(tr.msg().contains("No hand"), "msg: {}", tr.msg());

    // Three gestures: your own version of OPEN HAND, of FIST, and a new one.
    for _ in 0..4 {
        tr.handle(CustomCmd::Add(Some(POSE_NAMES[0].into())), &mut draft, live_of(&open));
        tr.handle(CustomCmd::Add(Some("FIST".into())), &mut draft, live_of(&fist));
        tr.handle(CustomCmd::Add(Some("VICTORY".into())), &mut draft, live_of(&victory));
    }
    assert_eq!(tr.samples().len(), 12, "msg: {}", tr.msg());
    assert!(tr.samples().iter().all(|s| s.thumb.len() == 84 * 63 * 4), "every sample has a preview photo");
    // A new gesture does not run anything until it is assigned.
    assert_eq!(tr.funcs().iter().find(|(n, _)| n == "VICTORY").map(|(_, f)| *f), Some(Func::Off));
    // Nothing is trained until asked.
    assert!(tr.model().is_none());
    tr.handle(CustomCmd::SetFunc("VICTORY".into(), Func::LeftClick), &mut draft, None);

    // Delete one sample, then train.
    tr.handle(CustomCmd::Delete("VICTORY".into(), 1), &mut draft, None);
    assert_eq!(tr.samples().len(), 11);
    tr.handle(CustomCmd::Train, &mut draft, None);
    let model = tr.model().expect("trained model");
    assert_eq!(model.samples, 11);
    assert_eq!(model.names, vec![POSE_NAMES[0].to_string(), "FIST".to_string(), "VICTORY".to_string()]);
    assert!(model.train_acc >= 0.9, "train acc {} ({})", model.train_acc, tr.msg());
    assert!(tr.msg().starts_with("Model:"), "msg: {}", tr.msg());

    // Files are on disk and come back after a restart.
    for f in ["gesture_samples.bin", "personal_model.bin", "gesture_funcs.txt"] {
        assert!(dir.join(f).exists(), "{f} missing");
    }
    let tr = Trainer::open(&ini);
    assert_eq!(tr.samples().len(), 11);
    assert!(tr.model().is_some());
    assert_eq!(tr.funcs().iter().find(|(n, _)| n == "VICTORY").map(|(_, f)| *f), Some(Func::LeftClick));
    // An unknown/off custom gesture is not blended into the built-in slots.
    let plan = tr.plan();
    assert_eq!(plan.len(), 3);
    // plan order = model names: [OPEN HAND -> slot 0, FIST -> slot 4, VICTORY -> slot 11 + k].
    assert!(matches!(plan[0], Some((0, w)) if w > 0.8));
    assert!(matches!(plan[1], Some((4, w)) if w > 0.8));
    let v_slot = tr.funcs().iter().position(|(n, _)| n == "VICTORY").unwrap();
    // 3 samples of VICTORY: weight 0.75 * 0.85; slot = 11 + its function entry.
    assert!(matches!(plan[2], Some((s, w)) if s == NUM_POSES + v_slot && w > 0.6), "{:?}", plan[2]);

    // Live probabilities: blend the personal model with the built-in AI output.
    fn live_probs(tr: &Trainer, cl: &GestureClassifier, plan: &[Option<(usize, f32)>], p: &Photo) -> (PoseProbs, Vec<f32>) {
        let feat = compute_features(&p.world);
        let mut engine_probs: PoseProbs = [0.0; NUM_POSES];
        let mp = cl.classify(&feat);
        engine_probs[..5].copy_from_slice(&mp);
        let mut extra = Vec::new();
        let mut custom_probs = Vec::new();
        let mut custom_top = None;
        tr.blend(&mut engine_probs, &mut extra, &mut custom_probs, &mut custom_top, plan, &feat);
        (engine_probs, extra)
    }
    let (p_victory, extra_v) = live_probs(&tr, &classifier, &plan, &victory);
    assert!(extra_v[v_slot] > 0.6, "VICTORY prob {} ({:?}) builtin {:?}", extra_v[v_slot], extra_v, p_victory);
    // The custom gesture must be clearly above every built-in class.
    let top_builtin = p_victory[..NUM_POSES].iter().cloned().fold(0.0f32, f32::max);
    assert!(extra_v[v_slot] > top_builtin * 1.4, "custom {} vs built-in top {} ({:?})", extra_v[v_slot], top_builtin, &p_victory);
    let (p_fist, _) = live_probs(&tr, &classifier, &plan, &fist);
    assert!(p_fist[4] > 0.6, "FIST prob {}", p_fist[4]);

    // Gesture engine: VICTORY (custom slot) left-clicks, FIST still toggles pause.
    let mut s = Settings::default();
    s.funcs[0] = Func::Move; // keep the pointer moving with an open hand
    let cfg = tr.config(&s, 500_000);
    assert_eq!(cfg.extra_funcs.len(), tr.funcs().len());
    let mut e = GestureEngine::new();
    e.set_config(cfg);
    let mut out = Vec::new();
    e.set_enabled(true, &mut out);

    // Open hand first (pointer moves), then VICTORY.
    let mut moved = false;
    for i in 0..4 {
        let (ep, ex) = live_probs(&tr, &classifier, &plan, &open);
        let o = e.update_with(
            &EngineInput { time_us: i * 33_000, hand_present: true, probs: ep, cursor: Vec2::new(100.0 + i as f32 * 5.0, 50.0) },
            &ex,
        );
        moved |= o.actions.iter().any(|a| a.kind == MouseActionType::Move);
    }
    assert!(moved, "open hand did not move the pointer");
    let mut clicked = false;
    for i in 0..6 {
        let (ep, ex) = live_probs(&tr, &classifier, &plan, &victory);
        let o = e.update_with(
            &EngineInput { time_us: 200_000 + i * 33_000, hand_present: true, probs: ep, cursor: Vec2::new(120.0, 50.0) },
            &ex,
        );
        clicked |= o.actions.iter().any(|a| a.kind == MouseActionType::LeftDown);
    }
    assert!(clicked, "custom gesture VICTORY did not left-click ({:?})", extra_v);
    assert_eq!(e.slot(), Some(NUM_POSES + v_slot));
    assert_eq!(e.pose(), None);
    assert_eq!(e.func(), Some(Func::LeftClick));

    // The built-in FIST keeps its own function (pause/resume here): hold it.
    let mut toggled = false;
    let mut t = 500_000i64;
    for _ in 0..30 {
        t += 33_000;
        let (ep, ex) = live_probs(&tr, &classifier, &plan, &fist);
        let o = e.update_with(
            &EngineInput { time_us: t, hand_present: true, probs: ep, cursor: Vec2::new(120.0, 50.0) },
            &ex,
        );
        toggled |= o.toggled;
    }
    assert!(toggled, "fist hold did not toggle control (slot {:?}, func {:?})", e.slot(), e.func());
    assert_eq!(e.slot(), Some(Pose::Fist as usize));

    let _ = std::fs::remove_dir_all(&dir);
}
