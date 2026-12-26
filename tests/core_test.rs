use mausely_core::features::{compute_features, NUM_FEATURES};
use mausely_core::geometry::{Landmarks, Vec2, Vec3};
use mausely_core::gesture::{PoseProbs, NUM_POSES};

/// Model probabilities (5 classes) in the full gesture array (extras = 0).
fn p5(a: [f32; 5]) -> PoseProbs {
    let mut p = [0.0f32; NUM_POSES];
    p[..5].copy_from_slice(&a);
    p
}

fn base_hand() -> Landmarks {
    let mut lm = [Vec3::default(); 21];
    for (i, p) in lm.iter_mut().enumerate() {
        let a = i as f32 * 0.3;
        *p = Vec3::new((a.cos()) * 0.1, (a.sin()) * 0.1, (i as f32) * 0.01);
    }
    lm[0] = Vec3::new(0.0, 0.0, 0.0);
    lm
}

#[test]
fn features_have_81_finite_values() {
    let f = compute_features(&base_hand());
    assert_eq!(f.len(), NUM_FEATURES);
    assert!(f.iter().all(|v| v.is_finite()));
}

#[test]
fn features_are_translation_invariant() {
    let a = base_hand();
    let f1 = compute_features(&a);
    let mut b = a;
    for p in b.iter_mut() {
        *p = Vec3::new(p.x + 5.0, p.y - 1.5, p.z + 2.0);
    }
    let f2 = compute_features(&b);
    let max = f1.iter().zip(f2.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
    assert!(max < 1e-4, "max diff {max}");
}

#[test]
fn cursor_mapping_mirrors_and_clamps() {
    use mausely_core::mouse::{ActiveRegion, CursorMapper, ScreenRect};
    let m = CursorMapper::new(ActiveRegion::default(), true, ScreenRect { left: 0, top: 0, width: 100, height: 50 });
    let p = m.to_screen(Vec2::new(0.5, 0.45));
    assert!((p.x - 49.5).abs() < 0.5);
    assert!(m.to_screen(Vec2::new(-5.0, 99.0)).x == 99.0);
}

#[test]
fn gesture_pinch_click_and_release() {
    use mausely_core::gesture::{EngineInput, GestureEngine, Pose};
    use mausely_core::mouse::MouseActionType;
    let mut e = GestureEngine::new();
    let mut out = Vec::new();
    e.set_enabled(true, &mut out);
    let mv = |t, x| EngineInput { time_us: t, hand_present: true, probs: p5([0.95, 0.02, 0.01, 0.01, 0.01]), cursor: Vec2::new(x, 10.0) };
    e.update(&mv(0, 50.0));
    e.update(&mv(33_000, 80.0));
    let pinch = EngineInput { time_us: 66_000, hand_present: true, probs: p5([0.01, 0.97, 0.01, 0.005, 0.005]), cursor: Vec2::new(300.0, 10.0) };
    e.update(&pinch);
    let o = e.update(&EngineInput { time_us: 70_000, ..pinch });
    assert_eq!(e.pose(), Some(Pose::PinchIndex));
    assert!(o.actions.iter().any(|a| a.kind == MouseActionType::LeftDown));
    let mut released = e.update(&mv(99_000, 300.0)).actions;
    released.extend(e.update(&mv(105_000, 300.0)).actions);
    assert!(released.iter().any(|a| a.kind == MouseActionType::LeftUp));
}

#[test]
fn fist_hold_toggles_control() {
    use mausely_core::gesture::{EngineInput, GestureEngine, Pose};
    let mut e = GestureEngine::new();
    let mut out: Vec<mausely_core::mouse::MouseAction> = Vec::new();
    let fist = |t| EngineInput { time_us: t, hand_present: true, probs: p5([0.01, 0.01, 0.01, 0.01, 0.96]), cursor: Vec2::new(200.0, 100.0) };
    e.update(&EngineInput { time_us: 0, hand_present: true, probs: p5([0.95, 0.01, 0.01, 0.01, 0.02]), cursor: Vec2::new(200.0, 100.0) });
    e.update(&fist(30_000));
    e.update(&fist(35_000));
    assert_eq!(e.pose(), Some(Pose::Fist));
    let o = e.update(&fist(900_000));
    assert!(o.toggled || e.enabled());
    e.set_enabled(false, &mut out);
    let _ = out;
}

#[test]
fn settings_round_trip_and_clamp() {
    use mausely_core::settings::{PointerMode, Settings};
    let mut s = Settings::default();
    s.pointer = PointerMode::Palm;
    s.stability = 8;
    s.speed = 4;
    s.deadzone = 3;
    s.region.x0 = 0.22;
    s.region.y0 = 0.18;
    s.region.x1 = 0.78;
    s.region.y1 = 0.80;
    let back = Settings::from_ini(&s.to_ini());
    assert_eq!(back.pointer, PointerMode::Palm);
    assert_eq!((back.stability, back.speed, back.deadzone), (8, 4, 3));
    assert!((back.region.x0 - 0.22).abs() < 1e-3);
    assert!((back.region.y1 - 0.80).abs() < 1e-3);

    let wild = Settings::from_ini(
        "stability=99\nspeed=0\ndeadzone=50\nregion_x0=0.8\nregion_x1=0.1\nregion_y0=0.9\nregion_y1=0.85\n",
    );
    assert!((1..=10).contains(&wild.stability));
    assert!((1..=10).contains(&wild.speed));
    assert_eq!(wild.deadzone, 10);
    assert!(wild.region.x1 >= wild.region.x0 + 0.08 - 1e-6);
    assert!(wild.region.y1 >= wild.region.y0 + 0.08 - 1e-6);
}

#[test]
fn settings_step_cursor_limits_speed_and_deadzone() {
    use mausely_core::geometry::Vec2;
    use mausely_core::settings::Settings;
    let s = Settings { speed: 1, deadzone: 0, ..Settings::default() };
    assert!(s.max_speed_px_s() > 0.0);
    let cur = Vec2::new(100.0, 100.0);
    // A small move inside the dead zone is ignored.
    let dz = Settings { deadzone: 5, ..Settings::default() };
    assert_eq!(dz.step_cursor(cur, Vec2::new(105.0, 100.0), 0.1), cur);
    // A huge jump is limited to max speed times time step.
    let next = s.step_cursor(cur, Vec2::new(5000.0, 100.0), 0.1);
    assert!((next.x - 100.0 - s.max_speed_px_s() * 0.1).abs() < 0.5);
    assert!((next.y - 100.0).abs() < 1e-4);
}

#[test]
fn settings_gesture_functions_round_trip() {
    use mausely_core::gesture::Func;
    use mausely_core::settings::Settings;
    let mut s = Settings::default();
    assert_eq!(&s.funcs[..5], &[Func::Move, Func::LeftClick, Func::RightClick, Func::Scroll, Func::Toggle]);
    assert!(s.funcs[5..].iter().all(|f| *f == Func::Off));
    s.funcs[4] = Func::Off;
    s.funcs[0] = Func::LeftClick;
    let back = Settings::from_ini(&s.to_ini());
    assert_eq!(back.funcs, s.funcs);
    // Unknown keys keep the default.
    let odd = Settings::from_ini("func_fist=bogus\nfunc_open=scroll\n");
    assert_eq!(odd.funcs[4], Func::Toggle);
    assert_eq!(odd.funcs[0], Func::Scroll);
    // The gesture config carries the assignment into the engine.
    let cfg = back.gesture_config(500_000);
    assert_eq!(cfg.funcs, back.funcs);
}

#[test]
fn remapped_gesture_runs_assigned_function() {
    use mausely_core::gesture::{Func, GestureConfig, GestureEngine, Pose};
    use mausely_core::mouse::MouseActionType;
    use mausely_core::settings::Settings;
    let mut s = Settings::default();
    // FIST becomes the left click, OPEN HAND is ignored.
    s.funcs = [Func::Off, Func::LeftClick, Func::RightClick, Func::Scroll, Func::LeftClick, Func::Off, Func::Off, Func::Off, Func::Off, Func::Off, Func::Off];
    let mut e = GestureEngine::new();
    e.set_config(GestureConfig { funcs: s.funcs, ..s.gesture_config(500_000) });
    let mut out = Vec::new();
    e.set_enabled(true, &mut out);
    let hand = |t, probs, x| mausely_core::gesture::EngineInput {
        time_us: t, hand_present: true, probs, cursor: Vec2::new(x, 50.0),
    };
    // Open hand (mapped to Off): moves nothing.
    for i in 0..4 {
        let o = e.update(&hand(i * 40_000, p5([0.97, 0.01, 0.01, 0.005, 0.005]), 100.0 + i as f32));
        assert!(!o.actions.iter().any(|a| a.kind == MouseActionType::LeftDown));
        assert!(!o.actions.iter().any(|a| a.kind == MouseActionType::Move));
    }
    assert_eq!(e.pose(), Some(Pose::Move));
    assert_eq!(e.func(), Some(Func::Off));
    // Fist now clicks instead of pausing.
    let mut clicked = false;
    for i in 0..4 {
        let o = e.update(&hand(160_000 + i * 40_000, p5([0.01, 0.01, 0.01, 0.01, 0.96]), 100.0));
        clicked |= o.actions.iter().any(|a| a.kind == MouseActionType::LeftDown);
    }
    assert!(clicked, "fist did not left-click");
    assert_eq!(e.func(), Some(Func::LeftClick));
    assert!(e.enabled(), "a click gesture must not toggle control");
}

#[test]
fn settings_tuning_round_trip() {
    use mausely_core::settings::Settings;
    let mut s = Settings::default();
    s.fist_hold_ms = 1500;
    s.scroll_speed = 8;
    s.drag_level = 9;
    s.smart_scroll = false;
    let back = Settings::from_ini(&s.to_ini());
    assert_eq!(back.fist_hold_ms, 1500);
    assert_eq!(back.scroll_speed, 8);
    assert_eq!(back.drag_level, 9);
    assert!(!back.smart_scroll);
    let cfg = back.gesture_config(500_000);
    assert_eq!(cfg.fist_hold_us, 1_500_000);
    assert!((cfg.scroll_gain - 8.0 / 80.0).abs() < 1e-6);
    assert!((cfg.drag_threshold_px - 46.0).abs() < 1e-4);
    let wild = Settings::from_ini("fist_hold_ms=10\nscroll_speed=99\ndrag_level=0\n");
    assert_eq!(wild.fist_hold_ms, 200);
    assert_eq!(wild.scroll_speed, 10);
    assert_eq!(wild.drag_level, 1);
}

#[test]
fn scroll_emits_whole_wheel_notches() {
    use mausely_core::gesture::{EngineInput, Func, GestureEngine, WHEEL_DELTA};
    use mausely_core::mouse::MouseActionType;
    let mut e = GestureEngine::new();
    let mut out = Vec::new();
    e.set_enabled(true, &mut out);
    let open = |t, y| EngineInput {
        time_us: t, hand_present: true, probs: p5([0.97, 0.01, 0.01, 0.005, 0.005]), cursor: Vec2::new(500.0, y),
    };
    e.update(&open(0, 400.0));
    e.update(&open(33_000, 400.0));
    let scroll = |t, y| EngineInput {
        time_us: t, hand_present: true, probs: p5([0.01, 0.01, 0.01, 0.96, 0.01]), cursor: Vec2::new(500.0, y),
    };
    let mut wheel = Vec::new();
    let mut y = 400.0f32;
    for i in 0..30 {
        y -= 4.0; // move the hand up
        let o = e.update(&scroll(66_000 + i * 33_000, y));
        for a in &o.actions {
            if a.kind == MouseActionType::Wheel {
                wheel.push(a.amount);
            }
        }
    }
    assert_eq!(e.func(), Some(Func::Scroll));
    assert!(!wheel.is_empty(), "no wheel events");
    for w in &wheel {
        assert_eq!(*w % WHEEL_DELTA as i32, 0, "wheel delta {w} is not a whole notch");
        assert!(*w > 0, "moving the hand up must scroll up");
    }
}

#[test]
fn smart_scroll_separates_v_sign_from_pinch_middle() {
    use mausely_core::gesture::{refine_scroll_pinch, Pose};
    use mausely_core::geometry::{Landmarks, Vec3};
    fn top(p: &[f32; 5]) -> usize {
        (0..5).max_by(|&a, &b| p[a].partial_cmp(&p[b]).unwrap()).unwrap()
    }
    let mut world: Landmarks = [Vec3::default(); 21];
    world[0] = Vec3::new(0.0, 0.0, 0.0); // wrist
    world[9] = Vec3::new(0.0, 0.08, 0.0); // index knuckle: palm size = 0.08
    // Pinch middle: thumb tip touches the middle fingertip, but the model says SCROLL.
    world[4] = Vec3::new(0.02, 0.06, 0.0);
    world[12] = Vec3::new(0.025, 0.06, 0.0);
    let mut p = [0.02f32, 0.02, 0.02, 0.90, 0.04];
    assert!(refine_scroll_pinch(&mut p, &world));
    assert_eq!(top(&p), Pose::PinchMiddle as usize);
    // V sign: thumb stays away from the middle fingertip, but the model says PINCH MIDDLE.
    world[4] = Vec3::new(0.03, 0.02, 0.0);
    world[12] = Vec3::new(0.02, 0.18, 0.0);
    let mut p = [0.02f32, 0.02, 0.90, 0.02, 0.04];
    assert!(refine_scroll_pinch(&mut p, &world));
    assert_eq!(top(&p), Pose::Scroll as usize);
    // Other gestures are not touched.
    let mut p = [0.95f32, 0.01, 0.01, 0.01, 0.02];
    let before = p;
    assert!(!refine_scroll_pinch(&mut p, &world));
    assert_eq!(p, before);
}

#[test]
fn dwell_click_fires_once_while_resting_and_rearms_after_moving() {
    use mausely_core::gesture::{EngineInput, GestureConfig, GestureEngine};
    use mausely_core::mouse::MouseActionType;
    let mut e = GestureEngine::new();
    e.set_config(GestureConfig { dwell_click: true, dwell_us: 500_000, ..Default::default() });
    let mut out = Vec::new();
    e.set_enabled(true, &mut out);
    let mv = |t, x| EngineInput { time_us: t, hand_present: true, probs: p5([0.97, 0.01, 0.01, 0.005, 0.005]), cursor: Vec2::new(x, 100.0) };
    e.update(&mv(0, 100.0));
    e.update(&mv(200_000, 102.0)); // small drift inside the radius: still resting
    let o = e.update(&mv(400_000, 103.0));
    assert!(!o.actions.iter().any(|a| a.kind == MouseActionType::LeftDown), "clicked too early");
    assert!(o.dwell_progress > 0.7);
    let o = e.update(&mv(520_000, 103.0));
    assert!(o.actions.iter().any(|a| a.kind == MouseActionType::LeftDown), "dwell click missing");
    assert!(o.actions.iter().any(|a| a.kind == MouseActionType::LeftUp));
    // Resting in place must not click again.
    let o = e.update(&mv(800_000, 103.0));
    assert!(!o.actions.iter().any(|a| a.kind == MouseActionType::LeftDown), "dwell clicked twice");
    // Move away: the next rest arms a new click.
    e.update(&mv(900_000, 200.0));
    e.update(&mv(905_000, 200.0));
    e.update(&mv(1_300_000, 200.0));
    let o = e.update(&mv(1_420_000, 200.0));
    assert!(o.actions.iter().any(|a| a.kind == MouseActionType::LeftDown), "dwell did not rearm");
}

#[test]
fn geometric_gesture_overrides_when_assigned() {
    use mausely_core::gesture::{EngineInput, Func, GestureEngine, Pose};
    use mausely_core::mouse::MouseActionType;
    let mut e = GestureEngine::new();
    let mut funcs = mausely_core::gesture::DEFAULT_FUNCS;
    funcs[Pose::ThumbUp as usize] = Func::LeftClick;
    e.set_config(mausely_core::gesture::GestureConfig { dwell_click: false, funcs, ..Default::default() });
    let mut out = Vec::new();
    e.set_enabled(true, &mut out);
    // Live scales the model classes down when a geometric gesture wins.
    let mut probs = p5([0.03, 0.01, 0.01, 0.01, 0.01]);
    probs[Pose::ThumbUp as usize] = 0.95;
    let o = e.update(&EngineInput { time_us: 0, hand_present: true, probs, cursor: Vec2::new(300.0, 200.0) });
    assert_eq!(e.pose(), Some(Pose::ThumbUp));
    assert_eq!(e.func(), Some(Func::LeftClick));
    assert!(o.actions.iter().any(|a| a.kind == MouseActionType::LeftDown));
}

#[test]
fn hand_side_and_beep_settings_round_trip() {
    use mausely_core::settings::{HandSide, Settings};
    let mut s = Settings::default();
    assert_eq!(s.hand_side, HandSide::Either);
    assert!(s.beep);
    s.hand_side = HandSide::Left;
    s.beep = false;
    let back = Settings::from_ini(&s.to_ini());
    assert_eq!(back.hand_side, HandSide::Left);
    assert!(!back.beep);
    assert_eq!(HandSide::from_key("RIGHT"), Some(HandSide::Right));
    assert!(HandSide::Right.allows(0.99));
    assert!(!HandSide::Right.allows(0.01));
    assert!(HandSide::Either.allows(0.01));
    assert_eq!(HandSide::Either.next(), HandSide::Right);
    assert_eq!(HandSide::from_score(0.2), HandSide::Left);
}

#[test]
fn personal_gesture_slot_runs_its_function_and_builtin_boost_works() {
    use mausely_core::gesture::{EngineInput, Func, GestureConfig, GestureEngine};
    use mausely_core::mouse::MouseActionType;
    // Slot 11 = first custom gesture (left click). Personal FIST gets the
    // "Right click" function through extra slot 4? No: built-in FIST keeps its
    // own function; the test checks the custom slot and the engine's slot id.
    let mut funcs = mausely_core::gesture::DEFAULT_FUNCS;
    funcs[4] = Func::Off; // stop toggle so the test only looks at clicks
    let cfg = GestureConfig { dwell_click: false, funcs, extra_funcs: vec![Func::LeftClick], ..Default::default() };
    let mut e = GestureEngine::new();
    e.set_config(cfg);
    let mut out = Vec::new();
    e.set_enabled(true, &mut out);
    // Open hand (slot 0), then the custom slot 11 with high probability.
    let mut p = p5([0.97, 0.01, 0.01, 0.005, 0.005]);
    e.update(&EngineInput { time_us: 0, hand_present: true, probs: p, cursor: Vec2::new(100.0, 50.0) });
    e.update(&EngineInput { time_us: 33_000, hand_present: true, probs: p, cursor: Vec2::new(110.0, 50.0) });
    p = p5([0.02, 0.01, 0.01, 0.01, 0.01]);
    let mut clicked = false;
    for i in 0..6 {
        let o = e.update_with(
            &EngineInput { time_us: 66_000 + i * 33_000, hand_present: true, probs: p, cursor: Vec2::new(110.0, 50.0) },
            &[0.95],
        );
        clicked |= o.actions.iter().any(|a| a.kind == MouseActionType::LeftDown);
    }
    assert!(clicked, "custom slot did not left-click");
    assert_eq!(e.slot(), Some(11));
    assert_eq!(e.pose(), None, "a personal gesture is not a built-in pose");
    assert_eq!(e.func(), Some(Func::LeftClick));

    // Shrinking the extra list while the custom slot is active must not panic.
    e.set_config(GestureConfig { dwell_click: false, funcs, extra_funcs: vec![], ..Default::default() });
    let o = e.update_with(&EngineInput { time_us: 400_000, hand_present: true, probs: p, cursor: Vec2::new(110.0, 50.0) }, &[]);
    assert!(o.actions.iter().any(|a| a.kind == MouseActionType::LeftUp), "leaving a click slot must release the button");
    assert!(e.slot().map(|s| s < NUM_POSES).unwrap_or(true));
}

#[test]
fn settings_merge_keeps_user_lines_and_applies_hand_edits() {
    use mausely_core::settings::Settings;
    let path = std::env::temp_dir().join("mausely_ini_merge_test.ini");
    let _ = std::fs::remove_file(&path);
    let mut s = Settings::default();
    s.save(&path).unwrap();
    // The user adds a comment and a key of their own, and changes one value by hand.
    let text = std::fs::read_to_string(&path).unwrap();
    let text = text.replace("speed=6", "speed=9") + "# my note\nmy_key=42\n";
    std::fs::write(&path, text).unwrap();
    s.apply_ini(&std::fs::read_to_string(&path).unwrap());
    assert_eq!(s.speed, 9);
    s.stability = 4;
    s.save(&path).unwrap();
    let back = std::fs::read_to_string(&path).unwrap();
    let _ = std::fs::remove_file(&path);
    assert!(back.contains("stability=4"), "{back}");
    assert!(back.contains("speed=9"), "{back}");
    assert!(back.contains("my_key=42"), "{back}");
    assert!(back.contains("# my note"), "{back}");
    assert_eq!(back.matches("stability=").count(), 1);
    // test_mode is never read back from the file.
    let loaded = Settings::from_ini("test_mode=1\nspeed=3\n");
    assert!(!loaded.test_mode);
    assert_eq!(loaded.speed, 3);
}
