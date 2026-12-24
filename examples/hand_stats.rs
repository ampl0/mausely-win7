//! Print hand geometry ratios for a JPEG photo (debug helper).
fn d(a: mausely_core::geometry::Vec3, b: mausely_core::geometry::Vec3) -> f32 {
    ((a.x - b.x).powi(2) + (a.y - b.y).powi(2) + (a.z - b.z).powi(2)).sqrt()
}
fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let dir = std::path::PathBuf::from("models");
    let mut tracker = mausely_core::vision::HandTracker::load(
        &dir.join("palm_detection_mediapipe_2023feb.onnx"),
        &dir.join("handpose_estimation_mediapipe_2023feb.onnx"),
    ).unwrap();
    for img in &args {
        let frame = mausely_core::vision::load_jpeg(std::path::Path::new(img)).unwrap();
        tracker.reset();
        let mut times = mausely_core::vision::TrackerTimes::default();
        let r = tracker.process(&frame, &mut times);
        let lm = match &r.lm { Some(l) if r.valid => l, _ => { println!("{img}: NO HAND"); continue; } };
        let w = &lm.world;
        let palm = d(w[9], w[0]);
        let tips = [4usize, 8, 12, 16, 20];
        let pips = [4usize, 6, 10, 14, 18];
        let mcps = [1usize, 5, 9, 13, 17];
        println!("{img}: palm={palm:.3}");
        for k in 0..5 {
            let t = d(w[tips[k]], w[0]) / palm;
            let p = d(w[pips[k]], w[0]) / palm;
            let m = d(w[mcps[k]], w[0]) / palm;
            println!("  finger{} tip/palm={:.2} pip/palm={:.2} mcp/palm={:.2} tip/pip={:.2}", k, t, p, m, t / p);
        }
        // thumb tip relative to index MCP and index tip
        println!("  thumb_tip_to_index_mcp/palm={:.2}  index_tip_to_middle_mcp/palm={:.2}  tip4.y={:.3} wrist.y={:.3} ip2.y={:.3}",
            d(w[4], w[5]) / palm, d(w[8], w[9]) / palm, w[4].y, w[0].y, w[2].y);
        // image coords y
        let im = &lm.image;
        println!("  image: index_tip=({:.0},{:.0}) wrist=({:.0},{:.0}) middle_tip=({:.0},{:.0})", im[8].x, im[8].y, im[0].x, im[0].y, im[12].x, im[12].y);
    }
}
