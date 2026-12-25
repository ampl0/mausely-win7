//! Host parity check for the Rust lab pipeline (no Windows needed):
//! tract runs MobileHand ONNX -> 39 params -> mano.rs joints, and compares
//! with the PyTorch results recorded by export_lab_data.py.
//!
//! usage: cargo run --release --example lab_parity -- ../labdata
#[path = "../src/lab/mano.rs"]
mod mano;
#[path = "../src/lab/mobilehand.rs"]
mod mobilehand;
#[path = "../src/lab/gesture3d.rs"]
mod gesture3d;

use mausely_core::gesture::POSE_NAMES;

fn main() {
    let dir = std::env::args().nth(1).unwrap_or_else(|| "../labdata".into());
    let dir = std::path::PathBuf::from(dir);
    let t0 = std::time::Instant::now();
    let mh = mano::Mano::load(&dir.join("mano_right.bin"))
        .unwrap_or_else(|e| { eprintln!("{e}"); std::process::exit(1); });
    let mut net = mobilehand::MobileHand::load(&dir.join("mobilehand_net.onnx"))
        .unwrap_or_else(|e| { eprintln!("{e}"); std::process::exit(1); });
    println!("loaded mano + mobilehand in {:.0} ms", t0.elapsed().as_secs_f64() * 1000.0);
    let text = std::fs::read_to_string(dir.join("expected.txt")).unwrap();
    let mut worst_joint = 0.0f32;
    let mut worst_param = 0.0f32;
    for line in text.lines() {
        let vals: Vec<f32> = line.split_whitespace().skip(1).filter_map(|s| s.parse().ok()).collect();
        if vals.len() < 39 + 63 { continue; }
        let name = line.split_whitespace().next().unwrap();
        let mut exp_params = [0.0f32; 39];
        exp_params.copy_from_slice(&vals[..39]);
        let exp_joints = &vals[39..102];
        let raw = std::fs::read(dir.join(format!("crop_{name}.f32"))).unwrap();
        let chw: Vec<f32> = raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let t = std::time::Instant::now();
        let mut params = [0.0f32; 39];
        for _ in 0..10 { params = net.run(&chw).unwrap(); }
        let model_ms = t.elapsed().as_secs_f64() * 1000.0 / 10.0;
        let mut pdiff = 0.0f32;
        for i in 0..39 { pdiff = pdiff.max((params[i] - exp_params[i]).abs()); }
        let t = std::time::Instant::now();
        let mut joints = [[0.0f32; 3]; 21];
        for _ in 0..100 { joints = mh.joints(&params); }
        let mano_ms = t.elapsed().as_secs_f64() * 1000.0 / 100.0;
        let shifted = mano::shift_to_knuckle(&joints);
        let mut jerr = 0.0f32;
        let mut sum = 0.0f32;
        for i in 0..21 {
            for d in 0..3 {
                let e = (shifted[i][d] - exp_joints[i * 3 + d]).abs();
                jerr = jerr.max(e);
                sum += e;
            }
        }
        let mean = sum / 63.0;
        worst_joint = worst_joint.max(jerr);
        worst_param = worst_param.max(pdiff);
        // Same 3D gesture rule as the lab GUI (src/lab/gesture3d.rs).
        let mut joints3d = [[0.0f32; 3]; 21];
        for i in 0..21 {
            joints3d[i] = [shifted[i][0], shifted[i][1], shifted[i][2]];
        }
        let (probs, best) = gesture3d::classify(&joints3d);
        let best = best.unwrap_or(0);
        let kp = mano::keypoints_2d(&joints, &params);
        println!(
            "{name}: params max diff {pdiff:.6}, joints max diff {jerr:.3} mm (mean {mean:.3} mm), \
             palm {:.1} mm, model {model_ms:.1} ms, mano {mano_ms:.3} ms, gesture {} {:.0}% \
             (index tip 2D {:.1},{:.1})",
            mano::palm_mm(&joints), POSE_NAMES[best], probs[best] * 100.0, kp[8][0], kp[8][1]
        );
        let _ = probs;
    }
    println!("worst: params {worst_param:.6}, joints {worst_joint:.3} mm");
}
