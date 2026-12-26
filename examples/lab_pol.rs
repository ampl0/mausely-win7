//! Policy comparison vs RTMPose GT: <labdata> <palm.onnx> <image.jpg> <gtKpFile>
#[path = "../src/lab/mano.rs"]
mod mano;
#[path = "../src/lab/mobilehand.rs"]
mod mobilehand;
#[path = "../src/lab/gesture3d.rs"]
mod gesture3d;

use mausely_core::gesture::POSE_NAMES;
use mausely_core::vision::{load_jpeg, Frame};

const S: usize = 224;

fn crop_chw(frame: &Frame, x0: f32, y0: f32, side: f32) -> Vec<f32> {
    let fw = frame.width as i32;
    let fh = frame.height as i32;
    let mut chw = vec![0.0f32; 3 * S * S];
    let inv = side / S as f32;
    for v in 0..S {
        let sy = y0 + (v as f32 + 0.5) * inv - 0.5;
        let y_a = sy.floor() as i32;
        let fy = sy - y_a as f32;
        for u in 0..S {
            let sx = x0 + (u as f32 + 0.5) * inv - 0.5;
            let x_a = sx.floor() as i32;
            let fx = sx - x_a as f32;
            let mut acc = [0.0f32; 3];
            for (dy, wy) in [(0, 1.0 - fy), (1, fy)] {
                for (dx, wx) in [(0, 1.0 - fx), (1, fx)] {
                    let px = x_a + dx;
                    let py = y_a + dy;
                    if px < 0 || py < 0 || px >= fw || py >= fh { continue; }
                    let p = (py as usize * fw as usize + px as usize) * 4;
                    let wgt = wx * wy;
                    acc[0] += wgt * frame.bgra[p + 2] as f32;
                    acc[1] += wgt * frame.bgra[p + 1] as f32;
                    acc[2] += wgt * frame.bgra[p] as f32;
                }
            }
            let o = v * S + u;
            chw[o] = acc[0] / 255.0;
            chw[S * S + o] = acc[1] / 255.0;
            chw[2 * S * S + o] = acc[2] / 255.0;
        }
    }
    chw
}


use mausely_core::vision::PalmDetector;

fn crop_from_points(kp: &[[f32; 2]; 21], margin: f32) -> (f32, f32, f32) {
    let mut mn = [f32::MAX; 2];
    let mut mx = [f32::MIN; 2];
    for p in kp { mn[0]=mn[0].min(p[0]); mn[1]=mn[1].min(p[1]); mx[0]=mx[0].max(p[0]); mx[1]=mx[1].max(p[1]); }
    let m = margin * (mx[0]-mn[0]).max(mx[1]-mn[1]);
    let (x1,y1,x2,y2) = (mn[0]-m, mn[1]-m, mx[0]+m, mx[1]+m);
    let side = (x2-x1).max(y2-y1);
    let (cx, cy) = ((x1+x2)*0.5, (y1+y2)*0.5);
    (cx-side*0.5, cy-side*0.5, side)
}

struct Out { kp: [[f32; 2]; 21], joints: [[f32; 3]; 21], params: [f32; 39] }

fn run(mh: &mano::Mano, net: &mut mobilehand::MobileHand, frame: &Frame, c: (f32, f32, f32)) -> Out {
    let chw = crop_chw(frame, c.0, c.1, c.2);
    let params = net.run(&chw).unwrap();
    let joints = mh.joints(&params);
    let kp224 = mano::keypoints_2d(&joints, &params);
    let mut kp = [[0.0f32; 2]; 21];
    for i in 0..21 { kp[i] = [c.0 + kp224[i][0] / S as f32 * c.2, c.1 + kp224[i][1] / S as f32 * c.2]; }
    Out { kp, joints, params }
}

fn score(tag: &str, c: (f32,f32,f32), o: &Out, gt: &[[f32;2];21]) -> (f32, String) {
    let mut sum = 0.0f32; let mut mx = 0.0f32;
    for i in 0..21 {
        let d = ((o.kp[i][0]-gt[i][0]).powi(2) + (o.kp[i][1]-gt[i][1]).powi(2)).sqrt();
        sum += d; mx = mx.max(d);
    }
    let (probs, best) = gesture3d::classify(&o.joints);
    let best = best.unwrap_or(0);
    let mean = sum / 21.0;
    let s = format!("{tag:<26} crop ({:5.0},{:5.0},{:4.0})  mean {:5.1} max {:5.1}  {:<11} {:3.0}%", c.0, c.1, c.2, mean, mx, POSE_NAMES[best], probs[best]*100.0);
    println!("{s}");
    (mean, s)
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let data = std::path::PathBuf::from(&a[0]);
    let mh = mano::Mano::load(&data.join("mano_right.bin")).unwrap();
    let mut net = mobilehand::MobileHand::load(&data.join("mobilehand_net.onnx")).unwrap();
    let mut palm = PalmDetector::load(std::path::Path::new(&a[1])).unwrap();
    let frame = load_jpeg(std::path::Path::new(&a[2])).unwrap();
    let (fw, fh) = (frame.width as f32, frame.height as f32);
    let name = std::path::Path::new(&a[2]).file_name().unwrap().to_string_lossy().to_string();
    let gtline = std::fs::read_to_string(&a[3]).unwrap().lines().find(|l| l.starts_with(&name)).unwrap().to_string();
    let vals: Vec<f32> = gtline.split_whitespace().skip(1).map(|v| v.parse().unwrap()).collect();
    let mut gt = [[0.0f32;2];21];
    for i in 0..21 { gt[i] = [vals[i*2], vals[i*2+1]]; }
    println!("== {name} ({fw:.0}x{fh:.0})");
    // reference: GT crop (crop_hand on GT points)
    let gtc = crop_from_points(&gt, 0.25);
    let o_gt = run(&mh, &mut net, &frame, gtc);
    score("gt-crop (reference)", gtc, &o_gt, &gt);
    // full frame square
    let side = fw.max(fh);
    let full = ((fw - side) * 0.5, (fh - side) * 0.5, side);
    let o_full = run(&mh, &mut net, &frame, full);
    score("full", full, &o_full, &gt);
    // palm-box based
    let d = palm.detect(&frame, 0.5, 0.3).into_iter().next().unwrap();
    let p0 = d.kp[0]; let p2 = d.kp[2];
    let pl = ((p2.x-p0.x).powi(2)+(p2.y-p0.y).powi(2)).sqrt();
    let ux = (p2.x-p0.x)/pl; let uy = (p2.y-p0.y)/pl;
    let mut mn = [f32::MAX;2]; let mut mx = [f32::MIN;2];
    for i in [0usize,1,2,3,4,5,6] { mn[0]=mn[0].min(d.kp[i].x); mn[1]=mn[1].min(d.kp[i].y); mx[0]=mx[0].max(d.kp[i].x); mx[1]=mx[1].max(d.kp[i].y); }
    let (pcx, pcy) = ((mn[0]+mx[0])*0.5, (mn[1]+mx[1])*0.5);
    let mut best_box = (0f32, 0f32, 0f32, (0f32,f32::MAX));
    for &(k, sh) in &[(2.4f32,0.25f32),(2.8,0.35),(3.0,0.4),(3.2,0.45),(3.4,0.45),(3.6,0.5)] {
        let sd = k * pl;
        let c = (pcx + ux*sh*pl - sd*0.5, pcy + uy*sh*pl - sd*0.5, sd);
        let o = run(&mh, &mut net, &frame, c);
        let (m, _) = score(&format!("box k={k} sh={sh}"), c, &o, &gt);
        if m < best_box.3 .1 { best_box = (k, sh, 0.0, (m, 0.0)); let _ = best_box; }
    }
    // non-clamped box crops (outside of frame = black, as crop_hand pads)
    for &(k, sh) in &[(3.2f32,0.45f32),(3.4,0.45),(3.6,0.5)] {
        let sd = k * pl;
        let c = (pcx + ux*sh*pl - sd*0.5, pcy + uy*sh*pl - sd*0.5, sd);
        let o = run(&mh, &mut net, &frame, c);
        score(&format!("pad box k={k} sh={sh}"), c, &o, &gt);
    }
    // two pass: full -> crop_from_points(margin)
    for &m in &[0.25f32, 0.4, 0.6, 0.8] {
        let c2 = crop_from_points(&o_full.kp, m);
        let o2 = run(&mh, &mut net, &frame, c2);
        score(&format!("full->pts m={m}"), c2, &o2, &gt);
    }
    // two pass: box k=3.0 sh=0.4 -> crop_from_points(margin)
    let sd = 3.0 * pl;
    let cbox = (pcx + ux*0.4*pl - sd*0.5, pcy + uy*0.4*pl - sd*0.5, sd);
    let obox = run(&mh, &mut net, &frame, cbox);
    for &m in &[0.25f32, 0.4, 0.6, 0.8] {
        let c2 = crop_from_points(&obox.kp, m);
        let o2 = run(&mh, &mut net, &frame, c2);
        score(&format!("box3.0->pts m={m}"), c2, &o2, &gt);
    }
}
