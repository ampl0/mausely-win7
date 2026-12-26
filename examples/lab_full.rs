//! Auto-crop test: run MobileHand on the whole frame (letterboxed square),
//! take its 21 2D points, apply crop_hand (bbox + 0.25 margin), run again.
//! usage: lab_full <labdata> <image.jpg> [outPrefix]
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

fn crop_from_points(kp: &[[f32; 2]; 21]) -> (f32, f32, f32) {
    let mut mn = [f32::MAX; 2];
    let mut mx = [f32::MIN; 2];
    for p in kp {
        mn[0] = mn[0].min(p[0]); mn[1] = mn[1].min(p[1]);
        mx[0] = mx[0].max(p[0]); mx[1] = mx[1].max(p[1]);
    }
    let m = 0.25 * (mx[0] - mn[0]).max(mx[1] - mn[1]);
    let (x1, y1, x2, y2) = (mn[0] - m, mn[1] - m, mx[0] + m, mx[1] + m);
    let side = (x2 - x1).max(y2 - y1);
    let (cx, cy) = ((x1 + x2) * 0.5, (y1 + y2) * 0.5);
    ((cx - side * 0.5).round(), (cy - side * 0.5).round(), side.round())
}

fn run(mh: &mano::Mano, net: &mut mobilehand::MobileHand, frame: &Frame, c: (f32, f32, f32))
    -> ([[f32; 2]; 21], [[f32; 3]; 21], [f32; 39], Vec<f32>)
{
    let chw = crop_chw(frame, c.0, c.1, c.2);
    let params = net.run(&chw).unwrap();
    let joints = mh.joints(&params);
    let kp224 = mano::keypoints_2d(&joints, &params);
    let mut kp = [[0.0f32; 2]; 21];
    for i in 0..21 {
        kp[i] = [c.0 + kp224[i][0] / S as f32 * c.2, c.1 + kp224[i][1] / S as f32 * c.2];
    }
    (kp, joints, params, chw)
}

fn report(tag: &str, c: (f32, f32, f32), kp: &[[f32; 2]; 21], j: &[[f32; 3]; 21], p: &[f32; 39]) -> String {
    let (probs, best) = gesture3d::classify(j);
    let best = best.unwrap_or(0);
    let x0 = kp.iter().map(|q| q[0]).fold(f32::MAX, f32::min);
    let x1 = kp.iter().map(|q| q[0]).fold(f32::MIN, f32::max);
    let y0 = kp.iter().map(|q| q[1]).fold(f32::MAX, f32::min);
    let y1 = kp.iter().map(|q| q[1]).fold(f32::MIN, f32::max);
    let s = format!("{tag}: crop ({:.0},{:.0},{:.0}) -> s={:.3} tx={:.1} ty={:.1} palm {:.1} {} {:.0}% kp x {:.0}..{:.0} y {:.0}..{:.0}\n",
        c.0, c.1, c.2, p[0], p[1], p[2], mano::palm_mm(j), POSE_NAMES[best], probs[best] * 100.0, x0, x1, y0, y1);
    print!("{s}");
    s
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let data = std::path::PathBuf::from(&a[0]);
    let mh = mano::Mano::load(&data.join("mano_right.bin")).unwrap();
    let mut net = mobilehand::MobileHand::load(&data.join("mobilehand_net.onnx")).unwrap();
    let frame = load_jpeg(std::path::Path::new(&a[1])).unwrap();
    let (fw, fh) = (frame.width as f32, frame.height as f32);
    let name = std::path::Path::new(&a[1]).file_name().unwrap().to_string_lossy().to_string();
    println!("{name} frame {fw:.0}x{fh:.0}");
    // whole frame as square around centre
    let side = fw.max(fh);
    let full = ((fw - side) * 0.5, (fh - side) * 0.5, side);
    let (kp1, j1, p1, _chw) = run(&mh, &mut net, &frame, full);
    report("full", full, &kp1, &j1, &p1);
    let mut c = crop_from_points(&kp1);
    for it in 0..4 {
        let (kp, j, p, chw) = run(&mh, &mut net, &frame, c);
        report(&format!("it{it}"), c, &kp, &j, &p);
        if a.len() > 2 && it == 0 {
            std::fs::write(format!("{}.f32", a[2]), chw.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        }
        c = crop_from_points(&kp);
    }
}
