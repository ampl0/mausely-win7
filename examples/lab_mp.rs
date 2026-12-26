//! Crop from the 21 2D points of the MediaPipe hand landmarker (box only),
//! then MobileHand -> MANO -> gesture + 2D points.
//! usage: lab_mp <labdata> <models> <image.jpg> [out.png]
#[path = "../src/lab/mano.rs"]
mod mano;
#[path = "../src/lab/mobilehand.rs"]
mod mobilehand;
#[path = "../src/lab/gesture3d.rs"]
mod gesture3d;

use mausely_core::gesture::POSE_NAMES;
use mausely_core::vision::{load_jpeg, palm_to_roi, Frame, HandLandmarker, PalmDetector};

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

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let data = std::path::PathBuf::from(&a[0]);
    let models = std::path::PathBuf::from(&a[1]);
    let mh = mano::Mano::load(&data.join("mano_right.bin")).unwrap();
    let mut net = mobilehand::MobileHand::load(&data.join("mobilehand_net.onnx")).unwrap();
    let mut palm = PalmDetector::load(&models.join("palm_detection_mediapipe_2023feb.onnx")).unwrap();
    let mut lm = HandLandmarker::load(&models.join("handpose_estimation_mediapipe_2023feb.onnx")).unwrap();
    let frame = load_jpeg(std::path::Path::new(&a[2])).unwrap();
    let (fw, fh) = (frame.width as f32, frame.height as f32);
    let d = palm.detect(&frame, 0.5, 0.3).into_iter().next().unwrap();
    let roi = palm_to_roi(&d);
    let res = lm.run(&frame, &roi).unwrap();
    let mut mp = [[0.0f32; 2]; 21];
    for i in 0..21 { mp[i] = [res.image[i].x, res.image[i].y]; }
    println!("mp presence {:.2} palm {:.0} px (wrist {:.0},{:.0} -> midMCP {:.0},{:.0})",
        res.presence, ((mp[9][0]-mp[0][0]).powi(2)+(mp[9][1]-mp[0][1]).powi(2)).sqrt(), mp[0][0], mp[0][1], mp[9][0], mp[9][1]);
    let c = crop_from_points(&mp);
    let chw = crop_chw(&frame, c.0, c.1, c.2);
    let params = net.run(&chw).unwrap();
    let joints = mh.joints(&params);
    let kp224 = mano::keypoints_2d(&joints, &params);
    let mut kp = [[0.0f32; 2]; 21];
    for i in 0..21 { kp[i] = [c.0 + kp224[i][0] / S as f32 * c.2, c.1 + kp224[i][1] / S as f32 * c.2]; }
    let (probs, best) = gesture3d::classify(&joints);
    let best = best.unwrap_or(0);
    let proj_palm = ((kp[9][0]-kp[0][0]).powi(2)+(kp[9][1]-kp[0][1]).powi(2)).sqrt();
    let mp_palm = ((mp[9][0]-mp[0][0]).powi(2)+(mp[9][1]-mp[0][1]).powi(2)).sqrt();
    println!("{}: crop ({:.0},{:.0},{:.0}) s={:.3} tx={:.1} ty={:.1} palm {:.1} mm -> {} {:.0}% | proj palm {:.0} px vs mp {:.0} px",
        a[2], c.0, c.1, c.2, params[0], params[1], params[2], mano::palm_mm(&joints), POSE_NAMES[best], probs[best]*100.0, proj_palm, mp_palm);
    // anchor the model's 2D points on the MediaPipe points: uniform scale by palm length, shift so wrist/midMCP mid match
    let k = mp_palm / proj_palm.max(1e-3);
    let mut anc = [[0.0f32; 2]; 21];
    for i in 0..21 { anc[i] = [mp[0][0] + (kp[i][0]-kp[0][0])*k, mp[0][1] + (kp[i][1]-kp[0][1])*k]; }
    print!("  anchored kp:");
    for i in 0..21 { print!(" ({:.0},{:.0})", anc[i][0], anc[i][1]); }
    println!();
    let _ = (fw, fh);
    if let Some(out) = a.get(3) {
        // overlay: green = MediaPipe 21 points, blue = anchored MobileHand points
        let (w, h) = (frame.width as usize, frame.height as usize);
        let mut rgb = vec![0u8; w * h * 3];
        for i in 0..w * h {
            rgb[i * 3] = frame.bgra[i * 4 + 2]; rgb[i * 3 + 1] = frame.bgra[i * 4 + 1]; rgb[i * 3 + 2] = frame.bgra[i * 4];
        }
        let put = |rgb: &mut Vec<u8>, x: i32, y: i32, c: [u8; 3]| {
            if x >= 0 && y >= 0 && (x as usize) < w && (y as usize) < h {
                let o = (y as usize * w + x as usize) * 3;
                rgb[o] = c[0]; rgb[o + 1] = c[1]; rgb[o + 2] = c[2];
            }
        };
        for i in 0..21 {
            for dy in -3..=3 { for dx in -3..=3 { put(&mut rgb, mp[i][0].round() as i32+dx, mp[i][1].round() as i32+dy, [0, 255, 80]); } }
            for dy in -2..=2 { for dx in -2..=2 { put(&mut rgb, anc[i][0].round() as i32+dx, anc[i][1].round() as i32+dy, [60, 170, 255]); } }
        }
        write_png(out, w, h, &rgb);
        println!("wrote {out}");
    }
}

fn write_png(path: &str, w: usize, h: usize, rgb: &[u8]) {
    fn crc32(data: &[u8]) -> u32 {
        let mut c = 0xffff_ffffu32;
        for &b in data { c ^= b as u32; for _ in 0..8 { c = if c & 1 != 0 { 0xedb8_8320 ^ (c >> 1) } else { c >> 1 }; } }
        !c
    }
    fn chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        let mut buf = Vec::with_capacity(4 + data.len());
        buf.extend_from_slice(kind); buf.extend_from_slice(data);
        out.extend_from_slice(&buf); out.extend_from_slice(&crc32(&buf).to_be_bytes());
    }
    let mut raw = Vec::with_capacity(h * (1 + w * 3));
    for y in 0..h { raw.push(0); raw.extend_from_slice(&rgb[y * w * 3..(y + 1) * w * 3]); }
    let mut z = Vec::new(); z.extend_from_slice(&[0x78, 0x01]);
    let mut i = 0usize;
    while i < raw.len() {
        let n = (raw.len() - i).min(65535);
        let last = if i + n >= raw.len() { 1u8 } else { 0 };
        z.push(last); z.extend_from_slice(&(n as u16).to_le_bytes());
        z.extend_from_slice(&(!(n as u16)).to_le_bytes());
        z.extend_from_slice(&raw[i..i + n]); i += n;
    }
    let mut s1 = 1u32; let mut s2 = 0u32;
    for &b in &raw { s1 = (s1 + b as u32) % 65521; s2 = (s2 + s1) % 65521; }
    z.extend_from_slice(&((s2 << 16) | s1).to_be_bytes());
    let mut png = vec![0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a];
    let mut ihdr = Vec::new();
    ihdr.extend_from_slice(&(w as u32).to_be_bytes()); ihdr.extend_from_slice(&(h as u32).to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
    chunk(&mut png, b"IHDR", &ihdr); chunk(&mut png, b"IDAT", &z); chunk(&mut png, b"IEND", &[]);
    std::fs::write(path, png).unwrap();
}
