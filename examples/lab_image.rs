//! Host check for the lab picture path (no Windows needed): palm detector box
//! -> 224 crop -> MobileHand -> MANO -> 2D keypoints -> PNG overlay.
//!
//! usage: cargo run --release --example lab_image -- <labdata> <palm.onnx> <image.jpg> [out.png]
#[path = "../src/lab/mano.rs"]
mod mano;
#[path = "../src/lab/mobilehand.rs"]
mod mobilehand;
#[path = "../src/lab/gesture3d.rs"]
mod gesture3d;

use mausely_core::gesture::POSE_NAMES;
use mausely_core::vision::{load_jpeg, Frame, PalmDetector};

const BONES: [(usize, usize); 21] = [
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10),
    (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18),
    (18, 19), (19, 20), (0, 17),
];

fn crop_chw(frame: &Frame, x0: f32, y0: f32, side: f32) -> Vec<f32> {
    const S: usize = 224;
    let fw = frame.width.max(1);
    let fh = frame.height.max(1);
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
                    let px = (x_a + dx).clamp(0, fw - 1) as usize;
                    let py = (y_a + dy).clamp(0, fh - 1) as usize;
                    let p = (py * fw as usize + px) * 4;
                    let wgt = wx * wy;
                    if p + 2 < frame.bgra.len() {
                        acc[0] += wgt * frame.bgra[p + 2] as f32;
                        acc[1] += wgt * frame.bgra[p + 1] as f32;
                        acc[2] += wgt * frame.bgra[p] as f32;
                    }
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

fn write_png(path: &str, w: usize, h: usize, rgb: &[u8]) {
    // minimal PNG writer (no compression: stored deflate blocks)
    fn crc32(data: &[u8]) -> u32 {
        let mut c = 0xffff_ffffu32;
        for &b in data {
            c ^= b as u32;
            for _ in 0..8 {
                c = if c & 1 != 0 { 0xedb8_8320 ^ (c >> 1) } else { c >> 1 };
            }
        }
        !c
    }
    fn chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        let mut buf = Vec::with_capacity(4 + data.len());
        buf.extend_from_slice(kind);
        buf.extend_from_slice(data);
        out.extend_from_slice(&buf);
        out.extend_from_slice(&crc32(&buf).to_be_bytes());
    }
    let mut raw = Vec::with_capacity(h * (1 + w * 3));
    for y in 0..h {
        raw.push(0);
        raw.extend_from_slice(&rgb[y * w * 3..(y + 1) * w * 3]);
    }
    let mut z = Vec::new();
    z.extend_from_slice(&[0x78, 0x01]);
    let mut i = 0usize;
    while i < raw.len() {
        let n = (raw.len() - i).min(65535);
        let last = if i + n >= raw.len() { 1u8 } else { 0 };
        z.push(last);
        z.extend_from_slice(&(n as u16).to_le_bytes());
        z.extend_from_slice(&(!(n as u16)).to_le_bytes());
        z.extend_from_slice(&raw[i..i + n]);
        i += n;
    }
    let mut s1 = 1u32; let mut s2 = 0u32;
    for &b in &raw { s1 = (s1 + b as u32) % 65521; s2 = (s2 + s1) % 65521; }
    z.extend_from_slice(&((s2 << 16) | s1).to_be_bytes());
    let mut png = vec![0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a];
    let mut ihdr = Vec::new();
    ihdr.extend_from_slice(&(w as u32).to_be_bytes());
    ihdr.extend_from_slice(&(h as u32).to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
    chunk(&mut png, b"IHDR", &ihdr);
    chunk(&mut png, b"IDAT", &z);
    chunk(&mut png, b"IEND", &[]);
    std::fs::write(path, png).unwrap();
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 3 {
        eprintln!("usage: lab_image <labdata> <palm.onnx> <image.jpg> [out.png]");
        std::process::exit(2);
    }
    let data = std::path::PathBuf::from(&args[0]);
    let palm_path = std::path::PathBuf::from(&args[1]);
    let img_path = std::path::PathBuf::from(&args[2]);
    let out_path = args.get(3).cloned().unwrap_or_else(|| "lab_overlay.png".into());

    let mh = mano::Mano::load(&data.join("mano_right.bin")).unwrap();
    let mut net = mobilehand::MobileHand::load(&data.join("mobilehand_net.onnx")).unwrap();
    let mut palm = PalmDetector::load(&palm_path).unwrap();
    let frame = load_jpeg(&img_path).unwrap();
    let fw = frame.width;
    let fh = frame.height;
    let dets = palm.detect(&frame, 0.5, 0.3);
    println!("image {}x{}, palms: {}", fw, fh, dets.len());
    let Some(d) = dets.first() else {
        println!("no palm");
        return;
    };
    let (w, h) = ((d.x2 - d.x1).abs(), (d.y2 - d.y1).abs());
    let (cx, cy) = ((d.x1 + d.x2) * 0.5, (d.y1 + d.y2) * 0.5);
    let mut side = w.max(h) * 1.9;
    side = side.max(32.0).min(fh as f32).min(fw as f32);
    let x0 = (cx - side * 0.5).clamp(0.0, (fw as f32 - side).max(0.0));
    let y0 = (cy - side * 0.5).clamp(0.0, (fh as f32 - side).max(0.0));
    println!("palm score {:.2} box ({:.0},{:.0})-({:.0},{:.0})  crop x0={:.0} y0={:.0} side={:.0}", d.score, d.x1, d.y1, d.x2, d.y2, x0, y0, side);
    for k in 0..7 { println!("  palmkp{k}: ({:.0},{:.0})", d.kp[k].x, d.kp[k].y); }
    let chw = crop_chw(&frame, x0, y0, side);
    let params = net.run(&chw).unwrap();
    let joints = mh.joints(&params);
    let palm_mm = mano::palm_mm(&joints);
    let kp224 = mano::keypoints_2d(&joints, &params);
    let mut kp = [[0.0f32; 2]; 21];
    for i in 0..21 {
        kp[i] = [x0 + kp224[i][0] / 224.0 * side, y0 + kp224[i][1] / 224.0 * side];
    }
    let s = params[0];
    let mn = (0..21).fold([f32::MAX; 2], |m, i| [m[0].min(kp224[i][0]), m[1].min(kp224[i][1])]);
    let mx = (0..21).fold([f32::MIN; 2], |m, i| [m[0].max(kp224[i][0]), m[1].max(kp224[i][1])]);
    println!("params scale {s:.3} tx {:.2} ty {:.2}  palm {palm_mm:.1} mm", params[1], params[2]);
    println!("kp224 bbox x {:.1}..{:.1}  y {:.1}..{:.1}  (wrist {:.1},{:.1})", mn[0], mx[0], mn[1], mx[1], kp224[0][0], kp224[0][1]);
    let (probs, best) = gesture3d::classify(&joints);
    let best = best.unwrap_or(0);
    println!("gesture {} {:.0}%", POSE_NAMES[best], probs[best] * 100.0);
    for i in 0..21 {
        println!("  j{i:2}: img ({:6.1},{:6.1})  mm [{:7.1},{:7.1},{:7.1}]", kp[i][0], kp[i][1], joints[i][0], joints[i][1], joints[i][2]);
    }

    // overlay on the image
    let w = fw as usize;
    let h = fh as usize;
    let mut rgb = vec![0u8; w * h * 3];
    for i in 0..w * h {
        rgb[i * 3] = frame.bgra[i * 4 + 2];
        rgb[i * 3 + 1] = frame.bgra[i * 4 + 1];
        rgb[i * 3 + 2] = frame.bgra[i * 4];
    }
    let put = |rgb: &mut Vec<u8>, x: i32, y: i32, c: [u8; 3]| {
        if x >= 0 && y >= 0 && (x as usize) < w && (y as usize) < h {
            let o = (y as usize * w + x as usize) * 3;
            rgb[o] = c[0]; rgb[o + 1] = c[1]; rgb[o + 2] = c[2];
        }
    };
    let line = |rgb: &mut Vec<u8>, a: [f32; 2], b: [f32; 2], c: [u8; 3]| {
        let n = ((a[0] - b[0]).abs().max((a[1] - b[1]).abs())).ceil() as i32 + 1;
        for t in 0..=n.min(2000) {
            let f = t as f32 / n.max(1) as f32;
            let x = a[0] + (b[0] - a[0]) * f;
            let y = a[1] + (b[1] - a[1]) * f;
            for dy in -1..=1 { for dx in -1..=1 { put(rgb, x.round() as i32 + dx, y.round() as i32 + dy, c); } }
        }
    };
    // crop box (yellow)
    for t in 0..=(side as i32) {
        let (ax, ay) = (x0 as i32 + t, y0 as i32);
        let (bx, by) = (x0 as i32, y0 as i32 + t);
        put(&mut rgb, ax, ay, [255, 214, 64]); put(&mut rgb, bx, by, [255, 214, 64]);
        put(&mut rgb, (x0 + side) as i32, ay, [255, 214, 64]); put(&mut rgb, ax, (y0 + side) as i32, [255, 214, 64]);
        put(&mut rgb, bx, (y0 + side) as i32, [255, 214, 64]); put(&mut rgb, (x0 + side) as i32, by, [255, 214, 64]);
    }
    for &(a, b) in BONES.iter() { line(&mut rgb, kp[a], kp[b], [30, 170, 255]); }
    for i in 0..21 {
        let c = if i == 0 { [255, 0, 0] } else if i == 8 { [255, 255, 0] } else { [0, 255, 80] };
        for dy in -3..=3 { for dx in -3..=3 { put(&mut rgb, kp[i][0].round() as i32 + dx, kp[i][1].round() as i32 + dy, c); } }
    }
    write_png(&out_path, w, h, &rgb);
    println!("wrote {out_path}");
}
