//! Evaluate the lab pipeline variants against the MediaPipe hand landmarker.
//! usage: lab_eval <labdata> <models> <image.jpg | dir> [max]
#[path = "../src/lab/mano.rs"]
mod mano;
#[path = "../src/lab/mobilehand.rs"]
mod mobilehand;
#[path = "../src/lab/labcore.rs"]
mod labcore;

use mausely_core::classifier::GestureClassifier;
use mausely_core::features::compute_features;
use mausely_core::geometry::{Landmarks, Vec3};
use mausely_core::gesture::POSE_NAMES;
use mausely_core::vision::{load_jpeg, palm_to_roi, Frame, HandLandmarker, PalmDetector};

const S: usize = 224;
const BONES: [(usize, usize); 20] = [
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (0, 9), (9, 10),
    (10, 11), (11, 12), (0, 13), (13, 14), (14, 15), (15, 16), (0, 17), (17, 18),
    (18, 19), (19, 20),
];

fn crop_from_mp(mp: &[[f32; 2]; 21], margin: f32) -> (f32, f32, f32) {
    let mut mn = [f32::MAX; 2];
    let mut mx = [f32::MIN; 2];
    for p in mp {
        mn[0] = mn[0].min(p[0]); mn[1] = mn[1].min(p[1]);
        mx[0] = mx[0].max(p[0]); mx[1] = mx[1].max(p[1]);
    }
    let m = margin * (mx[0] - mn[0]).max(mx[1] - mn[1]);
    let (x1, y1, x2, y2) = (mn[0] - m, mn[1] - m, mx[0] + m, mx[1] + m);
    let side = (x2 - x1).max(y2 - y1);
    let (cx, cy) = ((x1 + x2) * 0.5, (y1 + y2) * 0.5);
    (cx - side * 0.5, cy - side * 0.5, side)
}

/// 4-parameter similarity fit: model 2D points (224 crop) -> target 2D image points.
/// returns [a, b, tx, ty] with x' = a*x - b*y + tx, y' = b*x + a*y + ty (Umeyama, no rotation reflection).
fn fit_similarity(src: &[[f32; 2]; 21], dst: &[[f32; 2]; 21]) -> [f32; 4] {
    let n = 21.0f32;
    let (mut sx, mut sy, mut dx, mut dy) = (0.0f32, 0.0, 0.0, 0.0);
    for i in 0..21 { sx += src[i][0]; sy += src[i][1]; dx += dst[i][0]; dy += dst[i][1]; }
    let (mx, my, qx, qy) = (sx / n, sy / n, dx / n, dy / n);
    let (mut num_a, mut num_b, mut den) = (0.0f32, 0.0, 0.0);
    for i in 0..21 {
        let (u, v) = (src[i][0] - mx, src[i][1] - my);
        let (p, q) = (dst[i][0] - qx, dst[i][1] - qy);
        num_a += u * p + v * q;
        num_b += u * q - v * p;
        den += u * u + v * v;
    }
    let den = den.max(1e-6);
    let a = num_a / den;
    let b = num_b / den;
    [a, b, qx - (a * mx - b * my), qy - (b * mx + a * my)]
}

fn render(frame: &Frame, out: &str, mp: &[[f32; 2]; 21], modj: &[[f32; 2]; 21], verts2d: &[[f32; 2]], faces: &[[u32; 3]]) {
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
    let line = |rgb: &mut Vec<u8>, a: [f32; 2], b: [f32; 2], c: [u8; 3], th: i32| {
        let n = ((a[0] - b[0]).abs().max((a[1] - b[1]).abs())).ceil() as i32 + 1;
        for step in 0..=n.min(4000) {
            let f = step as f32 / n as f32;
            let x = (a[0] + (b[0] - a[0]) * f).round() as i32;
            let y = (a[1] + (b[1] - a[1]) * f).round() as i32;
            if th <= 1 { put(rgb, x, y, c); } else { for dy in -th/2..=th/2 { for dx in -th/2..=th/2 { put(rgb, x + dx, y + dy, c); } } }
        }
    };
    for t in faces {
        for k in 0..3 { line(&mut rgb, verts2d[t[k] as usize], verts2d[t[(k + 1) % 3] as usize], [120, 150, 205], 1); }
    }
    for &(ia, ib) in BONES.iter() { line(&mut rgb, modj[ia], modj[ib], [255, 170, 40], 1); }
    for i in 0..21 {
        let (x, y) = (mp[i][0].round() as i32, mp[i][1].round() as i32);
        for dy in -4..=4 { for dx in -4..=4 { put(&mut rgb, x + dx, y + dy, [0, 230, 90]); } }
        let (x, y) = (modj[i][0].round() as i32, modj[i][1].round() as i32);
        for dy in -2..=2 { for dx in -2..=2 { put(&mut rgb, x + dx, y + dy, [255, 190, 40]); } }
    }
    write_png(out, w, h, &rgb);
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

struct Res {
    name: String,
    palm: usize,
    score: f32,
    presence: f32,
    handed: f32,
    ges: String,
    err_model: f32, // mean 2D error (palm units) model keypoints vs MP (after crop fit)
    err_raw: f32,   // raw model keypoints in image, no fit
    crop_model: f32,
    crop_mp: f32,
    palm_mm: f32,
    ms: f32,
}

fn eval_image(palm: &mut PalmDetector, lm: &mut HandLandmarker, mh: &mano::Mano, net: &mut mobilehand::MobileHand, cls: &GestureClassifier, path: &std::path::Path, out_dir: Option<&str>) -> Option<Res> {
    let frame = load_jpeg(path).ok()?;
    let (fw, fh) = (frame.width as f32, frame.height as f32);
    let t0 = std::time::Instant::now();
    let dets = palm.detect(&frame, 0.5, 0.3);
    let mut found: Option<(f32, f32, f32, f32, [[f32; 2]; 21], Landmarks)> = None;
    for d in &dets {
        let roi = palm_to_roi(d);
        if let Some(l) = lm.run(&frame, &roi) {
            if l.presence >= 0.5 {
                let mut mp = [[0.0f32; 2]; 21];
                for i in 0..21 { mp[i] = [l.image[i].x, l.image[i].y]; }
                found = Some((d.score, l.presence, l.handedness, 0.0, mp, l.world));
                break;
            }
        }
    }
    let (score, presence, handed, _, mp, world) = found?;
    let prob = cls.classify(&compute_features(&world));
    let best = (0..5).max_by(|&a, &b| prob[a].partial_cmp(&prob[b]).unwrap()).unwrap();
    // model crop: hand_crop (old) vs mp crop
    let d = &dets[0];
    let c_mp = crop_from_mp(&mp, 0.25);
    let mp_palm = (((mp[9][0] - mp[0][0]).powi(2) + (mp[9][1] - mp[0][1]).powi(2)).sqrt()).max(1.0);
    let run = |net: &mut mobilehand::MobileHand, mh: &mano::Mano, c: (f32, f32, f32)| {
        let chw = labcore::crop_chw(&frame, c.0, c.1, c.2);
        let params = net.run(&chw).unwrap();
        let (joints, verts) = mh.solve(&params);
        let k224 = mano::keypoints_2d(&joints, &params);
        let mut kimg = [[0.0f32; 2]; 21];
        for i in 0..21 { kimg[i] = [c.0 + k224[i][0] / S as f32 * c.2, c.1 + k224[i][1] / S as f32 * c.2]; }
        (params, joints, verts, kimg)
    };
    let err = |k: &[[f32; 2]; 21]| -> f32 { (0..21).map(|i| ((k[i][0]-mp[i][0]).powi(2)+(k[i][1]-mp[i][1]).powi(2)).sqrt()).sum::<f32>() / 21.0 / mp_palm };
    let (params, joints, verts, kimg) = run(net, mh, c_mp);
    // fit model 2D -> MP points
    let k224: [[f32; 2]; 21] = std::array::from_fn(|i| [(kimg[i][0]-c_mp.0)/c_mp.2*S as f32, (kimg[i][1]-c_mp.1)/c_mp.2*S as f32]);
    let sim = fit_similarity(&k224, &mp);
    let mut fitted = [[0.0f32; 2]; 21];
    for i in 0..21 { fitted[i] = [sim[0]*k224[i][0] - sim[1]*k224[i][1] + sim[2], sim[1]*k224[i][0] + sim[0]*k224[i][1] + sim[3]]; }
    let mut v2 = vec![[0.0f32; 2]; verts.len()];
    for (i, v) in verts.iter().enumerate() {
        let x = v[0] * params[0] + params[1]; let y = v[1] * params[0] + params[2];
        v2[i] = [sim[0]*x - sim[1]*y + sim[2], sim[1]*x + sim[0]*y + sim[3]];
    }
    if let Some(dir) = out_dir {
        let name = path.file_stem().unwrap().to_string_lossy();
        render(&frame, &format!("{dir}/ev_{name}.png"), &mp, &fitted, &v2, mh.faces());
    }
    Some(Res {
        name: path.file_stem().unwrap().to_string_lossy().to_string(),
        palm: dets.len(), score, presence, handed,
        ges: POSE_NAMES[best].to_string(),
        err_model: err(&fitted), err_raw: err(&kimg),
        crop_model: c_mp.2, crop_mp: c_mp.2, palm_mm: mano::palm_mm(&joints),
        ms: t0.elapsed().as_secs_f64() as f32 * 1000.0,
    })
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let data = std::path::PathBuf::from(&a[0]);
    let models = std::path::PathBuf::from(&a[1]);
    let target = std::path::PathBuf::from(&a[2]);
    let out_dir = a.get(3).filter(|s| s.as_str() != "-").map(|s| s.to_string());
    if let Some(d) = &out_dir { let _ = std::fs::create_dir_all(d); }
    let mh = mano::Mano::load(&data.join("mano_right.bin")).unwrap();
    let mut net = mobilehand::MobileHand::load(&data.join("mobilehand_net.onnx")).unwrap();
    let mut palm = PalmDetector::load(&models.join("palm_detection_mediapipe_2023feb.onnx")).unwrap();
    let mut lm = HandLandmarker::load(&models.join("handpose_estimation_mediapipe_2023feb.onnx")).unwrap();
    let cls = GestureClassifier::load(&models.join("gesture_mlp.onnx")).unwrap();
    let mut files: Vec<std::path::PathBuf> = if target.is_dir() {
        let mut v: Vec<_> = std::fs::read_dir(&target).unwrap().filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.extension().map(|e| e == "jpg" || e == "png").unwrap_or(false)).collect();
        v.sort(); v
    } else { vec![target.clone()] };
    let max: usize = a.get(4).and_then(|s| s.parse().ok()).unwrap_or(usize::MAX);
    files.truncate(max);
    let mut res = Vec::new();
    for p in &files {
        match eval_image(&mut palm, &mut lm, &mh, &mut net, &cls, p, out_dir.as_deref()) {
            Some(r) => { println!("{}: palm {} gest {} err_raw {:.2} err_model {:.2} crop {:.0}/{:.0} palm {:.0}mm {:.0}ms", r.name, r.palm, r.ges, r.err_raw, r.err_model, r.crop_model, r.crop_mp, r.palm_mm, r.ms); res.push(r); }
            None => println!("{}: no hand", p.file_stem().unwrap().to_string_lossy()),
        }
    }
    if !res.is_empty() {
        let n = res.len() as f32;
        let mean = |f: &dyn Fn(&Res) -> f32| res.iter().map(f).sum::<f32>() / n;
        println!("--- {} images with a hand: err_raw {:.2}, err_model_fit {:.2}, presence {:.2}", res.len(), mean(&|r| r.err_raw), mean(&|r| r.err_model), mean(&|r| r.presence));
    }
    let _ = (BONES, out_dir);
}
