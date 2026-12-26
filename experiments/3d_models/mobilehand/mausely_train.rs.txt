//! mausely-train — teach the lab your own gestures on your own Windows PC.
//!
//! A small window: start the camera (or a set of photos), hold a gesture
//! and press a key from 1 to 9 / 0 / - to label the hand that the program
//! sees now. Every label stores the 63 3D features of the MobileHand joints
//! (palm frame, palm lengths) in `gesture_samples.txt`. Press T (or use
//! --train) to learn from the samples and write `gesture_model.bin`.
//! mausely-lab reads `gesture_model.bin` and then names gestures with the
//! learned model instead of the built-in 3D rule.
//!
//! All in pure Rust (no Python, no DLL), Windows 7 SP1. Win32 + GDI only.
//! Needs next to the EXE: models\palm_detection_mediapipe_2023feb.onnx,
//! mobilehand_net.onnx, mano_right.bin (same files as mausely-lab).
//!
//! Usage:
//!   mausely-train                          camera 0, keys below
//!   mausely-train --camera 1
//!   mausely-train --train                  no window: learn from the samples
//!   mausely-train --model out.bin          model path (default gesture_model.bin)
//!   mausely-train --samples in.txt         samples path (default gesture_samples.txt)
//!   mausely-train --image photo.jpg ...    start with photos (keys 1..9 work)
//!   mausely-train --models models --data .
//!
//! Keys (window):
//!   1..9, 0, -   save the current hand as gesture 1..11 (names below)
//!   T            learn from the samples -> gesture_model.bin
//!   Z            undo the last label
//!   C            clear all samples (asks two presses)
//!   R            reload the picture of the camera (hold still while holding a key)
//!   ESC          quit
//!
//! Gesture numbers:
//!   1 OPEN HAND  2 PINCH INDEX  3 PINCH MIDDLE  4 SCROLL  5 FIST
//!   6 THUMBS UP  7 THUMBS DOWN  8 ROCK  9 CALL ME  0 THREE  - FOUR

fn main() {
    #[cfg(not(windows))]
    {
        eprintln!("mausely-train needs Windows (Win32 GUI + camera).");
        eprintln!("The learning code is platform-independent: `cargo test learner` runs it here.");
        std::process::exit(1);
    }
    #[cfg(windows)]
    win_main();
}

#[cfg(windows)]
#[path = "../lab/mano.rs"]
mod mano;
#[cfg(windows)]
#[path = "../lab/mobilehand.rs"]
mod mobilehand;
#[cfg(windows)]
#[path = "../lab/features3d.rs"]
mod features3d;
#[cfg(windows)]
#[path = "../lab/learner.rs"]
mod learner;
#[cfg(windows)]
#[path = "../lab/labcore.rs"]
mod labcore;

#[cfg(windows)]
mod train {
    use std::ffi::c_void;
    use std::path::PathBuf;
    use std::time::Instant;

    use mausely_core::camera::Camera;
    use mausely_core::gesture::{NUM_POSES, POSE_NAMES};
    use mausely_core::vision::{load_jpeg, Frame, HandTracker, TrackerTimes};

    use crate::features3d::{self, NUM_FEATURES};
    use crate::labcore;
    use crate::learner::Softmax;
    use crate::mano::{self, Mano};
    use crate::mobilehand::MobileHand;

    type HWND = *mut c_void;
    type HINSTANCE = *mut c_void;
    type HCURSOR = *mut c_void;
    type HBRUSH = *mut c_void;
    type HFONT = *mut c_void;
    type HPEN = *mut c_void;
    type HBITMAP = *mut c_void;
    type HGDIOBJ = *mut c_void;
    type HDC = *mut c_void;
    type WPARAM = usize;
    type LPARAM = isize;
    type LRESULT = isize;
    type WNDPROC = unsafe extern "system" fn(HWND, u32, WPARAM, LPARAM) -> LRESULT;

    #[repr(C)]
    struct WNDCLASSEXW {
        cb_size: u32, style: u32, lpfn_wnd_proc: WNDPROC, cb_cls_extra: i32, cb_wnd_extra: i32,
        h_instance: HINSTANCE, h_icon: *mut c_void, h_cursor: HCURSOR, hbr_background: HBRUSH,
        lpsz_menu_name: *const u16, lpsz_class_name: *const u16, h_icon_sm: *mut c_void,
    }
    #[repr(C)]
    struct POINT { x: i32, y: i32 }
    #[repr(C)]
    struct RECT { left: i32, top: i32, right: i32, bottom: i32 }
    #[repr(C)]
    struct MSG { hwnd: HWND, message: u32, w_param: WPARAM, l_param: LPARAM, time: u32, pt: POINT }
    #[repr(C)]
    struct PAINTSTRUCT { hdc: HDC, f_erase: i32, rc_paint: RECT, f_restore: i32, f_inc_update: i32, rgb_reserved: [u8; 32] }
    #[repr(C)]
    struct BITMAPINFOHEADER {
        bi_size: u32, bi_width: i32, bi_height: i32, bi_planes: u16, bi_bit_count: u16,
        bi_compression: u32, bi_size_image: u32, bi_x_pels_per_meter: i32, bi_y_pels_per_meter: i32,
        bi_clr_used: u32, bi_clr_important: u32,
    }
    #[repr(C)]
    struct BITMAPINFO { bmi_header: BITMAPINFOHEADER, bmi_colors: [u32; 1] }

    #[link(name = "user32")]
    extern "system" {
        fn RegisterClassExW(wc: *const WNDCLASSEXW) -> u16;
        #[allow(clippy::too_many_arguments)]
        fn CreateWindowExW(ex_style: u32, class_name: *const u16, window_name: *const u16, style: u32,
            x: i32, y: i32, w: i32, h: i32, parent: HWND, menu: *mut c_void,
            instance: HINSTANCE, param: *mut c_void) -> HWND;
        fn DefWindowProcW(hwnd: HWND, msg: u32, wp: WPARAM, lp: LPARAM) -> LRESULT;
        fn ShowWindow(hwnd: HWND, cmd: i32) -> i32;
        fn UpdateWindow(hwnd: HWND) -> i32;
        fn DestroyWindow(hwnd: HWND) -> i32;
        fn GetMessageW(msg: *mut MSG, hwnd: HWND, min: u32, max: u32) -> i32;
        fn TranslateMessage(msg: *const MSG) -> i32;
        fn DispatchMessageW(msg: *const MSG) -> LRESULT;
        fn PostQuitMessage(code: i32);
        fn LoadCursorW(instance: HINSTANCE, name: *const u16) -> HCURSOR;
        fn GetClientRect(hwnd: HWND, rc: *mut RECT) -> i32;
        fn SetTimer(hwnd: HWND, id: usize, elapse: u32, func: *mut c_void) -> usize;
        fn InvalidateRect(hwnd: HWND, rc: *const RECT, erase: i32) -> i32;
        fn BeginPaint(hwnd: HWND, ps: *mut PAINTSTRUCT) -> HDC;
        fn EndPaint(hwnd: HWND, ps: *const PAINTSTRUCT) -> i32;
        fn DrawTextW(hdc: HDC, text: *const u16, len: i32, rc: *mut RECT, format: u32) -> i32;
        fn GetAsyncKeyState(vk: i32) -> i16;
    }
    #[link(name = "gdi32")]
    extern "system" {
        fn CreateCompatibleDC(hdc: HDC) -> HDC;
        fn CreateCompatibleBitmap(hdc: HDC, w: i32, h: i32) -> HBITMAP;
        fn SelectObject(hdc: HDC, obj: HGDIOBJ) -> HGDIOBJ;
        fn DeleteObject(obj: HGDIOBJ) -> i32;
        fn DeleteDC(hdc: HDC) -> i32;
        fn BitBlt(dst: HDC, x: i32, y: i32, w: i32, h: i32, src: HDC, sx: i32, sy: i32, rop: u32) -> i32;
        #[allow(clippy::too_many_arguments)]
        fn StretchDIBits(hdc: HDC, x: i32, y: i32, dw: i32, dh: i32, sx: i32, sy: i32, sw: i32, sh: i32,
            bits: *const c_void, bmi: *const BITMAPINFO, usage: u32, rop: u32) -> i32;
        fn CreateSolidBrush(color: u32) -> HBRUSH;
        fn CreatePen(style: i32, width: i32, color: u32) -> HPEN;
        #[allow(clippy::too_many_arguments)]
        fn CreateFontW(height: i32, width: i32, escapement: i32, orientation: i32, weight: i32,
            italic: u32, underline: u32, strike_out: u32, char_set: u32, out_precision: u32,
            clip_precision: u32, quality: u32, pitch_and_family: u32, face: *const u16) -> HFONT;
        fn SetBkMode(hdc: HDC, mode: i32) -> i32;
        fn SetTextColor(hdc: HDC, color: u32) -> u32;
        fn MoveToEx(hdc: HDC, x: i32, y: i32, old: *mut c_void) -> i32;
        fn LineTo(hdc: HDC, x: i32, y: i32) -> i32;
        fn Ellipse(hdc: HDC, l: i32, t: i32, r: i32, b: i32) -> i32;
        fn Rectangle(hdc: HDC, l: i32, t: i32, r: i32, b: i32) -> i32;
        fn GetStockObject(index: i32) -> HGDIOBJ;
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GetModuleHandleW(name: *const u16) -> HINSTANCE;
    }

    const WM_DESTROY: u32 = 2;
    const WM_PAINT: u32 = 15;
    const WM_TIMER: u32 = 0x0113;
    const WS_OVERLAPPED: u32 = 0;
    const WS_CAPTION: u32 = 0x00C0_0000;
    const WS_SYSMENU: u32 = 0x0008_0000;
    const WS_MINIMIZEBOX: u32 = 0x0002_0000;
    const SW_SHOW: i32 = 5;
    const DT_LEFT: u32 = 0;
    const DT_SINGLELINE: u32 = 0x20;
    const TRANSPARENT: i32 = 1;
    const SRCCOPY: u32 = 0x00CC_0020;
    const DIB_RGB_COLORS: u32 = 0;
    const BI_RGB: u32 = 0;
    const PS_SOLID: i32 = 0;
    const NULL_BRUSH: i32 = 5;
    const ANTIALIASED_QUALITY: u32 = 4;
    const DEFAULT_CHARSET: u32 = 1;
    const FW_NORMAL: i32 = 400;
    const FW_BOLD: i32 = 700;
    const IDC_ARROW: usize = 32512;

    const fn rgb(r: u32, g: u32, b: u32) -> u32 { r | (g << 8) | (b << 16) }
    const C_BG: u32 = rgb(16, 20, 26);
    const C_PANEL: u32 = rgb(25, 31, 40);
    const C_TEXT: u32 = rgb(233, 239, 246);
    const C_MUTED: u32 = rgb(145, 160, 176);
    const C_ACCENT: u32 = rgb(64, 170, 245);
    const C_GREEN: u32 = rgb(46, 190, 108);
    const C_RED: u32 = rgb(214, 72, 58);
    const C_AMBER: u32 = rgb(240, 170, 50);
    const C_BOX: u32 = rgb(255, 214, 64);
    const C_MESH: u32 = rgb(118, 148, 196);

    const WIN_W: i32 = 980;
    const WIN_H: i32 = 640;
    const VID: (i32, i32, i32, i32) = (12, 44, 640, 480);
    const PANEL_X: i32 = 668;

    const BONES: [(usize, usize); 21] = [
        (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10),
        (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18),
        (18, 19), (19, 20), (0, 17),
    ];
    const KEYS: [i32; 11] = [0x31, 0x32, 0x33, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x30, 0xBD];
    const VK_ESC: i32 = 0x1B;
    const VK_T: i32 = 0x54;
    const VK_Z: i32 = 0x5A;
    const VK_C: i32 = 0x43;

    struct Fonts { title: HFONT, bold: HFONT, small: HFONT, tiny: HFONT }

    struct Sample { f: [f32; NUM_FEATURES], y: usize }

    struct State {
        model: MobileHand,
        mano: Mano,
        tracker: HandTracker,
        camera: Option<Camera>,
        photo: Option<Frame>,
        photo_kp: Vec<[f32; 2]>,
        samples_path: PathBuf,
        model_path: PathBuf,
        samples: Vec<Sample>,
        cur: Option<[f32; NUM_FEATURES]>, // features of the hand in the last frame
        crop: Option<(f32, f32, f32)>,
        kp: [[f32; 2]; 21],
        mesh: Vec<[f32; 2]>,
        palm_mm: f32,
        hand: bool,
        fps: f32,
        model_ms: f32,
        last: Instant,
        msg: String,
        clear_armed: bool,
        keys_down: [bool; 11], // edge detect for the label keys
        // last frame's joints + params for samples
        last_j: [[f32; 3]; 21],
        last_p: Option<[f32; 39]>,
        err: Option<String>,
    }

    fn to_wide(s: &str) -> Vec<u16> { s.encode_utf16().collect() }

    unsafe fn make_font(px: i32, weight: i32) -> HFONT {
        let face = to_wide("Segoe UI");
        CreateFontW(-px, 0, 0, 0, weight, 0, 0, 0, DEFAULT_CHARSET, 0, 0, ANTIALIASED_QUALITY, 0, face.as_ptr())
    }
    unsafe fn text(hdc: HDC, font: HFONT, x: i32, y: i32, s: &str, color: u32) {
        let old = SelectObject(hdc, font);
        SetTextColor(hdc, color);
        let w = to_wide(s);
        let mut rc = RECT { left: x, top: y, right: x + 400, bottom: y + 24 };
        DrawTextW(hdc, w.as_ptr(), w.len() as i32, &mut rc, DT_LEFT | DT_SINGLELINE);
        SelectObject(hdc, old);
    }
    unsafe fn fill(hdc: HDC, l: i32, t: i32, r: i32, b: i32, color: u32) {
        let br = CreateSolidBrush(color);
        let old = SelectObject(hdc, br);
        let null_pen = GetStockObject(7); // NULL_PEN
        let old_pen = SelectObject(hdc, null_pen);
        Rectangle(hdc, l, t, r, b);
        SelectObject(hdc, old_pen);
        SelectObject(hdc, old);
        DeleteObject(br);
    }
    unsafe fn font_or(hdc: HDC, font: HFONT, x: i32, y: i32, s: &str, color: u32) {
        text(hdc, font, x, y, s, color);
    }
    unsafe fn text2(hdc: HDC, font: HFONT, x: i32, y: i32, s: &str, color: u32) {
        font_or(hdc, font, x, y, s, color);
    }
    unsafe fn text_line(hdc: HDC, font: HFONT, x: i32, y: &mut i32, s: &str, color: u32) {
        text2(hdc, font, x, *y, s, color);
        *y += 22;
    }

    impl State {
        fn load_samples(&mut self) {
            self.samples.clear();
            let Ok(s) = std::fs::read_to_string(&self.samples_path) else { return };
            for line in s.lines() {
                let mut it = line.split_whitespace();
                let Some(y) = it.next().and_then(|v| v.parse::<usize>().ok()) else { continue };
                if y >= NUM_POSES { continue; }
                let mut f = [0.0f32; NUM_FEATURES];
                let mut ok = true;
                for slot in f.iter_mut() {
                    match it.next().and_then(|v| v.parse::<f32>().ok()) {
                        Some(v) => *slot = v,
                        None => { ok = false; break; }
                    }
                }
                if ok && it.next().is_none() {
                    self.samples.push(Sample { f, y });
                }
            }
        }

        fn save_samples(&mut self) {
            let mut s = String::new();
            for sm in &self.samples {
                s.push_str(&sm.y.to_string());
                for v in &sm.f {
                    s.push(' ');
                    s.push_str(&format!("{v:.6}"));
                }
                s.push('\n');
            }
            if let Err(e) = std::fs::write(&self.samples_path, s) {
                self.err = Some(format!("samples: {e}"));
            }
        }

        fn counts(&self) -> [usize; NUM_POSES] {
            let mut c = [0usize; NUM_POSES];
            for s in &self.samples { c[s.y] += 1; }
            c
        }

        /// Learn from the samples and write the model file.
        fn train(&mut self) {
            if self.samples.is_empty() {
                self.msg = "no samples: hold a gesture and press a number key first".into();
                return;
            }
            let mut m = Softmax::new(NUM_FEATURES, NUM_POSES);
            let pairs: Vec<([f32; NUM_FEATURES], usize)> = self.samples.iter().map(|s| (s.f, s.y)).collect();
            let loss = m.train(&pairs, 400);
            let ok = match m.save(&self.model_path) {
                Ok(()) => format!("learned from {} samples (loss {:.3}) -> {}", self.samples.len(), loss, self.model_path.display()),
                Err(e) => format!("save model: {e}"),
            };
            self.msg = ok;
        }

        /// Add the hand of the last frame as a sample of class y.
        fn label(&mut self, y: usize) {
            if !self.hand || self.last_p.is_none() {
                self.msg = "no hand now: show your hand, then press the key again".into();
                return;
            }
            let Some(f) = features3d::features(&self.last_j) else {
                self.msg = "bad hand shape: try again".into();
                return;
            };
            self.samples.push(Sample { f, y });
            self.save_samples();
            let c = self.counts();
            self.msg = format!("saved as {} (samples: {} for this gesture, {} total) - press T to learn",
                POSE_NAMES[y], c[y], self.samples.len());
            let _ = self.last_p;
        }

        fn process(&mut self, frame: &Frame) {
            let t0 = Instant::now();
            if let Err(e) = self.process_inner(frame) {
                self.err = Some(e);
            }
            let now = Instant::now();
            let dt = now.duration_since(self.last).as_secs_f32();
            self.last = now;
            if dt > 0.001 { self.fps = 0.9 * self.fps + 0.1 * (1.0 / dt); }
            let _ = t0;
        }

        fn process_inner(&mut self, frame: &Frame) -> Result<(), String> {
            let fw = frame.width.max(1) as f32;
            // Same steps as mausely-lab: 21 accurate points from the MediaPipe
            // landmark model, tight crop, MobileHand -> MANO joints.
            let mut times = TrackerTimes::default();
            let trk = self.tracker.process(frame, &mut times);
            let Some(lm) = trk.lm.as_ref().filter(|_| trk.valid) else {
                self.hand = false;
                self.crop = None;
                self.cur = None;
                self.mesh.clear();
                return Ok(());
            };
            let mp = labcore::points_2d(lm);
            self.kp = mp;
            let flip = lm.handedness < 0.5; // left hand: mirrored crop
            let crop_pts = if flip { labcore::mirror_points(&mp, fw) } else { mp };
            let (x0, y0, side) = labcore::crop_from_points(&crop_pts, 0.25);
            self.crop = Some((x0, y0, side));
            let chw = labcore::crop_chw_mode(frame, x0, y0, side, flip);
            let tm = Instant::now();
            let params = self.model.run(&chw)?;
            self.model_ms = tm.elapsed().as_secs_f64() as f32 * 1000.0;
            let (joints, verts) = self.mano.solve(&params);
            self.palm_mm = mano::palm_mm(&joints);
            let kp224 = mano::keypoints_2d(&joints, &params);
            let mut k_model = [[0.0f32; 2]; 21];
            for i in 0..21 {
                k_model[i] = labcore::to_image((x0, y0, side), kp224[i][0], kp224[i][1], fw, flip);
            }
            let sim = labcore::fit_similarity(&k_model, &mp);
            let (sc, tx, ty) = (params[0], params[1], params[2]);
            self.mesh.clear();
            for v in &verts {
                let p = labcore::to_image((x0, y0, side), v[0] * sc + tx, v[1] * sc + ty, fw, flip);
                self.mesh.push(labcore::apply_sim(sim, p));
            }
            self.cur = features3d::features(&joints);
            self.last_j = joints;
            self.last_p = Some(params);
            self.hand = true;
            Ok(())
        }
    }

    static mut STATE: *mut State = std::ptr::null_mut();
    static mut FONTS: *mut Fonts = std::ptr::null_mut();
    static mut FLIP: *mut Vec<u8> = std::ptr::null_mut();

    unsafe fn paint(hwnd: HWND) {
        let st = &mut *STATE;
        let fonts = &*FONTS;
        let mut cr = RECT { left: 0, top: 0, right: 0, bottom: 0 };
        GetClientRect(hwnd, &mut cr);
        let (cw, ch) = (cr.right.max(1), cr.bottom.max(1));
        let mut ps: PAINTSTRUCT = std::mem::zeroed();
        let hdc = BeginPaint(hwnd, &mut ps);
        let mem = CreateCompatibleDC(hdc);
        let bmp = CreateCompatibleBitmap(hdc, cw, ch);
        let old_bmp = SelectObject(mem, bmp);
        SetBkMode(mem, TRANSPARENT);
        fill(mem, 0, 0, cw, ch, C_BG);

        let (vx, vy, vw, vh) = VID;
        fill(mem, vx - 1, vy - 1, vx + vw + 1, vy + vh + 1, C_PANEL);
        if let Some(f) = &st.photo {
            let fw = f.width.max(1);
            let fh = f.height.max(1);
            let flip = &mut *FLIP;
            let row = fw as usize * 4;
            flip.resize(row * fh as usize, 0);
            for y in 0..fh as usize {
                for x in 0..fw as usize {
                    let s = y * row + x * 4;
                    let d = y * row + (fw as usize - 1 - x) * 4;
                    flip[d..d + 4].copy_from_slice(&f.bgra[s..s + 4]);
                }
            }
            let bmi = BITMAPINFO {
                bmi_header: BITMAPINFOHEADER {
                    bi_size: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
                    bi_width: fw, bi_height: -fh, bi_planes: 1, bi_bit_count: 32,
                    bi_compression: BI_RGB, bi_size_image: 0, bi_x_pels_per_meter: 0,
                    bi_y_pels_per_meter: 0, bi_clr_used: 0, bi_clr_important: 0,
                },
                bmi_colors: [0],
            };
            StretchDIBits(mem, vx, vy, vw, vh, 0, 0, fw, fh, flip.as_ptr() as *const c_void, &bmi, DIB_RGB_COLORS, SRCCOPY);

            let map = |x: f32, y: f32| -> (i32, i32) {
                (
                    vx + ((1.0 - x / fw as f32) * vw as f32).round() as i32,
                    vy + ((y / fh as f32) * vh as f32).round() as i32,
                )
            };
            let null_br = GetStockObject(NULL_BRUSH);
            if let Some((x0, y0, side)) = st.crop {
                let pen = CreatePen(PS_SOLID, 1, C_BOX);
                let op = SelectObject(mem, pen);
                let ob = SelectObject(mem, null_br);
                let (ax, ay) = map(x0 + side, y0);
                let (bx, by) = map(x0, y0 + side);
                Rectangle(mem, ax, ay, bx, by);
                SelectObject(mem, ob);
                SelectObject(mem, op);
                DeleteObject(pen);
            }
            if st.hand {
                let faces = st.mano.faces();
                if !faces.is_empty() && st.mesh.len() == 778 {
                    let pen = CreatePen(PS_SOLID, 1, C_MESH);
                    let op = SelectObject(mem, pen);
                    for t in faces {
                        let (a, b, c) = (t[0] as usize, t[1] as usize, t[2] as usize);
                        for (i, j) in [(a, b), (b, c), (c, a)] {
                            let (x1, y1) = map(st.mesh[i][0], st.mesh[i][1]);
                            let (x2, y2) = map(st.mesh[j][0], st.mesh[j][1]);
                            MoveToEx(mem, x1, y1, std::ptr::null_mut());
                            LineTo(mem, x2, y2);
                        }
                    }
                    SelectObject(mem, op);
                    DeleteObject(pen);
                }
                let pen = CreatePen(PS_SOLID, 2, C_ACCENT);
                let op = SelectObject(mem, pen);
                for &(a, b) in BONES.iter() {
                    let (x1, y1) = map(st.kp[a][0], st.kp[a][1]);
                    let (x2, y2) = map(st.kp[b][0], st.kp[b][1]);
                    MoveToEx(mem, x1, y1, std::ptr::null_mut());
                    LineTo(mem, x2, y2);
                }
                SelectObject(mem, op);
                DeleteObject(pen);
                for i in 0..21 {
                    let (x, y) = map(st.kp[i][0], st.kp[i][1]);
                    let col = if i == 8 { C_BOX } else { C_GREEN };
                    let pen2 = CreatePen(PS_SOLID, 2, col);
                    let op2 = SelectObject(mem, pen2);
                    let ob = SelectObject(mem, null_br);
                    Ellipse(mem, x - 4, y - 4, x + 4, y + 4);
                    SelectObject(mem, ob);
                    SelectObject(mem, op2);
                    DeleteObject(pen2);
                }
            }
        }
        text(mem, fonts.title, vx, 10, "mausely-train  -  teach the lab your gestures", C_TEXT);

        let px = PANEL_X;
        let mut y = 44;
        text_line(mem, fonts.bold, px, &mut y, "HOW TO TEACH", C_ACCENT);
        text_line(mem, fonts.tiny, px, &mut y, "1. Hold a gesture in front of the camera.", C_MUTED);
        text_line(mem, fonts.tiny, px, &mut y, "2. Press its key 5 times (move the hand a bit).", C_MUTED);
        text_line(mem, fonts.tiny, px, &mut y, "3. Press T to learn from the samples.", C_MUTED);
        text_line(mem, fonts.tiny, px, &mut y, "4. Start mausely-lab: it uses gesture_model.bin.", C_MUTED);
        y += 8;
        let counts = st.counts();
        for i in 0..NUM_POSES {
            let key = match i {
                0 => "1", 1 => "2", 2 => "3", 3 => "4", 4 => "5", 5 => "6", 6 => "7",
                7 => "8", 8 => "9", 9 => "0", _ => "-",
            };
            let col = if counts[i] > 0 { C_TEXT } else { rgb(120, 132, 146) };
            text(mem, fonts.small, px, y, &format!("{key}  {}", POSE_NAMES[i]), col);
            text(mem, fonts.small, px + 200, y, &format!("{} samples", counts[i]), col);
            y += 22;
        }
        y += 6;
        if !st.msg.is_empty() {
            text_line(mem, fonts.tiny, px, &mut y, &st.msg, C_GREEN);
        }
        if let Some(e) = &st.err {
            text_line(mem, fonts.tiny, px, &mut y, &format!("error: {e}"), C_RED);
        }
        if st.hand {
            text_line(mem, fonts.tiny, px, &mut y, &format!("hand: found, palm {:.0} mm, model {:.1} ms", st.palm_mm, st.model_ms), C_GREEN);
        } else {
            text_line(mem, fonts.tiny, px, &mut y, "hand: not found", C_AMBER);
        }
        text(mem, fonts.tiny, px, WIN_H - 58, "Keys: 1..9 0 -  label  |  T train  |  Z undo  |  C clear", C_MUTED);
        text(mem, fonts.tiny, px, WIN_H - 42, "C twice clears all samples.  ESC quits.", C_MUTED);
        text(mem, fonts.tiny, px, WIN_H - 26, &format!("samples: {}", st.samples_path.display()), C_MUTED);

        BitBlt(hdc, 0, 0, cw, ch, mem, 0, 0, SRCCOPY);
        SelectObject(mem, old_bmp);
        DeleteObject(bmp);
        DeleteDC(mem);
        EndPaint(hwnd, &ps);
    }

    pub fn run() {
        let args: Vec<String> = std::env::args().skip(1).collect();
        let mut camera_index: usize = 0;
        let mut images: Vec<String> = Vec::new();
        let mut models = PathBuf::from("models");
        let mut data = PathBuf::from(".");
        let mut samples_path = PathBuf::from("gesture_samples.txt");
        let mut model_path = PathBuf::from("gesture_model.bin");
        let mut do_train = false;
        let mut i = 0;
        while i < args.len() {
            match args[i].as_str() {
                "--camera" => { camera_index = args.get(i + 1).and_then(|s| s.parse().ok()).unwrap_or(0); i += 2; }
                "--image" => { if let Some(s) = args.get(i + 1) { images.push(s.clone()); } i += 2; }
                "--models" => { models = PathBuf::from(args.get(i + 1).cloned().unwrap_or_default()); i += 2; }
                "--data" => { data = PathBuf::from(args.get(i + 1).cloned().unwrap_or_default()); i += 2; }
                "--samples" => { samples_path = PathBuf::from(args.get(i + 1).cloned().unwrap_or_default()); i += 2; }
                "--model" => { model_path = PathBuf::from(args.get(i + 1).cloned().unwrap_or_default()); i += 2; }
                "--train" => { do_train = true; i += 1; }
                _ => { i += 1; }
            }
        }
        let tracker = match HandTracker::load(
            &models.join("palm_detection_mediapipe_2023feb.onnx"),
            &models.join("handpose_estimation_mediapipe_2023feb.onnx"),
        ) {
            Ok(t) => t,
            Err(e) => { eprintln!("hand models: {e}"); std::process::exit(1); }
        };
        let model = match MobileHand::load(&data.join("mobilehand_net.onnx")) {
            Ok(m) => m,
            Err(e) => { eprintln!("MobileHand: {e}"); std::process::exit(1); }
        };
        let mano = match Mano::load(&data.join("mano_right.bin")) {
            Ok(m) => m,
            Err(e) => { eprintln!("MANO: {e}"); std::process::exit(1); }
        };
        let mut st = Box::new(State {
            model, mano, tracker, camera: None, photo: None, photo_kp: Vec::new(),
            samples_path, model_path, samples: Vec::new(), cur: None, crop: None,
            kp: [[0.0; 2]; 21], mesh: Vec::new(), palm_mm: 0.0, hand: false, fps: 0.0,
            model_ms: 0.0, last: Instant::now(), msg: String::new(), clear_armed: false,
            keys_down: [false; 11], last_j: [[0.0; 3]; 21], last_p: None, err: None,
        });
        st.load_samples();
        if do_train {
            st.train();
            if let Some(e) = &st.err { eprintln!("{e}"); }
            println!("{}", st.msg);
            return;
        }
        if !images.is_empty() {
            match load_jpeg(std::path::Path::new(&images[0])) {
                Ok(f) => {
                    st.process(&f);
                    st.photo = Some(f);
                }
                Err(e) => { eprintln!("image: {e}"); std::process::exit(1); }
            }
        } else {
            match Camera::open(camera_index) {
                Ok(c) => st.camera = Some(c),
                Err(e) => { eprintln!("camera: {e}"); std::process::exit(1); }
            }
        }
        let flip: Box<Vec<u8>> = Box::new(Vec::new());
        unsafe {
            let fonts = Box::new(Fonts {
                title: make_font(20, FW_BOLD), bold: make_font(14, FW_BOLD),
                small: make_font(13, FW_NORMAL), tiny: make_font(12, FW_NORMAL),
            });
            STATE = &mut *st;
            FONTS = &mut *(Box::into_raw(fonts));
            FLIP = Box::into_raw(flip);
            let hinst = GetModuleHandleW(std::ptr::null());
            let class_name = to_wide("MauselyTrain");
            let wc = WNDCLASSEXW {
                cb_size: std::mem::size_of::<WNDCLASSEXW>() as u32,
                style: 0, lpfn_wnd_proc: wnd_proc_entry, cb_cls_extra: 0, cb_wnd_extra: 0,
                h_instance: hinst, h_icon: std::ptr::null_mut(),
                h_cursor: LoadCursorW(std::ptr::null_mut(), IDC_ARROW as *const u16),
                hbr_background: CreateSolidBrush(C_BG), lpsz_menu_name: std::ptr::null(),
                lpsz_class_name: class_name.as_ptr(), h_icon_sm: std::ptr::null_mut(),
            };
            RegisterClassExW(&wc);
            let style = WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX;
            let mut rc = RECT { left: 0, top: 0, right: WIN_W, bottom: WIN_H };
            adjust_window_rect(&mut rc, style);
            let (ww, wh) = (rc.right - rc.left, rc.bottom - rc.top);
            let title = to_wide("mausely-train - teach the lab your gestures");
            let hwnd = CreateWindowExW(0, class_name.as_ptr(), title.as_ptr(), style, 40, 40, ww, wh,
                std::ptr::null_mut(), std::ptr::null_mut(), hinst, std::ptr::null_mut());
            if hwnd.is_null() { eprintln!("cannot create window"); std::process::exit(1); }
            SetTimer(hwnd, 1, 15, std::ptr::null_mut());
            ShowWindow(hwnd, SW_SHOW);
            UpdateWindow(hwnd);
            let mut msg: MSG = std::mem::zeroed();
            while GetMessageW(&mut msg, std::ptr::null_mut(), 0, 0) > 0 {
                TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
        }
    }

    unsafe extern "system" fn wnd_proc_entry(hwnd: HWND, msg: u32, wp: WPARAM, lp: LPARAM) -> LRESULT {
        use std::ptr::null_mut;
        match msg {
            WM_DESTROY => { PostQuitMessage(0); 0 }
            WM_PAINT => { paint(hwnd); 0 }
            WM_TIMER => {
                let st = &mut *STATE;
                // ESC quits; label keys store the hand of the last frame.
                if down(VK_ESC) {
                    DestroyWindow(hwnd);
                    return 0;
                }
                for (k, &vk) in KEYS.iter().enumerate() {
                    let d = down(vk);
                    if d && !st.keys_down[k] {
                        st.clear_armed = false;
                        st.label(k);
                    }
                    st.keys_down[k] = d;
                }
                if pressed(&mut KEY_T, VK_T) {
                    st.clear_armed = false;
                    st.train();
                }
                if pressed(&mut KEY_Z, VK_Z) {
                    st.clear_armed = false;
                    if st.samples.pop().is_some() {
                        st.save_samples();
                        st.msg = format!("last sample removed ({} left)", st.samples.len());
                    }
                }
                if pressed(&mut KEY_C, VK_C) {
                    if st.clear_armed {
                        st.samples.clear();
                        st.save_samples();
                        st.clear_armed = false;
                        st.msg = "all samples cleared".into();
                    } else {
                        st.clear_armed = true;
                        st.msg = "press C again to clear ALL samples".into();
                    }
                }
                if let Some(cam) = st.camera.as_mut() {
                    match cam.read() {
                        Ok(f) => {
                            st.photo = Some(f);
                            let f = (*st).photo.clone().unwrap();
                            st.process(&f);
                        }
                        Err(e) => { st.err = Some(format!("camera: {e}")); }
                    }
                }
                InvalidateRect(hwnd, null_mut(), 0);
                0
            }
            _ => DefWindowProcW(hwnd, msg, wp, lp),
        }
    }

    // Edge-detected extra keys (needed only for keys without a label).
    static mut KEY_T: bool = false;
    static mut KEY_Z: bool = false;
    static mut KEY_C: bool = false;

    unsafe fn down(vk: i32) -> bool {
        (GetAsyncKeyState(vk) as u16 & 0x8000) != 0
    }
    unsafe fn pressed(state: *mut bool, vk: i32) -> bool {
        let d = down(vk);
        let was = *state;
        *state = d;
        d && !was
    }

    unsafe fn adjust_window_rect(rc: *mut RECT, style: u32) {
        extern "system" {
            fn AdjustWindowRect(rc: *mut RECT, style: u32, menu: i32) -> i32;
        }
        AdjustWindowRect(rc, style, 0);
    }
}

#[cfg(windows)]
fn win_main() {
    train::run();
}
