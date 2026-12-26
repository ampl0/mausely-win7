//! mausely-lab — small test GUI for light, non-MediaPipe 3D hand models.
//!
//! Pipeline in this EXE (all pure Rust, no Python, no DLL):
//!   camera / photo -> MediaPipe palm detector + hand landmark model (tract)
//!   -> 21 accurate 2D hand points (the same model as the main mausely app)
//!   -> tight 224x224 crop around those 21 points (left hand: mirrored crop)
//!   -> MobileHand ONNX (tract) -> 39 MANO params
//!   -> MANO joints + 778 mesh vertices in Rust (src/lab/mano.rs)
//!   -> the mesh is fitted (scale + rotation + shift) onto the 21 points,
//!      so it sits on the real hand instead of floating in the air
//!   -> gestures: the main app classifier on the landmark model's world
//!      points (5 classes) + 6 geometric signs, or `gesture_model.bin`
//!      from mausely-train when one is present.
//!
//! Not in the main app: this is a test bench for the experimental branch
//! `experimental/3d-non-mediapipe`.
//!
//! Needs next to the EXE (or given with flags):
//!   models\palm_detection_mediapipe_2023feb.onnx   (hand box)
//!   models\handpose_estimation_mediapipe_2023feb.onnx (21 hand points)
//!   mobilehand_net.onnx    (exported by experiments/.../run_mobilehand.py)
//!   mano_right.bin         (exported by experiments/.../export_lab_data.py)
//!
//! Usage:
//!   mausely-lab                          live camera 0
//!   mausely-lab --camera 1
//!   mausely-lab --image testimages\fist.jpg
//!   mausely-lab --models models --data .
//! ESC or the close button quits.

fn main() {
    #[cfg(windows)]
    win_main();
    #[cfg(not(windows))]
    {
        eprintln!("mausely-lab needs Windows (Win32 GUI + camera).");
        std::process::exit(1);
    }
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
mod lab {
    use std::ffi::c_void;
    use std::path::PathBuf;
    use std::time::Instant;

    use mausely_core::camera::Camera;
    use mausely_core::classifier::GestureClassifier;
    use mausely_core::features::compute_features;
    use mausely_core::geometric;
    use mausely_core::gesture::{refine_scroll_pinch, MODEL_POSES, NUM_POSES, POSE_NAMES};
    use mausely_core::vision::{load_jpeg, Frame, HandTracker, TrackerTimes};

    use crate::features3d;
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
    const WIN_H: i32 = 812;
    const VID: (i32, i32, i32, i32) = (12, 44, 640, 480);
    const PANEL_X: i32 = 668;

    const BONES: [(usize, usize); 21] = [
        (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10),
        (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18),
        (18, 19), (19, 20), (0, 17),
    ];

    struct Fonts { title: HFONT, bold: HFONT, small: HFONT, tiny: HFONT }

    struct State {
        model: MobileHand,
        mano: Mano,
        tracker: HandTracker,
        classifier: GestureClassifier,
        camera: Option<Camera>,
        photo: Option<Frame>,
        pub_err: Option<String>,
        fps: f32,
        model_ms: f32,
        mano_ms: f32,
        total_ms: f32,
        palm_mm: f32,
        handed: f32, // landmark model handedness: above 0.5 = right hand
        probs: [f32; NUM_POSES],
        pose_index: Option<usize>,
        hand: bool,
        crop: Option<(f32, f32, f32)>, // x0, y0, side in source pixels
        kp: [[f32; 2]; 21],
        mesh: Vec<[f32; 2]>, // 778 mesh vertices in source pixels
        learned: Option<Softmax>, // gesture_model.bin (from mausely-train)
        last: Instant,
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
        let mut rc = RECT { left: l, top: t, right: r, bottom: b };
        // FillRect is in user32; use GDI Rectangle with a null pen instead.
        let null_pen = GetStockObject(7); // NULL_PEN
        let old_pen = SelectObject(hdc, null_pen);
        Rectangle(hdc, rc.left, rc.top, rc.right, rc.bottom);
        SelectObject(hdc, old_pen);
        SelectObject(hdc, old);
        let _ = &mut rc;
        DeleteObject(br);
    }

    impl State {
        fn process(&mut self, frame: &Frame) {
            let t0 = Instant::now();
            let r = self.process_inner(frame);
            if let Err(e) = r { self.pub_err = Some(e); }
            self.total_ms = t0.elapsed().as_secs_f64() as f32 * 1000.0;
            let now = Instant::now();
            let dt = now.duration_since(self.last).as_secs_f32();
            self.last = now;
            if dt > 0.001 { self.fps = 0.9 * self.fps + 0.1 * (1.0 / dt); }
        }

        fn process_inner(&mut self, frame: &Frame) -> Result<(), String> {
            let fw = frame.width.max(1) as f32;
            // 1. 21 accurate hand points: MediaPipe palm detector + hand
            // landmark model with ROI tracking (same models as the main app).
            let mut times = TrackerTimes::default();
            let trk = self.tracker.process(frame, &mut times);
            let Some(lm) = trk.lm.as_ref().filter(|_| trk.valid) else {
                self.hand = false;
                self.crop = None;
                self.mesh.clear();
                self.probs = [0.0; NUM_POSES];
                self.pose_index = None;
                return Ok(());
            };
            let mp = labcore::points_2d(lm);
            self.kp = mp;
            self.handed = lm.handedness;
            // 2. Gestures from the landmark model's world points: the 5
            // classes of the main app classifier + 6 geometric signs.
            let mut probs = [0.0f32; NUM_POSES];
            let mut model_probs = self.classifier.classify(&compute_features(&lm.world));
            refine_scroll_pinch(&mut model_probs, &lm.world);
            probs[..MODEL_POSES].copy_from_slice(&model_probs);
            if let Some((gi, gconf)) = geometric::top(&geometric::classify(&lm.world)) {
                if gconf >= 0.5 {
                    for p in probs[..MODEL_POSES].iter_mut() {
                        *p = (*p * 0.05).min(0.05);
                    }
                    probs[MODEL_POSES + gi] = gconf;
                }
            }
            // 3. Tight 224x224 crop around the 21 points (MobileHand's training
            // crop). A left hand is cut from the mirrored picture, because
            // MobileHand knows right hands only.
            let right = lm.handedness >= 0.5;
            let flip = !right;
            let crop_pts = if flip { labcore::mirror_points(&mp, fw) } else { mp };
            let (x0, y0, side) = labcore::crop_from_points(&crop_pts, 0.25);
            self.crop = Some((x0, y0, side));
            let chw = labcore::crop_chw_mode(frame, x0, y0, side, flip);
            // 4. MobileHand ONNX -> 39 params.
            let tm = Instant::now();
            let params = self.model.run(&chw)?;
            self.model_ms = tm.elapsed().as_secs_f64() as f32 * 1000.0;
            // 5. MANO joints + mesh vertices in Rust (one LBS pass).
            let tj = Instant::now();
            let (joints, verts) = self.mano.solve(&params);
            self.mano_ms = tj.elapsed().as_secs_f64() as f32 * 1000.0;
            self.palm_mm = mano::palm_mm(&joints);
            // 6. Model 2D points in picture pixels, then a similarity fit
            // (scale + rotation + shift) onto the 21 accurate points. The
            // same transform moves the 778 mesh vertices, so the mesh is
            // glued to the real hand.
            let kp224 = mano::keypoints_2d(&joints, &params);
            let mut k_model = [[0.0f32; 2]; 21];
            for i in 0..21 {
                k_model[i] = labcore::to_image((x0, y0, side), kp224[i][0], kp224[i][1], fw, flip);
            }
            let sim = labcore::fit_similarity(&k_model, &mp);
            let (sc, tx, ty) = (params[0], params[1], params[2]);
            self.mesh.clear();
            self.mesh.reserve(verts.len());
            for v in &verts {
                let p = labcore::to_image((x0, y0, side), v[0] * sc + tx, v[1] * sc + ty, fw, flip);
                self.mesh.push(labcore::apply_sim(sim, p));
            }
            // 7. A gesture model learned with mausely-train (gesture_model.bin)
            // takes over when it exists and names the hand well.
            if let Some(m) = self.learned.as_ref() {
                if let Some(f) = features3d::features(&joints) {
                    let p = m.predict(&f);
                    let mut arr = [0.0f32; NUM_POSES];
                    for (i, v) in p.iter().enumerate().take(NUM_POSES) {
                        arr[i] = *v;
                    }
                    probs = arr;
                }
            }
            let best = (0..NUM_POSES).max_by(|&a, &b| probs[a].partial_cmp(&probs[b]).unwrap_or(std::cmp::Ordering::Equal));
            self.probs = probs;
            self.pose_index = best.filter(|&i| probs[i] > 0.05);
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

        // Left: picture.
        let (vx, vy, vw, vh) = VID;
        fill(mem, vx - 1, vy - 1, vx + vw + 1, vy + vh + 1, C_PANEL);
        let shown: Option<&Frame> = if let Some(p) = &st.photo {
            Some(p)
        } else {
            None
        };
        if let Some(f) = shown {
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

            // Crop box and skeleton (picture is mirrored on screen).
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
                // Mesh wireframe: all MANO triangles (thin, grey-blue), under
                // the skeleton. Needs faces from mano_right.bin (MNH2).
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
                let pen = CreatePen(PS_SOLID, 1, C_GREEN);
                let op = SelectObject(mem, pen);
                let ob = SelectObject(mem, null_br);
                for i in 0..21 {
                    let (x, y) = map(st.kp[i][0], st.kp[i][1]);
                    let col = if i == 8 { C_BOX } else { C_GREEN };
                    let pen2 = CreatePen(PS_SOLID, 2, col);
                    let op2 = SelectObject(mem, pen2);
                    Ellipse(mem, x - 4, y - 4, x + 4, y + 4);
                    SelectObject(mem, op2);
                    DeleteObject(pen2);
                }
                SelectObject(mem, ob);
                SelectObject(mem, op);
                DeleteObject(pen);
            }
        }

        // Title.
        text(mem, fonts.title, vx, 10, "mausely-lab  -  light 3D hand model test bench", C_TEXT);

        // Right panel.
        let px = PANEL_X;
        let mut y = 44;
        let line = |s: &str, color: u32, f: HFONT, y: &mut i32| {
            text(mem, f, px, *y, s, color);
            *y += 24;
        };
        line("MODEL: MediaPipe points + MobileHand 3D", C_ACCENT, fonts.bold, &mut y);
        line("21 points: MediaPipe hand landmark model", C_MUTED, fonts.tiny, &mut y);
        line("3D mesh: MobileHand 224x224 ONNX -> MANO", C_MUTED, fonts.tiny, &mut y);
        line("Mesh fitted onto the 21 points (on the hand)", C_MUTED, fonts.tiny, &mut y);
        y += 8;
        line(&format!("fps: {:.1}", st.fps), C_TEXT, fonts.small, &mut y);
        line(&format!("model: {:.1} ms   MANO: {:.2} ms", st.model_ms, st.mano_ms), C_TEXT, fonts.small, &mut y);
        line(&format!("frame total: {:.1} ms", st.total_ms), C_TEXT, fonts.small, &mut y);
        if st.learned.is_some() {
            line("gestures: YOUR trained model (gesture_model.bin)", C_ACCENT, fonts.tiny, &mut y);
        } else {
            line("gestures: main app classifier + geometric signs", C_MUTED, fonts.tiny, &mut y);
        }
        if st.hand {
            let side = if st.handed >= 0.5 { "right" } else { "left (mirrored)" };
            line(&format!("hand: {}   palm: {:.1} mm", side, st.palm_mm), C_GREEN, fonts.small, &mut y);
        } else {
            line("hand: not found (show your hand)", C_AMBER, fonts.small, &mut y);
        }
        if let Some(e) = &st.pub_err {
            line(&format!("error: {e}"), C_RED, fonts.tiny, &mut y);
        }
        y += 8;
        line("ALL GESTURES: listed live under the webcam", C_ACCENT, fonts.bold, &mut y);
        if st.learned.is_some() {
            line("names come from gesture_model.bin (mausely-train)", C_MUTED, fonts.tiny, &mut y);
        } else {
            line("5 model gestures + 6 geometric signs = 11", C_MUTED, fonts.tiny, &mut y);
        }
        text(mem, fonts.tiny, px, WIN_H - 52, "Blue lines: MANO hand mesh (778 points), fitted.", C_MUTED);
        text(mem, fonts.tiny, px, WIN_H - 36, "Green: 21 hand points from the landmark model.", C_MUTED);
        text(mem, fonts.tiny, px, WIN_H - 20, "ESC or close button quits.", C_MUTED);

        // All gestures live, right under the webcam: every defined gesture
        // (the 5 model classes + 6 geometric signs, or all names from
        // gesture_model.bin when the trained model is loaded).
        let lx = vx;
        let bars_title_y = vy + vh + 10;
        text(mem, fonts.bold, lx, bars_title_y, "ALL GESTURES - LIVE (every defined gesture, not only 5)", C_MUTED);
        let bar_x = lx + 170;
        let bar_w = 360;
        for i in 0..NUM_POSES {
            let row_y = bars_title_y + 22 + i as i32 * 22;
            let p = if st.hand { st.probs[i].clamp(0.0, 1.0) } else { 0.0 };
            let active = st.hand && st.pose_index == Some(i);
            let col = if active { C_TEXT } else { C_MUTED };
            text(mem, if active { fonts.bold } else { fonts.small }, lx + 4, row_y, POSE_NAMES[i], col);
            fill(mem, bar_x, row_y + 4, bar_x + bar_w, row_y + 15, rgb(52, 64, 78));
            let w = (p * bar_w as f32).round() as i32;
            if w >= 4 {
                let bc = if active { C_ACCENT } else { rgb(70, 100, 130) };
                fill(mem, bar_x, row_y + 4, bar_x + w, row_y + 15, bc);
            }
            let pct = if st.hand { format!("{:.0}%", p * 100.0) } else { "-".into() };
            text(mem, fonts.small, bar_x + bar_w + 10, row_y, &pct, col);
        }

        BitBlt(hdc, 0, 0, cw, ch, mem, 0, 0, SRCCOPY);
        SelectObject(mem, old_bmp);
        DeleteObject(bmp);
        DeleteDC(mem);
        EndPaint(hwnd, &ps);

    }

    pub fn run() {
        let args: Vec<String> = std::env::args().skip(1).collect();
        let mut camera_index: usize = 0;
        let mut image: Option<String> = None;
        let mut models = PathBuf::from("models");
        let mut data = PathBuf::from(".");
        let mut gestures: Option<PathBuf> = None;
        let mut i = 0;
        while i < args.len() {
            match args[i].as_str() {
                "--camera" => { camera_index = args.get(i + 1).and_then(|s| s.parse().ok()).unwrap_or(0); i += 2; }
                "--image" => { image = args.get(i + 1).cloned(); i += 2; }
                "--models" => { models = PathBuf::from(args.get(i + 1).cloned().unwrap_or_default()); i += 2; }
                "--data" => { data = PathBuf::from(args.get(i + 1).cloned().unwrap_or_default()); i += 2; }
                "--gestures" => { gestures = Some(PathBuf::from(args.get(i + 1).cloned().unwrap_or_default())); i += 2; }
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
        let classifier = GestureClassifier::load(&models.join("gesture_mlp.onnx"))
            .unwrap_or_else(|e| { eprintln!("gesture classifier: {e}"); std::process::exit(1); });
        let model = match MobileHand::load(&data.join("mobilehand_net.onnx")) {
            Ok(m) => m,
            Err(e) => { eprintln!("MobileHand: {e}"); std::process::exit(1); }
        };
        let mano = match Mano::load(&data.join("mano_right.bin")) {
            Ok(m) => m,
            Err(e) => { eprintln!("MANO: {e}"); std::process::exit(1); }
        };
        // Learned gesture model from mausely-train (optional): --gestures FILE,
        // else gesture_model.bin next to the data folder/current folder.
        let gpath = gestures.clone().unwrap_or_else(|| data.join("gesture_model.bin"));
        let gesture_model = if gpath.is_file() {
            match Softmax::load(&gpath) {
                Ok(m) => Some(m),
                Err(e) => { eprintln!("gestures: {e}"); None }
            }
        } else {
            None
        };
        let camera = if image.is_none() {
            match Camera::open(camera_index) {
                Ok(c) => Some(c),
                Err(e) => { eprintln!("camera: {e}"); std::process::exit(1); }
            }
        } else {
            None
        };
        let mut st = Box::new(State {
            model, mano, tracker, classifier, camera, photo: None, pub_err: None, fps: 0.0,
            model_ms: 0.0, mano_ms: 0.0, total_ms: 0.0, palm_mm: 0.0, handed: 0.5,
            probs: [0.0; NUM_POSES], pose_index: None,
            hand: false, crop: None, kp: [[0.0; 2]; 21], mesh: Vec::new(),
            learned: gesture_model, last: Instant::now(),
        });
        if let Some(p) = &image {
            match load_jpeg(std::path::Path::new(p)) {
                Ok(f) => {
                    st.process(&f);
                    st.fps = 1.0;
                    st.photo = Some(f);
                }
                Err(e) => { eprintln!("image: {e}"); std::process::exit(1); }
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
            let class_name = to_wide("MauselyLab");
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
            let ww = rc.right - rc.left;
            let wh = rc.bottom - rc.top;
            let title = to_wide("mausely-lab - light 3D hand model test bench");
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

    // The window procedure is outside `paint` (Rust cannot nest extern fns cleanly).
    unsafe extern "system" fn wnd_proc_entry(hwnd: HWND, msg: u32, wp: WPARAM, lp: LPARAM) -> LRESULT {
        use std::ptr::null_mut;
        match msg {
            WM_DESTROY => { PostQuitMessage(0); 0 }
            WM_PAINT => { paint(hwnd); 0 }
            WM_TIMER => {
                let st = &mut *STATE;
                if (GetAsyncKeyState(0x1B) as u16 & 0x8000) != 0 {
                    DestroyWindow(hwnd);
                    return 0;
                }
                if let Some(cam) = st.camera.as_mut() {
                    match cam.read() {
                        Ok(f) => {
                            st.photo = Some(f);
                            let f = (*st).photo.clone().unwrap();
                            st.process(&f);
                        }
                        Err(e) => { st.pub_err = Some(format!("camera: {e}")); }
                    }
                    InvalidateRect(hwnd, null_mut(), 0);
                }
                0
            }
            _ => DefWindowProcW(hwnd, msg, wp, lp),
        }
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
    lab::run();
}
