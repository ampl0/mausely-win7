//! Native Win32/GDI GUI: live camera view, hand skeleton, gesture confidence,
//! control status and built-in instructions. Uses only Windows 7 APIs
//! (user32 + gdi32), so there is no extra DLL and no GPU requirement.
#![cfg(windows)]

use std::ffi::c_void;
use std::path::Path;
use std::sync::atomic::{AtomicPtr, Ordering};

use crate::live::{self, LiveHandle, Snapshot, POSE_NAMES};

type HWND = *mut c_void;
type HINSTANCE = *mut c_void;
type HICON = *mut c_void;
type HCURSOR = *mut c_void;
type HBRUSH = *mut c_void;
type HFONT = *mut c_void;
type HPEN = *mut c_void;
type HBITMAP = *mut c_void;
type HGDIOBJ = *mut c_void;
type HDC = *mut c_void;
type HMENU = *mut c_void;
type WPARAM = usize;
type LPARAM = isize;
type LRESULT = isize;
type WNDPROC = unsafe extern "system" fn(HWND, u32, WPARAM, LPARAM) -> LRESULT;

#[repr(C)]
struct WNDCLASSEXW {
    cb_size: u32,
    style: u32,
    lpfn_wnd_proc: WNDPROC,
    cb_cls_extra: i32,
    cb_wnd_extra: i32,
    h_instance: HINSTANCE,
    h_icon: HICON,
    h_cursor: HCURSOR,
    hbr_background: HBRUSH,
    lpsz_menu_name: *const u16,
    lpsz_class_name: *const u16,
    h_icon_sm: HICON,
}

#[repr(C)]
struct POINT {
    x: i32,
    y: i32,
}

#[repr(C)]
struct RECT {
    left: i32,
    top: i32,
    right: i32,
    bottom: i32,
}

#[repr(C)]
struct MSG {
    hwnd: HWND,
    message: u32,
    w_param: WPARAM,
    l_param: LPARAM,
    time: u32,
    pt: POINT,
}

#[repr(C)]
struct PAINTSTRUCT {
    hdc: HDC,
    f_erase: i32,
    rc_paint: RECT,
    f_restore: i32,
    f_inc_update: i32,
    rgb_reserved: [u8; 32],
}

#[repr(C)]
struct BITMAPINFOHEADER {
    bi_size: u32,
    bi_width: i32,
    bi_height: i32,
    bi_planes: u16,
    bi_bit_count: u16,
    bi_compression: u32,
    bi_size_image: u32,
    bi_x_pels_per_meter: i32,
    bi_y_pels_per_meter: i32,
    bi_clr_used: u32,
    bi_clr_important: u32,
}

#[repr(C)]
struct BITMAPINFO {
    bmi_header: BITMAPINFOHEADER,
    bmi_colors: [u32; 1],
}

#[link(name = "user32")]
extern "system" {
    fn RegisterClassExW(wc: *const WNDCLASSEXW) -> u16;
    fn CreateWindowExW(
        ex_style: u32,
        class_name: *const u16,
        window_name: *const u16,
        style: u32,
        x: i32,
        y: i32,
        w: i32,
        h: i32,
        parent: HWND,
        menu: HMENU,
        instance: HINSTANCE,
        param: *mut c_void,
    ) -> HWND;
    fn DefWindowProcW(hwnd: HWND, msg: u32, wp: WPARAM, lp: LPARAM) -> LRESULT;
    fn AdjustWindowRect(rc: *mut RECT, style: u32, menu: i32) -> i32;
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
    fn FillRect(hdc: HDC, rc: *const RECT, brush: HBRUSH) -> i32;
    fn DrawTextW(hdc: HDC, text: *const u16, len: i32, rc: *mut RECT, format: u32) -> i32;
    fn SetWindowTextW(hwnd: HWND, text: *const u16) -> i32;
    fn SendMessageW(hwnd: HWND, msg: u32, wp: WPARAM, lp: LPARAM) -> LRESULT;
    fn GetForegroundWindow() -> HWND;
    fn GetSystemMetrics(index: i32) -> i32;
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
    fn StretchDIBits(
        hdc: HDC,
        x: i32,
        y: i32,
        dw: i32,
        dh: i32,
        sx: i32,
        sy: i32,
        sw: i32,
        sh: i32,
        bits: *const c_void,
        bmi: *const BITMAPINFO,
        usage: u32,
        rop: u32,
    ) -> i32;
    fn CreateSolidBrush(color: u32) -> HBRUSH;
    fn CreatePen(style: i32, width: i32, color: u32) -> HPEN;
    #[allow(clippy::too_many_arguments)]
    fn CreateFontW(
        height: i32,
        width: i32,
        escapement: i32,
        orientation: i32,
        weight: i32,
        italic: u32,
        underline: u32,
        strike_out: u32,
        char_set: u32,
        out_precision: u32,
        clip_precision: u32,
        quality: u32,
        pitch_and_family: u32,
        face: *const u16,
    ) -> HFONT;
    fn SetBkMode(hdc: HDC, mode: i32) -> i32;
    fn SetTextColor(hdc: HDC, color: u32) -> u32;
    fn RoundRect(hdc: HDC, l: i32, t: i32, r: i32, b: i32, w: i32, h: i32) -> i32;
    fn Ellipse(hdc: HDC, l: i32, t: i32, r: i32, b: i32) -> i32;
    fn MoveToEx(hdc: HDC, x: i32, y: i32, old: *mut c_void) -> i32;
    fn LineTo(hdc: HDC, x: i32, y: i32) -> i32;
    fn GetStockObject(index: i32) -> HGDIOBJ;
}

#[link(name = "kernel32")]
extern "system" {
    fn GetModuleHandleW(name: *const u16) -> HINSTANCE;
    fn GetConsoleWindow() -> HWND;
    fn GetConsoleProcessList(list: *mut u32, count: u32) -> u32;
}

// ------------------------------------------------------------------ constants

const WS_OVERLAPPED: u32 = 0x0000_0000;
const WS_CAPTION: u32 = 0x00C0_0000;
const WS_SYSMENU: u32 = 0x0008_0000;
const WS_MINIMIZEBOX: u32 = 0x0002_0000;
const WS_VISIBLE: u32 = 0x1000_0000;
const WS_CHILD: u32 = 0x4000_0000;
const WS_TABSTOP: u32 = 0x0001_0000;
const BS_PUSHBUTTON: u32 = 0;
const CS_VREDRAW: u32 = 1;
const CS_HREDRAW: u32 = 2;
const SW_SHOW: i32 = 5;
const SW_HIDE: i32 = 0;

const WM_DESTROY: u32 = 2;
const WM_PAINT: u32 = 15;
const WM_CLOSE: u32 = 16;
const WM_ERASEBKGND: u32 = 20;
const WM_KEYDOWN: u32 = 0x0100;
const WM_COMMAND: u32 = 0x0111;
const WM_TIMER: u32 = 0x0113;
const WM_SETFONT: u32 = 0x0030;
const VK_ESCAPE: i32 = 0x1B;

const ID_TOGGLE: usize = 1;
const ID_EXIT: usize = 2;

const SM_CXSCREEN: i32 = 0;
const SM_CYSCREEN: i32 = 1;
const IDC_ARROW: usize = 32512;

const DT_LEFT: u32 = 0x0000;
const DT_CENTER: u32 = 0x0001;
const DT_VCENTER: u32 = 0x0004;
const DT_WORDBREAK: u32 = 0x0010;
const DT_SINGLELINE: u32 = 0x0020;
const DT_NOCLIP: u32 = 0x0100;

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

// Layout (client area).
const WIN_W: i32 = 1004;
const WIN_H: i32 = 628;
const VID_X: i32 = 14;
const VID_Y: i32 = 14;
const VID_W: i32 = 640;
const VID_H: i32 = 480;
const PANEL_L: i32 = 662;
const PANEL_T: i32 = 8;
const PANEL_R: i32 = 996;
const PANEL_B: i32 = 620;
const PX: i32 = 674;
const PW: i32 = 310;
const BTN_Y: i32 = 562;
const BTN_H: i32 = 36;

const fn rgb(r: u32, g: u32, b: u32) -> u32 {
    r | (g << 8) | (b << 16)
}
const C_BG: u32 = rgb(16, 20, 26);
const C_PANEL: u32 = rgb(27, 34, 43);
const C_PANEL2: u32 = rgb(44, 55, 69);
const C_TEXT: u32 = rgb(233, 239, 246);
const C_MUTED: u32 = rgb(145, 160, 176);
const C_ACCENT: u32 = rgb(64, 170, 245);
const C_GREEN: u32 = rgb(46, 190, 108);
const C_RED: u32 = rgb(214, 72, 58);
const C_AMBER: u32 = rgb(240, 170, 50);
const C_GRAY: u32 = rgb(72, 82, 96);
const C_BAR_BG: u32 = rgb(52, 64, 78);
const C_DOT: u32 = rgb(255, 214, 64);
const C_BONE: u32 = rgb(80, 220, 255);

/// Hand skeleton connections (MediaPipe 21 landmarks).
const BONES: [(usize, usize); 21] = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
];

// ------------------------------------------------------------------ GUI state

struct Fonts {
    title: HFONT,
    subtitle: HFONT,
    control: HFONT,
    label: HFONT,
    gesture: HFONT,
    body_bold: HFONT,
    small: HFONT,
    tiny: HFONT,
}

struct GuiState {
    handle: LiveHandle,
    btn_toggle: HWND,
    fonts: Fonts,
    flip: Vec<u8>,
    last_control: Option<bool>,
    last_esc: bool,
}

static STATE: AtomicPtr<GuiState> = AtomicPtr::new(std::ptr::null_mut());

fn to_wide(s: &str) -> Vec<u16> {
    s.encode_utf16().collect()
}

unsafe fn make_font(px: i32, weight: i32) -> HFONT {
    let face = to_wide("Segoe UI");
    CreateFontW(
        -px, 0, 0, 0, weight, 0, 0, 0, DEFAULT_CHARSET, 0, 0, ANTIALIASED_QUALITY, 0, face.as_ptr(),
    )
}

impl Fonts {
    unsafe fn new() -> Self {
        Self {
            title: make_font(25, FW_BOLD),
            subtitle: make_font(13, FW_NORMAL),
            control: make_font(19, FW_BOLD),
            label: make_font(12, FW_BOLD),
            gesture: make_font(24, FW_BOLD),
            body_bold: make_font(14, FW_BOLD),
            small: make_font(13, FW_NORMAL),
            tiny: make_font(12, FW_NORMAL),
        }
    }
}

// ------------------------------------------------------------------ drawing

unsafe fn fill_rect(hdc: HDC, l: i32, t: i32, r: i32, b: i32, color: u32) {
    let br = CreateSolidBrush(color);
    let rc = RECT { left: l, top: t, right: r, bottom: b };
    FillRect(hdc, &rc, br);
    DeleteObject(br);
}

unsafe fn fill_round(hdc: HDC, l: i32, t: i32, r: i32, b: i32, rad: i32, color: u32) {
    if r <= l || b <= t {
        return;
    }
    let br = CreateSolidBrush(color);
    let pen = CreatePen(PS_SOLID, 1, color);
    let old_br = SelectObject(hdc, br);
    let old_pen = SelectObject(hdc, pen);
    RoundRect(hdc, l, t, r, b, rad, rad);
    SelectObject(hdc, old_br);
    SelectObject(hdc, old_pen);
    DeleteObject(br);
    DeleteObject(pen);
}

unsafe fn outline_round(hdc: HDC, l: i32, t: i32, r: i32, b: i32, rad: i32, color: u32) {
    let null_br = GetStockObject(NULL_BRUSH);
    let pen = CreatePen(PS_SOLID, 1, color);
    let old_br = SelectObject(hdc, null_br);
    let old_pen = SelectObject(hdc, pen);
    RoundRect(hdc, l, t, r, b, rad, rad);
    SelectObject(hdc, old_br);
    SelectObject(hdc, old_pen);
    DeleteObject(pen);
}

unsafe fn draw_text_rect(hdc: HDC, font: HFONT, mut rc: RECT, s: &str, color: u32, format: u32) {
    let old = SelectObject(hdc, font);
    SetTextColor(hdc, color);
    let w = to_wide(s);
    DrawTextW(hdc, w.as_ptr(), w.len() as i32, &mut rc, format | DT_NOCLIP);
    SelectObject(hdc, old);
}

unsafe fn draw_text(hdc: HDC, font: HFONT, x: i32, y: i32, s: &str, color: u32) {
    let rc = RECT { left: x, top: y, right: x + 2000, bottom: y + 300 };
    draw_text_rect(hdc, font, rc, s, color, DT_LEFT | DT_SINGLELINE);
}

unsafe fn paint(hwnd: HWND, st: &mut GuiState, target: HDC) {
    let mut cr = RECT { left: 0, top: 0, right: 0, bottom: 0 };
    GetClientRect(hwnd, &mut cr);
    let w = cr.right - cr.left;
    let h = cr.bottom - cr.top;
    if w <= 0 || h <= 0 {
        return;
    }
    let mem = CreateCompatibleDC(target);
    let bmp = CreateCompatibleBitmap(target, w, h);
    let old_bmp = SelectObject(mem, bmp);
    SetBkMode(mem, TRANSPARENT);

    fill_rect(mem, 0, 0, w, h, C_BG);

    let snap = st.handle.snapshot();
    draw_panel(mem, st, &snap);
    draw_video(mem, st, &snap);
    draw_bars(mem, st, &snap);

    BitBlt(target, 0, 0, w, h, mem, 0, 0, SRCCOPY);
    SelectObject(mem, old_bmp);
    DeleteObject(bmp);
    DeleteDC(mem);
}

unsafe fn draw_video(hdc: HDC, st: &mut GuiState, snap: &Snapshot) {
    fill_rect(hdc, VID_X, VID_Y, VID_X + VID_W, VID_Y + VID_H, rgb(6, 8, 11));

    if let Some(frame) = &snap.frame {
        let fw = frame.width.max(1) as usize;
        let fh = frame.height.max(1) as usize;
        let row = fw * 4;
        if frame.bgra.len() >= row * fh {
            // Mirror the picture horizontally (like a mirror) so moving your hand
            // right on screen shows the hand moving right in the preview too.
            st.flip.resize(row * fh, 0);
            for y in 0..fh {
                let src = &frame.bgra[y * row..(y + 1) * row];
                let dst = &mut st.flip[y * row..(y + 1) * row];
                for x in 0..fw {
                    let s = x * 4;
                    let d = (fw - 1 - x) * 4;
                    dst[d..d + 4].copy_from_slice(&src[s..s + 4]);
                }
            }
            let scale = (VID_W as f32 / fw as f32).min(VID_H as f32 / fh as f32);
            let dw = (fw as f32 * scale).round() as i32;
            let dh = (fh as f32 * scale).round() as i32;
            let dx = VID_X + (VID_W - dw) / 2;
            let dy = VID_Y + (VID_H - dh) / 2;

            let bmi = BITMAPINFO {
                bmi_header: BITMAPINFOHEADER {
                    bi_size: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
                    bi_width: fw as i32,
                    bi_height: -(fh as i32), // top-down rows
                    bi_planes: 1,
                    bi_bit_count: 32,
                    bi_compression: BI_RGB,
                    bi_size_image: 0,
                    bi_x_pels_per_meter: 0,
                    bi_y_pels_per_meter: 0,
                    bi_clr_used: 0,
                    bi_clr_important: 0,
                },
                bmi_colors: [0],
            };
            StretchDIBits(
                hdc, dx, dy, dw, dh, 0, 0, fw as i32, fh as i32,
                st.flip.as_ptr() as *const c_void, &bmi, DIB_RGB_COLORS, SRCCOPY,
            );

            if snap.hand_valid {
                if let Some(lm) = &snap.landmarks {
                    let map = |i: usize| -> (i32, i32) {
                        let p = lm[i];
                        let px = dx as f32 + dw as f32 * (1.0 - p.x / fw as f32);
                        let py = dy as f32 + dh as f32 * (p.y / fh as f32);
                        (px.round() as i32, py.round() as i32)
                    };
                    let pen = CreatePen(PS_SOLID, 2, C_BONE);
                    let old_pen = SelectObject(hdc, pen);
                    for &(a, b) in BONES.iter() {
                        let (ax, ay) = map(a);
                        let (bx, by) = map(b);
                        MoveToEx(hdc, ax, ay, std::ptr::null_mut());
                        LineTo(hdc, bx, by);
                    }
                    SelectObject(hdc, old_pen);
                    DeleteObject(pen);

                    let dot = CreateSolidBrush(C_DOT);
                    let dot_pen = CreatePen(PS_SOLID, 1, C_DOT);
                    let old_br = SelectObject(hdc, dot);
                    let old_pen = SelectObject(hdc, dot_pen);
                    for i in 0..21 {
                        let (x, y) = map(i);
                        let r = if i == 0 { 5 } else { 4 };
                        Ellipse(hdc, x - r, y - r, x + r, y + r);
                    }
                    SelectObject(hdc, old_br);
                    SelectObject(hdc, old_pen);
                    DeleteObject(dot);
                    DeleteObject(dot_pen);
                }
            }

            // Hint when no hand is visible.
            if !snap.hand_valid && snap.error.is_none() {
                let msg = "Show your hand to the camera";
                let rc = RECT { left: dx + 20, top: dy + dh - 46, right: dx + dw - 20, bottom: dy + dh - 14 };
                fill_round(hdc, rc.left, rc.top, rc.right, rc.bottom, 8, C_PANEL);
                draw_text_rect(hdc, st.fonts.small, rc, msg, C_TEXT, DT_CENTER | DT_VCENTER | DT_SINGLELINE);
            }

            // Error banner over the video.
            if let Some(err) = &snap.error {
                let rc = RECT { left: VID_X + 12, top: VID_Y + VID_H - 92, right: VID_X + VID_W - 12, bottom: VID_Y + VID_H - 12 };
                fill_round(hdc, rc.left, rc.top, rc.right, rc.bottom, 8, rgb(70, 24, 22));
                draw_text_rect(hdc, st.fonts.small, RECT { left: rc.left + 10, top: rc.top + 6, right: rc.right - 10, bottom: rc.bottom - 6 }, err, C_TEXT, DT_CENTER | DT_WORDBREAK | DT_VCENTER);
            }

            // Corner badge: LIVE + fps.
            let badge = format!("LIVE  {:.0} fps", snap.fps);
            let rc = RECT { left: dx + 10, top: dy + 10, right: dx + 10 + 128, bottom: dy + 36 };
            fill_round(hdc, rc.left, rc.top, rc.right, rc.bottom, 8, rgb(10, 14, 18));
            draw_text_rect(hdc, st.fonts.tiny, rc, &badge, C_TEXT, DT_CENTER | DT_VCENTER | DT_SINGLELINE);
        }
    } else {
        // Loading / error screen.
        let (msg, color) = if let Some(err) = &snap.error {
            (err.clone(), rgb(255, 150, 140))
        } else {
            (format!("{}\n\nPlease wait...", snap.stage), C_TEXT)
        };
        let rc = RECT { left: VID_X + 40, top: VID_Y + 150, right: VID_X + VID_W - 40, bottom: VID_Y + VID_H - 60 };
        draw_text_rect(hdc, st.fonts.control, rc, &msg, color, DT_CENTER | DT_WORDBREAK | DT_VCENTER);
    }

    outline_round(hdc, VID_X - 1, VID_Y - 1, VID_X + VID_W + 1, VID_Y + VID_H + 1, 4, C_PANEL2);
}

unsafe fn draw_bars(hdc: HDC, st: &GuiState, snap: &Snapshot) {
    draw_text(hdc, st.fonts.label, VID_X + 4, 502, "GESTURE CONFIDENCE", C_MUTED);
    let best = if snap.hand_valid {
        (0..5).max_by(|&a, &b| snap.probs[a].partial_cmp(&snap.probs[b]).unwrap_or(std::cmp::Ordering::Equal)).unwrap_or(0)
    } else {
        255
    };
    let bx = VID_X + 126;
    let bw = 420;
    let y0 = 524;
    for i in 0..5 {
        let y = y0 + i as i32 * 18;
        let p = if snap.hand_valid { snap.probs[i].clamp(0.0, 1.0) } else { 0.0 };
        let active = i == best;
        let label_color = if active { C_TEXT } else { C_MUTED };
        draw_text(hdc, if active { st.fonts.body_bold } else { st.fonts.tiny }, VID_X + 4, y - 1, POSE_NAMES[i], label_color);
        fill_round(hdc, bx, y + 2, bx + bw, y + 13, 5, C_BAR_BG);
        let fill = (p * bw as f32).round() as i32;
        if fill >= 6 {
            let col = if active { C_ACCENT } else { rgb(70, 100, 130) };
            fill_round(hdc, bx, y + 2, bx + fill, y + 13, 5, col);
        }
        let pct = if snap.hand_valid { format!("{:.0}%", p * 100.0) } else { "-".to_string() };
        draw_text(hdc, st.fonts.tiny, bx + bw + 10, y - 1, &pct, label_color);
    }
}

unsafe fn draw_panel(hdc: HDC, st: &GuiState, snap: &Snapshot) {
    fill_round(hdc, PANEL_L, PANEL_T, PANEL_R, PANEL_B, 10, C_PANEL);

    draw_text(hdc, st.fonts.title, PX, 14, "Mausely Win7", C_TEXT);
    draw_text(hdc, st.fonts.subtitle, PX + 1, 48, "Hand-gesture mouse  -  camera + AI on your PC", C_MUTED);

    // Control state box.
    let (box_color, box_text) = if snap.error.is_some() {
        (C_RED, "ERROR")
    } else if snap.control_on {
        (C_GREEN, "CONTROL: ON")
    } else if snap.stage != "Running" && snap.stage != "Stopped" {
        (C_GRAY, "LOADING...")
    } else {
        (C_GRAY, "CONTROL: OFF (paused)")
    };
    fill_round(hdc, PX, 70, PX + PW, 112, 8, box_color);
    draw_text_rect(
        hdc, st.fonts.control,
        RECT { left: PX, top: 70, right: PX + PW, bottom: 112 },
        box_text, C_TEXT, DT_CENTER | DT_VCENTER | DT_SINGLELINE,
    );

    // Current gesture.
    draw_text(hdc, st.fonts.label, PX + 1, 124, "CURRENT GESTURE", C_MUTED);
    let (gesture, gcolor) = if snap.error.is_some() {
        ("ERROR".to_string(), C_RED)
    } else if !snap.hand_valid {
        ("No hand".to_string(), C_MUTED)
    } else {
        match snap.pose {
            Some(p) => (POSE_NAMES[p as usize].to_string(), C_ACCENT),
            None => ("-".to_string(), C_MUTED),
        }
    };
    draw_text(hdc, st.fonts.gesture, PX, 140, &gesture, gcolor);

    // Fist-hold progress bar (start / pause control).
    fill_round(hdc, PX, 172, PX + PW, 178, 3, C_BAR_BG);
    let fp = if snap.hand_valid { snap.fist_progress.clamp(0.0, 1.0) } else { 0.0 };
    if fp > 0.01 {
        let w = (PW as f32 * fp).round() as i32;
        if w >= 6 {
            fill_round(hdc, PX, 172, PX + w, 178, 3, if snap.control_on { C_AMBER } else { C_GREEN });
        }
    }

    // Live info.
    let hand_line = if snap.hand_valid { "Hand: detected" } else { "Hand: not detected" };
    let hand_color = if snap.hand_valid { C_GREEN } else { C_MUTED };
    draw_text(hdc, st.fonts.small, PX + 1, 188, hand_line, hand_color);
    let pose_prob = if snap.hand_valid { snap.probs.iter().cloned().fold(0.0f32, f32::max) * 100.0 } else { 0.0 };
    draw_text(
        hdc, st.fonts.small, PX + 1, 206,
        &format!("Speed: {:.1} fps    Gesture match: {:.0}%", snap.fps, pose_prob),
        C_TEXT,
    );
    draw_text(
        hdc, st.fonts.small, PX + 1, 224,
        &format!("Track: {:.0} ms (palm {:.0} + hand {:.0})", snap.palm_ms + snap.lm_ms, snap.palm_ms, snap.lm_ms),
        C_TEXT,
    );
    let (cam_line, cam_color) = if snap.error.is_some() {
        ("Camera: not working".to_string(), C_RED)
    } else if snap.stage == "Running" || snap.stage == "Stopped" {
        (format!("Camera #{} - {}x{} - {} frames", snap.camera_index, snap.width, snap.height, snap.frames), C_TEXT)
    } else {
        (snap.stage.clone(), C_AMBER)
    };
    draw_text(hdc, st.fonts.small, PX + 1, 242, &cam_line, cam_color);
    draw_text(
        hdc, st.fonts.small, PX + 1, 260,
        &format!("Cursor target: ({:.0}, {:.0})", snap.cursor.x, snap.cursor.y),
        C_MUTED,
    );

    fill_rect(hdc, PX, 286, PX + PW, 287, C_PANEL2);

    // Instructions.
    draw_text(hdc, st.fonts.label, PX + 1, 296, "HOW TO START", C_ACCENT);
    draw_text(hdc, st.fonts.small, PX + 1, 316, "Hold a FIST for 1 second to turn control ON.", C_TEXT);
    draw_text(hdc, st.fonts.small, PX + 1, 334, "Open hand moves the cursor. Ctrl+Alt+M toggles.", C_TEXT);
    draw_text(hdc, st.fonts.small, PX + 1, 352, "Green box = ON. Gray box = OFF (paused).", C_TEXT);

    draw_text(hdc, st.fonts.label, PX + 1, 380, "GESTURES", C_ACCENT);
    let lines = [
        "Open hand  -  move the cursor",
        "Thumb + index pinch  -  left click / drag",
        "Thumb + middle pinch  -  right click",
        "V sign  -  scroll",
        "Fist (1 s)  -  pause / resume",
        "ESC  -  close this window",
    ];
    for (i, line) in lines.iter().enumerate() {
        let color = if i == 5 { C_MUTED } else { C_TEXT };
        draw_text(hdc, st.fonts.small, PX + 1, 400 + i as i32 * 18, line, color);
    }
    draw_text(hdc, st.fonts.tiny, PX + 1, 514, "Mirrored view. Active area: middle of the picture.", C_MUTED);
    draw_text(hdc, st.fonts.tiny, PX + 1, 530, "You can also use the button below to toggle control.", C_MUTED);
}

// ------------------------------------------------------------------ window

unsafe fn hide_own_console() {
    let hwnd = GetConsoleWindow();
    if hwnd.is_null() {
        return;
    }
    let mut pids = [0u32; 2];
    let n = GetConsoleProcessList(pids.as_mut_ptr(), 2);
    // Only hide the console when this process is its only user (double-click start).
    if n == 1 {
        ShowWindow(hwnd, SW_HIDE);
    }
}

unsafe extern "system" fn wnd_proc(hwnd: HWND, msg: u32, wp: WPARAM, lp: LPARAM) -> LRESULT {
    let st_ptr = STATE.load(Ordering::Relaxed);
    match msg {
        WM_ERASEBKGND => 1,
        WM_PAINT => {
            let mut ps: PAINTSTRUCT = std::mem::zeroed();
            let hdc = BeginPaint(hwnd, &mut ps);
            if !st_ptr.is_null() {
                let st = &mut *st_ptr;
                paint(hwnd, st, hdc);
            }
            EndPaint(hwnd, &ps);
            0
        }
        WM_TIMER => {
            if !st_ptr.is_null() {
                let st = &mut *st_ptr;
                let snap = st.handle.snapshot();
                if st.last_control != Some(snap.control_on) {
                    st.last_control = Some(snap.control_on);
                    let label = if snap.control_on { "Turn control OFF" } else { "Turn control ON" };
                    let w = to_wide(label);
                    SetWindowTextW(st.btn_toggle, w.as_ptr());
                }
                let fg = GetForegroundWindow() == hwnd;
                let down = fg && (GetAsyncKeyState(VK_ESCAPE) as u16 & 0x8000) != 0;
                if down && !st.last_esc {
                    DestroyWindow(hwnd);
                    return 0;
                }
                st.last_esc = down;
                InvalidateRect(hwnd, std::ptr::null(), 0);
            }
            0
        }
        WM_COMMAND => {
            let id = wp & 0xFFFF;
            if !st_ptr.is_null() {
                let st = &mut *st_ptr;
                if id == ID_TOGGLE {
                    st.handle.request_toggle();
                } else if id == ID_EXIT {
                    DestroyWindow(hwnd);
                }
            }
            0
        }
        WM_KEYDOWN => {
            if wp == VK_ESCAPE as usize {
                DestroyWindow(hwnd);
            }
            0
        }
        WM_CLOSE => {
            DestroyWindow(hwnd);
            0
        }
        WM_DESTROY => {
            if !st_ptr.is_null() {
                let st = &mut *st_ptr;
                st.handle.stop_and_wait(1000);
            }
            PostQuitMessage(0);
            0
        }
        _ => DefWindowProcW(hwnd, msg, wp, lp),
    }
}

/// Open the GUI window and run the message loop until the user closes it.
pub fn run(models: &Path, camera_index: usize) {
    unsafe {
        hide_own_console();
        let hinst = GetModuleHandleW(std::ptr::null());

        let class_name = to_wide("MauselyWin7Gui");
        let wc = WNDCLASSEXW {
            cb_size: std::mem::size_of::<WNDCLASSEXW>() as u32,
            style: CS_HREDRAW | CS_VREDRAW,
            lpfn_wnd_proc: wnd_proc,
            cb_cls_extra: 0,
            cb_wnd_extra: 0,
            h_instance: hinst,
            h_icon: std::ptr::null_mut(),
            h_cursor: LoadCursorW(std::ptr::null_mut(), IDC_ARROW as *const u16),
            hbr_background: CreateSolidBrush(C_BG),
            lpsz_menu_name: std::ptr::null(),
            lpsz_class_name: class_name.as_ptr(),
            h_icon_sm: std::ptr::null_mut(),
        };
        RegisterClassExW(&wc);

        let style = WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX;
        let mut rc = RECT { left: 0, top: 0, right: WIN_W, bottom: WIN_H };
        AdjustWindowRect(&mut rc, style, 0);
        let ww = rc.right - rc.left;
        let wh = rc.bottom - rc.top;
        let x = ((GetSystemMetrics(SM_CXSCREEN) - ww) / 2).max(0);
        let y = ((GetSystemMetrics(SM_CYSCREEN) - wh) / 2).max(0);

        let handle = live::spawn(models.to_path_buf(), camera_index, false);
        let fonts = Fonts::new();

        let title = to_wide("Mausely Win7 - hand gesture mouse");
        let hwnd = CreateWindowExW(
            0, class_name.as_ptr(), title.as_ptr(), style, x, y, ww, wh,
            std::ptr::null_mut(), std::ptr::null_mut(), hinst, std::ptr::null_mut(),
        );
        if hwnd.is_null() {
            eprintln!("Cannot create the GUI window.");
            let mut handle = handle;
            handle.stop_and_wait(500);
            return;
        }

        let button_class = to_wide("BUTTON");
        let btn_toggle_label = to_wide("Turn control ON");
        let btn_toggle = CreateWindowExW(
            0, button_class.as_ptr(), btn_toggle_label.as_ptr(),
            WS_CHILD | WS_VISIBLE | WS_TABSTOP | BS_PUSHBUTTON,
            PX, BTN_Y, 206, BTN_H, hwnd, ID_TOGGLE as usize as HMENU, hinst, std::ptr::null_mut(),
        );
        let btn_exit_label = to_wide("Exit");
        let _btn_exit = CreateWindowExW(
            0, button_class.as_ptr(), btn_exit_label.as_ptr(),
            WS_CHILD | WS_VISIBLE | WS_TABSTOP | BS_PUSHBUTTON,
            PX + 218, BTN_Y, 92, BTN_H, hwnd, ID_EXIT as usize as HMENU, hinst, std::ptr::null_mut(),
        );
        SendMessageW(btn_toggle, WM_SETFONT, fonts.body_bold as usize, 1);
        SendMessageW(_btn_exit, WM_SETFONT, fonts.body_bold as usize, 1);

        let mut state = Box::new(GuiState {
            handle,
            btn_toggle,
            fonts,
            flip: Vec::new(),
            last_control: None,
            last_esc: false,
        });
        STATE.store(&mut *state as *mut GuiState, Ordering::SeqCst);

        SetTimer(hwnd, 1, 40, std::ptr::null_mut());
        ShowWindow(hwnd, SW_SHOW);
        UpdateWindow(hwnd);

        let mut msg: MSG = std::mem::zeroed();
        while GetMessageW(&mut msg, std::ptr::null_mut(), 0, 0) > 0 {
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }

        STATE.store(std::ptr::null_mut(), Ordering::SeqCst);
        state.handle.stop_and_wait(1000);
    }
}
