//! Native Win32/GDI GUI: live camera view, hand skeleton, gesture confidence,
//! control status, settings, gesture-to-function assignment and fake-mouse
//! test mode. Uses only Windows 7 APIs (user32 + gdi32), so there is no extra
//! DLL and no GPU requirement.
#![cfg(windows)]

use std::ffi::c_void;
use std::path::Path;
use std::sync::atomic::{AtomicPtr, Ordering};

use mausely_core::geometry::Vec2;
use mausely_core::gesture::{Func, FUNC_NAMES};
use mausely_core::settings::PointerMode;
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

#[repr(C)]
struct SCROLLINFO {
    cb_size: u32,
    f_mask: u32,
    n_min: i32,
    n_max: i32,
    n_page: u32,
    n_pos: i32,
    n_track_pos: i32,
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
    fn SetWindowPos(hwnd: HWND, after: HWND, x: i32, y: i32, w: i32, h: i32, flags: u32) -> i32;
    fn SetLayeredWindowAttributes(hwnd: HWND, key: u32, alpha: u8, flags: u32) -> i32;
    fn SetScrollInfo(hwnd: HWND, bar: i32, info: *const SCROLLINFO, redraw: i32) -> i32;
    fn GetScrollInfo(hwnd: HWND, bar: i32, info: *mut SCROLLINFO) -> i32;
    fn SystemParametersInfoW(action: u32, param: u32, vparam: *mut c_void, win_ini: u32) -> i32;
}

#[link(name = "gdi32")]
extern "system" {
    fn CreateCompatibleDC(hdc: HDC) -> HDC;
    fn CreateCompatibleBitmap(hdc: HDC, w: i32, h: i32) -> HBITMAP;
    fn SelectObject(hdc: HDC, obj: HGDIOBJ) -> HGDIOBJ;
    fn DeleteObject(obj: HGDIOBJ) -> i32;
    fn DeleteDC(hdc: HDC) -> i32;
    fn BitBlt(dst: HDC, x: i32, y: i32, w: i32, h: i32, src: HDC, sx: i32, sy: i32, rop: u32) -> i32;
    fn SetViewportOrgEx(hdc: HDC, x: i32, y: i32, old: *mut POINT) -> i32;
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
const WS_THICKFRAME: u32 = 0x0004_0000;
const WS_MINIMIZEBOX: u32 = 0x0002_0000;
const WS_MAXIMIZEBOX: u32 = 0x0001_0000;
const WS_VISIBLE: u32 = 0x1000_0000;
const WS_CLIPCHILDREN: u32 = 0x0200_0000;
const WS_VSCROLL: u32 = 0x0020_0000;
const WS_CHILD: u32 = 0x4000_0000;
const WS_TABSTOP: u32 = 0x0001_0000;
const WS_POPUP: u32 = 0x8000_0000;
const BS_PUSHBUTTON: u32 = 0;
const CS_VREDRAW: u32 = 1;
const CS_HREDRAW: u32 = 2;
const SW_SHOW: i32 = 5;
const SW_HIDE: i32 = 0;

const WM_DESTROY: u32 = 2;
const WM_SIZE: u32 = 5;
const WM_PAINT: u32 = 15;
const WM_CLOSE: u32 = 16;
const WM_ERASEBKGND: u32 = 20;
const WM_KEYDOWN: u32 = 0x0100;
const WM_COMMAND: u32 = 0x0111;
const WM_TIMER: u32 = 0x0113;
const WM_VSCROLL: u32 = 0x0115;
const WM_SETFONT: u32 = 0x0030;
const WM_MOUSEWHEEL: u32 = 0x020A;
const WM_LBUTTONDOWN: u32 = 0x0201;
const VK_ESCAPE: i32 = 0x1B;

const WS_EX_LAYERED: u32 = 0x0008_0000;
const WS_EX_TRANSPARENT: u32 = 0x0000_0020;
const WS_EX_TOOLWINDOW: u32 = 0x0000_0080;
const WS_EX_TOPMOST: u32 = 0x0000_0008;
const WS_EX_NOACTIVATE: u32 = 0x0800_0000;
const LWA_COLORKEY: u32 = 1;
const SWP_NOSIZE: u32 = 0x0001;
const SWP_NOZORDER: u32 = 0x0004;
const SWP_NOACTIVATE: u32 = 0x0010;
const SWP_SHOWWINDOW: u32 = 0x0040;
const SB_VERT: i32 = 1;
const SIF_RANGE: u32 = 0x0001;
const SIF_PAGE: u32 = 0x0002;
const SIF_POS: u32 = 0x0004;
const SIF_TRACKPOS: u32 = 0x0010;
const SB_LINEUP: u32 = 0;
const SB_LINEDOWN: u32 = 1;
const SB_PAGEUP: u32 = 2;
const SB_PAGEDOWN: u32 = 3;
const SB_THUMBPOSITION: u32 = 4;
const SB_THUMBTRACK: u32 = 5;
const SB_TOP: u32 = 6;
const SB_BOTTOM: u32 = 7;
const SPI_GETWORKAREA: u32 = 0x30;

const ID_EXIT: usize = 2;
const ID_POINTER: usize = 3;
const ID_STAB_MINUS: usize = 4;
const ID_STAB_PLUS: usize = 5;
const ID_SPEED_MINUS: usize = 6;
const ID_SPEED_PLUS: usize = 7;
const ID_DEAD_MINUS: usize = 8;
const ID_DEAD_PLUS: usize = 9;
const ID_CAL: usize = 10;
const ID_RESET: usize = 11;
const ID_TEST: usize = 12;
const ID_PAUSE: usize = 13;
/// First ID of the five gesture-function buttons (OPEN HAND..FIST).
const ID_GEST_BASE: usize = 20;

const SM_CXSCREEN: i32 = 0;
const SM_CYSCREEN: i32 = 1;
const IDC_ARROW: usize = 32512;

const DT_LEFT: u32 = 0x0000;
const DT_CENTER: u32 = 0x0001;
const DT_RIGHT: u32 = 0x0002;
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

// Page layout (logical content; the window scrolls vertically when smaller).
// PAGE_H is chosen so the whole page fits a 768-pixel-high screen.
const PAGE_W: i32 = 1004;
const PAGE_H: i32 = 690;
const VID_X: i32 = 14;
const VID_Y: i32 = 14;
const VID_W: i32 = 640;
const VID_H: i32 = 480;
const BARS_LABEL_Y: i32 = 502;
const BARS_Y0: i32 = 524;
const PAUSE_X: i32 = 14;
const PAUSE_Y: i32 = 600;
const PAUSE_W: i32 = 176;
const PAUSE_H: i32 = 30;
const PANEL_L: i32 = 662;
const PANEL_T: i32 = 8;
const PANEL_R: i32 = 996;
const PANEL_B: i32 = 682;
const PX: i32 = 674;
const PW: i32 = 310;
const STATUS_Y: i32 = 68;
const STATUS_H: i32 = 46;
const CUR_LABEL_Y: i32 = 120;
const CUR_GESTURE_Y: i32 = 132;
const CUR_FUNC_Y: i32 = 162;
const PROGRESS_Y: i32 = 178;
const INFO_Y: i32 = 190;
const INFO_STEP: i32 = 18;
const DIV1_Y: i32 = 268;
const SET_LABEL_Y: i32 = 274;
const ROW_Y: i32 = 288;
const ROW_H: i32 = 28;
const ROW_BTN_H: i32 = 24;
const ROW_SMALL_W: i32 = 36;
const ROW_SMALL_DX: i32 = 234; // '-' button, relative to PX
const ROW_PLUS_DX: i32 = 274; // '+' button, relative to PX
const BTN_FULL_W: i32 = 310;
const BTN_HALF_W: i32 = 176;
const DIV2_Y: i32 = 462;
const GEST_LABEL_Y: i32 = 466;
const GEST_Y: i32 = 478;
const GEST_H: i32 = 26;
const GEST_BTN_DX: i32 = 102; // relative to PX
const GEST_BTN_W: i32 = 208;
const GEST_BTN_H: i32 = 21;
const HINT_Y: i32 = 612;
const EXIT_Y: i32 = 648;
const EXIT_H: i32 = 28;

/// Size of the fake-mouse circle window.
const DOT: i32 = 40;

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
/// Colour key of the fake-mouse overlay (transparent around the circle).
const C_KEY: u32 = rgb(255, 0, 255);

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

/// A child button with its position on the scrollable page.
struct ChildBtn {
    hwnd: HWND,
    x: i32,
    y: i32,
    w: i32,
    h: i32,
}

/// Buttons whose caption changes while running.
const LBL_PAUSE: usize = 0;
const LBL_POINTER: usize = 1;
const LBL_CAL: usize = 2;
const LBL_RESET: usize = 3;
const LBL_TEST: usize = 4;
const LBL_GEST0: usize = 5;
const NUM_LABELS: usize = 10;

struct GuiState {
    handle: LiveHandle,
    fonts: Fonts,
    flip: Vec<u8>,
    last_esc: bool,
    /// Fake-mouse circle window (shown only in test mode).
    overlay: HWND,
    overlay_shown: bool,
    /// Vertical scroll offset of the page in pixels.
    scroll_y: i32,
    btns: Vec<ChildBtn>,
    label_btns: [(HWND, usize); NUM_LABELS],
    last_labels: [String; NUM_LABELS],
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

/// The fake mouse: a ring with a dot in the middle. Its colour shows the state:
/// grey = control off, green = control on, blue = left button, red = right.
unsafe fn draw_circle_pointer(hdc: HDC, cx: i32, cy: i32, snap: &Snapshot) {
    let ring = if snap.left_down {
        C_ACCENT
    } else if snap.right_down {
        C_RED
    } else if snap.control_on {
        C_GREEN
    } else {
        C_GRAY
    };
    let null_br = GetStockObject(NULL_BRUSH);
    let pen = CreatePen(PS_SOLID, 3, ring);
    let old_br = SelectObject(hdc, null_br);
    let old_pen = SelectObject(hdc, pen);
    Ellipse(hdc, cx - 11, cy - 11, cx + 11, cy + 11);
    SelectObject(hdc, old_br);
    SelectObject(hdc, old_pen);
    DeleteObject(pen);

    let inner = if snap.left_down {
        C_ACCENT
    } else if snap.right_down {
        C_RED
    } else {
        C_TEXT
    };
    let br = CreateSolidBrush(inner);
    let ip = CreatePen(PS_SOLID, 1, inner);
    let old_br = SelectObject(hdc, br);
    let old_pen = SelectObject(hdc, ip);
    Ellipse(hdc, cx - 4, cy - 4, cx + 4, cy + 4);
    SelectObject(hdc, old_br);
    SelectObject(hdc, old_pen);
    DeleteObject(br);
    DeleteObject(ip);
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
    // Scroll the whole page: every draw call below uses page coordinates.
    SetViewportOrgEx(mem, 0, -st.scroll_y, std::ptr::null_mut());

    let snap = st.handle.snapshot();
    draw_panel(mem, st, &snap);
    if snap.test_mode {
        draw_test_screen(mem, st, &snap);
    } else {
        draw_video(mem, st, &snap);
    }
    draw_bars(mem, st, &snap);

    SetViewportOrgEx(mem, 0, 0, std::ptr::null_mut());
    BitBlt(target, 0, 0, w, h, mem, 0, 0, SRCCOPY);
    SelectObject(mem, old_bmp);
    DeleteObject(bmp);
    DeleteDC(mem);
}

/// Paint the small always-on-top fake-mouse circle.
unsafe fn paint_overlay(hdc: HDC, snap: &Snapshot) {
    fill_rect(hdc, 0, 0, DOT, DOT, C_KEY);
    draw_circle_pointer(hdc, DOT / 2, DOT / 2, snap);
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

            if snap.hand_valid && !snap.paused_video {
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

            // Active hand area: green while calibrating, faint outline otherwise.
            let region = snap.settings.region;
            let cal = snap.settings.calibrating;
            let rx0 = dx + (dw as f32 * region.x0).round() as i32;
            let ry0 = dy + (dh as f32 * region.y0).round() as i32;
            let rx1 = dx + (dw as f32 * region.x1).round() as i32;
            let ry1 = dy + (dh as f32 * region.y1).round() as i32;
            outline_round(hdc, rx0, ry0, rx1, ry1, 0, if cal { C_GREEN } else { rgb(70, 92, 118) });
            if cal {
                let dot_xy = |p: Vec2| -> (i32, i32) {
                    (dx + (dw as f32 * p.x).round() as i32, dy + (dh as f32 * p.y).round() as i32)
                };
                for (pt, col) in [(snap.cal_first, C_DOT), (snap.cal_second, C_GREEN)] {
                    if let Some(p) = pt {
                        let (x, y) = dot_xy(p);
                        fill_round(hdc, x - 7, y - 7, x + 7, y + 7, 14, col);
                        outline_round(hdc, x - 9, y - 9, x + 9, y + 9, 18, rgb(10, 14, 18));
                    }
                }
                if let Some(t) = snap.index_tip {
                    let (x, y) = dot_xy(t);
                    fill_round(hdc, x - 5, y - 5, x + 5, y + 5, 10, C_ACCENT);
                    outline_round(hdc, x - 7, y - 7, x + 7, y + 7, 14, C_TEXT);
                }
                let banner = if snap.cal_first.is_none() {
                    "CALIBRATION 1/2: put your index finger at one corner of your working area"
                } else {
                    "CALIBRATION 2/2: move your index finger to the opposite corner"
                };
                let rc = RECT { left: dx + 12, top: dy + dh - 54, right: dx + dw - 12, bottom: dy + dh - 12 };
                fill_round(hdc, rc.left, rc.top, rc.right, rc.bottom, 8, rgb(18, 50, 32));
                draw_text_rect(
                    hdc, st.fonts.small,
                    RECT { left: rc.left + 10, top: rc.top + 4, right: rc.right - 10, bottom: rc.bottom - 4 },
                    banner, C_TEXT, DT_CENTER | DT_WORDBREAK | DT_VCENTER,
                );
            }

            // Hint when no hand is visible.
            if !snap.hand_valid && snap.error.is_none() && !cal && !snap.paused_video {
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

            // Corner badge: LIVE (or PAUSED) + fps.
            let badge = if snap.paused_video {
                "PAUSED".to_string()
            } else {
                format!("LIVE  {:.0} fps", snap.fps)
            };
            let rc = RECT { left: dx + 10, top: dy + 10, right: dx + 10 + 128, bottom: dy + 36 };
            fill_round(hdc, rc.left, rc.top, rc.right, rc.bottom, 8, if snap.paused_video { rgb(60, 44, 16) } else { rgb(10, 14, 18) });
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

/// Fake desktop for test mode. The real mouse is NOT touched: the drawn circle
/// shows where the fake pointer is and what the hand would do.
unsafe fn draw_test_screen(hdc: HDC, st: &GuiState, snap: &Snapshot) {
    let l = VID_X;
    let t = VID_Y;
    let r = VID_X + VID_W;
    let b = VID_Y + VID_H;
    fill_rect(hdc, l, t, r, b, rgb(22, 28, 36));

    // Fake "desktop" rectangle inside the area.
    let dl = l + 16;
    let dt = t + 46;
    let dr = r - 16;
    let db = b - 50;

    // Grid lines.
    let pen = CreatePen(PS_SOLID, 1, rgb(38, 48, 60));
    let old_pen = SelectObject(hdc, pen);
    let mut gx = dl + 40;
    while gx < dr {
        MoveToEx(hdc, gx, dt, std::ptr::null_mut());
        LineTo(hdc, gx, db);
        gx += 40;
    }
    let mut gy = dt + 40;
    while gy < db {
        MoveToEx(hdc, dl, gy, std::ptr::null_mut());
        LineTo(hdc, dr, gy);
        gy += 40;
    }
    SelectObject(hdc, old_pen);
    DeleteObject(pen);
    outline_round(hdc, dl, dt, dr, db, 0, rgb(80, 100, 124));
    draw_text_rect(
        hdc, st.fonts.tiny,
        RECT { left: dr - 110, top: dt + 4, right: dr - 6, bottom: dt + 18 },
        "fake screen", rgb(110, 130, 150), DT_RIGHT | DT_SINGLELINE,
    );

    // Map the pointer from screen pixels into the fake desktop.
    let sc = snap.screen;
    let sw = (sc.width.max(2) - 1) as f32;
    let sh = (sc.height.max(2) - 1) as f32;
    let u = ((snap.cursor.x - sc.left as f32) / sw).clamp(0.0, 1.0);
    let v = ((snap.cursor.y - sc.top as f32) / sh).clamp(0.0, 1.0);
    let cx = dl + 16 + (u * (dr - dl - 32) as f32).round() as i32;
    let cy = dt + 16 + (v * (db - dt - 32) as f32).round() as i32;

    // Rings for a held button.
    let null_br = GetStockObject(NULL_BRUSH);
    for (down, color) in [(snap.left_down, C_ACCENT), (snap.right_down, C_RED)] {
        if down {
            let pen = CreatePen(PS_SOLID, 3, color);
            let ob = SelectObject(hdc, null_br);
            let op = SelectObject(hdc, pen);
            Ellipse(hdc, cx - 22, cy - 22, cx + 22, cy + 22);
            SelectObject(hdc, ob);
            SelectObject(hdc, op);
            DeleteObject(pen);
        }
    }

    // The fake mouse: a circle.
    draw_circle_pointer(hdc, cx, cy, snap);

    // Header.
    draw_text(hdc, st.fonts.body_bold, l + 12, t + 8, "TEST MODE - FAKE MOUSE (real mouse is not touched)", C_AMBER);
    draw_text(
        hdc, st.fonts.tiny, l + 12, t + 28,
        &format!("Fake screen {}x{}   Circle: ({:.0}, {:.0})", sc.width, sc.height, snap.cursor.x, snap.cursor.y),
        C_MUTED,
    );

    // Center hint while control is OFF (or the video is paused).
    if snap.paused_video || !snap.control_on {
        let msg = if snap.paused_video {
            "Video is paused. Click the status box on the right to resume.".to_string()
        } else {
            let names = toggle_gesture_names(snap);
            if names.is_empty() {
                "Control is OFF. Click the status box on the right to start.".to_string()
            } else {
                format!(
                    "Control is OFF. Hold {} for 1 s, or click the status box, to start.",
                    names.join(" or ")
                )
            }
        };
        let rc = RECT { left: dl + 20, top: dt + (db - dt) / 2 - 18, right: dr - 20, bottom: dt + (db - dt) / 2 + 18 };
        draw_text_rect(hdc, st.fonts.small, rc, &msg, C_MUTED, DT_CENTER | DT_SINGLELINE | DT_VCENTER);
    }

    // Bottom strip: button states and last action.
    let by = b - 36;
    let bh = 24;
    let left_col = if snap.left_down { C_ACCENT } else { C_PANEL2 };
    let right_col = if snap.right_down { C_RED } else { C_PANEL2 };
    fill_round(hdc, l + 12, by, l + 82, by + bh, 6, left_col);
    draw_text_rect(hdc, st.fonts.tiny, RECT { left: l + 12, top: by, right: l + 82, bottom: by + bh }, "LEFT", C_TEXT, DT_CENTER | DT_SINGLELINE | DT_VCENTER);
    fill_round(hdc, l + 88, by, l + 158, by + bh, 6, right_col);
    draw_text_rect(hdc, st.fonts.tiny, RECT { left: l + 88, top: by, right: l + 158, bottom: by + bh }, "RIGHT", C_TEXT, DT_CENTER | DT_SINGLELINE | DT_VCENTER);
    draw_text_rect(
        hdc, st.fonts.small,
        RECT { left: l + 170, top: by, right: r - 12, bottom: by + bh },
        &format!("Action: {}", snap.last_action), C_TEXT, DT_LEFT | DT_SINGLELINE | DT_VCENTER,
    );

    outline_round(hdc, VID_X - 1, VID_Y - 1, VID_X + VID_W + 1, VID_Y + VID_H + 1, 4, C_AMBER);
}

unsafe fn draw_bars(hdc: HDC, st: &GuiState, snap: &Snapshot) {
    draw_text(hdc, st.fonts.label, VID_X + 4, BARS_LABEL_Y, "GESTURE CONFIDENCE", C_MUTED);
    let best = if snap.hand_valid {
        (0..5).max_by(|&a, &b| snap.probs[a].partial_cmp(&snap.probs[b]).unwrap_or(std::cmp::Ordering::Equal)).unwrap_or(0)
    } else {
        255
    };
    let bx = VID_X + 126;
    let bw = 420;
    for i in 0..5 {
        let y = BARS_Y0 + i as i32 * 18;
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

    let calibrating = snap.settings.calibrating;

    // Big status box; it is clickable (see WM_LBUTTONDOWN).
    let (box_color, box_text, box_hint) = if snap.error.is_some() {
        (C_RED, "ERROR", "")
    } else if calibrating {
        (C_AMBER, "CALIBRATING - PAUSED", "gestures are paused")
    } else if snap.paused_video {
        (C_AMBER, "VIDEO PAUSED", "click here to resume")
    } else if snap.test_mode {
        if snap.control_on {
            (rgb(28, 120, 140), "TEST MODE: ON", "click here to pause (real mouse is off)")
        } else {
            (rgb(55, 86, 98), "TEST MODE: OFF", "click here to turn on")
        }
    } else if snap.control_on {
        (C_GREEN, "CONTROL: ON", "click here to pause")
    } else if snap.stage != "Running" && snap.stage != "Stopped" {
        (C_GRAY, "LOADING...", "")
    } else {
        (C_GRAY, "CONTROL: OFF (paused)", "click here to start")
    };
    fill_round(hdc, PX, STATUS_Y, PX + PW, STATUS_Y + STATUS_H, 8, box_color);
    draw_text_rect(
        hdc, st.fonts.control,
        RECT { left: PX, top: STATUS_Y, right: PX + PW, bottom: STATUS_Y + 28 },
        box_text, C_TEXT, DT_CENTER | DT_VCENTER | DT_SINGLELINE,
    );
    draw_text_rect(
        hdc, st.fonts.tiny,
        RECT { left: PX, top: STATUS_Y + 24, right: PX + PW, bottom: STATUS_Y + STATUS_H - 2 },
        box_hint, rgb(232, 240, 248), DT_CENTER | DT_VCENTER | DT_SINGLELINE,
    );

    // Current gesture and its function.
    draw_text(hdc, st.fonts.label, PX + 1, CUR_LABEL_Y, "CURRENT GESTURE", C_MUTED);
    draw_text(hdc, st.fonts.gesture, PX, CUR_GESTURE_Y, &gesture_text(snap), gesture_color(snap));
    draw_text(hdc, st.fonts.tiny, PX + 1, CUR_FUNC_Y, &gesture_func_text(snap), C_MUTED);

    // Hold progress bar (start / pause control).
    fill_round(hdc, PX, PROGRESS_Y, PX + PW, PROGRESS_Y + 6, 3, C_BAR_BG);
    let fp = if snap.hand_valid && !calibrating && !snap.paused_video { snap.fist_progress.clamp(0.0, 1.0) } else { 0.0 };
    if fp > 0.01 {
        let w = (PW as f32 * fp).round() as i32;
        if w >= 6 {
            fill_round(hdc, PX, PROGRESS_Y, PX + w, PROGRESS_Y + 6, 3, if snap.control_on { C_AMBER } else { C_GREEN });
        }
    }

    // Live info.
    let hand_line = if snap.hand_valid { "Hand: detected" } else { "Hand: not detected" };
    let hand_color = if snap.hand_valid { C_GREEN } else { C_MUTED };
    draw_text(hdc, st.fonts.small, PX + 1, INFO_Y, hand_line, hand_color);
    let pose_prob = if snap.hand_valid { snap.probs.iter().cloned().fold(0.0f32, f32::max) * 100.0 } else { 0.0 };
    draw_text(
        hdc, st.fonts.small, PX + 1, INFO_Y + INFO_STEP,
        &format!("Speed: {:.1} fps    Gesture match: {:.0}%", snap.fps, pose_prob),
        C_TEXT,
    );
    draw_text(
        hdc, st.fonts.small, PX + 1, INFO_Y + 2 * INFO_STEP,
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
    draw_text(hdc, st.fonts.small, PX + 1, INFO_Y + 3 * INFO_STEP, &cam_line, cam_color);

    fill_rect(hdc, PX, DIV1_Y, PX + PW, DIV1_Y + 1, C_PANEL2);

    // Settings. The buttons are child windows; the row labels are drawn here.
    draw_text(hdc, st.fonts.label, PX + 1, SET_LABEL_Y, "SETTINGS", C_ACCENT);
    let sx = &snap.settings;
    let row_y = |i: i32| ROW_Y + i * ROW_H;
    draw_text(hdc, st.fonts.small, PX + 1, row_y(1) + 5, &format!("Stability:   {} / 10", sx.stability), C_TEXT);
    draw_text(hdc, st.fonts.small, PX + 1, row_y(2) + 5, &format!("Speed limit: {} / 10", sx.speed), C_TEXT);
    draw_text(hdc, st.fonts.small, PX + 1, row_y(3) + 5, &format!("Dead zone:   {} / 10", sx.deadzone), C_TEXT);

    fill_rect(hdc, PX, DIV2_Y, PX + PW, DIV2_Y + 1, C_PANEL2);

    // Every model gesture is listed here. Its button cycles the function it runs.
    draw_text(hdc, st.fonts.label, PX + 1, GEST_LABEL_Y, "GESTURES (click a button to change its function)", C_ACCENT);
    for i in 0..5 {
        let y = GEST_Y + i as i32 * GEST_H;
        let active = snap.hand_valid && snap.pose.map(|p| p as usize) == Some(i);
        let off = snap.settings.funcs[i] == Func::Off;
        let col = if active {
            C_TEXT
        } else if off {
            C_GRAY
        } else {
            C_MUTED
        };
        draw_text(hdc, if active { st.fonts.body_bold } else { st.fonts.small }, PX + 1, y + 3, POSE_NAMES[i], col);
    }

    // Hint / calibration status.
    let hint = if snap.cal_hint.is_empty() {
        "Click the status box to start or stop control. Ctrl+Alt+M works everywhere.".to_string()
    } else {
        snap.cal_hint.clone()
    };
    let hint_color = if calibrating { C_AMBER } else { C_MUTED };
    draw_text_rect(
        hdc, st.fonts.tiny,
        RECT { left: PX + 1, top: HINT_Y, right: PX + PW, bottom: HINT_Y + 32 },
        &hint, hint_color, DT_LEFT | DT_WORDBREAK,
    );
}

/// Gesture name shown in the panel.
fn gesture_text(snap: &Snapshot) -> String {
    if snap.error.is_some() {
        "ERROR".to_string()
    } else if snap.paused_video {
        "PAUSED".to_string()
    } else if snap.settings.calibrating {
        "CALIBRATING".to_string()
    } else if !snap.hand_valid {
        "No hand".to_string()
    } else {
        match snap.pose {
            Some(p) => POSE_NAMES[p as usize].to_string(),
            None => "-".to_string(),
        }
    }
}

fn gesture_color(snap: &Snapshot) -> u32 {
    if snap.error.is_some() {
        C_RED
    } else if snap.paused_video || snap.settings.calibrating {
        C_AMBER
    } else if !snap.hand_valid {
        C_MUTED
    } else {
        C_ACCENT
    }
}

/// Function assigned to the gesture the hand is showing now.
fn gesture_func_text(snap: &Snapshot) -> String {
    if snap.error.is_some() {
        "Fix the error first.".to_string()
    } else if snap.paused_video {
        "Video is paused - nothing is tracked.".to_string()
    } else if snap.settings.calibrating {
        "Calibration is running - gestures are paused.".to_string()
    } else if snap.hand_valid {
        match (snap.pose, snap.func) {
            (Some(p), Some(f)) => format!("'{}' runs: {}", POSE_NAMES[p as usize], f.name()),
            _ => "-".to_string(),
        }
    } else {
        "Show your hand to the camera.".to_string()
    }
}

/// Names of the gestures that currently toggle pause/resume.
fn toggle_gesture_names(snap: &Snapshot) -> Vec<&'static str> {
    (0..5)
        .filter(|&i| snap.settings.funcs[i] == Func::Toggle)
        .map(|i| POSE_NAMES[i])
        .collect()
}

// ------------------------------------------------------------------ scroll

unsafe fn update_scroll(hwnd: HWND, st: &mut GuiState) {
    let mut cr = RECT { left: 0, top: 0, right: 0, bottom: 0 };
    GetClientRect(hwnd, &mut cr);
    let ch = (cr.bottom - cr.top).max(1);
    let max_scroll = (PAGE_H - ch).max(0);
    if st.scroll_y > max_scroll {
        st.scroll_y = max_scroll;
    }
    if st.scroll_y < 0 {
        st.scroll_y = 0;
    }
    let si = SCROLLINFO {
        cb_size: std::mem::size_of::<SCROLLINFO>() as u32,
        f_mask: SIF_RANGE | SIF_PAGE | SIF_POS,
        n_min: 0,
        n_max: (PAGE_H - 1).max(0),
        n_page: ch as u32,
        n_pos: st.scroll_y,
        n_track_pos: 0,
    };
    SetScrollInfo(hwnd, SB_VERT, &si, 1);
}

unsafe fn scroll_children(st: &mut GuiState) {
    for b in st.btns.iter() {
        SetWindowPos(b.hwnd, std::ptr::null_mut(), b.x, b.y - st.scroll_y, b.w, b.h, SWP_NOZORDER | SWP_NOACTIVATE);
    }
}

unsafe fn set_scroll(hwnd: HWND, st: &mut GuiState, y: i32) {
    let mut cr = RECT { left: 0, top: 0, right: 0, bottom: 0 };
    GetClientRect(hwnd, &mut cr);
    let ch = (cr.bottom - cr.top).max(1);
    let max_scroll = (PAGE_H - ch).max(0);
    st.scroll_y = y.clamp(0, max_scroll);
    update_scroll(hwnd, st);
    scroll_children(st);
    InvalidateRect(hwnd, std::ptr::null(), 0);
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

/// Window procedure of the small fake-mouse circle.
unsafe extern "system" fn overlay_proc(hwnd: HWND, msg: u32, wp: WPARAM, lp: LPARAM) -> LRESULT {
    match msg {
        WM_ERASEBKGND => 1,
        WM_PAINT => {
            let mut ps: PAINTSTRUCT = std::mem::zeroed();
            let hdc = BeginPaint(hwnd, &mut ps);
            let ptr = STATE.load(Ordering::Relaxed);
            if !ptr.is_null() {
                let snap = (*ptr).handle.snapshot();
                paint_overlay(hdc, &snap);
            }
            EndPaint(hwnd, &ps);
            0
        }
        _ => DefWindowProcW(hwnd, msg, wp, lp),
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
        WM_SIZE => {
            if !st_ptr.is_null() {
                let st = &mut *st_ptr;
                update_scroll(hwnd, st);
                scroll_children(st);
                InvalidateRect(hwnd, std::ptr::null(), 0);
            }
            0
        }
        WM_VSCROLL => {
            if !st_ptr.is_null() {
                let st = &mut *st_ptr;
                let mut cr = RECT { left: 0, top: 0, right: 0, bottom: 0 };
                GetClientRect(hwnd, &mut cr);
                let page = (cr.bottom - cr.top).max(1);
                let code = (wp & 0xFFFF) as u32;
                let mut new_y = st.scroll_y;
                match code {
                    SB_LINEUP => new_y -= 48,
                    SB_LINEDOWN => new_y += 48,
                    SB_PAGEUP => new_y -= page - 48,
                    SB_PAGEDOWN => new_y += page - 48,
                    SB_THUMBTRACK | SB_THUMBPOSITION => {
                        let mut si: SCROLLINFO = std::mem::zeroed();
                        si.cb_size = std::mem::size_of::<SCROLLINFO>() as u32;
                        si.f_mask = SIF_TRACKPOS;
                        if GetScrollInfo(hwnd, SB_VERT, &mut si) != 0 {
                            new_y = si.n_track_pos;
                        }
                    }
                    SB_TOP => new_y = 0,
                    SB_BOTTOM => new_y = PAGE_H,
                    _ => {}
                }
                set_scroll(hwnd, st, new_y);
            }
            0
        }
        WM_MOUSEWHEEL => {
            if !st_ptr.is_null() {
                let st = &mut *st_ptr;
                let delta = (wp >> 16) as u16 as i16 as i32;
                if delta != 0 {
                    set_scroll(hwnd, st, st.scroll_y - delta.signum() * 48);
                }
            }
            0
        }
        WM_LBUTTONDOWN => {
            if !st_ptr.is_null() {
                let st = &mut *st_ptr;
                let mx = (lp & 0xFFFF) as i16 as i32;
                let my = ((lp >> 16) & 0xFFFF) as i16 as i32 + st.scroll_y;
                // The big status box works like a button.
                if mx >= PX && mx < PX + PW && my >= STATUS_Y && my < STATUS_Y + STATUS_H {
                    let snap = st.handle.snapshot();
                    if snap.paused_video {
                        st.handle.set_paused(false);
                    } else {
                        st.handle.request_toggle();
                    }
                }
            }
            0
        }
        WM_TIMER => {
            if !st_ptr.is_null() {
                let st = &mut *st_ptr;
                let snap = st.handle.snapshot();
                let labels = button_labels(&snap);
                for i in 0..NUM_LABELS {
                    let (btn, _) = st.label_btns[i];
                    if !btn.is_null() && st.last_labels[i] != labels[i] {
                        st.last_labels[i] = labels[i].clone();
                        let w = to_wide(&labels[i]);
                        SetWindowTextW(btn, w.as_ptr());
                    }
                }
                // Fake-mouse circle: follows the fake pointer in test mode.
                if !st.overlay.is_null() {
                    if snap.test_mode {
                        let x = snap.cursor.x.round() as i32 - DOT / 2;
                        let y = snap.cursor.y.round() as i32 - DOT / 2;
                        let after = (-1isize) as HWND;
                        SetWindowPos(st.overlay, after, x, y, 0, 0, SWP_NOSIZE | SWP_NOACTIVATE | SWP_SHOWWINDOW);
                        InvalidateRect(st.overlay, std::ptr::null(), 0);
                        st.overlay_shown = true;
                    } else if st.overlay_shown {
                        ShowWindow(st.overlay, SW_HIDE);
                        st.overlay_shown = false;
                    }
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
                handle_command(st, hwnd, id);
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
                if !st.overlay.is_null() {
                    DestroyWindow(st.overlay);
                    st.overlay = std::ptr::null_mut();
                }
                st.handle.stop_and_wait(1000);
            }
            PostQuitMessage(0);
            0
        }
        _ => DefWindowProcW(hwnd, msg, wp, lp),
    }
}

/// Captions for the buttons whose text changes: pause, pointer, calibrate,
/// reset, test mode and the five gesture-function buttons.
fn button_labels(snap: &Snapshot) -> [String; NUM_LABELS] {
    let s = &snap.settings;
    let mut out: [String; NUM_LABELS] = Default::default();
    out[LBL_PAUSE] = if snap.paused_video { "Resume video" } else { "Pause video (freeze)" }.to_string();
    out[LBL_POINTER] = match s.pointer {
        PointerMode::IndexTip => "Pointer: INDEX FINGERTIP",
        PointerMode::Palm => "Pointer: PALM CENTRE",
    }
    .to_string();
    out[LBL_CAL] = if s.calibrating {
        if snap.cal_first.is_none() { "Set point 1" } else { "Set point 2" }
    } else {
        "Calibrate area"
    }
    .to_string();
    out[LBL_RESET] = if s.calibrating { "Cancel" } else { "Reset area" }.to_string();
    out[LBL_TEST] = if snap.test_mode {
        "Test mode: ON (fake mouse circle)"
    } else {
        "Test mode: OFF (fake mouse circle)"
    }
    .to_string();
    for i in 0..5 {
        out[LBL_GEST0 + i] = FUNC_NAMES[s.funcs[i] as usize].to_string();
    }
    out
}

/// A settings button or mode button was clicked.
unsafe fn handle_command(st: &mut GuiState, hwnd: HWND, id: usize) {
    if id >= ID_GEST_BASE && id < ID_GEST_BASE + 5 {
        let snap = st.handle.snapshot();
        let mut s = snap.settings.clone();
        let i = id - ID_GEST_BASE;
        s.funcs[i] = s.funcs[i].next();
        st.handle.update_settings(s);
        return;
    }
    let snap = st.handle.snapshot();
    let mut s = snap.settings.clone();
    match id {
        ID_EXIT => {
            DestroyWindow(hwnd);
        }
        ID_PAUSE => {
            st.handle.set_paused(!snap.paused_video);
        }
        ID_POINTER => {
            s.pointer = match s.pointer {
                PointerMode::IndexTip => PointerMode::Palm,
                PointerMode::Palm => PointerMode::IndexTip,
            };
            st.handle.update_settings(s);
        }
        ID_STAB_MINUS | ID_STAB_PLUS => {
            if id == ID_STAB_MINUS { s.stability = s.stability.saturating_sub(1).max(1); }
            else { s.stability = (s.stability + 1).min(10); }
            st.handle.update_settings(s);
        }
        ID_SPEED_MINUS | ID_SPEED_PLUS => {
            if id == ID_SPEED_MINUS { s.speed = s.speed.saturating_sub(1).max(1); }
            else { s.speed = (s.speed + 1).min(10); }
            st.handle.update_settings(s);
        }
        ID_DEAD_MINUS | ID_DEAD_PLUS => {
            if id == ID_DEAD_MINUS { s.deadzone = s.deadzone.saturating_sub(1); }
            else { s.deadzone = (s.deadzone + 1).min(10); }
            st.handle.update_settings(s);
        }
        ID_CAL => {
            if snap.settings.calibrating {
                st.handle.capture_cal_point();
            } else {
                // Calibration is drawn on the camera picture: leave test mode
                // and make sure the video is running.
                s.test_mode = false;
                s.calibrating = false;
                st.handle.update_settings(s);
                st.handle.set_paused(false);
                st.handle.set_calibrating(true);
            }
        }
        ID_RESET => {
            if snap.settings.calibrating {
                st.handle.set_calibrating(false);
            } else {
                st.handle.reset_region();
            }
        }
        ID_TEST => {
            if snap.settings.calibrating {
                st.handle.set_calibrating(false);
            }
            s.test_mode = !snap.test_mode;
            st.handle.update_settings(s);
        }
        _ => {}
    }
}

unsafe fn make_button(
    parent: HWND, class_name: &[u16], label: &str, id: usize,
    x: i32, y: i32, w: i32, h: i32, hinst: HINSTANCE, font: HFONT,
) -> HWND {
    let text = to_wide(label);
    let hwnd = CreateWindowExW(
        0, class_name.as_ptr(), text.as_ptr(),
        WS_CHILD | WS_VISIBLE | WS_TABSTOP | BS_PUSHBUTTON,
        x, y, w, h, parent, id as usize as HMENU, hinst, std::ptr::null_mut(),
    );
    SendMessageW(hwnd, WM_SETFONT, font as usize, 1);
    hwnd
}

#[allow(clippy::too_many_arguments)]
unsafe fn add_button(
    parent: HWND, class_name: &[u16], label: &str, id: usize, lbl: Option<usize>,
    x: i32, y: i32, w: i32, h: i32, hinst: HINSTANCE, font: HFONT,
    btns: &mut Vec<ChildBtn>, label_btns: &mut [(HWND, usize); NUM_LABELS],
) -> HWND {
    let child = make_button(parent, class_name, label, id, x, y, w, h, hinst, font);
    btns.push(ChildBtn { hwnd: child, x, y, w, h });
    if let Some(l) = lbl {
        label_btns[l] = (child, l);
    }
    child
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

        // Window class of the fake-mouse circle (layered, click-through, topmost).
        let dot_class = to_wide("MauselyDot");
        let oclass = WNDCLASSEXW {
            cb_size: std::mem::size_of::<WNDCLASSEXW>() as u32,
            style: CS_HREDRAW | CS_VREDRAW,
            lpfn_wnd_proc: overlay_proc,
            cb_cls_extra: 0,
            cb_wnd_extra: 0,
            h_instance: hinst,
            h_icon: std::ptr::null_mut(),
            h_cursor: LoadCursorW(std::ptr::null_mut(), IDC_ARROW as *const u16),
            hbr_background: std::ptr::null_mut(),
            lpsz_menu_name: std::ptr::null(),
            lpsz_class_name: dot_class.as_ptr(),
            h_icon_sm: std::ptr::null_mut(),
        };
        RegisterClassExW(&oclass);

        // Resizable, with scroll bar: the page is taller than some screens.
        let style = WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_THICKFRAME | WS_MINIMIZEBOX
            | WS_MAXIMIZEBOX | WS_CLIPCHILDREN | WS_VSCROLL;

        // Start with a window that fits the desktop work area, so nothing is
        // cut off below the task bar on small screens.
        let mut frame_rc = RECT { left: 0, top: 0, right: PAGE_W, bottom: PAGE_H };
        AdjustWindowRect(&mut frame_rc, style, 0);
        let frame_w = (frame_rc.right - frame_rc.left) - PAGE_W;
        let frame_h = (frame_rc.bottom - frame_rc.top) - PAGE_H;
        let mut work = RECT {
            left: 0,
            top: 0,
            right: GetSystemMetrics(SM_CXSCREEN),
            bottom: GetSystemMetrics(SM_CYSCREEN),
        };
        SystemParametersInfoW(SPI_GETWORKAREA, 0, &mut work as *mut RECT as *mut c_void, 0);
        let work_w = (work.right - work.left).max(320);
        let work_h = (work.bottom - work.top).max(240);
        let cw = PAGE_W.min((work_w - frame_w).max(320));
        let ch = PAGE_H.min((work_h - frame_h).max(200));
        let mut rc = RECT { left: 0, top: 0, right: cw, bottom: ch };
        AdjustWindowRect(&mut rc, style, 0);
        let ww = rc.right - rc.left;
        let wh = rc.bottom - rc.top;
        let x = work.left + ((work_w - ww) / 2).max(0);
        let y = work.top + ((work_h - wh) / 2).max(0);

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

        let overlay = CreateWindowExW(
            WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOOLWINDOW | WS_EX_TOPMOST | WS_EX_NOACTIVATE,
            dot_class.as_ptr(),
            std::ptr::null(),
            WS_POPUP,
            0, 0, DOT, DOT,
            std::ptr::null_mut(), std::ptr::null_mut(), hinst, std::ptr::null_mut(),
        );
        if !overlay.is_null() {
            SetLayeredWindowAttributes(overlay, C_KEY, 255, LWA_COLORKEY);
        }

        let button_class = to_wide("BUTTON");
        let bc = &button_class;
        let mut btns: Vec<ChildBtn> = Vec::new();
        let mut label_btns: [(HWND, usize); NUM_LABELS] = [(std::ptr::null_mut(), 0); NUM_LABELS];

        // Under the video: pause the camera and the preview.
        add_button(hwnd, bc, "Pause video (freeze)", ID_PAUSE, Some(LBL_PAUSE), PAUSE_X, PAUSE_Y, PAUSE_W, PAUSE_H, hinst, fonts.small, &mut btns, &mut label_btns);

        // Settings rows.
        let ry = |i: i32| ROW_Y + i * ROW_H;
        add_button(hwnd, bc, "Pointer: INDEX FINGERTIP", ID_POINTER, Some(LBL_POINTER), PX, ry(0), BTN_FULL_W, ROW_BTN_H, hinst, fonts.small, &mut btns, &mut label_btns);
        let bx_minus = PX + ROW_SMALL_DX;
        let bx_plus = PX + ROW_PLUS_DX;
        add_button(hwnd, bc, "-", ID_STAB_MINUS, None, bx_minus, ry(1), ROW_SMALL_W, ROW_BTN_H, hinst, fonts.body_bold, &mut btns, &mut label_btns);
        add_button(hwnd, bc, "+", ID_STAB_PLUS, None, bx_plus, ry(1), ROW_SMALL_W, ROW_BTN_H, hinst, fonts.body_bold, &mut btns, &mut label_btns);
        add_button(hwnd, bc, "-", ID_SPEED_MINUS, None, bx_minus, ry(2), ROW_SMALL_W, ROW_BTN_H, hinst, fonts.body_bold, &mut btns, &mut label_btns);
        add_button(hwnd, bc, "+", ID_SPEED_PLUS, None, bx_plus, ry(2), ROW_SMALL_W, ROW_BTN_H, hinst, fonts.body_bold, &mut btns, &mut label_btns);
        add_button(hwnd, bc, "-", ID_DEAD_MINUS, None, bx_minus, ry(3), ROW_SMALL_W, ROW_BTN_H, hinst, fonts.body_bold, &mut btns, &mut label_btns);
        add_button(hwnd, bc, "+", ID_DEAD_PLUS, None, bx_plus, ry(3), ROW_SMALL_W, ROW_BTN_H, hinst, fonts.body_bold, &mut btns, &mut label_btns);
        add_button(hwnd, bc, "Calibrate area", ID_CAL, Some(LBL_CAL), PX, ry(4), BTN_HALF_W, ROW_BTN_H, hinst, fonts.small, &mut btns, &mut label_btns);
        add_button(hwnd, bc, "Reset area", ID_RESET, Some(LBL_RESET), PX + BTN_HALF_W + 4, ry(4), BTN_FULL_W - BTN_HALF_W - 4, ROW_BTN_H, hinst, fonts.small, &mut btns, &mut label_btns);
        add_button(hwnd, bc, "Test mode: OFF (fake mouse circle)", ID_TEST, Some(LBL_TEST), PX, ry(5), BTN_FULL_W, ROW_BTN_H, hinst, fonts.small, &mut btns, &mut label_btns);

        // One button per model gesture; each click changes the function it runs.
        for i in 0..5 {
            let id = ID_GEST_BASE + i;
            add_button(hwnd, bc, FUNC_NAMES[i], id, Some(LBL_GEST0 + i), PX + GEST_BTN_DX, GEST_Y + i as i32 * GEST_H, GEST_BTN_W, GEST_BTN_H, hinst, fonts.small, &mut btns, &mut label_btns);
        }
        add_button(hwnd, bc, "Exit", ID_EXIT, None, PX, EXIT_Y, BTN_FULL_W, EXIT_H, hinst, fonts.body_bold, &mut btns, &mut label_btns);

        let mut state = Box::new(GuiState {
            handle,
            fonts,
            flip: Vec::new(),
            last_esc: false,
            overlay,
            overlay_shown: false,
            scroll_y: 0,
            btns,
            label_btns,
            last_labels: Default::default(),
        });
        STATE.store(&mut *state as *mut GuiState, Ordering::SeqCst);

        update_scroll(hwnd, &mut *state);
        SetTimer(hwnd, 1, 40, std::ptr::null_mut());
        ShowWindow(hwnd, SW_SHOW);
        UpdateWindow(hwnd);

        let mut msg: MSG = std::mem::zeroed();
        while GetMessageW(&mut msg, std::ptr::null_mut(), 0, 0) > 0 {
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }

        STATE.store(std::ptr::null_mut(), Ordering::SeqCst);
        if !state.overlay.is_null() {
            DestroyWindow(state.overlay);
            state.overlay = std::ptr::null_mut();
        }
        state.handle.stop_and_wait(1000);
    }
}
