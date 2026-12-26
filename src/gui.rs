//! Native Win32/GDI GUI: live camera view, hand skeleton, gesture confidence,
//! control status, settings, gesture-to-function assignment and fake-mouse
//! test mode. Uses only Windows 7 APIs (user32 + gdi32), so there is no extra
//! DLL and no GPU requirement.
//!
//! Every control is drawn directly on the page (no child windows), so buttons
//! cannot vanish when the window is resized or scrolled. Clicks are matched
//! against the rectangles drawn in the last paint.
#![cfg(windows)]

use std::ffi::c_void;
use std::path::Path;
use std::sync::atomic::{AtomicPtr, Ordering};

use mausely_core::diag;
use mausely_core::geometry::Vec2;
use mausely_core::gesture::{Func, FUNC_NAMES, NUM_POSES};
use mausely_core::settings::{HandSide, PointerMode};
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
    fn GetForegroundWindow() -> HWND;
    fn GetSystemMetrics(index: i32) -> i32;
    fn GetAsyncKeyState(vk: i32) -> i16;
    fn GetCursorPos(pt: *mut POINT) -> i32;
    fn ScreenToClient(hwnd: HWND, pt: *mut POINT) -> i32;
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
    fn GetLastError() -> u32;
}

// ------------------------------------------------------------------ constants

const WS_OVERLAPPED: u32 = 0x0000_0000;
const WS_CAPTION: u32 = 0x00C0_0000;
const WS_SYSMENU: u32 = 0x0008_0000;
const WS_THICKFRAME: u32 = 0x0004_0000;
const WS_MINIMIZEBOX: u32 = 0x0002_0000;
const WS_MAXIMIZEBOX: u32 = 0x0001_0000;
const WS_VSCROLL: u32 = 0x0020_0000;
const WS_POPUP: u32 = 0x8000_0000;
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
const WM_CHAR: u32 = 0x0102;
const WM_TIMER: u32 = 0x0113;
const WM_VSCROLL: u32 = 0x0115;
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

const ID_STATUS: usize = 1;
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
const ID_FIST_MINUS: usize = 14;
const ID_FIST_PLUS: usize = 15;
const ID_SCROLL_MINUS: usize = 16;
const ID_SCROLL_PLUS: usize = 17;
const ID_DRAG_MINUS: usize = 18;
const ID_DRAG_PLUS: usize = 19;
const ID_SMART: usize = 20;
const ID_TAP: usize = 21;
const ID_DWELL: usize = 22;
const ID_DWELL_MINUS: usize = 23;
const ID_DWELL_PLUS: usize = 24;
const ID_FAST: usize = 25;
const ID_HAND: usize = 26;
const ID_BEEP: usize = 27;
/// First ID of the gesture-function buttons (OPEN HAND .. FOUR).
/// First ID of the gesture-function buttons (OPEN HAND .. FOUR).
const ID_GEST_BASE: usize = 40;
/// Custom gesture trainer controls.
const ID_NAME_BOX: usize = 30;
const ID_CUSTOM_ADD: usize = 31;
const ID_CUSTOM_TRAIN: usize = 32;
const ID_CUSTOM_UNDO: usize = 33;
const ID_CUSTOM_CLEAR: usize = 34;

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

// Page layout (logical; the page scrolls vertically and adapts to the width).
const PAGE_W: i32 = 1004;
const PAGE_H: i32 = 690;
const PANEL_W: i32 = 338;
const MARGIN: i32 = 14;
const GAP: i32 = 12;
const ROW_H: i32 = 29;
const ROW_BTN_H: i32 = 24;
const SMALL_BTN_W: i32 = 34;
const GEST_ROW_H: i32 = 27;
const GEST_BTN_H: i32 = 22;
const GEST_BTN_W: i32 = 186;

/// Size of the fake-mouse circle window.
const DOT: i32 = 40;

const fn rgb(r: u32, g: u32, b: u32) -> u32 {
    r | (g << 8) | (b << 16)
}
const fn lighten(c: u32, d: u32) -> u32 {
    let r = (c & 0xFF) + d;
    let g = ((c >> 8) & 0xFF) + d;
    let b = ((c >> 16) & 0xFF) + d;
    let (r, g, b) = (if r > 255 { 255 } else { r }, if g > 255 { 255 } else { g }, if b > 255 { 255 } else { b });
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
const C_BTN: u32 = rgb(44, 55, 69);
const C_BTN_ON: u32 = rgb(26, 88, 116);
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

#[derive(Clone, Copy, Default)]
struct Rect {
    l: i32,
    t: i32,
    r: i32,
    b: i32,
}

impl Rect {
    fn new(l: i32, t: i32, r: i32, b: i32) -> Self {
        Self { l, t, r, b }
    }
    fn at(&self, x: i32, y: i32) -> bool {
        x >= self.l && x < self.r && y >= self.t && y < self.b
    }
}

/// A clickable rectangle from the last paint, in page coordinates.
#[derive(Clone, Copy)]
struct Hit {
    id: usize,
    r: Rect,
}

/// Positions of everything for the current client size, in page coordinates.
#[derive(Clone, Copy)]
struct Layout {
    page_h: i32,
    vid: Rect,
    bars_label_y: i32,
    bars_y0: i32,
    bars_x: i32,
    bars_w: i32,
    pause: Rect,
    panel: Rect,
    px: i32,
    pw: i32,
    status: Rect,
    row_y: i32,
    gest_y: i32,
    cust_label_y: i32,
    cust_name: Rect,
    cust_add: Rect,
    cust_train: Rect,
    cust_undo: Rect,
    cust_clear: Rect,
    cust_msg_y: i32,
    cust_list_y: i32,
    hint: Rect,
    exit: Rect,
}

impl Default for Layout {
    fn default() -> Self {
        Self {
            page_h: PAGE_H,
            vid: Rect::default(),
            bars_label_y: 0,
            bars_y0: 0,
            bars_x: 0,
            bars_w: 0,
            pause: Rect::default(),
            panel: Rect::default(),
            px: 0,
            pw: 0,
            status: Rect::default(),
            row_y: 0,
            gest_y: 0,
            cust_label_y: 0,
            cust_name: Rect::default(),
            cust_add: Rect::default(),
            cust_train: Rect::default(),
            cust_undo: Rect::default(),
            cust_clear: Rect::default(),
            cust_msg_y: 0,
            cust_list_y: 0,
            hint: Rect::default(),
            exit: Rect::default(),
        }
    }
}

fn compute_layout(cw: i32, _ch: i32, custom_rows: i32) -> Layout {
    let custom_rows = custom_rows.max(0);
    let cw = cw.max(200);
    // Keep the right panel visible at any window width: the camera column
    // shrinks first, then the panel.
    let panel_w = PANEL_W.min((cw - 2 * MARGIN - GAP - 250).max(250));
    let left_w = (cw - 2 * MARGIN - GAP - panel_w).max(200);
    let left_x = MARGIN;
    let panel_x = left_x + left_w + GAP;

    let vid_h = ((left_w as f32 * 0.75).round() as i32).clamp(150, 480);
    let vid = Rect::new(left_x, 14, left_x + left_w, 14 + vid_h);
    let bars_label_y = vid.b + 10;
    let bars_y0 = bars_label_y + 22;
    let bars_x = left_x + 122;
    let bars_w = (left_w - 122 - 56).max(60);
    let custom_in_bars = if custom_rows > 0 { custom_rows * 18 + 26 } else { 0 };
    let pause_t = bars_y0 + NUM_POSES as i32 * 18 + custom_in_bars + 12;
    let pause = Rect::new(left_x, pause_t, left_x + left_w, pause_t + 30);

    let panel_t = 8;
    let px = panel_x + 12;
    let pw = panel_w - 24;
    let status = Rect::new(px, 68, px + pw, 68 + 60);
    let row_y = 292;
    let rows_bottom = row_y + 16 * ROW_H;
    let gest_label_y = rows_bottom + 16;
    let gest_y = gest_label_y + 18;
    let gest_bottom = gest_y + NUM_POSES as i32 * GEST_ROW_H;
    // Custom gesture trainer: name box, buttons, status line, list of taught gestures.
    let cust_label_y = gest_bottom + 14;
    let cust_name = Rect::new(px, cust_label_y + 18, px + pw, cust_label_y + 18 + 26);
    let cust_add = Rect::new(px, cust_name.b + 6, px + pw, cust_name.b + 6 + 26);
    let cust_train = Rect::new(px, cust_add.b + 4, px + pw, cust_add.b + 4 + 26);
    let c_half = pw / 2;
    let cust_undo = Rect::new(px, cust_train.b + 4, px + c_half - 2, cust_train.b + 4 + 26);
    let cust_clear = Rect::new(px + c_half + 2, cust_train.b + 4, px + pw, cust_train.b + 4 + 26);
    let cust_msg_y = cust_undo.b + 6;
    let cust_list_y = cust_msg_y + 30;
    let cust_bottom = cust_list_y + custom_rows * 22 + 6;
    let hint = Rect::new(px, cust_bottom, px + pw, cust_bottom + 38);
    let exit = Rect::new(px, hint.b + 6, px + pw, hint.b + 36);
    let panel = Rect::new(panel_x, panel_t, panel_x + panel_w, exit.b + 8);
    let left_bottom = pause.b + 12;
    let page_h = panel.b.max(left_bottom) + 8;

    Layout {
        page_h,
        vid,
        bars_label_y,
        bars_y0,
        bars_x,
        bars_w,
        pause,
        panel,
        px,
        pw,
        status,
        row_y,
        gest_y,
        cust_label_y,
        cust_name,
        cust_add,
        cust_train,
        cust_undo,
        cust_clear,
        cust_msg_y,
        cust_list_y,
        hint,
        exit,
    }
}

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
    page_h: i32,
    /// Clickable rectangles from the last paint (page coordinates).
    hits: Vec<Hit>,
    hover: Option<usize>,
    mouse: (i32, i32),
    /// Text typed into the custom gesture name box.
    name_input: String,
    /// True while the name box has keyboard focus.
    name_focus: bool,
}

static STATE: AtomicPtr<GuiState> = AtomicPtr::new(std::ptr::null_mut());

/// UTF-16 with the trailing 0 that Win32 expects for class names, titles and
/// font faces. (Without it, Win32 reads past the end of the buffer.)
fn to_wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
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

/// Draw a clickable button and remember its rectangle for hit testing.
#[allow(clippy::too_many_arguments)]
unsafe fn button(
    hdc: HDC, font: HFONT, id: usize, r: Rect, label: &str, base: u32, hovered: bool, hits: &mut Vec<Hit>,
) {
    let col = if hovered { lighten(base, 20) } else { base };
    fill_round(hdc, r.l, r.t, r.r, r.b, 6, col);
    outline_round(hdc, r.l, r.t, r.r, r.b, 6, if hovered { C_ACCENT } else { rgb(74, 92, 112) });
    let rc = RECT { left: r.l + 4, top: r.t, right: r.r - 4, bottom: r.b };
    draw_text_rect(hdc, font, rc, label, C_TEXT, DT_CENTER | DT_VCENTER | DT_SINGLELINE);
    hits.push(Hit { id, r });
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
    let paint_no = diag::paint_tick();
    let snap = st.handle.snapshot();
    let lay = compute_layout(w, h, snap.custom_names.len() as i32);
    if let Some(n) = paint_no {
        diag::log(&format!(
            "gui: paint #{n} {w}x{h} scroll={} page_h={} stage='{}' error={:?} custom={} hand={}",
            st.scroll_y, lay.page_h, snap.stage, snap.error, snap.custom_names.len(), snap.hand_valid
        ));
    }
    let mem = CreateCompatibleDC(target);
    let bmp = CreateCompatibleBitmap(target, w, h);
    let old_bmp = SelectObject(mem, bmp);
    SetBkMode(mem, TRANSPARENT);

    fill_rect(mem, 0, 0, w, h, C_BG);
    // Scroll the whole page: every draw call below uses page coordinates.
    SetViewportOrgEx(mem, 0, -st.scroll_y, std::ptr::null_mut());

    let mut hits: Vec<Hit> = Vec::new();
    draw_panel(mem, &st.fonts, st, &snap, &lay, &mut hits);
    if snap.test_mode {
        draw_test_screen(mem, &st.fonts, &snap, &lay);
    } else {
        draw_video(mem, &st.fonts, &mut st.flip, &snap, &lay);
    }
    draw_bars(mem, &st.fonts, &snap, &lay);
    let pause_label = if snap.paused_video { "Resume video" } else { "Pause video (freeze)" };
    button(
        mem, st.fonts.small, ID_PAUSE, lay.pause, pause_label,
        if snap.paused_video { C_BTN_ON } else { C_BTN }, st.hover == Some(ID_PAUSE), &mut hits,
    );

    SetViewportOrgEx(mem, 0, 0, std::ptr::null_mut());
    BitBlt(target, 0, 0, w, h, mem, 0, 0, SRCCOPY);
    SelectObject(mem, old_bmp);
    DeleteObject(bmp);
    DeleteDC(mem);

    st.hits = hits;
    st.page_h = lay.page_h;
    let mut cr2 = RECT { left: 0, top: 0, right: 0, bottom: 0 };
    GetClientRect(hwnd, &mut cr2);
    sync_scrollbar(hwnd, st, cr2.bottom - cr2.top);
    if let Some(n) = paint_no {
        diag::log(&format!("gui: paint #{n} done ({} hit areas, page_h={})", st.hits.len(), st.page_h));
    }
}

/// Paint the small always-on-top fake-mouse circle.
unsafe fn paint_overlay(hdc: HDC, snap: &Snapshot) {
    fill_rect(hdc, 0, 0, DOT, DOT, C_KEY);
    draw_circle_pointer(hdc, DOT / 2, DOT / 2, snap);
}

unsafe fn draw_video(hdc: HDC, fonts: &Fonts, flip: &mut Vec<u8>, snap: &Snapshot, lay: &Layout) {
    let vid = lay.vid;
    fill_rect(hdc, vid.l, vid.t, vid.r, vid.b, rgb(6, 8, 11));

    if let Some(frame) = &snap.frame {
        let fw = frame.width.max(1) as usize;
        let fh = frame.height.max(1) as usize;
        let row = fw * 4;
        if frame.bgra.len() >= row * fh {
            // Mirror the picture horizontally (like a mirror) so moving your hand
            // right on screen shows the hand moving right in the preview too.
            flip.resize(row * fh, 0);
            for y in 0..fh {
                let src = &frame.bgra[y * row..(y + 1) * row];
                let dst = &mut flip[y * row..(y + 1) * row];
                for x in 0..fw {
                    let s = x * 4;
                    let d = (fw - 1 - x) * 4;
                    dst[d..d + 4].copy_from_slice(&src[s..s + 4]);
                }
            }
            let vw = vid.r - vid.l;
            let vh = vid.b - vid.t;
            let scale = (vw as f32 / fw as f32).min(vh as f32 / fh as f32);
            let dw = (fw as f32 * scale).round() as i32;
            let dh = (fh as f32 * scale).round() as i32;
            let dx = vid.l + (vw - dw) / 2;
            let dy = vid.t + (vh - dh) / 2;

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
                flip.as_ptr() as *const c_void, &bmi, DIB_RGB_COLORS, SRCCOPY,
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
                    hdc, fonts.small,
                    RECT { left: rc.left + 10, top: rc.top + 4, right: rc.right - 10, bottom: rc.bottom - 4 },
                    banner, C_TEXT, DT_CENTER | DT_WORDBREAK | DT_VCENTER,
                );
            }

            // Hint when no hand is visible.
            if !snap.hand_valid && snap.error.is_none() && !cal && !snap.paused_video {
                let msg = "Show your hand to the camera";
                let rc = RECT { left: dx + 20, top: dy + dh - 46, right: dx + dw - 20, bottom: dy + dh - 14 };
                fill_round(hdc, rc.left, rc.top, rc.right, rc.bottom, 8, C_PANEL);
                draw_text_rect(hdc, fonts.small, rc, msg, C_TEXT, DT_CENTER | DT_VCENTER | DT_SINGLELINE);
            }

            // Error banner over the video.
            if let Some(err) = &snap.error {
                let rc = RECT { left: vid.l + 12, top: vid.b - 92, right: vid.r - 12, bottom: vid.b - 12 };
                fill_round(hdc, rc.left, rc.top, rc.right, rc.bottom, 8, rgb(70, 24, 22));
                draw_text_rect(hdc, fonts.small, RECT { left: rc.left + 10, top: rc.top + 6, right: rc.right - 10, bottom: rc.bottom - 6 }, err, C_TEXT, DT_CENTER | DT_WORDBREAK | DT_VCENTER);
            }

            // Corner badge: LIVE (or PAUSED) + fps.
            let badge = if snap.paused_video {
                "PAUSED".to_string()
            } else {
                format!("LIVE  {:.0} fps", snap.fps)
            };
            let rc = RECT { left: dx + 10, top: dy + 10, right: dx + 10 + 128, bottom: dy + 36 };
            fill_round(hdc, rc.left, rc.top, rc.right, rc.bottom, 8, if snap.paused_video { rgb(60, 44, 16) } else { rgb(10, 14, 18) });
            draw_text_rect(hdc, fonts.tiny, rc, &badge, C_TEXT, DT_CENTER | DT_VCENTER | DT_SINGLELINE);
        }
    } else {
        // Loading / error screen.
        let (msg, color) = if let Some(err) = &snap.error {
            (err.clone(), rgb(255, 150, 140))
        } else {
            (format!("{}\n\nPlease wait...", snap.stage), C_TEXT)
        };
        let rc = RECT {
            left: vid.l + 40,
            top: vid.t + (vid.b - vid.t) / 2 - 80,
            right: vid.r - 40,
            bottom: vid.t + (vid.b - vid.t) / 2 + 80,
        };
        draw_text_rect(hdc, fonts.control, rc, &msg, color, DT_CENTER | DT_WORDBREAK | DT_VCENTER);
        if let Some(err) = &snap.error {
            let rc2 = RECT { left: vid.l + 12, top: vid.b - 150, right: vid.r - 12, bottom: vid.b - 12 };
            draw_text_rect(hdc, fonts.tiny, rc2, err, C_MUTED, DT_CENTER | DT_WORDBREAK | DT_VCENTER);
        }
    }

    outline_round(hdc, vid.l - 1, vid.t - 1, vid.r + 1, vid.b + 1, 4, C_PANEL2);
}

/// Fake desktop for test mode. The real mouse is NOT touched: the drawn circle
/// shows where the fake pointer is and what the hand would do.
unsafe fn draw_test_screen(hdc: HDC, fonts: &Fonts, snap: &Snapshot, lay: &Layout) {
    let vid = lay.vid;
    let l = vid.l;
    let t = vid.t;
    let r = vid.r;
    let b = vid.b;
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
        hdc, fonts.tiny,
        RECT { left: dr - 110, top: dt + 4, right: dr - 6, bottom: dt + 18 },
        "fake screen", rgb(110, 130, 150), DT_RIGHT | DT_SINGLELINE,
    );

    // Map the pointer from screen pixels into the fake desktop.
    let sc = snap.screen;
    let sw = (sc.width.max(2) - 1) as f32;
    let sh = (sc.height.max(2) - 1) as f32;
    let u = ((snap.cursor.x - sc.left as f32) / sw).clamp(0.0, 1.0);
    let v = ((snap.cursor.y - sc.top as f32) / sh).clamp(0.0, 1.0);
    let cx = dl + 16 + (u * (dr - dl - 32).max(1) as f32).round() as i32;
    let cy = dt + 16 + (v * (db - dt - 32).max(1) as f32).round() as i32;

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
    draw_text(hdc, fonts.body_bold, l + 12, t + 8, "TEST MODE - FAKE MOUSE (real mouse is not touched)", C_AMBER);
    draw_text(
        hdc, fonts.tiny, l + 12, t + 28,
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
                    "Control is OFF. Hold {} for {:.1} s, or click the status box, to start.",
                    names.join(" or "),
                    snap.settings.fist_hold_ms as f32 / 1000.0
                )
            }
        };
        let rc = RECT { left: dl + 20, top: dt + (db - dt) / 2 - 18, right: dr - 20, bottom: dt + (db - dt) / 2 + 18 };
        draw_text_rect(hdc, fonts.small, rc, &msg, C_MUTED, DT_CENTER | DT_SINGLELINE | DT_VCENTER);
    }

    // Bottom strip: button states and last action.
    let by = b - 36;
    let bh = 24;
    let left_col = if snap.left_down { C_ACCENT } else { C_PANEL2 };
    let right_col = if snap.right_down { C_RED } else { C_PANEL2 };
    fill_round(hdc, l + 12, by, l + 82, by + bh, 6, left_col);
    draw_text_rect(hdc, fonts.tiny, RECT { left: l + 12, top: by, right: l + 82, bottom: by + bh }, "LEFT", C_TEXT, DT_CENTER | DT_SINGLELINE | DT_VCENTER);
    fill_round(hdc, l + 88, by, l + 158, by + bh, 6, right_col);
    draw_text_rect(hdc, fonts.tiny, RECT { left: l + 88, top: by, right: l + 158, bottom: by + bh }, "RIGHT", C_TEXT, DT_CENTER | DT_SINGLELINE | DT_VCENTER);
    draw_text_rect(
        hdc, fonts.small,
        RECT { left: l + 170, top: by, right: r - 12, bottom: by + bh },
        &format!("Action: {}", snap.last_action), C_TEXT, DT_LEFT | DT_SINGLELINE | DT_VCENTER,
    );

    outline_round(hdc, vid.l - 1, vid.t - 1, vid.r + 1, vid.b + 1, 4, C_AMBER);
}

unsafe fn draw_bars(hdc: HDC, fonts: &Fonts, snap: &Snapshot, lay: &Layout) {
    let left = lay.vid.l;
    let total = NUM_POSES + snap.custom_names.len();
    let title = format!("GESTURE CONFIDENCE - ALL {total} GESTURES (built-in + yours)");
    draw_text(hdc, fonts.label, left + 4, lay.bars_label_y, &title, C_MUTED);
    let best = if snap.hand_valid {
        (0..NUM_POSES).max_by(|&a, &b| {
            snap.pose_probs[a].partial_cmp(&snap.pose_probs[b]).unwrap_or(std::cmp::Ordering::Equal)
        }).unwrap_or(0)
    } else {
        255
    };
    let bx = lay.bars_x;
    let bw = lay.bars_w;
    for i in 0..NUM_POSES {
        let y = lay.bars_y0 + i as i32 * 18;
        let p = if snap.hand_valid { snap.pose_probs[i].clamp(0.0, 1.0) } else { 0.0 };
        let active = i == best;
        let label_color = if active { C_TEXT } else { C_MUTED };
        draw_text(hdc, if active { fonts.body_bold } else { fonts.tiny }, left + 4, y - 1, POSE_NAMES[i], label_color);
        fill_round(hdc, bx, y + 2, bx + bw, y + 13, 5, C_BAR_BG);
        let fill = (p * bw as f32).round() as i32;
        if fill >= 6 {
            let col = if active { C_ACCENT } else { rgb(70, 100, 130) };
            fill_round(hdc, bx, y + 2, bx + fill, y + 13, 5, col);
        }
        let pct = if snap.hand_valid { format!("{:.0}%", p * 100.0) } else { "-".to_string() };
        draw_text(hdc, fonts.tiny, bx + bw + 10, y - 1, &pct, label_color);
    }
    // Gestures taught by the user, live under the webcam too.
    if !snap.custom_names.is_empty() {
        let mut y = lay.bars_y0 + NUM_POSES as i32 * 18 + 8;
        draw_text(hdc, fonts.label, left + 4, y, "YOUR GESTURES (trained by you)", C_ACCENT);
        y += 18;
        for (ci, name) in snap.custom_names.iter().enumerate() {
            let p = if snap.hand_valid {
                snap.custom_probs.get(ci).copied().unwrap_or(0.0).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let active = snap.hand_valid && snap.custom_top == Some(ci);
            let label_color = if active { C_TEXT } else { C_MUTED };
            draw_text(hdc, if active { fonts.body_bold } else { fonts.tiny }, left + 4, y - 1, name, label_color);
            fill_round(hdc, bx, y + 2, bx + bw, y + 13, 5, C_BAR_BG);
            let fill = (p * bw as f32).round() as i32;
            if fill >= 6 {
                let col = if active { C_GREEN } else { rgb(70, 100, 130) };
                fill_round(hdc, bx, y + 2, bx + fill, y + 13, 5, col);
            }
            let pct = if snap.hand_valid { format!("{:.0}%", p * 100.0) } else { "-".to_string() };
            draw_text(hdc, fonts.tiny, bx + bw + 10, y - 1, &pct, label_color);
            y += 18;
        }
    }
}

/// One settings row: label text on the left, '-' and '+' buttons on the right.
#[allow(clippy::too_many_arguments)]
unsafe fn stepper_row(
    hdc: HDC, fonts: &Fonts, hover: Option<usize>, hits: &mut Vec<Hit>,
    px: i32, pw: i32, y: i32, label: &str,
    minus_id: usize, plus_id: usize,
) {
    draw_text(hdc, fonts.small, px + 2, y + 5, label, C_TEXT);
    let minus = Rect::new(px + pw - 2 * SMALL_BTN_W - 4, y, px + pw - SMALL_BTN_W - 4, y + ROW_BTN_H);
    let plus = Rect::new(px + pw - SMALL_BTN_W, y, px + pw, y + ROW_BTN_H);
    button(hdc, fonts.body_bold, minus_id, minus, "-", C_BTN, hover == Some(minus_id), hits);
    button(hdc, fonts.body_bold, plus_id, plus, "+", C_BTN, hover == Some(plus_id), hits);
}

unsafe fn draw_panel(
    hdc: HDC, fonts: &Fonts, st: &GuiState, snap: &Snapshot, lay: &Layout, hits: &mut Vec<Hit>,
) {
    let hover = st.hover;
    let panel = lay.panel;
    let px = lay.px;
    let pw = lay.pw;
    fill_round(hdc, panel.l, panel.t, panel.r, panel.b, 10, C_PANEL);

    draw_text(hdc, fonts.title, px, 14, "Mausely Win7", C_TEXT);
    draw_text(hdc, fonts.subtitle, px + 1, 46, "Hand-gesture mouse  -  camera + AI on your PC", C_MUTED);

    let calibrating = snap.settings.calibrating;
    let s = &snap.settings;

    // Big status box; it is clickable.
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
    let sr = lay.status;
    let box_col = if hover == Some(ID_STATUS) { lighten(box_color, 18) } else { box_color };
    fill_round(hdc, sr.l, sr.t, sr.r, sr.b, 8, box_col);
    outline_round(hdc, sr.l, sr.t, sr.r, sr.b, 8, lighten(box_color, 40));
    hits.push(Hit { id: ID_STATUS, r: sr });
    draw_text_rect(
        hdc, fonts.control,
        RECT { left: sr.l, top: sr.t + 2, right: sr.r, bottom: sr.t + 30 },
        box_text, C_TEXT, DT_CENTER | DT_VCENTER | DT_SINGLELINE,
    );
    draw_text_rect(
        hdc, fonts.tiny,
        RECT { left: sr.l, top: sr.t + 26, right: sr.r, bottom: sr.t + 44 },
        box_hint, rgb(232, 240, 248), DT_CENTER | DT_VCENTER | DT_SINGLELINE,
    );
    // Hold progress bar inside the status box: white = fist hold (start/stop),
    // amber = dwell click countdown.
    let bar = Rect::new(sr.l + 10, sr.b - 12, sr.r - 10, sr.b - 6);
    fill_round(hdc, bar.l, bar.t, bar.r, bar.b, 3, rgb(20, 26, 32));
    let fp = if snap.hand_valid && !calibrating && !snap.paused_video {
        snap.fist_progress.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let dp = if snap.hand_valid && !calibrating && !snap.paused_video {
        snap.dwell_progress.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let (prog, prog_col) = if fp > 0.01 { (fp, C_TEXT) } else { (dp, C_AMBER) };
    if prog > 0.01 {
        let w = ((bar.r - bar.l) as f32 * prog).round() as i32;
        if w >= 4 {
            fill_round(hdc, bar.l, bar.t, bar.l + w, bar.b, 3, prog_col);
        }
    }

    // Current gesture and its function.
    draw_text(hdc, fonts.label, px + 1, 134, "CURRENT GESTURE", C_MUTED);
    draw_text(hdc, fonts.gesture, px, 145, &gesture_text(snap), gesture_color(snap));
    draw_text(hdc, fonts.tiny, px + 1, 177, &gesture_func_text(snap), C_MUTED);

    // Live info.
    let hand_line = match (snap.hand_valid, snap.hand_side) {
        (true, Some(HandSide::Right)) => "Hand: RIGHT hand detected",
        (true, Some(HandSide::Left)) => "Hand: LEFT hand detected",
        (true, _) => "Hand: detected",
        _ => "Hand: not detected",
    };
    let hand_color = if snap.hand_valid { C_GREEN } else { C_MUTED };
    draw_text(hdc, fonts.small, px + 1, 196, hand_line, hand_color);
    let pose_prob = if snap.hand_valid {
        snap.pose_probs.iter().cloned().fold(0.0f32, f32::max) * 100.0
    } else {
        0.0
    };
    draw_text(
        hdc, fonts.small, px + 1, 196 + 17,
        &format!("Speed: {:.1} fps    Gesture match: {:.0}%", snap.fps, pose_prob),
        C_TEXT,
    );
    draw_text(
        hdc, fonts.small, px + 1, 196 + 34,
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
    draw_text(hdc, fonts.small, px + 1, 196 + 51, &cam_line, cam_color);

    fill_rect(hdc, px, 266, px + pw, 267, C_PANEL2);

    // Settings. All buttons are drawn on the page and hit-tested in WM_LBUTTONDOWN.
    draw_text(hdc, fonts.label, px + 1, 272, "SETTINGS (everything can be changed)", C_ACCENT);
    let row_y = lay.row_y;
    let ry = |i: i32| row_y + i * ROW_H;
    let full = |y: i32| Rect::new(px, y, px + pw, y + ROW_BTN_H);

    // Row 0: pointer mode.
    button(
        hdc, fonts.small, ID_POINTER, full(ry(0)),
        match s.pointer {
            PointerMode::IndexTip => "Pointer: INDEX FINGERTIP",
            PointerMode::Palm => "Pointer: PALM CENTRE",
        },
        C_BTN, hover == Some(ID_POINTER), hits,
    );
    // Row 1: stability / smoothing.
    stepper_row(
        hdc, fonts, hover, hits, px, pw, ry(1),
        &format!("Stability (smoothing): {} / 10", s.stability), ID_STAB_MINUS, ID_STAB_PLUS,
    );
    // Row 2: speed limit.
    stepper_row(
        hdc, fonts, hover, hits, px, pw, ry(2),
        &format!("Pointer speed: {} / 10", s.speed), ID_SPEED_MINUS, ID_SPEED_PLUS,
    );
    // Row 3: dead zone.
    stepper_row(
        hdc, fonts, hover, hits, px, pw, ry(3),
        &format!("Dead zone (anti-shake): {} / 10", s.deadzone), ID_DEAD_MINUS, ID_DEAD_PLUS,
    );
    // Row 4: hold time of the stop/resume gesture.
    stepper_row(
        hdc, fonts, hover, hits, px, pw, ry(4),
        &format!("Fist hold to stop: {:.1} s", s.fist_hold_ms as f32 / 1000.0), ID_FIST_MINUS, ID_FIST_PLUS,
    );
    // Row 5: scroll speed.
    stepper_row(
        hdc, fonts, hover, hits, px, pw, ry(5),
        &format!("Scroll speed: {} / 10", s.scroll_speed), ID_SCROLL_MINUS, ID_SCROLL_PLUS,
    );
    // Row 6: how far the hand moves before a click becomes a drag.
    stepper_row(
        hdc, fonts, hover, hits, px, pw, ry(6),
        &format!("Drag start (click hold): {} / 10", s.drag_level), ID_DRAG_MINUS, ID_DRAG_PLUS,
    );
    // Row 7: smart scroll separation.
    button(
        hdc, fonts.small, ID_SMART, full(ry(7)),
        &format!("Scroll check (V sign vs pinch): {}", if s.smart_scroll { "ON" } else { "OFF" }),
        if s.smart_scroll { C_BTN_ON } else { C_BTN }, hover == Some(ID_SMART), hits,
    );
    // Row 8: calibration.
    let cal_label = if calibrating {
        if snap.cal_first.is_none() { "Set point 1" } else { "Set point 2" }
    } else {
        "Calibrate area"
    };
    let reset_label = if calibrating { "Cancel" } else { "Reset area" };
    let half = pw / 2;
    let cal_rect = Rect::new(px, ry(8), px + half - 2, ry(8) + ROW_BTN_H);
    let reset_rect = Rect::new(px + half + 2, ry(8), px + pw, ry(8) + ROW_BTN_H);
    button(hdc, fonts.small, ID_CAL, cal_rect, cal_label, C_BTN, hover == Some(ID_CAL), hits);
    button(hdc, fonts.small, ID_RESET, reset_rect, reset_label, C_BTN, hover == Some(ID_RESET), hits);
    // Row 9: test mode.
    button(
        hdc, fonts.small, ID_TEST, full(ry(9)),
        &format!("Test mode (fake mouse circle): {}", if snap.test_mode { "ON" } else { "OFF" }),
        if snap.test_mode { C_BTN_ON } else { C_BTN }, hover == Some(ID_TEST), hits,
    );
    // Row 10: tap click (dip the index finger).
    button(
        hdc, fonts.small, ID_TAP, full(ry(10)),
        &format!("Tap click (dip index finger): {}", if s.tap_click { "ON" } else { "OFF" }),
        if s.tap_click { C_BTN_ON } else { C_BTN }, hover == Some(ID_TAP), hits,
    );
    // Row 11: dwell click (rest the pointer still).
    button(
        hdc, fonts.small, ID_DWELL, full(ry(11)),
        &format!("Dwell click (hold still to click): {}", if s.dwell_click { "ON" } else { "OFF" }),
        if s.dwell_click { C_BTN_ON } else { C_BTN }, hover == Some(ID_DWELL), hits,
    );
    // Row 12: dwell time.
    stepper_row(
        hdc, fonts, hover, hits, px, pw, ry(12),
        &format!("Dwell click time: {:.1} s", s.dwell_ms as f32 / 1000.0), ID_DWELL_MINUS, ID_DWELL_PLUS,
    );
    // Row 13: fast search (palm detector on every 2nd frame when no hand).
    button(
        hdc, fonts.small, ID_FAST, full(ry(13)),
        &format!("Fast search (half palm checks): {}", if s.fast_search { "ON" } else { "OFF" }),
        if s.fast_search { C_BTN_ON } else { C_BTN }, hover == Some(ID_FAST), hits,
    );
    // Row 14: which hand controls the mouse (the other hand is ignored).
    button(
        hdc, fonts.small, ID_HAND, full(ry(14)),
        &format!("Hand to use: {}", s.hand_side.label()),
        if s.hand_side == HandSide::Either { C_BTN } else { C_BTN_ON },
        hover == Some(ID_HAND), hits,
    );
    // Row 15: beep when control turns ON or OFF.
    button(
        hdc, fonts.small, ID_BEEP, full(ry(15)),
        &format!("Beep when ON / OFF: {}", if s.beep { "ON" } else { "OFF" }),
        if s.beep { C_BTN_ON } else { C_BTN }, hover == Some(ID_BEEP), hits,
    );

    let rows_bottom = ry(16);
    let div2 = rows_bottom + 6;
    fill_rect(hdc, px, div2, px + pw, div2 + 1, C_PANEL2);

    // Every gesture is listed here. Its button cycles the function it runs.
    draw_text(hdc, fonts.label, px + 1, div2 + 5, "GESTURES - click a button to change its function", C_ACCENT);
    for i in 0..NUM_POSES {
        let y = lay.gest_y + i as i32 * GEST_ROW_H;
        let active = snap.hand_valid && snap.pose.map(|p| p as usize) == Some(i);
        let off = s.funcs[i] == Func::Off;
        let col = if active {
            C_TEXT
        } else if off {
            C_GRAY
        } else {
            C_MUTED
        };
        draw_text(hdc, if active { fonts.body_bold } else { fonts.small }, px + 1, y + 4, POSE_NAMES[i], col);
        let id = ID_GEST_BASE + i;
        let br = Rect::new(px + pw - GEST_BTN_W, y, px + pw, y + GEST_BTN_H);
        let on = s.funcs[i] != Func::Off;
        button(
            hdc, fonts.small, id, br, FUNC_NAMES[s.funcs[i] as usize],
            if on { C_BTN_ON } else { C_BTN }, hover == Some(id), hits,
        );
    }

    // Custom gestures: define / teach your own gesture with the webcam.
    let cl = lay.cust_label_y;
    fill_rect(hdc, px, cl - 8, px + pw, cl - 7, C_PANEL2);
    draw_text(hdc, fonts.label, px + 1, cl, "YOUR GESTURES - define & teach your own", C_ACCENT);
    let nr = lay.cust_name;
    fill_round(hdc, nr.l, nr.t, nr.r, nr.b, 5, C_BG);
    outline_round(hdc, nr.l, nr.t, nr.r, nr.b, 5, if st.name_focus { C_ACCENT } else { rgb(74, 92, 112) });
    let name_show = if st.name_input.is_empty() {
        if st.name_focus { "|".to_string() } else { "Click here and type a name (e.g. MY SIGN)".to_string() }
    } else if st.name_focus {
        format!("{}|", st.name_input)
    } else {
        st.name_input.clone()
    };
    draw_text(
        hdc, fonts.small, nr.l + 8, nr.t + 6, &name_show,
        if st.name_input.is_empty() && !st.name_focus { C_GRAY } else { C_TEXT },
    );
    hits.push(Hit { id: ID_NAME_BOX, r: nr });
    button(
        hdc, fonts.small, ID_CUSTOM_ADD, lay.cust_add,
        &format!("Add sample of this hand to '{}'", if st.name_input.trim().is_empty() { "?" } else { st.name_input.trim() }),
        C_BTN, hover == Some(ID_CUSTOM_ADD), hits,
    );
    button(hdc, fonts.small, ID_CUSTOM_TRAIN, lay.cust_train, "Train & save custom gestures", C_BTN_ON, hover == Some(ID_CUSTOM_TRAIN), hits);
    button(hdc, fonts.small, ID_CUSTOM_UNDO, lay.cust_undo, "Undo sample", C_BTN, hover == Some(ID_CUSTOM_UNDO), hits);
    button(hdc, fonts.small, ID_CUSTOM_CLEAR, lay.cust_clear, "Clear samples", C_BTN, hover == Some(ID_CUSTOM_CLEAR), hits);
    let msg = if snap.custom_msg.is_empty() {
        "1) type a name  2) show the hand and press Add sample 3-5 times  3) Train & save.".to_string()
    } else {
        snap.custom_msg.clone()
    };
    draw_text_rect(
        hdc, fonts.tiny,
        RECT { left: px + 1, top: lay.cust_msg_y, right: px + pw, bottom: lay.cust_msg_y + 28 },
        &msg, C_MUTED, DT_LEFT | DT_WORDBREAK,
    );
    if snap.custom_names.is_empty() {
        draw_text(hdc, fonts.tiny, px + 1, lay.cust_list_y, "No custom gestures trained yet.", C_GRAY);
    }
    for (ci, name) in snap.custom_names.iter().enumerate() {
        let y = lay.cust_list_y + ci as i32 * 22;
        let cnt = snap.custom_counts.get(ci).copied().unwrap_or(0);
        let active = snap.hand_valid && snap.custom_top == Some(ci);
        let pct = if snap.hand_valid {
            let p = snap.custom_probs.get(ci).copied().unwrap_or(0.0);
            format!("{:.0}%", p * 100.0)
        } else {
            "-".to_string()
        };
        let col = if active { C_TEXT } else { C_GRAY };
        draw_text(hdc, if active { fonts.body_bold } else { fonts.small }, px + 1, y + 2, name, col);
        draw_text(hdc, fonts.tiny, px + pw - 96, y + 3, &format!("{cnt} smp  {pct}"), C_MUTED);
    }

    // Hint / calibration status.
    let hint_text = if snap.cal_hint.is_empty() {
        "Click the status box to start or stop control. Ctrl+Alt+M works everywhere. Mouse wheel or the scroll bar shows everything."
            .to_string()
    } else {
        snap.cal_hint.clone()
    };
    let hint_color = if calibrating { C_AMBER } else { C_MUTED };
    draw_text_rect(
        hdc, fonts.tiny,
        RECT { left: px + 1, top: lay.hint.t, right: px + pw, bottom: lay.hint.b },
        &hint_text, hint_color, DT_LEFT | DT_WORDBREAK,
    );

    button(hdc, fonts.body_bold, ID_EXIT, lay.exit, "Exit", C_BTN, hover == Some(ID_EXIT), hits);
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
    } else if let Some(ci) = snap.custom_top {
        match snap.custom_names.get(ci) {
            Some(n) => format!("{n} (yours)"),
            None => "-".to_string(),
        }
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
        if let Some(ci) = snap.custom_top {
            let n = snap.custom_names.get(ci).cloned().unwrap_or_default();
            return format!("Your custom gesture '{n}' (listed under webcam)");
        }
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
    (0..NUM_POSES)
        .filter(|&i| snap.settings.funcs[i] == Func::Toggle)
        .map(|i| POSE_NAMES[i])
        .collect()
}

// ------------------------------------------------------------------ scroll

unsafe fn client_size(hwnd: HWND) -> (i32, i32) {
    let mut cr = RECT { left: 0, top: 0, right: 0, bottom: 0 };
    GetClientRect(hwnd, &mut cr);
    ((cr.right - cr.left).max(1), (cr.bottom - cr.top).max(1))
}

unsafe fn sync_scrollbar(hwnd: HWND, st: &GuiState, ch: i32) {
    let si = SCROLLINFO {
        cb_size: std::mem::size_of::<SCROLLINFO>() as u32,
        f_mask: SIF_RANGE | SIF_PAGE | SIF_POS,
        n_min: 0,
        n_max: (st.page_h - 1).max(0),
        n_page: ch.max(1) as u32,
        n_pos: st.scroll_y,
        n_track_pos: 0,
    };
    SetScrollInfo(hwnd, SB_VERT, &si, 1);
}

unsafe fn on_layout_changed(hwnd: HWND, st: &mut GuiState) {
    let (cw, ch) = client_size(hwnd);
    let lay = compute_layout(cw, ch, st.handle.snapshot().custom_names.len() as i32);
    st.page_h = lay.page_h;
    let max_scroll = (st.page_h - ch).max(0);
    st.scroll_y = st.scroll_y.clamp(0, max_scroll);
    sync_scrollbar(hwnd, st, ch);
}

unsafe fn update_hover(hwnd: HWND, st: &mut GuiState) {
    let py = st.mouse.1 + st.scroll_y;
    let mut hv = None;
    for h in st.hits.iter().rev() {
        if h.r.at(st.mouse.0, py) {
            hv = Some(h.id);
            break;
        }
    }
    if hv != st.hover {
        st.hover = hv;
        InvalidateRect(hwnd, std::ptr::null(), 0);
    }
}

unsafe fn set_scroll(hwnd: HWND, st: &mut GuiState, y: i32) {
    let (_cw, ch) = client_size(hwnd);
    let max_scroll = (st.page_h - ch).max(0);
    st.scroll_y = y.clamp(0, max_scroll);
    sync_scrollbar(hwnd, st, ch);
    update_hover(hwnd, st);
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
                let (cw, ch) = client_size(hwnd);
                diag::log(&format!("gui: WM_SIZE {cw}x{ch}"));
                on_layout_changed(hwnd, st);
                InvalidateRect(hwnd, std::ptr::null(), 0);
            }
            0
        }
        WM_VSCROLL => {
            if !st_ptr.is_null() {
                let st = &mut *st_ptr;
                let (_cw, ch) = client_size(hwnd);
                let code = (wp & 0xFFFF) as u32;
                let mut new_y = st.scroll_y;
                match code {
                    SB_LINEUP => new_y -= 48,
                    SB_LINEDOWN => new_y += 48,
                    SB_PAGEUP => new_y -= (ch - 48).max(32),
                    SB_PAGEDOWN => new_y += (ch - 48).max(32),
                    SB_THUMBTRACK | SB_THUMBPOSITION => {
                        let mut si: SCROLLINFO = std::mem::zeroed();
                        si.cb_size = std::mem::size_of::<SCROLLINFO>() as u32;
                        si.f_mask = SIF_TRACKPOS;
                        if GetScrollInfo(hwnd, SB_VERT, &mut si) != 0 {
                            new_y = si.n_track_pos;
                        }
                    }
                    SB_TOP => new_y = 0,
                    SB_BOTTOM => new_y = st.page_h,
                    _ => {}
                }
                set_scroll(hwnd, st, new_y);
            }
            0
        }
        WM_MOUSEWHEEL => {
            if !st_ptr.is_null() {
                let st = &mut *st_ptr;
                let delta = ((wp >> 16) & 0xFFFF) as u16 as i16 as i32;
                if delta != 0 {
                    let steps = if delta > 0 { (delta / 120).max(1) } else { (delta / 120).min(-1) };
                    set_scroll(hwnd, st, st.scroll_y - steps * 60);
                }
            }
            0
        }
        WM_LBUTTONDOWN => {
            if !st_ptr.is_null() {
                let st = &mut *st_ptr;
                let mx = (lp & 0xFFFF) as i16 as i32;
                let my = ((lp >> 16) & 0xFFFF) as i16 as i32;
                let py = my + st.scroll_y;
                let mut chosen = None;
                for h in st.hits.iter().rev() {
                    if h.r.at(mx, py) {
                        chosen = Some(h.id);
                        break;
                    }
                }
                st.name_focus = chosen == Some(ID_NAME_BOX);
                if let Some(id) = chosen {
                    handle_command(st, hwnd, id);
                }
            }
            0
        }
        WM_CHAR => {
            if !st_ptr.is_null() {
                let st = &mut *st_ptr;
                if st.name_focus {
                    let c = wp as u32;
                    if c == 8 || c == 127 {
                        st.name_input.pop();
                    } else if c == 13 {
                        handle_command(st, hwnd, ID_CUSTOM_ADD);
                    } else if c >= 32 && c < 127 && st.name_input.len() < 24 {
                        st.name_input.push((c as u8).to_ascii_uppercase() as char);
                    }
                }
            }
            0
        }
        WM_TIMER => {
            if !st_ptr.is_null() {
                let st = &mut *st_ptr;
                let snap = st.handle.snapshot();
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
                // Keep the hover highlight correct under the real mouse cursor.
                let mut pt = POINT { x: 0, y: 0 };
                if GetCursorPos(&mut pt) != 0 {
                    ScreenToClient(hwnd, &mut pt);
                    st.mouse = (pt.x, pt.y);
                    update_hover(hwnd, st);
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
            diag::log("gui: WM_DESTROY");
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

/// A settings button or mode button was clicked.
unsafe fn handle_command(st: &mut GuiState, hwnd: HWND, id: usize) {
    match id {
        ID_NAME_BOX => {
            st.name_focus = true;
            return;
        }
        ID_CUSTOM_ADD => {
            diag::log(&format!("gui: Add sample '{}'", st.name_input));
            if st.name_input.trim().is_empty() {
                st.name_focus = true;
            } else {
                st.handle.custom_add(&st.name_input);
            }
            return;
        }
        ID_CUSTOM_TRAIN => {
            diag::log("gui: Train & save custom gestures");
            st.handle.custom_train();
            return;
        }
        ID_CUSTOM_UNDO => {
            diag::log("gui: Undo custom sample");
            st.handle.custom_undo();
            return;
        }
        ID_CUSTOM_CLEAR => {
            diag::log("gui: Clear custom samples");
            st.handle.custom_clear();
            return;
        }
        _ => {}
    }
    if id >= ID_GEST_BASE && id < ID_GEST_BASE + NUM_POSES {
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
        ID_STATUS => {
            if snap.paused_video {
                st.handle.set_paused(false);
            } else {
                st.handle.request_toggle();
            }
        }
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
        ID_FIST_MINUS | ID_FIST_PLUS => {
            if id == ID_FIST_MINUS {
                s.fist_hold_ms = s.fist_hold_ms.saturating_sub(100).max(200);
            } else {
                s.fist_hold_ms = (s.fist_hold_ms + 100).min(3000);
            }
            st.handle.update_settings(s);
        }
        ID_SCROLL_MINUS | ID_SCROLL_PLUS => {
            if id == ID_SCROLL_MINUS { s.scroll_speed = s.scroll_speed.saturating_sub(1).max(1); }
            else { s.scroll_speed = (s.scroll_speed + 1).min(10); }
            st.handle.update_settings(s);
        }
        ID_DRAG_MINUS | ID_DRAG_PLUS => {
            if id == ID_DRAG_MINUS { s.drag_level = s.drag_level.saturating_sub(1).max(1); }
            else { s.drag_level = (s.drag_level + 1).min(10); }
            st.handle.update_settings(s);
        }
        ID_SMART => {
            s.smart_scroll = !s.smart_scroll;
            st.handle.update_settings(s);
        }
        ID_TAP => {
            s.tap_click = !s.tap_click;
            st.handle.update_settings(s);
        }
        ID_DWELL => {
            s.dwell_click = !s.dwell_click;
            st.handle.update_settings(s);
        }
        ID_DWELL_MINUS | ID_DWELL_PLUS => {
            if id == ID_DWELL_MINUS {
                s.dwell_ms = s.dwell_ms.saturating_sub(100).max(300);
            } else {
                s.dwell_ms = (s.dwell_ms + 100).min(3000);
            }
            st.handle.update_settings(s);
        }
        ID_FAST => {
            s.fast_search = !s.fast_search;
            st.handle.update_settings(s);
        }
        ID_HAND => {
            s.hand_side = s.hand_side.next();
            st.handle.update_settings(s);
        }
        ID_BEEP => {
            s.beep = !s.beep;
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

/// Open the GUI window and run the message loop until the user closes it.
pub fn run(models: &Path, camera_index: usize) {
    diag::log(&format!("gui: run start (camera #{camera_index}, models {})", models.display()));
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
        let atom = RegisterClassExW(&wc);
        diag::log(&format!("gui: RegisterClassExW main -> {atom} (last error {})", GetLastError()));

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
        let atom2 = RegisterClassExW(&oclass);
        diag::log(&format!("gui: RegisterClassExW overlay -> {atom2} (last error {})", GetLastError()));

        // Resizable, with a vertical scroll bar: the page can be taller than
        // the screen (more settings can be added without hiding anything).
        let style = WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_THICKFRAME | WS_MINIMIZEBOX
            | WS_MAXIMIZEBOX | WS_VSCROLL;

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
        diag::log("gui: fonts created");
        diag::log(&format!("gui: window {ww}x{wh} at {x},{y} (work area {work_w}x{work_h})"));

        let title = to_wide("Mausely Win7 - hand gesture mouse");
        let hwnd = CreateWindowExW(
            0, class_name.as_ptr(), title.as_ptr(), style, x, y, ww, wh,
            std::ptr::null_mut(), std::ptr::null_mut(), hinst, std::ptr::null_mut(),
        );
        if hwnd.is_null() {
            diag::log(&format!("gui: CreateWindowExW FAILED (last error {})", GetLastError()));
            eprintln!("Cannot create the GUI window.");
            let mut handle = handle;
            handle.stop_and_wait(500);
            return;
        }
        diag::log(&format!("gui: CreateWindowExW ok hwnd=0x{:X}", hwnd as usize));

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
        diag::log(&format!("gui: overlay window 0x{:X}", overlay as usize));

        let mut state = Box::new(GuiState {
            name_input: String::new(),
            name_focus: false,
            handle,
            fonts,
            flip: Vec::new(),
            last_esc: false,
            overlay,
            overlay_shown: false,
            scroll_y: 0,
            page_h: PAGE_H,
            hits: Vec::new(),
            hover: None,
            mouse: (-1, -1),
        });
        STATE.store(&mut *state as *mut GuiState, Ordering::SeqCst);

        on_layout_changed(hwnd, &mut *state);
        SetTimer(hwnd, 1, 40, std::ptr::null_mut());
        diag::log("gui: showing window");
        ShowWindow(hwnd, SW_SHOW);
        UpdateWindow(hwnd);
        diag::log("gui: message loop start");

        let mut msg: MSG = std::mem::zeroed();
        while GetMessageW(&mut msg, std::ptr::null_mut(), 0, 0) > 0 {
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
        diag::log("gui: message loop end");

        STATE.store(std::ptr::null_mut(), Ordering::SeqCst);
        if !state.overlay.is_null() {
            DestroyWindow(state.overlay);
            state.overlay = std::ptr::null_mut();
        }
        state.handle.stop_and_wait(1000);
    }
}
