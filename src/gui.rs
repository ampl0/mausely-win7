//! Native Win32/GDI GUI: live camera view + tabbed pages (Control, Gestures,
//! Train, Settings, Help). Uses only Windows 7 APIs (user32 + gdi32), so there
//! is no extra DLL and no GPU requirement.
//!
//! The camera view is always visible on the left; the right panel switches
//! tabs, so nothing scrolls out of sight. Every control is drawn directly on
//! the window (no child windows) and clicks are matched against the rectangles
//! drawn in the last paint.
//!
//! Keyboard:
//!   Esc                   close the window (first leaves the name box)
//!   1-9, A-Z              gesture keys: pick a gesture / save a sample in Train
//!   Space                 save a sample for the selected gesture (Train tab)
//!   Ctrl+Alt+M            turn control ON / OFF (works anywhere)
//!
//! While the Train tab is open, control is paused and the fist toggle is
//! ignored, so teaching a gesture never moves the real mouse or clicks.
#![cfg(windows)]

use std::ffi::c_void;
use std::path::Path;
use std::sync::atomic::{AtomicPtr, Ordering};

use mausely_core::custom::slot_key;
use mausely_core::diag;
use mausely_core::geometry::Vec2;
use mausely_core::gesture::{Func, FUNC_NAMES, NUM_POSES};
use mausely_core::settings::{HandSide, PointerMode};
use mausely_core::live::{self, LiveHandle, SampleView, Snapshot, POSE_NAMES};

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
struct MINMAXINFO {
    reserved: POINT,
    max_size: POINT,
    max_pos: POINT,
    min_track: POINT,
    max_track: POINT,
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
    fn GetSystemMetrics(index: i32) -> i32;
    fn GetCursorPos(pt: *mut POINT) -> i32;
    fn ScreenToClient(hwnd: HWND, pt: *mut POINT) -> i32;
    fn SetWindowPos(hwnd: HWND, after: HWND, x: i32, y: i32, w: i32, h: i32, flags: u32) -> i32;
    fn SetLayeredWindowAttributes(hwnd: HWND, key: u32, alpha: u8, flags: u32) -> i32;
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
    #[allow(clippy::too_many_arguments)]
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
const WM_LBUTTONDOWN: u32 = 0x0201;
const WM_GETMINMAXINFO: u32 = 0x0024;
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
const SPI_GETWORKAREA: u32 = 0x30;
const SM_CXSCREEN: i32 = 0;
const SM_CYSCREEN: i32 = 1;
const IDC_ARROW: usize = 32512;

const ID_STATUS: usize = 1;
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
/// First ID of the gesture-function buttons (slot 0 .. slot 34).
const ID_GEST_BASE: usize = 40;
/// Tab buttons.
const ID_TAB_BASE: usize = 100;
/// Train tab controls.
const ID_TRAIN_BOX: usize = 110;
const ID_TRAIN_ADD: usize = 111;
const ID_TRAIN_SAVE: usize = 112;
const ID_TRAIN_PREV: usize = 113;
const ID_TRAIN_NEXT: usize = 114;
const ID_TRAIN_TRAIN: usize = 115;
const ID_TRAIN_DELGEST: usize = 116;
const ID_TRAIN_UNDO: usize = 117;
const ID_TRAIN_SEL_PREV: usize = 118;
const ID_TRAIN_SEL_NEXT: usize = 119;
/// Sample thumbnails: click = select its gesture, delete = remove the sample.
const ID_SAMPLE_BASE: usize = 600;
const ID_SAMPLE_DEL_BASE: usize = 800;

const DT_LEFT: u32 = 0x0000;
const DT_CENTER: u32 = 0x0001;
const DT_RIGHT: u32 = 0x0002;
const DT_VCENTER: u32 = 0x0004;
const DT_WORDBREAK: u32 = 0x0010;
const DT_SINGLELINE: u32 = 0x0020;
const DT_NOCLIP: u32 = 0x0100;
const DT_END_ELLIPSIS: u32 = 0x8000;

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

// Window layout.
const TB_H: i32 = 52; // top bar (app name + tabs + status pill)
const MIN_W: i32 = 900;
const MIN_H: i32 = 640;
const MARGIN: i32 = 12;
const GAP: i32 = 12;
const PANEL_W: i32 = 466;
const ROW_H: i32 = 29;
const ROW_BTN_H: i32 = 24;
const SMALL_BTN_W: i32 = 34;
const CELL_H: i32 = 96;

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
const C_PANEL: u32 = rgb(24, 30, 38);
const C_CARD: u32 = rgb(31, 39, 49);
const C_PANEL2: u32 = rgb(44, 55, 69);
const C_TEXT: u32 = rgb(233, 239, 246);
const C_MUTED: u32 = rgb(145, 160, 176);
const C_DIM: u32 = rgb(96, 110, 126);
const C_ACCENT: u32 = rgb(64, 170, 245);
const C_GREEN: u32 = rgb(46, 190, 108);
const C_RED: u32 = rgb(214, 72, 58);
const C_AMBER: u32 = rgb(240, 170, 50);
const C_GRAY: u32 = rgb(72, 82, 96);
const C_BAR_BG: u32 = rgb(46, 57, 70);
const C_BTN: u32 = rgb(44, 55, 69);
const C_BTN_ON: u32 = rgb(26, 88, 116);
const C_BTN_HOT: u32 = rgb(30, 112, 72);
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
    fn w(&self) -> i32 {
        self.r - self.l
    }
    fn h(&self) -> i32 {
        self.b - self.t
    }
}

/// A clickable rectangle from the last paint (client coordinates).
#[derive(Clone, Copy)]
struct Hit {
    id: usize,
    arg: usize,
    r: Rect,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Tab {
    Control = 0,
    Gestures = 1,
    Train = 2,
    Settings = 3,
    Help = 4,
}
const TABS: [Tab; 5] = [Tab::Control, Tab::Gestures, Tab::Train, Tab::Settings, Tab::Help];
const TAB_NAMES: [&str; 5] = ["Control", "Gestures", "Train", "Settings", "Help"];

/// Positions of the fixed parts for the current client size.
#[derive(Clone, Copy)]
struct Layout {
    w: i32,
    tabs: [Rect; 5],
    pill: Rect,
    vid: Rect,
    strip: Rect,
    panel: Rect,
    px: i32,
    pw: i32,
}

fn compute_layout(cw: i32, ch: i32) -> Layout {
    let cw = cw.max(MIN_W);
    let ch = ch.max(MIN_H);
    let tab_h = 32;
    let tx0 = 190;
    // Leave room for the app name on the left and the status pill on the right.
    let tab_w = ((cw - tx0 - MARGIN - 232 - 24 - 4 * 6) / 5).clamp(60, 92);
    let mut tabs = [Rect::default(); 5];
    for (i, t) in tabs.iter_mut().enumerate() {
        let l = tx0 + i as i32 * (tab_w + 6);
        *t = Rect::new(l, (TB_H - tab_h) / 2, l + tab_w, (TB_H - tab_h) / 2 + tab_h);
    }
    let pill = Rect::new(cw - MARGIN - 232, 8, cw - MARGIN, TB_H - 8);

    let cy = TB_H + 10;
    let panel_w = PANEL_W.min((cw - 2 * MARGIN - GAP - 300).max(300));
    let left_w = cw - 2 * MARGIN - GAP - panel_w;
    let panel = Rect::new(cw - MARGIN - panel_w, cy, cw - MARGIN, ch - MARGIN);

    // 4:3 camera view that always fits in the left column, above the strip.
    let strip_h = 56;
    let avail_h = ch - MARGIN - cy - strip_h - 6;
    let mut vw = left_w;
    let mut vh = (vw * 3) / 4;
    if vh > avail_h {
        vh = avail_h.max(120);
        vw = (vh * 4) / 3;
    }
    let vid = Rect::new(MARGIN + (left_w - vw) / 2, cy, MARGIN + (left_w - vw) / 2 + vw, cy + vh);
    let strip = Rect::new(MARGIN, vid.b + 6, MARGIN + left_w, vid.b + 6 + strip_h);

    Layout {
        w: cw,
        tabs,
        pill,
        vid,
        strip,
        panel,
        px: panel.l + 14,
        pw: panel.w() - 28,
    }
}

struct GuiState {
    handle: LiveHandle,
    fonts: Fonts,
    flip: Vec<u8>,
    /// Fake-mouse circle window (shown only in test mode).
    overlay: HWND,
    overlay_shown: bool,
    /// Clickable rectangles from the last paint.
    hits: Vec<Hit>,
    hover: Option<usize>,
    mouse: (i32, i32),
    tab: Tab,
    /// Text typed into the "new gesture name" box (Train tab).
    name_input: String,
    /// True while the name box has keyboard focus.
    name_focus: bool,
    /// Gesture slot selected in the Train tab (0..11 built-in, 11+ custom).
    selected: usize,
    /// A new custom name sent to the worker; select it once it appears.
    pending_select: Option<String>,
    /// First sample shown in the Train tab grid.
    sample_page: usize,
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
            title: make_font(21, FW_BOLD),
            control: make_font(18, FW_BOLD),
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
    if r <= l || b <= t {
        return;
    }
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
    DrawTextW(hdc, w.as_ptr(), w.len() as i32 - 1, &mut rc, format | DT_NOCLIP);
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
    button_arg(hdc, font, id, 0, r, label, base, hovered, hits);
}

#[allow(clippy::too_many_arguments)]
unsafe fn button_arg(
    hdc: HDC, font: HFONT, id: usize, arg: usize, r: Rect, label: &str, base: u32, hovered: bool,
    hits: &mut Vec<Hit>,
) {
    let col = if hovered { lighten(base, 22) } else { base };
    fill_round(hdc, r.l, r.t, r.r, r.b, 6, col);
    outline_round(hdc, r.l, r.t, r.r, r.b, 6, if hovered { C_ACCENT } else { rgb(74, 92, 112) });
    let rc = RECT { left: r.l + 4, top: r.t, right: r.r - 4, bottom: r.b };
    draw_text_rect(hdc, font, rc, label, C_TEXT, DT_CENTER | DT_VCENTER | DT_SINGLELINE);
    hits.push(Hit { id, arg, r });
}

/// Draw a BGRA image (top-down rows) scaled into a rectangle.
#[allow(clippy::too_many_arguments)]
unsafe fn draw_bgra(hdc: HDC, x: i32, y: i32, w: i32, h: i32, data: &[u8], fw: i32, fh: i32) {
    if w <= 0 || h <= 0 || fw <= 0 || fh <= 0 || data.len() < (fw as usize) * (fh as usize) * 4 {
        return;
    }
    let bmi = BITMAPINFO {
        bmi_header: BITMAPINFOHEADER {
            bi_size: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
            bi_width: fw,
            bi_height: -fh, // top-down rows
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
        hdc, x, y, w, h, 0, 0, fw, fh, data.as_ptr() as *const c_void, &bmi, DIB_RGB_COLORS, SRCCOPY,
    );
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

/// Gesture name for a gesture slot (0..11 built-in, 11+ custom gesture names).
fn slot_name(snap: &Snapshot, slot: usize) -> Option<String> {
    if slot < NUM_POSES {
        Some(POSE_NAMES[slot].to_string())
    } else {
        snap.custom_list.get(slot - NUM_POSES).map(|(n, _)| n.clone())
    }
}

/// Function assigned to a gesture slot.
fn slot_func(snap: &Snapshot, slot: usize) -> Func {
    if slot < NUM_POSES {
        snap.settings.funcs[slot]
    } else {
        snap.custom_list.get(slot - NUM_POSES).map(|(_, f)| *f).unwrap_or(Func::Off)
    }
}

/// Number of saved samples for a gesture slot.
fn slot_count(snap: &Snapshot, slot: usize) -> usize {
    snap.counts.get(slot).copied().unwrap_or(0)
}

/// Number of gesture slots that exist (built-in + custom names).
fn slot_total(snap: &Snapshot) -> usize {
    NUM_POSES + snap.custom_list.len()
}

/// Live probability of a gesture slot (0..1).
fn slot_prob(snap: &Snapshot, slot: usize) -> f32 {
    if !snap.hand_valid {
        return 0.0;
    }
    let p = if slot < NUM_POSES {
        snap.pose_probs.get(slot).copied().unwrap_or(0.0)
    } else {
        snap.slot_probs.get(slot - NUM_POSES).copied().unwrap_or(0.0)
    };
    p.clamp(0.0, 1.0)
}

/// Find the slot of a gesture name (built-in or custom).
fn slot_of_name(snap: &Snapshot, name: &str) -> Option<usize> {
    if let Some(i) = POSE_NAMES.iter().position(|p| p.eq_ignore_ascii_case(name)) {
        return Some(i);
    }
    snap.custom_list.iter().position(|(n, _)| n == name).map(|i| NUM_POSES + i)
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
    let lay = compute_layout(w, h);
    if let Some(n) = paint_no {
        diag::log(&format!(
            "gui: paint #{n} {w}x{h} tab={:?} stage='{}' error={:?} custom={} hand={}",
            st.tab, snap.stage, snap.error, snap.custom_list.len(), snap.hand_valid
        ));
    }
    // Keep the selection inside the existing slots.
    let total = slot_total(&snap);
    if st.selected >= total {
        st.selected = 0;
    }
    if let Some(name) = st.pending_select.clone() {
        if let Some(i) = live::builtin_index(&name) {
            st.selected = i;
            st.pending_select = None;
        } else if let Some(i) = snap.custom_list.iter().position(|(n, _)| n == &name) {
            st.selected = NUM_POSES + i;
            st.pending_select = None;
        }
    }

    let mem = CreateCompatibleDC(target);
    let bmp = CreateCompatibleBitmap(target, w, h);
    let old_bmp = SelectObject(mem, bmp);
    SetBkMode(mem, TRANSPARENT);

    fill_rect(mem, 0, 0, w, h, C_BG);

    let mut hits: Vec<Hit> = Vec::new();
    draw_top_bar(mem, &st.fonts, st, &snap, &lay, &mut hits);
    draw_video(mem, &st.fonts, &mut st.flip, &snap, &lay);
    draw_strip(mem, &st.fonts, &snap, &lay);
    draw_panel_bg(mem, &lay);
    match st.tab {
        Tab::Control => draw_tab_control(mem, &st.fonts, st, &snap, &lay, &mut hits),
        Tab::Gestures => draw_tab_gestures(mem, &st.fonts, st, &snap, &lay, &mut hits),
        Tab::Train => draw_tab_train(mem, &st.fonts, st, &snap, &lay, &mut hits),
        Tab::Settings => draw_tab_settings(mem, &st.fonts, st, &snap, &lay, &mut hits),
        Tab::Help => draw_tab_help(mem, &st.fonts, &lay),
    }

    if snap.test_mode {
        draw_test_overlay(mem, &st.fonts, &snap, &lay);
    }

    BitBlt(target, 0, 0, w, h, mem, 0, 0, SRCCOPY);
    SelectObject(mem, old_bmp);
    DeleteObject(bmp);
    DeleteDC(mem);

    st.hits = hits;
    if let Some(n) = paint_no {
        diag::log(&format!("gui: paint #{n} done ({} hit areas)", st.hits.len()));
    }
}

unsafe fn draw_panel_bg(hdc: HDC, lay: &Layout) {
    let p = lay.panel;
    fill_round(hdc, p.l, p.t, p.r, p.b, 10, C_PANEL);
}

/// Top bar: app name, the tab buttons and the always-visible control pill.
struct Pill {
    color: u32,
    main: String,
    sub: String,
}

fn status_pill(snap: &Snapshot, tab: Tab) -> Pill {
    let loading = snap.stage != "Running" && snap.stage != "Stopped" && snap.stage != "Error";
    if snap.error.is_some() {
        Pill { color: C_RED, main: "ERROR".into(), sub: "see the message".into() }
    } else if loading {
        Pill { color: C_GRAY, main: "LOADING...".into(), sub: snap.stage.clone() }
    } else if tab == Tab::Train {
        Pill { color: C_AMBER, main: "PAUSED - TRAINING".into(), sub: "mouse is off on this tab".into() }
    } else if snap.settings.calibrating {
        Pill { color: C_AMBER, main: "CALIBRATING".into(), sub: "gestures are paused".into() }
    } else if snap.paused_video {
        Pill { color: C_AMBER, main: "VIDEO PAUSED".into(), sub: "click to resume".into() }
    } else if snap.test_mode {
        if snap.control_on {
            Pill { color: rgb(28, 120, 140), main: "TEST MODE: ON".into(), sub: "click to pause".into() }
        } else {
            Pill { color: rgb(55, 86, 98), main: "TEST MODE: OFF".into(), sub: "click to start".into() }
        }
    } else if snap.control_on {
        Pill { color: C_GREEN, main: "CONTROL: ON".into(), sub: "click to pause".into() }
    } else {
        Pill { color: rgb(88, 100, 116), main: "CONTROL: OFF".into(), sub: "click, or hold a fist".into() }
    }
}

unsafe fn draw_top_bar(
    hdc: HDC, fonts: &Fonts, st: &GuiState, snap: &Snapshot, lay: &Layout, hits: &mut Vec<Hit>,
) {
    fill_rect(hdc, 0, 0, lay.w, TB_H, C_PANEL);
    fill_rect(hdc, 0, TB_H - 1, lay.w, TB_H, C_PANEL2);
    draw_text(hdc, fonts.title, 14, 10, "Mausely Win7", C_TEXT);
    draw_text(hdc, fonts.tiny, 16, 34, &format!("v{}", env!("CARGO_PKG_VERSION")), C_DIM);

    for (i, tab) in TABS.iter().enumerate() {
        let r = lay.tabs[i];
        let on = st.tab == *tab;
        let hovered = st.hover == Some(ID_TAB_BASE + i);
        let base = if on { C_BTN_ON } else { C_CARD };
        let col = if hovered { lighten(base, 22) } else { base };
        fill_round(hdc, r.l, r.t, r.r, r.b, 6, col);
        outline_round(hdc, r.l, r.t, r.r, r.b, 6, if on { C_ACCENT } else { rgb(60, 74, 92) });
        let rc = RECT { left: r.l, top: r.t, right: r.r, bottom: r.b };
        draw_text_rect(
            hdc,
            if on { fonts.body_bold } else { fonts.small },
            rc,
            TAB_NAMES[i],
            if on { C_TEXT } else { C_MUTED },
            DT_CENTER | DT_VCENTER | DT_SINGLELINE,
        );
        hits.push(Hit { id: ID_TAB_BASE + i, arg: 0, r });
    }

    let pill = status_pill(snap, st.tab);
    let r = lay.pill;
    let hovered = st.hover == Some(ID_STATUS);
    let base = if hovered { lighten(pill.color, 20) } else { pill.color };
    fill_round(hdc, r.l, r.t, r.r, r.b, 8, base);
    outline_round(hdc, r.l, r.t, r.r, r.b, 8, lighten(pill.color, 50));
    draw_text_rect(
        hdc, fonts.body_bold,
        RECT { left: r.l, top: r.t + 1, right: r.r, bottom: r.t + 20 },
        &pill.main, C_TEXT, DT_CENTER | DT_VCENTER | DT_SINGLELINE,
    );
    draw_text_rect(
        hdc, fonts.tiny,
        RECT { left: r.l, top: r.t + 18, right: r.r, bottom: r.b - 1 },
        &pill.sub, rgb(232, 240, 248), DT_CENTER | DT_VCENTER | DT_SINGLELINE,
    );
    hits.push(Hit { id: ID_STATUS, arg: 0, r });
}

/// Under the camera: current gesture, its function and live numbers.
unsafe fn draw_strip(hdc: HDC, fonts: &Fonts, snap: &Snapshot, lay: &Layout) {
    let s = lay.strip;
    fill_round(hdc, s.l, s.t, s.r, s.b, 8, C_PANEL);
    draw_text(hdc, fonts.label, s.l + 12, s.t + 6, "NOW", C_DIM);
    let gname = gesture_name(snap);
    draw_text(hdc, fonts.gesture, s.l + 12, s.t + 18, &gname, gesture_color(snap));
    let gx = s.l + 12 + 230.min(s.w() / 2);
    let f = match (snap.hand_valid, snap.slot) {
        (true, _) => gesture_func_text(snap),
        _ => "show your hand to the camera".to_string(),
    };
    draw_text(hdc, fonts.small, gx, s.t + 14, &f, C_TEXT);
    let info = format!(
        "{:.0} fps   track {:.0} ms   camera {}x{}   hand: {}",
        snap.fps,
        snap.palm_ms + snap.lm_ms,
        snap.width,
        snap.height,
        match snap.hand_side {
            Some(HandSide::Right) => "RIGHT",
            Some(HandSide::Left) => "LEFT",
            _ => "none",
        }
    );
    draw_text(hdc, fonts.tiny, gx, s.t + 34, &info, C_MUTED);
    if snap.test_mode {
        let badge = Rect::new(s.r - 150, s.t + 8, s.r - 8, s.t + 28);
        fill_round(hdc, badge.l, badge.t, badge.r, badge.b, 6, rgb(28, 120, 140));
        draw_text_rect(
            hdc, fonts.tiny, RECT { left: badge.l, top: badge.t, right: badge.r, bottom: badge.b },
            "TEST MODE - fake mouse", C_TEXT, DT_CENTER | DT_VCENTER | DT_SINGLELINE,
        );
    }
}

/// Current gesture name for the strip.
fn gesture_name(snap: &Snapshot) -> String {
    if snap.error.is_some() {
        "ERROR".to_string()
    } else if snap.suspended {
        "TRAINING".to_string()
    } else if snap.settings.calibrating {
        "CALIBRATING".to_string()
    } else if snap.paused_video {
        "VIDEO PAUSED".to_string()
    } else if !snap.hand_valid {
        "No hand".to_string()
    } else {
        match snap.slot {
            Some(s) => slot_name(snap, s).unwrap_or_else(|| "-".into()),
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

/// Function of the gesture the hand shows now.
fn gesture_func_text(snap: &Snapshot) -> String {
    if snap.suspended {
        return "nothing clicks or scrolls on the Train tab".into();
    }
    if snap.paused_video {
        return "video is paused".into();
    }
    if snap.settings.calibrating {
        return "calibration is running".into();
    }
    match snap.slot {
        Some(s) => {
            let name = slot_name(snap, s).unwrap_or_else(|| "-".into());
            let f = slot_func(snap, s);
            if f == Func::Off {
                format!("'{name}' is not assigned to anything (Gestures tab)")
            } else {
                format!("'{name}' runs: {}", f.name())
            }
        }
        None => "-".to_string(),
    }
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
            let vw = vid.w();
            let vh = vid.h();
            let scale = (vw as f32 / fw as f32).min(vh as f32 / fh as f32);
            let dw = (fw as f32 * scale).round() as i32;
            let dh = (fh as f32 * scale).round() as i32;
            let dx = vid.l + (vw - dw) / 2;
            let dy = vid.t + (vh - dh) / 2;
            draw_bgra(hdc, dx, dy, dw, dh, flip, fw as i32, fh as i32);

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
                let rc = RECT { left: dx + 20, top: dy + dh - 44, right: dx + dw - 20, bottom: dy + dh - 12 };
                fill_round(hdc, rc.left, rc.top, rc.right, rc.bottom, 8, C_PANEL);
                draw_text_rect(
                    hdc, fonts.small, rc, "Show your hand to the camera", C_TEXT,
                    DT_CENTER | DT_VCENTER | DT_SINGLELINE,
                );
            }

            // Error banner over the video.
            if let Some(err) = &snap.error {
                let rc = RECT { left: vid.l + 12, top: vid.b - 92, right: vid.r - 12, bottom: vid.b - 12 };
                fill_round(hdc, rc.left, rc.top, rc.right, rc.bottom, 8, rgb(70, 24, 22));
                draw_text_rect(
                    hdc, fonts.small,
                    RECT { left: rc.left + 10, top: rc.top + 6, right: rc.right - 10, bottom: rc.bottom - 6 },
                    err, C_TEXT, DT_CENTER | DT_WORDBREAK | DT_VCENTER,
                );
            }

            // Corner badge: LIVE (or PAUSED) + fps.
            let badge = if snap.paused_video {
                "PAUSED".to_string()
            } else {
                format!("LIVE  {:.0} fps", snap.fps)
            };
            let rc = RECT { left: dx + 10, top: dy + 10, right: dx + 10 + 128, bottom: dy + 36 };
            fill_round(
                hdc, rc.left, rc.top, rc.right, rc.bottom, 8,
                if snap.paused_video { rgb(60, 44, 16) } else { rgb(10, 14, 18) },
            );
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
            top: vid.t + vid.h() / 2 - 80,
            right: vid.r - 40,
            bottom: vid.t + vid.h() / 2 + 80,
        };
        draw_text_rect(hdc, fonts.control, rc, &msg, color, DT_CENTER | DT_WORDBREAK | DT_VCENTER);
    }

    outline_round(hdc, vid.l - 1, vid.t - 1, vid.r + 1, vid.b + 1, 4, C_PANEL2);
}

/// Mark the fake-mouse position on the Test-mode picture corners.
unsafe fn draw_test_overlay(hdc: HDC, fonts: &Fonts, snap: &Snapshot, lay: &Layout) {
    let vid = lay.vid;
    let strip = Rect::new(vid.l + 8, vid.b - 34, vid.r - 8, vid.b - 6);
    fill_round(hdc, strip.l, strip.t, strip.r, strip.b, 6, rgb(20, 26, 34));
    let action = if snap.last_action.is_empty() { "none yet" } else { &snap.last_action };
    draw_text_rect(
        hdc, fonts.small,
        RECT { left: strip.l + 8, top: strip.t, right: strip.r - 8, bottom: strip.b },
        &format!(
            "FAKE MOUSE (real mouse OFF)  -  circle at ({:.0}, {:.0})  -  {}",
            snap.cursor.x, snap.cursor.y, action
        ),
        C_AMBER, DT_LEFT | DT_VCENTER | DT_SINGLELINE,
    );
    draw_circle_pointer(hdc, vid.r - 26, vid.t + 56, snap);
}

/// Paint the small always-on-top fake-mouse circle.
unsafe fn paint_overlay(hdc: HDC, snap: &Snapshot) {
    fill_rect(hdc, 0, 0, DOT, DOT, C_KEY);
    draw_circle_pointer(hdc, DOT / 2, DOT / 2, snap);
}

// ------------------------------------------------------------------ Control tab

unsafe fn draw_tab_control(
    hdc: HDC, fonts: &Fonts, st: &GuiState, snap: &Snapshot, lay: &Layout, hits: &mut Vec<Hit>,
) {
    let (px, pw) = (lay.px, lay.pw);
    let mut y = lay.panel.t + 12;
    let pill = status_pill(snap, st.tab);

    // Status card (click = same as the pill).
    let r = Rect::new(px, y, px + pw, y + 66);
    let hovered = st.hover == Some(ID_STATUS);
    let base = if hovered { lighten(pill.color, 20) } else { pill.color };
    fill_round(hdc, r.l, r.t, r.r, r.b, 8, base);
    outline_round(hdc, r.l, r.t, r.r, r.b, 8, lighten(pill.color, 50));
    draw_text_rect(
        hdc, fonts.control,
        RECT { left: r.l, top: r.t + 6, right: r.r, bottom: r.t + 34 },
        &pill.main, C_TEXT, DT_CENTER | DT_VCENTER | DT_SINGLELINE,
    );
    draw_text_rect(
        hdc, fonts.small,
        RECT { left: r.l, top: r.t + 34, right: r.r, bottom: r.t + 52 },
        &pill.sub, rgb(232, 240, 248), DT_CENTER | DT_VCENTER | DT_SINGLELINE,
    );
    // Hold progress bar inside the status card: white = fist hold, amber = dwell.
    let bar = Rect::new(r.l + 12, r.b - 11, r.r - 12, r.b - 5);
    fill_round(hdc, bar.l, bar.t, bar.r, bar.b, 3, rgb(20, 26, 32));
    let fp = if snap.hand_valid && !snap.paused_video && !snap.settings.calibrating {
        snap.fist_progress.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let dp = if snap.hand_valid && !snap.paused_video && !snap.settings.calibrating {
        snap.dwell_progress.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let (prog, pcol) = if fp > 0.01 { (fp, C_TEXT) } else { (dp, C_AMBER) };
    if prog > 0.01 {
        let w = ((bar.w()) as f32 * prog).round() as i32;
        if w >= 4 {
            fill_round(hdc, bar.l, bar.t, bar.l + w, bar.b, 3, pcol);
        }
    }
    hits.push(Hit { id: ID_STATUS, arg: 0, r });
    y += 76;

    // Current gesture.
    let card = Rect::new(px, y, px + pw, y + 58);
    fill_round(hdc, card.l, card.t, card.r, card.b, 8, C_CARD);
    draw_text(hdc, fonts.label, px + 10, y + 6, "CURRENT GESTURE", C_DIM);
    draw_text(hdc, fonts.gesture, px + 10, y + 20, &gesture_name(snap), gesture_color(snap));
    let ftxt = if snap.hand_valid { gesture_func_text(snap) } else { "show your hand".to_string() };
    draw_text_rect(
        hdc, fonts.tiny,
        RECT { left: px + pw - 200, top: y + 10, right: px + pw - 8, bottom: y + 48 },
        &ftxt, C_MUTED, DT_RIGHT | DT_WORDBREAK | DT_VCENTER,
    );
    y += 66;

    // Quick buttons: pointer mode, test mode, pause video, calibrate.
    let bw = (pw - 12) / 2;
    let s = &snap.settings;
    let b0 = Rect::new(px, y, px + bw, y + 28);
    let b1 = Rect::new(px + bw + 12, y, px + pw, y + 28);
    button(
        hdc, fonts.small, ID_POINTER, b0,
        match s.pointer {
            PointerMode::IndexTip => "Pointer: INDEX TIP",
            PointerMode::Palm => "Pointer: PALM",
        },
        C_BTN, st.hover == Some(ID_POINTER), hits,
    );
    button(
        hdc, fonts.small, ID_TEST, b1,
        &format!("Test mode: {}", if snap.test_mode { "ON" } else { "OFF" }),
        if snap.test_mode { C_BTN_ON } else { C_BTN }, st.hover == Some(ID_TEST), hits,
    );
    y += 32;
    let b2 = Rect::new(px, y, px + bw, y + 28);
    let b3 = Rect::new(px + bw + 12, y, px + pw, y + 28);
    button(
        hdc, fonts.small, ID_PAUSE, b2,
        if snap.paused_video { "Resume video" } else { "Pause video (freeze)" },
        if snap.paused_video { C_BTN_ON } else { C_BTN }, st.hover == Some(ID_PAUSE), hits,
    );
    let cal_label = if s.calibrating {
        if snap.cal_first.is_none() { "Calibrate: Set point 1" } else { "Calibrate: Set point 2" }
    } else {
        "Calibrate hand area"
    };
    button(
        hdc, fonts.small, ID_CAL, b3, cal_label,
        if s.calibrating { C_BTN_ON } else { C_BTN }, st.hover == Some(ID_CAL), hits,
    );
    y += 40;
    fill_rect(hdc, px, y, px + pw, y + 1, C_PANEL2);
    y += 8;

    // Live gesture probabilities.
    let total = slot_total(snap);
    let title = format!("GESTURE CONFIDENCE - ALL {total} GESTURES (live)");
    draw_text(hdc, fonts.label, px, y, &title, C_ACCENT);
    y += 18;
    let row_h = 19;
    let avail = lay.panel.b - 8 - y;
    let fit = (avail / row_h).max(1) as usize;
    let best = if snap.hand_valid {
        (0..total).max_by(|&a, &b| {
            slot_prob(snap, a).partial_cmp(&slot_prob(snap, b)).unwrap_or(std::cmp::Ordering::Equal)
        }).unwrap_or(0)
    } else {
        usize::MAX
    };
    let mut shown = 0usize;
    for slot in 0..total {
        if shown >= fit.saturating_sub(if total > fit { 1 } else { 0 }) {
            break;
        }
        let yy = y + shown as i32 * row_h;
        let active = slot == snap.slot.unwrap_or(usize::MAX);
        let p = slot_prob(snap, slot);
        let label_color = if active { C_TEXT } else if slot == best { C_MUTED } else { C_DIM };
        let name = slot_name(snap, slot).unwrap_or_default();
        draw_text(
            hdc, if active { fonts.body_bold } else { fonts.tiny }, px + 2, yy, &name, label_color,
        );
        let bx = px + 168;
        let bw2 = pw - 168 - 44;
        fill_round(hdc, bx, yy + 4, bx + bw2, yy + 13, 4, C_BAR_BG);
        let fill = (p * bw2 as f32).round() as i32;
        if fill >= 4 {
            let col = if active { C_ACCENT } else if p >= 0.6 { C_GREEN } else { rgb(70, 100, 130) };
            fill_round(hdc, bx, yy + 4, bx + fill, yy + 13, 4, col);
        }
        let pct = if snap.hand_valid { format!("{:.0}%", p * 100.0) } else { "-".to_string() };
        draw_text(hdc, fonts.tiny, px + pw - 38, yy, &pct, label_color);
        shown += 1;
    }
    if shown < total {
        draw_text(
            hdc, fonts.tiny, px + 2, y + shown as i32 * row_h,
            &format!("... and {} more (Gestures tab)", total - shown), C_DIM,
        );
    }
}

// ------------------------------------------------------------------ Gestures tab

unsafe fn draw_tab_gestures(
    hdc: HDC, fonts: &Fonts, st: &GuiState, snap: &Snapshot, lay: &Layout, hits: &mut Vec<Hit>,
) {
    let (px, pw) = (lay.px, lay.pw);
    let mut y = lay.panel.t + 12;
    draw_text(hdc, fonts.label, px, y, "GESTURE -> FUNCTION", C_ACCENT);
    draw_text(
        hdc, fonts.tiny, px + 172, y, "click a button to change what that gesture does", C_DIM,
    );
    y += 22;
    let total = slot_total(snap);
    let cols = if total > 12 { 2 } else { 1 };
    let col_gap = 10;
    let col_w = (pw - col_gap * (cols as i32 - 1)) / cols as i32;
    let row_h = if cols == 2 { 28 } else { 30 };
    let rows = ((total + cols - 1) / cols) as i32;
    for slot in 0..total {
        let col = slot / (rows as usize).max(1);
        let row = slot % (rows as usize).max(1);
        let key = slot_key(slot).map(|c| c.to_string()).unwrap_or_else(|| "?".into());
        let name = slot_name(snap, slot).unwrap_or_default();
        let f = slot_func(snap, slot);
        let on = f != Func::Off;
        let active = snap.slot == Some(slot);
        let yy = y + row as i32 * row_h;
        let x0 = px + col as i32 * (col_w + col_gap);
        // Caption: key badge + gesture name.
        let badge = Rect::new(x0, yy + 3, x0 + 22, yy + 23);
        fill_round(hdc, badge.l, badge.t, badge.r, badge.b, 4, if on { C_BTN_ON } else { C_CARD });
        draw_text_rect(
            hdc, fonts.tiny, RECT { left: badge.l, top: badge.t, right: badge.r, bottom: badge.b },
            &key, if on { C_TEXT } else { C_MUTED }, DT_CENTER | DT_VCENTER | DT_SINGLELINE,
        );
        let cap_col = if active { C_TEXT } else if on { C_TEXT } else { C_DIM };
        let cap_len = if cols == 1 { 20 } else { 11 };
        let cap = if name.chars().count() > cap_len {
            format!("{}…", name.chars().take(cap_len - 1).collect::<String>())
        } else {
            name.clone()
        };
        draw_text(hdc, if active { fonts.body_bold } else { fonts.tiny }, x0 + 27, yy + 5, &cap, cap_col);
        // Function button.
        let fw = 104;
        let fb = Rect::new(x0 + col_w - fw, yy + 1, x0 + col_w, yy + 1 + 24);
        let id = ID_GEST_BASE + slot;
        let fname = FUNC_NAMES[f as usize];
        button(
            hdc, fonts.tiny, id, fb, fname,
            if on { C_BTN_ON } else { C_BTN }, st.hover == Some(id), hits,
        );
    }
    y += rows * row_h + 8;
    if y < lay.panel.b - 40 {
        fill_rect(hdc, px, y, px + pw, y + 1, C_PANEL2);
        y += 8;
    }
    draw_text_rect(
        hdc, fonts.tiny,
        RECT { left: px, top: y, right: px + pw, bottom: lay.panel.b - 8 },
        "Keys 1-9 and A-Z pick these gestures in the Train tab to save samples, or to switch what your hand runs. Built-in functions are saved in mausely.ini; your own gestures are saved in gesture_funcs.txt.",
        C_DIM, DT_LEFT | DT_WORDBREAK,
    );
}

// ------------------------------------------------------------------ Train tab

unsafe fn draw_tab_train(
    hdc: HDC, fonts: &Fonts, st: &GuiState, snap: &Snapshot, lay: &Layout, hits: &mut Vec<Hit>,
) {
    let (px, pw) = (lay.px, lay.pw);
    let mut y = lay.panel.t + 12;
    draw_text(hdc, fonts.label, px, y, "TEACH YOUR GESTURES", C_ACCENT);
    draw_text(hdc, fonts.tiny, px + 178, y, "control is paused on this tab", C_AMBER);
    y += 18;
    draw_text_rect(
        hdc, fonts.tiny,
        RECT { left: px, top: y, right: px + pw, bottom: y + 48 },
        "Show the hand, then press its key (1-9, A-Z) or 'Save sample'. Save 3-5 samples per gesture for at least 2 gestures and the model trains itself. Built-in gestures work too. Click the name box to type a new name.",
        C_MUTED, DT_LEFT | DT_WORDBREAK,
    );
    y += 52;

    // New gesture name: text box + Add name.
    let name_box = Rect::new(px, y, px + pw - 94, y + 28);
    fill_round(hdc, name_box.l, name_box.t, name_box.r, name_box.b, 5, C_BG);
    outline_round(hdc, name_box.l, name_box.t, name_box.r, name_box.b, 5, if st.name_focus { C_ACCENT } else { rgb(74, 92, 112) });
    let show = if st.name_input.is_empty() {
        if st.name_focus { "|".to_string() } else { "New gesture name (e.g. PEACE) - click to type".to_string() }
    } else if st.name_focus {
        format!("{}|", st.name_input)
    } else {
        st.name_input.clone()
    };
    draw_text(
        hdc, fonts.small, name_box.l + 8, name_box.t + 6, &show,
        if st.name_input.is_empty() && !st.name_focus { C_DIM } else { C_TEXT },
    );
    hits.push(Hit { id: ID_TRAIN_BOX, arg: 0, r: name_box });
    button(
        hdc, fonts.small, ID_TRAIN_ADD, Rect::new(px + pw - 88, y, px + pw, y + 28),
        "Add name", C_BTN, st.hover == Some(ID_TRAIN_ADD), hits,
    );
    y += 34;

    // Selected gesture selector: [<] [key] NAME (n) [>]
    let sel = st.selected.min(slot_total(snap).saturating_sub(1));
    let sel_name = slot_name(snap, sel).unwrap_or_else(|| "-".into());
    let sel_key = slot_key(sel).map(|c| c.to_string()).unwrap_or_else(|| "?".into());
    let sel_cnt = slot_count(snap, sel);
    let nav_w = 30;
    let prev = Rect::new(px, y, px + nav_w, y + 30);
    let next = Rect::new(px + pw - nav_w, y, px + pw, y + 30);
    button(hdc, fonts.body_bold, ID_TRAIN_SEL_PREV, prev, "‹", C_BTN, st.hover == Some(ID_TRAIN_SEL_PREV), hits);
    button(hdc, fonts.body_bold, ID_TRAIN_SEL_NEXT, next, "›", C_BTN, st.hover == Some(ID_TRAIN_SEL_NEXT), hits);
    let mid = Rect::new(px + nav_w + 4, y, px + pw - nav_w - 4, y + 30);
    fill_round(hdc, mid.l, mid.t, mid.r, mid.b, 6, C_CARD);
    let kb = Rect::new(mid.l + 6, mid.t + 5, mid.l + 26, mid.t + 25);
    fill_round(hdc, kb.l, kb.t, kb.r, kb.b, 4, C_BTN_ON);
    draw_text_rect(
        hdc, fonts.body_bold, RECT { left: kb.l, top: kb.t, right: kb.r, bottom: kb.b },
        &sel_key, C_TEXT, DT_CENTER | DT_VCENTER | DT_SINGLELINE,
    );
    draw_text(hdc, fonts.body_bold, kb.r + 8, mid.t + 6, &sel_name, C_TEXT);
    let cnt_txt = format!("{sel_cnt} sample{}", if sel_cnt == 1 { "" } else { "s" });
    draw_text_rect(
        hdc, fonts.tiny, RECT { left: mid.r - 110, top: mid.t, right: mid.r - 8, bottom: mid.b },
        &cnt_txt, if sel_cnt > 0 { C_GREEN } else { C_DIM }, DT_RIGHT | DT_VCENTER | DT_SINGLELINE,
    );
    y += 36;

    // Save sample + delete buttons.
    let save_w = pw - 96 - 6;
    button(
        hdc, fonts.body_bold, ID_TRAIN_SAVE, Rect::new(px, y, px + save_w, y + 30),
        "Save sample for this hand  (Space)",
        C_BTN_HOT, st.hover == Some(ID_TRAIN_SAVE), hits,
    );
    button(
        hdc, fonts.tiny, ID_TRAIN_UNDO, Rect::new(px + save_w + 6, y, px + pw, y + 30),
        "Delete last", C_BTN, st.hover == Some(ID_TRAIN_UNDO), hits,
    );
    y += 36;

    // Status message (2 lines).
    draw_text_rect(
        hdc, fonts.tiny,
        RECT { left: px, top: y, right: px + pw, bottom: y + 30 },
        &snap.custom_msg, C_MUTED, DT_LEFT | DT_WORDBREAK,
    );
    y += 32;
    // Model quality line (full width).
    let (sum_txt, sum_col) = if snap.model_summary.is_empty() {
        ("No trained model yet - save samples for 2+ gestures, then 'Train now'.".to_string(), C_AMBER)
    } else if snap.trained {
        (format!("{}  (saved)", snap.model_summary), C_GREEN)
    } else {
        (format!("{}  - samples changed: press 'Train now'", snap.model_summary), C_AMBER)
    };
    // (ellipsis instead of running out of the panel when there are many samples)
    {
        let mut rc = RECT { left: px, top: y, right: px + pw, bottom: y + 16 };
        let old = SelectObject(hdc, fonts.tiny);
        SetTextColor(hdc, sum_col);
        let w = to_wide(&sum_txt);
        DrawTextW(hdc, w.as_ptr(), w.len() as i32 - 1, &mut rc, DT_LEFT | DT_SINGLELINE | DT_END_ELLIPSIS);
        SelectObject(hdc, old);
    }
    y += 18;

    // Saved samples: header + pager.
    let samples: &Vec<SampleView> = &snap.samples;
    let cols = 4i32;
    let gap = 8i32;
    let cell_w = (pw - gap * (cols - 1)) / cols;
    let grid_top = y + 20;
    let bottom_y = lay.panel.b - 46;
    let rows_fit = ((bottom_y - grid_top) / CELL_H).clamp(1, 3);
    let per_page = (cols * rows_fit) as usize;
    let pages = ((samples.len() + per_page - 1) / per_page).max(1);
    let page = st.sample_page.min(pages - 1);

    let hdr = format!("SAVED SAMPLES ({}) - click to select, x deletes", samples.len());
    draw_text_rect(
        hdc, fonts.tiny, RECT { left: px, top: y, right: px + pw - 130, bottom: y + 18 },
        &hdr, C_ACCENT, DT_LEFT | DT_SINGLELINE,
    );
    let pv = Rect::new(px + pw - 126, y - 2, px + pw - 96, y + 16);
    let nx = Rect::new(px + pw - 30, y - 2, px + pw, y + 16);
    button(hdc, fonts.tiny, ID_TRAIN_PREV, pv, "‹", C_BTN, page > 0 && st.hover == Some(ID_TRAIN_PREV), hits);
    button(hdc, fonts.tiny, ID_TRAIN_NEXT, nx, "›", C_BTN, page + 1 < pages && st.hover == Some(ID_TRAIN_NEXT), hits);
    draw_text_rect(
        hdc, fonts.tiny, RECT { left: pv.r, top: pv.t, right: nx.l, bottom: pv.b },
        &format!("{}/{}", page + 1, pages), C_MUTED, DT_CENTER | DT_VCENTER | DT_SINGLELINE,
    );

    let start = page * per_page;
    if samples.is_empty() {
        draw_text(
            hdc, fonts.small, px + 2, grid_top + 8,
            "No samples saved yet. Pick a gesture above, show the hand, press Space.",
            C_DIM,
        );
    }
    for v in start..(start + per_page).min(samples.len()) {
        let i = (v - start) as i32;
        let col = i % cols;
        let row = i / cols;
        let x = px + col * (cell_w + gap);
        let yy = grid_top + row * CELL_H;
        let sv = &samples[v];
        let th_w = cell_w - 6;
        let th_h = (th_w * 63 / 84).min(THUMB_H);
        let thumb_rc = Rect::new(x, yy, x + th_w, yy + th_h);
        fill_rect(hdc, thumb_rc.l, thumb_rc.t, thumb_rc.r, thumb_rc.b, rgb(9, 12, 16));
        if sv.thumb.len() == (THUMB_W * THUMB_H * 4) as usize {
            draw_bgra(hdc, thumb_rc.l, thumb_rc.t, th_w, th_h, &sv.thumb, THUMB_W, THUMB_H);
        } else {
            draw_text_rect(
                hdc, fonts.tiny,
                RECT { left: thumb_rc.l, top: thumb_rc.t, right: thumb_rc.r, bottom: thumb_rc.b },
                "(no photo)", C_DIM, DT_CENTER | DT_VCENTER | DT_SINGLELINE,
            );
        }
        // A sample belongs to the selected gesture: bright border.
        let is_sel_gesture = slot_of_name(snap, &sv.name) == Some(sel);
        outline_round(
            hdc, thumb_rc.l, thumb_rc.t, thumb_rc.r, thumb_rc.b, 3,
            if is_sel_gesture { C_ACCENT } else { rgb(58, 70, 86) },
        );
        hits.push(Hit { id: ID_SAMPLE_BASE + v, arg: v, r: thumb_rc });
        // Delete button on the corner of the thumbnail.
        let del = Rect::new(thumb_rc.r - 20, thumb_rc.t - 4, thumb_rc.r + 4, thumb_rc.t + 16);
        button_arg(
            hdc, fonts.body_bold, ID_SAMPLE_DEL_BASE + v, v, del, "x", rgb(96, 40, 36),
            st.hover == Some(ID_SAMPLE_DEL_BASE + v), hits,
        );
        let nm = if sv.name.chars().count() > 13 {
            format!("{}…", sv.name.chars().take(12).collect::<String>())
        } else {
            sv.name.clone()
        };
        draw_text(
            hdc, fonts.tiny, thumb_rc.l + 2, thumb_rc.b + 3,
            &format!("{nm} {}", sv.idx + 1), if is_sel_gesture { C_TEXT } else { C_MUTED },
        );
    }

    // Delete gesture + Train buttons at the bottom.
    let del_w = 128;
    button(
        hdc, fonts.tiny, ID_TRAIN_DELGEST, Rect::new(px, bottom_y + 8, px + del_w, bottom_y + 36),
        "Delete its samples", rgb(84, 40, 38), st.hover == Some(ID_TRAIN_DELGEST), hits,
    );
    let train_w = 110;
    button(
        hdc, fonts.body_bold, ID_TRAIN_TRAIN,
        Rect::new(px + del_w + 8, bottom_y + 8, px + del_w + 8 + train_w, bottom_y + 36),
        "Train now", C_BTN_HOT, st.hover == Some(ID_TRAIN_TRAIN), hits,
    );
    draw_text_rect(
        hdc, fonts.tiny,
        RECT { left: px + del_w + 8 + train_w + 10, top: bottom_y + 8, right: px + pw, bottom: bottom_y + 36 },
        &format!("{} saved sample(s)", snap.custom_samples), C_MUTED,
        DT_LEFT | DT_VCENTER | DT_SINGLELINE,
    );
}
const THUMB_W: i32 = mausely_core::custom::THUMB_W;
const THUMB_H: i32 = mausely_core::custom::THUMB_H;

// ------------------------------------------------------------------ Settings tab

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

unsafe fn draw_tab_settings(
    hdc: HDC, fonts: &Fonts, st: &GuiState, snap: &Snapshot, lay: &Layout, hits: &mut Vec<Hit>,
) {
    let (px, pw) = (lay.px, lay.pw);
    let mut y = lay.panel.t + 12;
    draw_text(hdc, fonts.label, px, y, "SETTINGS", C_ACCENT);
    draw_text(hdc, fonts.tiny, px + 74, y, "saved in mausely.ini (your edits and comments are kept)", C_DIM);
    y += 22;
    let hover = st.hover;
    let s = &snap.settings;
    let full = |yy: i32| Rect::new(px, yy, px + pw, yy + ROW_BTN_H);

    stepper_row(
        hdc, fonts, hover, hits, px, pw, y,
        &format!("Stability (smoothing): {} / 10", s.stability), ID_STAB_MINUS, ID_STAB_PLUS,
    );
    y += ROW_H;
    stepper_row(
        hdc, fonts, hover, hits, px, pw, y,
        &format!("Pointer speed: {} / 10", s.speed), ID_SPEED_MINUS, ID_SPEED_PLUS,
    );
    y += ROW_H;
    stepper_row(
        hdc, fonts, hover, hits, px, pw, y,
        &format!("Dead zone (anti-shake): {} / 10", s.deadzone), ID_DEAD_MINUS, ID_DEAD_PLUS,
    );
    y += ROW_H;
    stepper_row(
        hdc, fonts, hover, hits, px, pw, y,
        &format!("Fist hold to stop / start: {:.1} s", s.fist_hold_ms as f32 / 1000.0),
        ID_FIST_MINUS, ID_FIST_PLUS,
    );
    y += ROW_H;
    stepper_row(
        hdc, fonts, hover, hits, px, pw, y,
        &format!("Scroll speed: {} / 10", s.scroll_speed), ID_SCROLL_MINUS, ID_SCROLL_PLUS,
    );
    y += ROW_H;
    stepper_row(
        hdc, fonts, hover, hits, px, pw, y,
        &format!("Drag start (click hold): {} / 10", s.drag_level), ID_DRAG_MINUS, ID_DRAG_PLUS,
    );
    y += ROW_H;
    stepper_row(
        hdc, fonts, hover, hits, px, pw, y,
        &format!("Dwell click time: {:.1} s", s.dwell_ms as f32 / 1000.0),
        ID_DWELL_MINUS, ID_DWELL_PLUS,
    );
    y += ROW_H + 4;
    button(
        hdc, fonts.small, ID_SMART, full(y),
        &format!("Scroll check (V sign vs pinch): {}", if s.smart_scroll { "ON" } else { "OFF" }),
        if s.smart_scroll { C_BTN_ON } else { C_BTN }, hover == Some(ID_SMART), hits,
    );
    y += ROW_H;
    button(
        hdc, fonts.small, ID_TAP, full(y),
        &format!("Tap click (dip index finger): {}", if s.tap_click { "ON" } else { "OFF" }),
        if s.tap_click { C_BTN_ON } else { C_BTN }, hover == Some(ID_TAP), hits,
    );
    y += ROW_H;
    button(
        hdc, fonts.small, ID_DWELL, full(y),
        &format!("Dwell click (hold still to click): {}", if s.dwell_click { "ON" } else { "OFF" }),
        if s.dwell_click { C_BTN_ON } else { C_BTN }, hover == Some(ID_DWELL), hits,
    );
    y += ROW_H;
    button(
        hdc, fonts.small, ID_FAST, full(y),
        &format!("Fast search (half palm checks): {}", if s.fast_search { "ON" } else { "OFF" }),
        if s.fast_search { C_BTN_ON } else { C_BTN }, hover == Some(ID_FAST), hits,
    );
    y += ROW_H;
    button(
        hdc, fonts.small, ID_HAND, full(y),
        &format!("Hand to use: {}", s.hand_side.label()),
        if s.hand_side == HandSide::Either { C_BTN } else { C_BTN_ON }, hover == Some(ID_HAND), hits,
    );
    y += ROW_H;
    button(
        hdc, fonts.small, ID_BEEP, full(y),
        &format!("Beep when control turns ON / OFF: {}", if s.beep { "ON" } else { "OFF" }),
        if s.beep { C_BTN_ON } else { C_BTN }, hover == Some(ID_BEEP), hits,
    );
    y += ROW_H;
    button(
        hdc, fonts.small, ID_TEST, full(y),
        &format!("Test mode (fake mouse, real mouse OFF): {}", if snap.test_mode { "ON" } else { "OFF" }),
        if snap.test_mode { C_BTN_ON } else { C_BTN }, hover == Some(ID_TEST), hits,
    );
    y += ROW_H + 8;
    fill_rect(hdc, px, y, px + pw, y + 1, C_PANEL2);
    y += 10;
    let half = pw / 2;
    button(
        hdc, fonts.small, ID_CAL, Rect::new(px, y, px + half - 2, y + ROW_BTN_H),
        if s.calibrating { "Calibrate: next point" } else { "Calibrate hand area" },
        if s.calibrating { C_BTN_ON } else { C_BTN }, hover == Some(ID_CAL), hits,
    );
    button(
        hdc, fonts.small, ID_RESET, Rect::new(px + half + 2, y, px + pw, y + ROW_BTN_H),
        if s.calibrating { "Cancel calibration" } else { "Reset hand area" },
        C_BTN, hover == Some(ID_RESET), hits,
    );
    y += ROW_BTN_H + 12;
    draw_text_rect(
        hdc, fonts.tiny,
        RECT { left: px, top: y, right: px + pw, bottom: lay.panel.b - 8 },
        &format!(
            "Settings file: {}\nLog file: mausely.log next to mausely.exe\nHotkey: Ctrl+Alt+M turns control ON / OFF anywhere.",
            snap.settings_path
        ),
        C_DIM, DT_LEFT | DT_WORDBREAK,
    );
}

// ------------------------------------------------------------------ Help tab

unsafe fn draw_tab_help(hdc: HDC, fonts: &Fonts, lay: &Layout) {
    let (px, pw) = (lay.px, lay.pw);
    let mut y = lay.panel.t + 12;
    draw_text(hdc, fonts.label, px, y, "HOW TO USE", C_ACCENT);
    y += 22;
    let text = "\
KEYS
  Ctrl+Alt+M   turn control ON / OFF anywhere
  Esc          close the window (first leaves the name box)
  Train tab:   press 1-9 or A-Z to pick a gesture / save a sample
  Space        save a sample for the selected gesture

CONTROL (start here)
  1. Click the coloured status box (top right) to turn control ON.
     A held fist or the box turns it ON / OFF again.
  2. Show an open hand: the pointer follows it. Put the hand down to stop.
  3. Test mode draws a fake mouse circle so you can try things without
     touching the real mouse.

BUILT-IN GESTURES (change their function in the Gestures tab)
  1 OPEN HAND       move the pointer
  2 PINCH INDEX     left click / hold to drag
  3 PINCH MIDDLE    right click
  4 SCROLL          scroll up / down (move hand)
  5 FIST            hold to pause / resume control
  6-9, A, B         THUMBS UP, THUMBS DOWN, ROCK, CALL ME, THREE, FOUR
  No pinch needed: dip the index finger (tap click) or hold still (dwell).

YOUR OWN GESTURES (Train tab)
  1. Type a name (e.g. PEACE), click 'Add name'. It gets the next key.
     You can also save samples of a built-in gesture (e.g. your FIST).
  2. Show the hand and press its key 3-5 times (or use 'Save sample').
     Each sample is saved with a small photo - see the grid below.
     Click a photo to select its gesture, x deletes one sample.
  3. Save samples for at least 2 gestures, then 'Train now' (automatic
     after each save). The model shows its training quality.
  4. Gestures tab: give your gesture a function (left click, scroll, ...).
  While the Train tab is open, control is paused so nothing is clicked
  or turned ON by accident.

CAMERA AREA
  Calibrate hand area: point at two opposite corners of the zone you
  want to use. The green box is the active area while calibrating.

IF SOMETHING IS WRONG
  mausely.log (and mausely.prev.log) next to mausely.exe records the
  start, paint, errors, panics and crash details.";
    draw_text_rect(
        hdc, fonts.tiny, RECT { left: px, top: y, right: px + pw, bottom: lay.panel.b - 8 },
        text, C_MUTED, DT_LEFT | DT_WORDBREAK,
    );
}

// ------------------------------------------------------------------ interaction

unsafe fn update_hover(hwnd: HWND, st: &mut GuiState) {
    let mut hv = None;
    for h in st.hits.iter().rev() {
        if h.r.at(st.mouse.0, st.mouse.1) {
            hv = Some(h.id);
            break;
        }
    }
    if hv != st.hover {
        st.hover = hv;
        InvalidateRect(hwnd, std::ptr::null(), 0);
    }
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

unsafe fn save_sample_for_slot(st: &mut GuiState, slot: usize) {
    let snap = st.handle.snapshot();
    if let Some(name) = slot_name(&snap, slot) {
        diag::log(&format!("gui: save sample for '{name}' (slot {slot})"));
        st.handle.custom_add(Some(&name));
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
        WM_GETMINMAXINFO => {
            // Keep the window at least MIN_W x MIN_H client pixels so every
            // tab fits without scrolling.
            if lp != 0 {
                let style = WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_THICKFRAME | WS_MINIMIZEBOX
                    | WS_MAXIMIZEBOX;
                let mut rc = RECT { left: 0, top: 0, right: MIN_W, bottom: MIN_H };
                AdjustWindowRect(&mut rc, style, 0);
                let mmi = &mut *(lp as *mut MINMAXINFO);
                mmi.min_track.x = rc.right - rc.left;
                mmi.min_track.y = rc.bottom - rc.top;
                return 0;
            }
            DefWindowProcW(hwnd, msg, wp, lp)
        }
        WM_SIZE => {
            diag::log("gui: WM_SIZE");
            if !st_ptr.is_null() {
                InvalidateRect(hwnd, std::ptr::null(), 0);
            }
            0
        }
        WM_LBUTTONDOWN => {
            if !st_ptr.is_null() {
                let st = &mut *st_ptr;
                let mx = (lp & 0xFFFF) as i16 as i32;
                let my = ((lp >> 16) & 0xFFFF) as i16 as i32;
                let mut chosen: Option<Hit> = None;
                for h in st.hits.iter().rev() {
                    if h.r.at(mx, my) {
                        chosen = Some(*h);
                        break;
                    }
                }
                st.name_focus = chosen.map(|h| h.id == ID_TRAIN_BOX).unwrap_or(false);
                if let Some(h) = chosen {
                    handle_command(st, hwnd, h.id, h.arg);
                }
            }
            0
        }
        WM_CHAR => {
            if !st_ptr.is_null() {
                let st = &mut *st_ptr;
                let c = wp as u32;
                if st.name_focus {
                    if c == 8 || c == 127 {
                        st.name_input.pop();
                    } else if c == 13 {
                        handle_command(st, hwnd, ID_TRAIN_ADD, 0);
                    } else if c >= 32 && c < 127 && st.name_input.len() < 24 {
                        let ch = (c as u8).to_ascii_uppercase() as char;
                        if ch.is_ascii_alphanumeric() || ch == ' ' || ch == '_' || ch == '-' {
                            st.name_input.push(ch);
                        }
                    }
                } else if st.tab == Tab::Train && c == 32 {
                    // Space: save a sample for the selected gesture.
                    let sel = st.selected;
                    save_sample_for_slot(st, sel);
                } else if st.tab == Tab::Train && c < 128 {
                    // Gesture keys: 1-9 then A-Z pick the gesture and save a sample.
                    let ch = (c as u8).to_ascii_uppercase();
                    if let Some(pos) = mausely_core::custom::KEY_POOL.iter().position(|&k| k == ch) {
                        save_sample_for_slot(st, pos);
                    }
                }
                InvalidateRect(hwnd, std::ptr::null(), 0);
            }
            0
        }
        WM_KEYDOWN => {
            if !st_ptr.is_null() {
                let st = &mut *st_ptr;
                if wp == VK_ESCAPE as usize {
                    if st.name_focus {
                        st.name_focus = false;
                        InvalidateRect(hwnd, std::ptr::null(), 0);
                    } else {
                        DestroyWindow(hwnd);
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
                    if snap.test_mode && !snap.suspended {
                        let x = snap.cursor.x.round() as i32 - DOT / 2;
                        let y = snap.cursor.y.round() as i32 - DOT / 2;
                        let after = (-1isize) as HWND;
                        SetWindowPos(
                            st.overlay, after, x, y, 0, 0,
                            SWP_NOSIZE | SWP_NOACTIVATE | SWP_SHOWWINDOW,
                        );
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
                InvalidateRect(hwnd, std::ptr::null(), 0);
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

/// A button or key shortcut was used.
unsafe fn handle_command(st: &mut GuiState, hwnd: HWND, id: usize, arg: usize) {
    // Tabs.
    if (ID_TAB_BASE..ID_TAB_BASE + TABS.len()).contains(&id) {
        let tab = TABS[id - ID_TAB_BASE];
        if st.tab != tab {
            st.tab = tab;
            st.name_focus = false;
            st.hover = None;
            if tab == Tab::Train {
                // Pause control while teaching: nothing clicks or turns ON.
                st.handle.set_suspended(true);
                diag::log("gui: Train tab open -> control suspended");
            } else {
                st.handle.set_suspended(false);
            }
            InvalidateRect(hwnd, std::ptr::null(), 0);
        }
        return;
    }
    // Sample thumbnails (delete / select).
    if (ID_SAMPLE_DEL_BASE..ID_SAMPLE_DEL_BASE + 200).contains(&id) {
        let snap = st.handle.snapshot();
        if let Some(sv) = snap.samples.get(arg) {
            diag::log(&format!("gui: delete sample {} #{} of '{}'", sv.name, sv.idx, sv.name));
            st.handle.custom_delete(&sv.name, sv.idx);
        }
        return;
    }
    if (ID_SAMPLE_BASE..ID_SAMPLE_BASE + 200).contains(&id) {
        let snap = st.handle.snapshot();
        if let Some(sv) = snap.samples.get(arg) {
            if let Some(slot) = slot_of_name(&snap, &sv.name) {
                st.selected = slot;
            }
        }
        return;
    }
    // Save/space shortcuts.
    if id == ID_TRAIN_SAVE {
        let sel = st.selected;
        save_sample_for_slot(st, sel);
        return;
    }
    match id {
        ID_TRAIN_BOX => {
            st.name_focus = true;
            InvalidateRect(hwnd, std::ptr::null(), 0);
            return;
        }
        ID_TRAIN_ADD => {
            let raw = st.name_input.clone();
            let name = mausely_core::custom::clean_name(&raw);
            st.name_focus = false;
            if name.is_empty() {
                diag::log("gui: Add name: empty name");
            } else if let Some(slot) = live::builtin_index(&name) {
                // A built-in gesture: pick its slot (samples map to it directly).
                diag::log(&format!("gui: pick built-in gesture '{name}' (slot {slot})"));
                st.selected = slot;
                st.name_input.clear();
            } else {
                diag::log(&format!("gui: Add gesture name '{name}'"));
                st.handle.custom_set_func(&name, Func::Off);
                st.pending_select = Some(name);
                st.name_input.clear();
            }
            InvalidateRect(hwnd, std::ptr::null(), 0);
            return;
        }
        ID_TRAIN_SEL_PREV | ID_TRAIN_SEL_NEXT => {
            let snap = st.handle.snapshot();
            let total = slot_total(&snap).max(1);
            if id == ID_TRAIN_SEL_PREV {
                st.selected = if st.selected == 0 { total - 1 } else { st.selected - 1 };
            } else {
                st.selected = (st.selected + 1) % total;
            }
            InvalidateRect(hwnd, std::ptr::null(), 0);
            return;
        }
        ID_TRAIN_PREV => {
            st.sample_page = st.sample_page.saturating_sub(1);
            InvalidateRect(hwnd, std::ptr::null(), 0);
            return;
        }
        ID_TRAIN_NEXT => {
            st.sample_page += 1;
            InvalidateRect(hwnd, std::ptr::null(), 0);
            return;
        }
        ID_TRAIN_TRAIN => {
            diag::log("gui: Train now");
            st.handle.custom_train();
            return;
        }
        ID_TRAIN_UNDO => {
            let snap = st.handle.snapshot();
            if let Some(name) = slot_name(&snap, st.selected) {
                let cnt = slot_count(&snap, st.selected);
                if cnt > 0 {
                    diag::log(&format!("gui: delete last sample of '{name}'"));
                    st.handle.custom_delete(&name, cnt - 1);
                }
            }
            return;
        }
        ID_TRAIN_DELGEST => {
            let snap = st.handle.snapshot();
            if let Some(name) = slot_name(&snap, st.selected) {
                diag::log(&format!("gui: delete samples of '{name}'"));
                let was_builtin = st.selected < NUM_POSES;
                st.handle.custom_delete_gesture(&name);
                if was_builtin {
                    st.selected = 0;
                } else {
                    st.selected = st.selected.saturating_sub(1).max(0);
                    st.sample_page = 0;
                }
            }
            return;
        }
        _ => {}
    }
    // Gesture function buttons (built-in and custom slots).
    if (ID_GEST_BASE..ID_GEST_BASE + 35).contains(&id) {
        let slot = id - ID_GEST_BASE;
        let snap = st.handle.snapshot();
        if slot < NUM_POSES {
            let mut s = snap.settings.clone();
            s.funcs[slot] = s.funcs[slot].next();
            st.handle.update_settings(s);
        } else if let Some((name, f)) = snap.custom_list.get(slot - NUM_POSES) {
            st.handle.custom_set_func(name, f.next());
        }
        return;
    }
    let snap = st.handle.snapshot();
    let mut s = snap.settings.clone();
    match id {
        ID_STATUS => {
            if st.tab == Tab::Train {
                diag::log("gui: status click ignored (Train tab)");
            } else if snap.paused_video {
                st.handle.set_paused(false);
            } else {
                st.handle.request_toggle();
            }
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
        ID_PAUSE => {
            st.handle.set_paused(!snap.paused_video);
        }
        _ => {}
    }
}

/// Open the GUI window and run the message loop until the user closes it.
pub fn run(models: &Path, camera_index: usize, replay: Option<std::path::PathBuf>) {
    diag::log(&format!(
        "gui: run start (camera #{camera_index}, models {}, replay={:?})",
        models.display(), replay
    ));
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

        // Resizable; no scroll bar: the pages are tabs and the camera view
        // always stays in sight.
        let style = WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_THICKFRAME | WS_MINIMIZEBOX
            | WS_MAXIMIZEBOX;

        // Start with a window that fits the desktop work area, so nothing is
        // cut off below the task bar on small screens.
        let mut frame_rc = RECT { left: 0, top: 0, right: MIN_W, bottom: MIN_H };
        AdjustWindowRect(&mut frame_rc, style, 0);
        let frame_w = (frame_rc.right - frame_rc.left) - MIN_W;
        let frame_h = (frame_rc.bottom - frame_rc.top) - MIN_H;
        let mut work = RECT {
            left: 0,
            top: 0,
            right: GetSystemMetrics(SM_CXSCREEN),
            bottom: GetSystemMetrics(SM_CYSCREEN),
        };
        SystemParametersInfoW(SPI_GETWORKAREA, 0, &mut work as *mut RECT as *mut c_void, 0);
        let work_w = (work.right - work.left).max(320);
        let work_h = (work.bottom - work.top).max(240);
        // Preferred client size: video column + right panel.
        let pref_w = 1160.min((work_w - frame_w).max(MIN_W));
        let pref_h = 740.min((work_h - frame_h).max(MIN_H));
        let cw = pref_w.max(MIN_W).min((work_w - frame_w).max(MIN_W));
        let ch = pref_h.max(MIN_H).min((work_h - frame_h).max(MIN_H));
        let mut rc = RECT { left: 0, top: 0, right: cw, bottom: ch };
        AdjustWindowRect(&mut rc, style, 0);
        let ww = rc.right - rc.left;
        let wh = rc.bottom - rc.top;
        let x = work.left + ((work_w - ww) / 2).max(0);
        let y = work.top + ((work_h - wh) / 2).max(0);

        let handle = live::spawn(models.to_path_buf(), camera_index, false, replay);
        let fonts = Fonts::new();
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
            selected: 0,
            pending_select: None,
            sample_page: 0,
            handle,
            fonts,
            flip: Vec::new(),
            overlay,
            overlay_shown: false,
            hits: Vec::new(),
            hover: None,
            mouse: (-1, -1),
            tab: Tab::Control,
        });
        STATE.store(&mut *state as *mut GuiState, Ordering::SeqCst);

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
