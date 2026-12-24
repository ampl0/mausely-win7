//! Windows 7-compatible FFI: SendInput + virtual desktop metrics.
//! Uses only APIs present since Windows 2000, so it works on Win7 SP1.
#![cfg(windows)]

use crate::mouse::{MouseAction, MouseActionType, ScreenRect};

pub fn double_click_us() -> i64 {
    extern "system" {
        fn GetDoubleClickTime() -> u32;
    }
    unsafe { GetDoubleClickTime() as i64 * 1000 }
}

fn key_down(vk: i32) -> bool {
    extern "system" {
        fn GetAsyncKeyState(vkey: i32) -> i16;
    }
    unsafe { (GetAsyncKeyState(vk) as u16 & 0x8000) != 0 }
}

pub fn escape_pressed() -> bool { key_down(0x1B) }

/// Beep when control turns ON or OFF. Runs on a short helper thread so the
/// gesture loop never waits for the sound. Windows 7 has Beep in kernel32.
pub fn beep(enabled: bool) {
    extern "system" {
        fn Beep(freq: u32, dur: u32) -> i32;
    }
    let (freq, dur) = if enabled { (950u32, 110u32) } else { (520u32, 110u32) };
    std::thread::spawn(move || unsafe {
        Beep(freq, dur);
    });
}

/// True while Ctrl+Alt+M is held (global hotkey, no window focus needed).
pub fn hotkey_down() -> bool { key_down(0x11) && key_down(0x12) && key_down(0x4D) }

pub fn virtual_desktop() -> ScreenRect {
    // Raw FFI avoids a dependency on the `windows` crate and keeps the binary tiny.
    extern "system" {
        fn GetSystemMetrics(index: i32) -> i32;
    }
    const SM_XVIRTUALSCREEN: i32 = 76;
    const SM_YVIRTUALSCREEN: i32 = 77;
    const SM_CXVIRTUALSCREEN: i32 = 78;
    const SM_CYVIRTUALSCREEN: i32 = 79;
    unsafe {
        ScreenRect {
            left: GetSystemMetrics(SM_XVIRTUALSCREEN),
            top: GetSystemMetrics(SM_YVIRTUALSCREEN),
            width: GetSystemMetrics(SM_CXVIRTUALSCREEN).max(1),
            height: GetSystemMetrics(SM_CYVIRTUALSCREEN).max(1),
        }
    }
}

#[repr(C)]
struct MouseInput {
    dx: i32,
    dy: i32,
    mouse_data: u32,
    dw_flags: u32,
    time: u32,
    dw_extra_info: usize,
}

#[repr(C)]
struct Input {
    kind: u32,
    // No explicit padding: repr(C) adds it on 64-bit only, so the size is
    // 28 bytes on x86 and 40 bytes on x64, the same as Win32 INPUT.
    mi: MouseInput,
}

pub fn inject(actions: &[MouseAction]) {
    extern "system" {
        fn SendInput(count: u32, inputs: *const Input, size: i32) -> u32;
    }
    use MouseActionType::*;
    const INPUT_MOUSE: u32 = 0;
    const MOVE: u32 = 0x0001;
    const ABSOLUTE: u32 = 0x8000;
    const VIRTUAL_DESKTOP: u32 = 0x4000;
    const LEFTDOWN: u32 = 0x0002;
    const LEFTUP: u32 = 0x0004;
    const RIGHTDOWN: u32 = 0x0008;
    const RIGHTUP: u32 = 0x0010;
    const WHEEL: u32 = 0x0800;
    const HWHEEL: u32 = 0x1000;

    let screen = virtual_desktop();
    let norm = |v: i32, origin: i32, span: i32| -> i32 {
        (((v - origin) as i64) * 65535 / (span.max(2) - 1) as i64) as i32
    };
    for a in actions {
        let (flags, data) = match a.kind {
            LeftDown => (LEFTDOWN, 0),
            LeftUp => (LEFTUP, 0),
            RightDown => (RIGHTDOWN, 0),
            RightUp => (RIGHTUP, 0),
            Wheel => (WHEEL, a.amount as u32),
            HWheel => (HWHEEL, a.amount as u32),
            Move => {
                // Absolute coordinates are normalised to 0..65535 over the
                // virtual desktop (Windows 2000+ behaviour, works on Win7).
                // ABSOLUTE is required: without it Windows treats dx/dy as
                // relative movement and the cursor runs to the bottom-right.
                (MOVE | ABSOLUTE | VIRTUAL_DESKTOP, 0)
            }
        };
        let (dx, dy) = if a.kind == Move {
            (norm(a.x, screen.left, screen.width), norm(a.y, screen.top, screen.height))
        } else {
            (0, 0)
        };
        let input = Input {
            kind: INPUT_MOUSE,
            mi: MouseInput { dx, dy, mouse_data: data, dw_flags: flags, time: 0, dw_extra_info: 0 },
        };
        unsafe {
            SendInput(1, &input, core::mem::size_of::<Input>() as i32);
        }
    }
}
