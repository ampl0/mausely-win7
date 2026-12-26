//! Internal diagnostics: a small log file (`mausely.log`) and crash capture.
//!
//! The log sits next to mausely.exe (or in the temp folder when that folder
//! is read-only). Every start makes a fresh log; the previous one is kept as
//! `mausely.prev.log`.
//!
//! What is recorded:
//!   - start info: version, EXE path, working folder, arguments, model files
//!   - GUI steps: window class, window creation (and the error code if it fails),
//!     first paints, message-loop end
//!   - worker stages: model loading, camera open, live loop start/stop, errors
//!   - every Rust panic (message, file, line, thread) through a panic hook
//!   - a Windows crash (access violation, abort, ...) through an unhandled
//!     exception filter: exception code, fault address, EXE offset of the
//!     faulting instruction
//!
//! Set `MAUSELY_LOG=0` to turn logging off, or `MAUSELY_LOG=<path>` to choose
//! the file.

use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::OnceLock;
use std::time::Instant;

static ENABLED: AtomicBool = AtomicBool::new(true);
static START: OnceLock<Instant> = OnceLock::new();
static LOG_PATH: OnceLock<PathBuf> = OnceLock::new();
static PAINT_COUNT: AtomicU64 = AtomicU64::new(0);

fn default_path() -> PathBuf {
    if let Ok(p) = std::env::var("MAUSELY_LOG") {
        if !p.is_empty() && p != "0" && p != "1" {
            return PathBuf::from(p);
        }
    }
    // Next to the EXE (same place as mausely.ini and the custom gesture files).
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let p = dir.join("mausely.log");
            // Probe: can we write there? (Program Files is often read-only.)
            if std::fs::OpenOptions::new().create(true).append(true).open(&p).is_ok() {
                return p;
            }
        }
    }
    std::env::temp_dir().join("mausely.log")
}

/// Start the log: pick the file, rotate the old log, write the start banner,
/// install the panic hook (and the Windows crash filter).
pub fn init() {
    if let Ok(v) = std::env::var("MAUSELY_LOG") {
        if v == "0" {
            ENABLED.store(false, Ordering::SeqCst);
            return;
        }
    }
    let path = default_path();
    // Keep one previous log.
    let prev = path.with_extension("prev.log");
    if path.exists() {
        let _ = std::fs::remove_file(&prev);
        let _ = std::fs::rename(&path, &prev);
    }
    START.set(Instant::now()).ok();
    LOG_PATH.set(path).ok();
    let exe = std::env::current_exe()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|_| "?".into());
    let cwd = std::env::current_dir()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|_| "?".into());
    let args: Vec<String> = std::env::args().skip(1).collect();
    let version = env!("CARGO_PKG_VERSION");
    log(&format!(
        "==== mausely {version} start | pid {} | exe: {exe} | cwd: {cwd} | args: {:?}",
        std::process::id(),
        args
    ));

    // Panic hook: runs before the process aborts (panic = "abort").
    let default_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let thread = std::thread::current();
        let name = thread.name().unwrap_or("?").to_string();
        let loc = info.location().map(|l| format!("{}:{}:{}", l.file(), l.line(), l.column()))
            .unwrap_or_else(|| "?".into());
        let msg = if let Some(s) = info.payload().downcast_ref::<&str>() {
            s.to_string()
        } else if let Some(s) = info.payload().downcast_ref::<String>() {
            s.clone()
        } else {
            "(unknown panic payload)".into()
        };
        let line = format!("PANIC in thread '{name}' at {loc}: {msg}");
        log(&line);
        if enabled() {
            eprintln!("{line}");
        }
        // Still show the normal panic text when a console is attached.
        default_hook(info);
    }));

    #[cfg(windows)]
    crash_filter::install();
}

/// True when logging is on.
pub fn enabled() -> bool {
    ENABLED.load(Ordering::SeqCst) && LOG_PATH.get().is_some()
}

/// Path of the current log file, when logging is on.
pub fn log_path() -> Option<&'static PathBuf> {
    LOG_PATH.get()
}

/// Append one line to the log (timestamp + thread + message).
pub fn log(msg: &str) {
    if !enabled() {
        return;
    }
    let path = match LOG_PATH.get() {
        Some(p) => p,
        None => return,
    };
    let ms = START.get().map(|s| s.elapsed().as_millis()).unwrap_or(0);
    let secs = ms / 1000;
    let thread = std::thread::current();
    let tname = thread.name().unwrap_or("?").to_string();
    let line = format!("[{secs:>4}.{:03}] [{tname}] {msg}\n", ms % 1000);
    // Open-append-write-close each time: safe from any thread, and the line
    // is on disk even if the process dies right after it.
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
        let _ = f.write_all(line.as_bytes());
        let _ = f.flush();
    }
    let _ = std::io::stderr().write_all(b""); // keep stderr usable when redirected
}

/// Write only the first `limit` paints of the window (keeps the log small).
pub fn paint_tick() -> Option<u64> {
    let n = PAINT_COUNT.fetch_add(1, Ordering::Relaxed) + 1;
    if n <= 3 || n % 250 == 0 {
        Some(n)
    } else {
        None
    }
}

// ------------------------------------------------------------------ crashes

#[cfg(windows)]
mod crash_filter {
    //! Unhandled exception filter: records exception code, fault address and
    //! the faulting instruction address (EXE offset when the address is inside
    //! the EXE image), then lets Windows show its normal error dialog.

    use std::ffi::c_void;

    #[repr(C)]
    struct ExceptionRecord {
        code: u32,
        flags: u32,
        record: *mut ExceptionRecord,
        address: *mut c_void,
        num_params: u32,
        info: [usize; 15],
    }

    #[repr(C)]
    struct ExceptionPointers {
        record: *mut ExceptionRecord,
        context: *mut c_void,
    }

    type Filter = unsafe extern "system" fn(*mut ExceptionPointers) -> i32;

    #[link(name = "kernel32")]
    extern "system" {
        fn SetUnhandledExceptionFilter(filter: Option<Filter>) -> *mut c_void;
        fn GetModuleHandleW(name: *const u16) -> *mut c_void;
        fn GetCurrentProcess() -> *mut c_void;
        fn GetModuleInformation(
            process: *mut c_void,
            module: *mut c_void,
            info: *mut ModuleInfo,
            size: u32,
        ) -> i32;
    }

    #[repr(C)]
    struct ModuleInfo {
        base: *mut c_void,
        size: u32,
        entry: *mut c_void,
    }

    // Instruction pointer inside the saved context record.
    #[cfg(target_arch = "x86_64")]
    const IP_OFFSET: usize = 0xF8; // CONTEXT.Rip
    #[cfg(target_arch = "x86_64")]
    const SP_OFFSET: usize = 0x98; // CONTEXT.Rsp
    #[cfg(target_arch = "x86")]
    const IP_OFFSET: usize = 0xB8; // CONTEXT.Eip
    #[cfg(target_arch = "x86")]
    const SP_OFFSET: usize = 0xC4; // CONTEXT.Esp

    unsafe extern "system" fn filter(ep: *mut ExceptionPointers) -> i32 {
        let mut text = String::from("CRASH: unhandled exception");
        if !ep.is_null() {
            let rec = (*ep).record;
            if !rec.is_null() {
                let code = (*rec).code;
                let addr = (*rec).address as usize;
                text.push_str(&format!(" code=0x{code:08X} address=0x{addr:X}"));
                // Module (EXE) base + size to turn the address into an offset.
                let module = GetModuleHandleW(std::ptr::null());
                let mut mi = ModuleInfo { base: std::ptr::null_mut(), size: 0, entry: std::ptr::null_mut() };
                if !module.is_null()
                    && GetModuleInformation(GetCurrentProcess(), module, &mut mi, std::mem::size_of::<ModuleInfo>() as u32) != 0
                {
                    let base = mi.base as usize;
                    let end = base + mi.size as usize;
                    if addr >= base && addr < end {
                        text.push_str(&format!(" (exe+0x{:X})", addr - base));
                    }
                    // Where was the code running?
                    let ctx = (*ep).context as *const u8;
                    if !ctx.is_null() {
                        let ip = *(ctx.add(IP_OFFSET) as *const usize);
                        let sp = *(ctx.add(SP_OFFSET) as *const usize);
                        text.push_str(&format!(" | ip=0x{ip:X}"));
                        if ip >= base && ip < end {
                            text.push_str(&format!(" (exe+0x{:X})", ip - base));
                        }
                        text.push_str(&format!(" sp=0x{sp:X}"));
                    }
                    for (i, p) in (*rec).info.iter().enumerate().take((*rec).num_params.min(4) as usize) {
                        if *p != 0 {
                            text.push_str(&format!(" p{i}=0x{p:X}"));
                        }
                    }
                }
            }
        }
        crate::diag::log(&text);
        // 0 = EXCEPTION_CONTINUE_SEARCH: Windows shows its normal error dialog.
        0
    }

    pub fn install() {
        unsafe {
            SetUnhandledExceptionFilter(Some(filter));
        }
    }
}
