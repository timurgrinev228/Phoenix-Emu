//! armrun — pure-Rust user-mode AArch64 -> x86_64 runner for Linux.
//!
//! Usage: armrun [--cores N] [--ram M] <target.AppImage | target_arm64_elf> [args...]

use armrun_decoder::decode_block;
use armrun_ir::{CpuState, GuestVaddr};
use armrun_jit::{ExitReason, Jit};
use armrun_loader::{try_load_elf, try_open_appimage, LoadedImage};
use armrun_sys::{
    dispatch, install_handlers, set_current_context, set_gs_base, set_guest_arch,
    GuestArch, HostCallbacks, PcMapEntry,
};
use std::ffi::c_void;
use std::fs;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

#[derive(Debug)]
struct Options {
    cores: usize,
    ram_mb: usize,
    target: PathBuf,
    args: Vec<String>,
    quiet: bool,
}

/// Detailed translator output goes to stderr unless --quiet is given.
static VERBOSE: AtomicBool = AtomicBool::new(true);

macro_rules! trace {
    ($($arg:tt)*) => {
        if VERBOSE.load(Ordering::Relaxed) {
            eprintln!("[trace] {}", format_args!($($arg)*));
        }
    };
}

fn parse_args() -> Result<Options, String> {
    let mut raw = std::env::args().skip(1);
    let mut cores = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    let mut ram_mb = 4096usize;
    let mut quiet = false;
    let mut positional = Vec::<String>::new();

    while let Some(arg) = raw.next() {
        // Everything after `--` belongs to the guest, even flags.
        if arg == "--" {
            positional.extend(raw);
            break;
        }
        match arg.as_str() {
            "--cores" => {
                cores = raw.next().ok_or("--cores requires a value")?.parse()
                    .map_err(|_| "invalid --cores value")?;
            }
            "--ram" => {
                ram_mb = raw.next().ok_or("--ram requires a value")?.parse()
                    .map_err(|_| "invalid --ram value")?;
            }
            "--quiet" | "-q" => quiet = true,
            "--trace" | "-v" => quiet = false,
            "--help" | "-h" => {
                print_help();
                std::process::exit(0);
            }
            other if positional.is_empty() && other.starts_with('-') => {
                return Err(format!("unknown option: {other}"));
            }
            other => positional.push(other.to_string()),
        }
    }
    if positional.is_empty() {
        return Err("missing target".to_string());
    }
    let target = PathBuf::from(&positional[0]);
    let args = positional[1..].to_vec();
    Ok(Options { cores, ram_mb, target, args, quiet })
}

fn print_help() {
    println!("armrun — pure-Rust AArch64 user-mode runner");
    println!();
    println!("Usage: armrun [--cores N] [--ram M] <target.AppImage | target_arm64_elf> [args...]");
    println!();
    println!("Options:");
    println!("  --cores N   Limit guest CPUs via cgroups v2 + sched_setaffinity");
    println!("  --ram M     Memory limit in MiB (cgroups v2 memory.max)");
    println!("  --quiet     Suppress the detailed translator trace on stderr");
    println!("  -h, --help  Show this help");
}

// ---------------------------------------------------------------------------
// Globals used by the async-signal-safe callbacks.
// ---------------------------------------------------------------------------

static mut JIT_PTR: *mut Jit = std::ptr::null_mut();
static mut CTX_PTR: *mut CpuState = std::ptr::null_mut();

const MAX_BLOCKS: usize = 4096;
static mut BLOCK_START: [AtomicU64; MAX_BLOCKS] = make_atomic_array();
static mut BLOCK_END: [AtomicU64; MAX_BLOCKS] = make_atomic_array();
static mut BLOCK_GUEST: [AtomicU64; MAX_BLOCKS] = make_atomic_array();
static BLOCK_COUNT: AtomicU64 = AtomicU64::new(0);

const fn make_atomic_array() -> [AtomicU64; MAX_BLOCKS] {
    [const { AtomicU64::new(0) }; MAX_BLOCKS]
}

fn record_block(entry: u64, len: usize, guest_pc: u64) {
    let idx = BLOCK_COUNT.fetch_add(1, Ordering::Relaxed) as usize;
    if idx >= MAX_BLOCKS {
        BLOCK_COUNT.store(MAX_BLOCKS as u64, Ordering::Relaxed);
        return;
    }
    unsafe {
        BLOCK_START[idx].store(entry, Ordering::Relaxed);
        BLOCK_END[idx].store(entry + len as u64, Ordering::Relaxed);
        BLOCK_GUEST[idx].store(guest_pc, Ordering::Relaxed);
    }
}

unsafe extern "C" fn lookup_pc(host_pc: u64, out: *mut PcMapEntry) -> i32 {
    let n = BLOCK_COUNT.load(Ordering::Relaxed) as usize;
    for i in 0..n.min(MAX_BLOCKS) {
        let start = BLOCK_START[i].load(Ordering::Relaxed);
        let end = BLOCK_END[i].load(Ordering::Relaxed);
        if host_pc >= start && host_pc < end {
            (*out).guest_pc = BLOCK_GUEST[i].load(Ordering::Relaxed);
            (*out).host_insn_len = 0;
            return 0;
        }
    }
    -1
}

unsafe extern "C" fn read_guest(addr: u64, dst: *mut u8, len: usize) -> i32 {
    if dst.is_null() || len > 1 << 20 {
        return -22;
    }
    // Flat identity mapping: guest VA is a host pointer owned by LoadedImage.
    std::ptr::copy_nonoverlapping(addr as *const u8, dst, len);
    0
}

unsafe extern "C" fn write_guest(addr: u64, src: *const u8, len: usize) -> i32 {
    if src.is_null() || len > 1 << 20 {
        return -22;
    }
    std::ptr::copy_nonoverlapping(src, addr as *mut u8, len);
    0
}

unsafe extern "C" fn resume_guest(_ctx: *mut CpuState) -> ! {
    loop {
        let jit = &mut *JIT_PTR;
        let ctx = &mut *CTX_PTR;
        match jit.enter(ctx) {
            ExitReason::Stop | ExitReason::Hlt(_) | ExitReason::Brk(_) => break,
            ExitReason::Svc { .. } => ctx.pc += 4,
            ExitReason::BlockEnd(pc) => ctx.pc = pc,
            ExitReason::Miss(_) | ExitReason::Unsupported(_) => break,
        }
    }
    std::process::exit(0)
}

unsafe extern "C" fn signal_log(msg: *const u8, len: usize) {
    let _ = libc_write_raw(2, msg, len);
}

unsafe fn libc_write_raw(fd: usize, buf: *const u8, len: usize) -> isize {
    let ret: isize;
    core::arch::asm!(
        "syscall",
        inlateout("rax") 1isize => ret,
        in("rdi") fd,
        in("rsi") buf,
        in("rdx") len,
        lateout("rcx") _,
        lateout("r11") _,
        options(nostack),
    );
    ret
}

pub(crate) extern "C" fn syscall_shim(ctx: *mut CpuState, nr: u64) -> i64 {
    // SAFETY: the dispatcher only touches the CpuState handed to it by the
    // generated block, which outlives the call.
    unsafe {
        let state = &*ctx;
        let args = [
            state.x[0], state.x[1], state.x[2], state.x[3], state.x[4], state.x[5],
        ];
        trace!("syscall #{nr}({:#x}, {:#x}, {:#x}, {:#x}, {:#x}, {:#x})",
               args[0], args[1], args[2], args[3], args[4], args[5]);
        let result = dispatch(ctx, nr);
        trace!("syscall #{nr} -> {result}");
        result
    }
}

// ---------------------------------------------------------------------------
// JIT dispatch loop
// ---------------------------------------------------------------------------

fn guest_bytes(image: &LoadedImage, pc: GuestVaddr, max: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(max);
    let mut cur = pc;
    while out.len() < max {
        let Some(p) = image.host_ptr(cur) else { break };
        // SAFETY: p points into a live anonymous mapping owned by image.
        out.push(unsafe { *p });
        cur += 1;
    }
    out
}

fn compile_at(jit: &mut Jit, image: &LoadedImage, pc: GuestVaddr) -> Result<(), String> {
    let bytes = guest_bytes(image, pc, 256);
    if bytes.len() < 4 {
        return Err(format!("cannot fetch guest code at {pc:#x}"));
    }
    let block = decode_block(&bytes, pc, 64);
    trace!("decode {pc:#x}: {} instruction(s)", block.ops.len());
    for (index, op) in block.ops.iter().enumerate() {
        trace!("  {index:02} {pc:#x} {op:?}");
    }
    let compiled = jit.compile(&block).map_err(|e| format!("emit failed: {e:?}"))?;
    let key = compiled.key.iter().map(|b| format!("{b:02x}")).collect::<String>();
    trace!("emit   {pc:#x}: {} host bytes, key {key}", compiled.code.len());
    record_block(compiled.entry_addr() as u64, compiled.code.len(), pc);
    Ok(())
}

fn run_image(state_box: Box<CpuState>, image: &LoadedImage) -> i32 {
    set_guest_arch(GuestArch::AArch64);
    let state_ptr = Box::into_raw(state_box);
    let state = unsafe { &mut *state_ptr };
    unsafe {
        if let Err(e) = set_gs_base(&state) {
            eprintln!("armrun: arch_prctl(ARCH_SET_GS) failed: {e:?}");
            return 1;
        }
    }
    set_current_context(state_ptr);

    let callbacks = HostCallbacks {
        lookup_pc,
        read_guest,
        write_guest,
        resume_guest,
        log: Some(signal_log),
    };
    if let Err(e) = install_handlers(callbacks) {
        eprintln!("armrun: cannot install signal handlers: {e:?}");
        return 1;
    }

    // Own the JIT through a raw pointer: signal callbacks also hold this
    // address, so keeping a second Rust reference in scope would be aliasing
    // undefined behaviour.
    let jit_ptr = Box::into_raw(Box::new(Jit::new()));
    unsafe {
        JIT_PTR = jit_ptr;
        CTX_PTR = state_ptr;
        (*jit_ptr).set_syscall_handler(syscall_shim);
    }

    let mut budget: u64 = 0;
    let mut code = 0;
    loop {
        if state.pc == 0 {
            break;
        }
        let jit = unsafe { &mut *JIT_PTR };
        if jit.lookup(state.pc).is_none() {
            if let Err(e) = compile_at(jit, image, state.pc) {
                eprintln!("armrun: {e}");
                break;
            }
        }
        let at = state.pc;
        trace!("block {at:#x}: enter");
        let reason = jit.enter(state);
        let next_pc = state.pc;
        trace!("block {at:#x}: exit {reason:?} (next pc {next_pc:#x})");
        match reason {
            ExitReason::BlockEnd(pc) => state.pc = pc,
            ExitReason::Svc { .. } => {
                if state.pc == at {
                    state.pc += 4;
                }
            }
            ExitReason::Miss(pc) => state.pc = pc,
            ExitReason::Unsupported(op) => {
                eprintln!("armrun: unsupported guest opcode {op:#010x} at {:#x}", state.pc);
                code = 1;
                break;
            }
            ExitReason::Brk(imm) => {
                eprintln!("armrun: guest BRK #{imm} at {:#x}", state.pc);
                code = 1;
                break;
            }
            ExitReason::Hlt(imm) => {
                if imm == 0xA11C {
                    // thunk stub: handled by the ABI bridge in a later phase
                    state.pc += 4;
                } else {
                    break;
                }
            }
            ExitReason::Stop => break,
        }
        budget += 1;
        if budget > 500_000_000 {
            eprintln!("armrun: execution budget exhausted");
            code = 1;
            break;
        }
    }
    code
}

// ---------------------------------------------------------------------------
// Entry points
// ---------------------------------------------------------------------------

fn is_aarch64_elf(path: &Path) -> bool {
    let Ok(bytes) = fs::read(path) else { return false };
    bytes.len() > 18
        && bytes[0..4] == [0x7f, b'E', b'L', b'F']
        && bytes[4] == 2  // ELFCLASS64
        && bytes[5] == 1  // ELFDATA2LSB
        && u16::from_le_bytes([bytes[18], bytes[19]]) == 183
}

fn find_guest_elf(root: &Path) -> Option<PathBuf> {
    let apprun = root.join("AppRun");
    if is_aarch64_elf(&apprun) {
        return Some(apprun);
    }
    // AppRun is usually a shell script; look for the real ARM64 binary.
    let bin = root.join("usr/bin");
    if bin.is_dir() {
        for entry in fs::read_dir(&bin).ok()?.flatten() {
            let p = entry.path();
            if p.is_file() && is_aarch64_elf(&p) {
                return Some(p);
            }
        }
    }
    let lib = root.join("usr/lib");
    if lib.is_dir() {
        for entry in fs::read_dir(&lib).ok()?.flatten() {
            let p = entry.path();
            if p.is_file() && is_aarch64_elf(&p) {
                return Some(p);
            }
        }
    }
    None
}

fn main() {
    let opts = match parse_args() {
        Ok(o) => o,
        Err(e) => {
            eprintln!("armrun: {e}");
            std::process::exit(2);
        }
    };

    let target = if opts.target.extension().and_then(|s| s.to_str()) == Some("AppImage") {
        let dir = match try_open_appimage(&opts.target) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("armrun: AppImage extract failed: {e}");
                std::process::exit(1);
            }
        };
        for (k, v) in dir.envs() {
            std::env::set_var(k, v);
        }
        match find_guest_elf(dir.appdir()) {
            Some(p) => p,
            None => {
                eprintln!("armrun: no AArch64 ELF found in {}", dir.appdir().display());
                std::process::exit(1);
            }
        }
    } else {
        opts.target.clone()
    };

    VERBOSE.store(!opts.quiet, Ordering::Relaxed);

    // Ordinary binaries are executed natively with their arguments intact.
    if !is_aarch64_elf(&target) {
        trace!("native exec: {} {:?}", target.display(), opts.args);
        let error = std::process::Command::new(&target).args(&opts.args).exec();
        eprintln!("armrun: cannot execute {}: {error}", target.display());
        std::process::exit(1);
    }

    trace!("guest: {} {:?}", target.display(), opts.args);
    let envp: Vec<String> = std::env::vars().map(|(k, v)| format!("{k}={v}")).collect();
    let image = match try_load_elf(&target, &opts.args_string(), &envp, opts.cores, opts.ram_mb) {
        Ok(i) => i,
        Err(e) => {
            eprintln!("armrun: ELF load failed: {e}");
            std::process::exit(1);
        }
    };

    let state = Box::new(image.cpu_state());
    let code = run_image(state, &image);
    std::process::exit(code);
}

impl Options {
    fn args_string(&self) -> Vec<String> {
        self.args.clone()
    }
}

// Keep the `c_void` import used (the dispatcher's C ABI pointer type).
#[allow(dead_code)]
fn _assert_void(_: *mut c_void) {}
