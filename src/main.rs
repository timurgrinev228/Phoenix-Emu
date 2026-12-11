//! Phoenix-Emu — pure-Rust user-mode AArch64 -> x86_64 emulator for Linux.
//!
//! Usage: phoenix [options] <aarch64_program | program.AppImage> [args...]
//! The AArch64 userland defaults to `~/phoenix` and is prepared on first use.

mod lkm;
mod vgpu;

use decoder::decode_block;
use ir::{CpuState, GuestVaddr};
use jit::{ExitReason, Jit, JitContext};
use loader::{try_load_elf, try_open_appimage, LoadedImage};
use sys::{
    dispatch, install_handlers, set_current_context, set_guest_brk_base,
    set_guest_process_info, set_gs_base, set_guest_arch, GuestArch, HostCallbacks, PcMapEntry,
};
use std::collections::HashMap;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicPtr, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use thunks::{host, ThunkTable};

/// Runtime-resolved native graphics/session symbols. The thunk table keeps the
/// declarative AAPCS64 -> SysV signatures; `dlopen`/`dlsym` happen at runtime
/// through `thunks::host`, never at build time.
static HOST_THUNKS: OnceLock<HashMap<&'static str, usize>> = OnceLock::new();

fn host_thunks() -> &'static HashMap<&'static str, usize> {
    HOST_THUNKS.get_or_init(|| {
        let mut out = HashMap::new();
        let table = ThunkTable::with_defaults();
        for name in [
            "wl_display_connect", "wl_display_disconnect", "wl_display_dispatch",
            "wl_display_roundtrip", "wl_proxy_marshal_flags", "wl_proxy_add_listener",
        ] {
            if let Some(sym) = table.lookup_symbol(name) {
                if let Ok(addr) = host::resolve_host_address(&sym) {
                    out.insert(name, addr);
                }
            }
        }
        out
    })
}

#[derive(Debug)]
struct Options {
    cores: usize,
    ram_mb: usize,
    lkm: Option<PathBuf>,
    rootfs: Option<PathBuf>,
    target: PathBuf,
    args: Vec<String>,
    quiet: bool,
    trace_blocks: bool,
}

/// Detailed translator output is off by default; `--trace` enables it.
#[no_mangle]
pub static mut PHOENIX_JIT_ADDR: u64 = 0;

static GUEST_EXEC_RANGE: std::sync::Mutex<(u64, u64)> = std::sync::Mutex::new((0, 0));
static VERBOSE: AtomicBool = AtomicBool::new(false);
/// Per-block enter/exit logs are opt-in: a tight guest loop would otherwise
/// produce hundreds of thousands of lines on stderr.
static TRACE_BLOCKS: AtomicBool = AtomicBool::new(false);
/// Serialize block compilation across guest threads: one PC must never be
/// decoded/compiled concurrently by the parent and a clone child.
static COMPILE_LOCK: Mutex<()> = Mutex::new(());
/// Preallocated guest frames for clone children: allocating in the child
/// after a host clone is unsafe (malloc locks are inherited held).
static CHILD_FRAMES: OnceLock<Vec<u64>> = OnceLock::new();
/// Last spawned guest contexts `(ctx, resume pc, flags)` in a lock-free ring,
/// so a thread that later resumes at a bad PC can be matched to its clone.
static SPAWN_RING: [(AtomicU64, AtomicU64, AtomicU64, AtomicU64); 256] =
    [const { (AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)) }; 256];
static SPAWN_NEXT: AtomicUsize = AtomicUsize::new(0);

fn record_spawn(ctx: u64, pc: u64, flags: u64, tls: u64) {
    let index = SPAWN_NEXT.fetch_add(1, Ordering::Relaxed) % SPAWN_RING.len();
    let slot = &SPAWN_RING[index];
    slot.0.store(ctx, Ordering::Relaxed);
    slot.1.store(pc, Ordering::Relaxed);
    slot.2.store(flags, Ordering::Relaxed);
    slot.3.store(tls, Ordering::Relaxed);
}

fn spawn_record(ctx: u64) -> Option<(u64, u64, u64)> {
    SPAWN_RING.iter().find(|slot| slot.0.load(Ordering::Relaxed) == ctx)
        .map(|slot| (slot.1.load(Ordering::Relaxed), slot.2.load(Ordering::Relaxed), slot.3.load(Ordering::Relaxed)))
}
static CHILD_NEXT: AtomicUsize = AtomicUsize::new(0);
/// Preallocated per-thread JitContexts (VREGS/RAS/icache), see CHILD_FRAMES.
static CHILD_JIT_CTX: OnceLock<Vec<u64>> = OnceLock::new();

macro_rules! trace_block {
    ($($arg:tt)*) => {
        if TRACE_BLOCKS.load(Ordering::Relaxed) {
            write_trace(format_args!($($arg)*));
        }
    };
}

macro_rules! trace {
    ($($arg:tt)*) => {
        if VERBOSE.load(Ordering::Relaxed) {
            write_trace(format_args!($($arg)*));
        }
    };
}

/// Logs must survive the guest redirecting its own stderr to /dev/null.
/// `TRACE_FD` is a high-numbered duplicate of the original fd 2.
static TRACE_FD: AtomicUsize = AtomicUsize::new(2);

fn init_trace_fd() {
    // A re-executed guest keeps the host log across execve by passing the
    // descriptor in PHOENIX_TRACE_FD. The descriptor must not be close-on-exec.
    if let Some(fd) = std::env::var_os("PHOENIX_TRACE_FD")
        .and_then(|s| s.to_string_lossy().parse::<usize>().ok())
    {
        TRACE_FD.store(fd, Ordering::Relaxed);
        return;
    }
    // fcntl(2, F_DUPFD=0, 198) keeps the host log out of the low fd range the
    // guest allocates for itself while still surviving guest execve.
    let fd: isize;
    unsafe {
        core::arch::asm!(
            "syscall",
            inlateout("rax") 72isize => fd,
            in("rdi") 2isize,
            in("rsi") 0isize,
            in("rdx") 198isize,
            lateout("rcx") _,
            lateout("r11") _,
        );
    }
    if fd >= 0 {
        TRACE_FD.store(fd as usize, Ordering::Relaxed);
        std::env::set_var("PHOENIX_TRACE_FD", fd.to_string());
    }
}

fn write_trace(args: core::fmt::Arguments<'_>) {
    let line = format!("[trace] {args}\n");
    unsafe {
        libc_write_raw(
            TRACE_FD.load(Ordering::Relaxed),
            line.as_ptr(),
            line.len(),
        );
    }
}

/// Guest code probes CPU features by faulting on purpose (fastfetch does).
/// Their children die by SIGSEGV; the host then writes a multi-gigabyte core
/// of the emulator's address space, which took ~12 s per probe. The guest
/// keeps its own core limit semantics if it asks, but the default is none.
fn disable_core_dumps() {
    #[repr(C)]
    struct RLimit {
        cur: u64,
        max: u64,
    }
    let limit = RLimit { cur: 0, max: 0 };
    if std::env::var_os("PHOENIX_CORE").is_some() {
        return;
    }
    unsafe {
        sys::raw::syscall2(160, 4, &limit as *const RLimit as u64); // setrlimit(RLIMIT_CORE)
    }
}

fn parse_args() -> Result<Options, String> {
    let mut raw = std::env::args_os().skip(1).map(|s| s.to_string_lossy().into_owned());
    let mut cores = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    let mut ram_mb = 4096usize;
    let mut lkm = None;
    let mut rootfs = None;
    let mut quiet = true;
    let mut trace_blocks = std::env::var_os("PHOENIX_TRACE_BLOCKS").is_some();
    let mut positional = Vec::<String>::new();

    while let Some(arg) = raw.next() {
        // Once the guest program is known, every following token is its
        // argument, including `--help`, `-h`, `--` and flags phoenix also
        // knows. In particular `--` must reach the guest: dpkg maintainer
        // scripts pass it to dpkg-maintscript-helper, and swallowing it
        // made every conffile migration fail with "missing arguments".
        if !positional.is_empty() {
            positional.push(arg);
            continue;
        }
        // Everything after phoenix's own `--` belongs to the guest.
        if arg == "--" {
            positional.extend(raw);
            break;
        }
        match arg.as_str() {
            "--cores" => {
                cores = raw.next().ok_or("--cores requires a value")?.parse()
                    .map_err(|_| "invalid --cores value")?;
                if cores == 0 {
                    return Err("--cores must be greater than zero".to_string());
                }
            }
            "--ram" => {
                ram_mb = raw.next().ok_or("--ram requires a value")?.parse()
                    .map_err(|_| "invalid --ram value")?;
                if ram_mb == 0 {
                    return Err("--ram must be greater than zero".to_string());
                }
            }
            "--rootfs" => {
                rootfs = Some(PathBuf::from(raw.next().ok_or("--rootfs requires a path")?));
            }
            "--lkm" => {
                lkm = Some(PathBuf::from(raw.next().ok_or("--lkm requires a path")?));
            }
            "--quiet" | "-q" => quiet = true,
            "--trace" | "-v" => quiet = false,
            "--trace-blocks" => trace_blocks = true,
            "--help" | "-h" | "--usage" => {
                print_help();
                std::process::exit(0);
            }
            other if positional.is_empty() && other.starts_with('-') => {
                return Err(format!("unknown option: {other}"));
            }
            other => positional.push(other.to_string()),
        }
    }
    if lkm.is_none() && positional.is_empty() {
        print_help();
        std::process::exit(0);
    }
    let target = positional.first().map(PathBuf::from).unwrap_or_default();
    let args = if positional.is_empty() { Vec::new() } else { positional[1..].to_vec() };
    Ok(Options { cores, ram_mb, lkm, rootfs, target, args, quiet, trace_blocks })
}

fn print_help() {
    println!("Phoenix-Emu — pure-Rust AArch64 user-mode emulator");
    println!();
    println!("Usage: phoenix [options] <aarch64_program | program.AppImage> [args...]");
    println!("       phoenix --usage");
    println!();
    println!("Examples:");
    println!("  phoenix /usr/bin/fastfetch");
    println!("  phoenix --rootfs ~/phoenix /usr/bin/fish");
    println!("  phoenix ./program.AppImage --version");
    println!();
    println!("AArch64 guest programs and their libraries are resolved inside the");
    println!("rootfs, which defaults to ~/phoenix (or $PHOENIX_ROOTFS). If it does");
    println!("not exist yet, the first program run prepares it automatically.");
    println!();
    println!("Options:");
    println!("  --rootfs DIR   Use DIR as the AArch64 userland (default ~/phoenix)");
    println!("  --cores N      Limit guest CPUs via cgroups v2 + sched_setaffinity");
    println!("  --ram M        Memory limit in MiB (cgroups v2 memory.max)");
    println!("  --lkm FILE     Load an AArch64 kernel module instead of a program");
    println!("  --quiet        Suppress the detailed translator trace (default)");
    println!("  --trace        Show the detailed translator trace on stderr");
    println!("  --trace-blocks Log every compiled block enter/exit (very verbose)");
    println!("  --             Pass all remaining arguments to the guest unchanged");
    println!("  --usage        Show this help");
    println!("  -h, --help     Show this help");
}

fn default_rootfs() -> Option<PathBuf> {
    std::env::var_os("PHOENIX_ROOTFS")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|home| PathBuf::from(home).join("phoenix")))
}

fn dir_nonempty(path: &Path) -> bool {
    fs::read_dir(path).map(|mut entries| entries.next().is_some()).unwrap_or(false)
}

/// Create the default AArch64 userland on first use. Keeping the script in the
/// binary means a plain `cargo build --release` produces a runnable `phoenix`;
/// no separate bootstrap step or script path is required.
fn ensure_rootfs(root: &Path) -> Result<(), String> {
    if root.exists() && !root.is_dir() {
        return Err(format!("rootfs path is not a directory: {}", root.display()));
    }
    if dir_nonempty(root) {
        return Ok(());
    }
    eprintln!("phoenix: preparing AArch64 rootfs in {} (first run)", root.display());
    let script = include_str!("../scripts/bootstrap-rootfs.sh");
    let mut child = std::process::Command::new("bash")
        .arg("-s")
        .arg("--")
        .arg("--root")
        .arg(root)
        .stdin(std::process::Stdio::piped())
        .spawn()
        .map_err(|e| format!("cannot start rootfs setup: {e}"))?;
    {
        use std::io::Write;
        let stdin = child.stdin.as_mut().ok_or("cannot open rootfs setup pipe")?;
        stdin
            .write_all(script.as_bytes())
            .map_err(|e| format!("cannot run rootfs setup: {e}"))?;
    }
    let status = child.wait().map_err(|e| format!("cannot wait for rootfs setup: {e}"))?;
    if !status.success() {
        return Err("rootfs setup failed; run scripts/bootstrap-rootfs.sh to see why".to_string());
    }
    Ok(())
}

/// Pick the userland for this invocation. An explicit `--rootfs` always wins.
/// A host-side AArch64 ELF (AppImage or developer build) runs without forcing
/// a network bootstrap; plain guest paths default to `~/phoenix` and prepare
/// it on demand.
fn select_rootfs(opts: &Options) -> Result<Option<PathBuf>, String> {
    if opts.lkm.is_some() {
        return Ok(None);
    }
    if let Some(root) = &opts.rootfs {
        ensure_rootfs(root)?;
        return Ok(Some(root.clone()));
    }
    let Some(root) = default_rootfs() else { return Ok(None); };
    if opts.target.is_file() {
        if is_aarch64_elf(&opts.target) {
            return Ok(if root.is_dir() { Some(root) } else { None });
        }
        // A host file outside the system-path namespace (for example a
        // script in /tmp) is a developer target, not a guest command. Let
        // the loader reject it instead of downloading a userland for it.
        let s = opts.target.to_string_lossy();
        let guest_path = s.starts_with('/')
            && !s.starts_with("/proc")
            && !s.starts_with("/sys")
            && !s.starts_with("/dev")
            && !s.starts_with("/run")
            && !s.starts_with("/tmp")
            && !s.starts_with("/home");
        if !guest_path {
            return Ok(None);
        }
    }
    ensure_rootfs(&root)?;
    Ok(Some(root))
}

// ---------------------------------------------------------------------------
// Globals used by the async-signal-safe callbacks.
// ---------------------------------------------------------------------------

// Atomic pointers (not `static mut`): the signal path loads them while the
// main loop is suspended, which must not create a data race.
thread_local! {
    /// The JIT owning the code this host thread is executing. Guest threads
    /// are real host threads, so a process-global pointer would let one
    /// thread overwrite another's `Jit` and mutate its block map.
    static JIT_PTR: core::cell::Cell<*mut Jit> = const { core::cell::Cell::new(ptr::null_mut()) };
}

#[inline]
fn current_jit() -> *mut Jit { JIT_PTR.with(|c| c.get()) }

#[inline]
fn set_current_jit(p: *mut Jit) { JIT_PTR.with(|c| c.set(p)); }
static IMAGE_PTR: AtomicPtr<LoadedImage> = AtomicPtr::new(ptr::null_mut());

/// One published code range. All fields are atomic so a signal handler can
/// read them without a data race while the writer replaces a slot.
/// One entry of a block's instruction map: the x86 code offset where a guest
/// instruction starts and the guest PC it was translated from. The signal
/// handler needs the exact instruction, not the block start, or an implicit
/// null check is reported at the wrong PC and HotSpot treats it as fatal.
#[repr(C)]
#[derive(Clone, Copy)]
struct FaultMapEntry {
    off: u32,
    _pad: u32,
    pc: u64,
}

struct BlockSlot {
    start: AtomicU64,
    end: AtomicU64,
    guest_pc: AtomicU64,
    /// 1 = Stela translator, 2 = native emitter. Fault recovery differs.
    kind: AtomicU64,
    /// Leaked `FaultMapEntry` array and its length; never freed because the
    /// signal handler reads it without a lock.
    map: AtomicU64,
    map_len: AtomicU64,
    /// Per-slot seqlock: odd while the writer is updating this slot.
    seq: AtomicU64,
}

impl BlockSlot {
    fn new() -> Self {
        Self {
            start: AtomicU64::new(0),
            end: AtomicU64::new(0),
            guest_pc: AtomicU64::new(0),
            kind: AtomicU64::new(0),
            map: AtomicU64::new(0),
            map_len: AtomicU64::new(0),
            seq: AtomicU64::new(0),
        }
    }
}

struct BlockSlots {
    slots: Box<[BlockSlot]>,
}

/// Append-only slot array. When it fills up a larger array is allocated and
/// the old one is intentionally leaked: a signal handler may be reading it.
static BLOCK_SLOTS: AtomicPtr<BlockSlots> = AtomicPtr::new(ptr::null_mut());
static BLOCK_LEN: AtomicUsize = AtomicUsize::new(0);
const BLOCK_CAP: usize = 262_144;
/// O(1) lookup for replacing an existing guest PC instead of a linear `retain`.
static BLOCK_INDEX: OnceLock<Mutex<HashMap<u64, usize>>> = OnceLock::new();

fn block_index() -> &'static Mutex<HashMap<u64, usize>> {
    BLOCK_INDEX.get_or_init(|| Mutex::new(HashMap::new()))
}

fn block_slots() -> &'static BlockSlots {
    let ptr = BLOCK_SLOTS.load(Ordering::Acquire);
    if !ptr.is_null() {
        return unsafe { &*ptr };
    }
    let slots = Box::new(BlockSlots {
        slots: (0..BLOCK_CAP).map(|_| BlockSlot::new()).collect(),
    });
    let raw = Box::into_raw(slots);
    match BLOCK_SLOTS.compare_exchange(
        ptr::null_mut(),
        raw,
        Ordering::AcqRel,
        Ordering::Acquire,
    ) {
        Ok(_) => unsafe { &*raw },
        Err(winner) => {
            // Another writer published first; leak our unused array.
            unsafe { drop(Box::from_raw(raw)) };
            unsafe { &*winner }
        }
    }
}

fn record_block(entry: u64, len: usize, guest_pc: u64, map: Vec<(u32, u64)>, kind: u32) {
    let mut slots = block_slots();
    let mut index = block_index().lock().unwrap_or_else(|e| e.into_inner());
    let len_now = BLOCK_LEN.load(Ordering::Relaxed);
    // Key on the host entry, not the guest PC: each guest thread has its own
    // JIT, so several code ranges can describe the same guest PC. Keying by
    // guest PC replaced one thread's slot and made the other thread's faults
    // look like "host faults outside JIT code".
    let slot_idx = match index.get(&entry) {
        Some(&i) => i,
        None if len_now < slots.slots.len() => {
            let i = len_now;
            BLOCK_LEN.store(i + 1, Ordering::Release);
            index.insert(entry, i);
            i
        }
        None => {
            // Capacity exhausted: grow by leaking the old array so a signal
            // handler that already loaded its pointer stays valid.
            let mut grown = BlockSlots {
                slots: (0..slots.slots.len() * 2).map(|_| BlockSlot::new()).collect(),
            };
            for (dst, src) in grown.slots.iter_mut().zip(slots.slots.iter()) {
                let s = src.seq.load(Ordering::Acquire);
                dst.start.store(src.start.load(Ordering::Relaxed), Ordering::Relaxed);
                dst.end.store(src.end.load(Ordering::Relaxed), Ordering::Relaxed);
                dst.kind.store(src.kind.load(Ordering::Relaxed), Ordering::Relaxed);
                dst.guest_pc.store(src.guest_pc.load(Ordering::Relaxed), Ordering::Relaxed);
                dst.map.store(src.map.load(Ordering::Relaxed), Ordering::Relaxed);
                dst.map_len.store(src.map_len.load(Ordering::Relaxed), Ordering::Relaxed);
                dst.seq.store(s, Ordering::Relaxed);
            }
            let raw = Box::into_raw(Box::new(grown));
            BLOCK_SLOTS.store(raw, Ordering::Release);
            let i = len_now;
            BLOCK_LEN.store(i + 1, Ordering::Release);
            index.insert(entry, i);
            // Use the new array directly. Recursing here re-locked the
            // non-reentrant BLOCK_INDEX mutex and wedged the thread once the
            // launcher had compiled a quarter-million blocks.
            slots = unsafe { &*raw };
            i
        }
    };
    // Snapshot the instruction map into an immutable array. It outlives the
    // slot entry on purpose: a signal handler can be reading the old map
    // while another thread replaces this slot.
    let map = if map.is_empty() {
        (0u64, 0u64)
    } else {
        let boxed: Box<[FaultMapEntry]> = map
            .iter()
            .map(|(off, pc)| FaultMapEntry { off: *off, _pad: 0, pc: *pc })
            .collect();
        (Box::into_raw(boxed) as *mut FaultMapEntry as u64, map.len() as u64)
    };
    let slot = &slots.slots[slot_idx];
    slot.seq.store(1, Ordering::Relaxed); // odd
    slot.start.store(entry, Ordering::Relaxed);
    slot.end.store(entry + len as u64, Ordering::Relaxed);
    slot.guest_pc.store(guest_pc, Ordering::Relaxed);
    slot.kind.store(kind as u64, Ordering::Relaxed);
    slot.map.store(map.0, Ordering::Relaxed);
    slot.map_len.store(map.1, Ordering::Relaxed);
    slot.seq.store(2, Ordering::Release); // even
}

unsafe extern "C" fn lookup_pc(host_pc: u64, out: *mut PcMapEntry) -> i32 {
    if out.is_null() {
        return -1;
    }
    let ptr = BLOCK_SLOTS.load(Ordering::Acquire);
    if ptr.is_null() {
        return -1;
    }
    let slots = unsafe { &*ptr };
    let len = BLOCK_LEN.load(Ordering::Acquire).min(slots.slots.len());
    // Signal faults are rare, so a linear scan of atomic slots is cheaper than
    // maintaining a sorted structure that the writer would have to shift.
    for slot in slots.slots.iter().take(len) {
        let before = slot.seq.load(Ordering::Acquire);
        if before & 1 != 0 {
            continue;
        }
        let start = slot.start.load(Ordering::Relaxed);
        let end = slot.end.load(Ordering::Relaxed);
        let guest_pc = slot.guest_pc.load(Ordering::Relaxed);
        let kind = slot.kind.load(Ordering::Relaxed);
        let map = slot.map.load(Ordering::Relaxed);
        let map_len = slot.map_len.load(Ordering::Relaxed);
        std::sync::atomic::compiler_fence(Ordering::Acquire);
        if slot.seq.load(Ordering::Acquire) != before {
            continue;
        }
        if host_pc >= start && host_pc < end {
            let mut pc = guest_pc;
            if map != 0 && map_len != 0 {
                let entries = unsafe {
                    core::slice::from_raw_parts(map as *const FaultMapEntry, map_len as usize)
                };
                let off = host_pc.wrapping_sub(start) as u32;
                let index = match entries.binary_search_by_key(&off, |e| e.off) {
                    Ok(i) => i,
                    Err(0) => 0,
                    Err(i) => i - 1,
                };
                if let Some(entry) = entries.get(index) {
                    if entry.pc != 0 {
                        pc = entry.pc;
                    }
                }
            }
            (*out).guest_pc = pc;
            (*out).block_start = start;
            (*out).kind = kind as u32;
            (*out).host_insn_len = 0;
            return 0;
        }
    }
    -1
}

#[repr(C)]
struct GuestIoVec {
    base: *mut u8,
    len: usize,
}

/// process_vm_readv(pid, local_iov, 1, remote_iov, 1, 0). The six-argument
/// syscall must be issued with the exact register layout; a three-argument
/// call made the kernel read garbage iovecs and always return EINVAL.
unsafe fn raw_process_vm_readv(addr: usize, dst: *mut u8, len: usize) -> isize {
    let local = GuestIoVec { base: dst, len };
    let remote = GuestIoVec { base: addr as *mut u8, len };
    let ret: isize;
    core::arch::asm!(
        "syscall",
        inlateout("rax") SYS_PROCESS_VM_READV as isize => ret,
        in("rdi") host_pid() as usize,
        in("rsi") &local as *const GuestIoVec as usize,
        in("rdx") 1usize,
        in("r10") &remote as *const GuestIoVec as usize,
        in("r8") 1usize,
        in("r9") 0usize,
        lateout("rcx") _,
        lateout("r11") _,
    );
    ret
}

unsafe extern "C" fn read_guest(addr: u64, dst: *mut u8, len: usize) -> i32 {
    if dst.is_null() || len > 1 << 20 {
        return -22;
    }
    let mut ret = raw_process_vm_readv(addr as usize, dst, len);
    if ret != len as isize {
        let mut fd = MEM_FD.load(Ordering::Relaxed);
        if fd < 0 {
            let path = b"/proc/self/mem\0";
            fd = unsafe { libc_syscall3(2, path.as_ptr() as usize, 0, 0) } as i32;
            MEM_FD.store(fd, Ordering::Relaxed);
        }
        if fd >= 0 {
            ret = unsafe { libc_syscall4(17, fd as usize, dst as usize, len, addr as usize) };
        }
    }
    if ret == len as isize { 0 } else { -14 }
}

unsafe extern "C" fn write_guest(addr: u64, src: *const u8, len: usize) -> i32 {
    if src.is_null() || len > 1 << 20 {
        return -22;
    }
    let (lo, hi) = *GUEST_EXEC_RANGE.lock().unwrap_or_else(|e| e.into_inner());
    if lo != 0 && addr >= lo && addr < hi {
        eprintln!(
            "phoenix: refused guest write into executable text at {addr:#x} (len {len:#x})"
        );
        return -22;
    }
    std::ptr::copy_nonoverlapping(src, addr as *mut u8, len);
    0
}

/// AArch64 guest PCs are canonical user addresses. The last page and the
/// non-canonical half of the 64-bit range can never hold translated code;
/// a PC there means the register frame was corrupted (for example by a
/// clone child exiting while its parent still holds a stale frame).
fn guest_pc_in_range(pc: u64) -> bool {
    let pc = untag_pc(pc);
    const USER_MAX: u64 = 0x0000_7fff_ffff_ffff;
    // The top 64 KiB of the low 32-bit range is the `-1`/LR sentinel area;
    // no guest text is mapped there.
    if pc >= 0xffff_0000 && pc <= 0xffff_ffff {
        return false;
    }
    pc >= 0x1000 && pc <= USER_MAX - 0x1000
}

/// Re-enter the JIT with the register frame of the calling host thread.
///
/// The context comes from the callback argument (or this thread's TLS for a
/// signal trampoline), never from a process-global pointer: with CLONE_VM a
/// child would otherwise overwrite its parent's frame during `wait4`/`waitid`
/// and the parent would resume with the child's PC (e.g. `0x7fffffffffff`).
unsafe extern "C" fn resume_guest(ctx_ptr: *mut CpuState) -> ! {
    let ctx_ptr = if ctx_ptr.is_null() {
        sys::state::current_context()
    } else {
        ctx_ptr
    };
    if ctx_ptr.is_null() {
        let msg = b"phoenix: signal resume: no guest context\n";
        signal_log(msg.as_ptr(), msg.len());
        terminate_guest_thread();
    }
    set_current_context(ctx_ptr);
    // A signal handler returns via X30 (the synthetic restorer). Clear stale
    // software-RAS entries once, before entering its block.
    {
        let jit = &mut *current_jit();
        jit.clear_ras();
    }
    loop {
        let jit = &mut *current_jit();
        let ctx = &mut *ctx_ptr;
        if !guest_pc_in_range(ctx.pc) {
            let msg = format!("phoenix: signal resume: guest pc {:#x} outside guest range; terminating thread\n", ctx.pc);
            signal_log(msg.as_ptr(), msg.len());
            terminate_guest_thread();
        }
        if ctx.pending_signal != 0 {
            let signo = ctx.pending_signal as i32;
            if sys::signal::deliver_pending_signal(ctx, signo) {
                ctx.pending_signal = 0;
            }
        }
        drain_pending_invalidations(jit);
        if jit.lookup(ctx.pc).is_none() && !jit.has_translator(ctx.pc) {
            // A guest signal handler or a clone child may start at a PC that
            // was never reached by normal dispatch; compile it here.
            if let Err(e) = compile_at(jit, unsafe { &*IMAGE_PTR.load(Ordering::Acquire) }, ctx.pc) {
                let msg = format!("phoenix: signal resume: compile at {:#x}: {e}\n", ctx.pc);
                signal_log(msg.as_ptr(), msg.len());
                terminate_guest_thread();
            }
        }
        sys::state::push_pc(ctx.pc);
        match jit.enter(ctx) {
            ExitReason::Stop | ExitReason::Hlt(_) | ExitReason::Brk(_) => break,
            // The JIT publishes the post-SVC PC in CpuState.pc.
            ExitReason::Svc { .. } => {}
            ExitReason::BlockEnd(pc) => ctx.pc = pc,
            ExitReason::Miss(pc) => {
                let pc = untag_pc(pc);
                // The JIT can publish a garbage miss target after a clone
                // child exits (0x7fffffffffff in the fastfetch repro). The
                // loop-top guard only sees ctx.pc, so validate the raw miss
                // PC before compiling it.
                if !guest_pc_in_range(pc) {
                    let tid = sys::raw::syscall0(sys::raw::SYS_GETTID);
                    let ctxp = ctx_ptr as u64;
                    let spawn = match spawn_record(ctxp) {
                        Some((pc, flags, tls)) => format!(" spawn_pc={pc:#x} spawn_flags={flags:#x} spawn_tls={tls:#x} tpidr={:#x}", ctx.tpidr_el0),
                        None => String::from(" spawn=unknown"),
                    };
                    let mut msg = format!(
                        "phoenix: signal resume: bad miss pc {pc:#x}; terminating thread tid={tid} ctx={ctxp:#x} last_syscall={} last_ret={} block_pc={:#x} lr={:#x} sp={:#x}\n",
                        sys::state::last_syscall(),
                        sys::state::last_syscall_result(),
                        ctx.pc,
                        ctx.x[30],
                        ctx.sp
                    );
                    for (i, value) in ctx.x.iter().enumerate() {
                        msg.push_str(&format!(" x{i}={value:#x}"));
                    }
                    msg.push_str(&spawn);
                    msg.push('\n');
                    // One line per event: serialize against fault dumps from
                    // other threads when the lock is free.
                    let serialized = sys::state::log_try_lock();
                    signal_log(msg.as_ptr(), msg.len());
                    if serialized {
                        sys::state::log_unlock();
                    }
                    terminate_guest_thread();
                }
                // A miss can follow a mapping-change flush or a newly created
                // guest thread. Compile and retry instead of killing the task.
                if let Err(e) = compile_at(jit, unsafe { &*IMAGE_PTR.load(Ordering::Acquire) }, pc) {
                    let msg = format!("phoenix: signal resume: compile at {pc:#x}: {e}\n");
                    signal_log(msg.as_ptr(), msg.len());
                    terminate_guest_thread();
                }
                ctx.pc = pc;
            }
            ExitReason::Unsupported(op) => {
                let msg = format!(
                    "phoenix: signal resume: unsupported guest opcode {op:#010x} at {:#x}\n",
                    ctx.pc
                );
                log_unsupported(ctx.pc, op);
                signal_log(msg.as_ptr(), msg.len());
                terminate_guest_thread();
            }
        }
    }
    exit_guest_thread(0)
}

/// Leave a guest thread without taking down unrelated guests. The initial
/// thread must use `exit_group`: returning into the dispatcher after a host
/// fault would re-execute the faulting instruction forever.
fn exit_guest_thread(code: i32) -> ! {
    // Emulate the kernel's CLONE_CHILD_CLEARTID before this host thread goes
    // away; pthread_join waits for the guest word to become zero.
    sys::state::clear_thread_ctid();
    let pid = unsafe { libc_syscall3(39, 0, 0, 0) }; // SYS_getpid
    let tid = unsafe { libc_syscall3(186, 0, 0, 0) }; // SYS_gettid
    if tid == pid {
        unsafe { sys::raw::exit_group(code) }
    } else {
        unsafe { sys::raw::exit(code) }
    }
}

fn terminate_guest_thread() -> ! {
    exit_guest_thread(1)
}

/// Create a real host thread for a guest clone child. The thread gets its
/// own pthread TCB (host FS base), so glibc malloc is safe, while the guest
/// register frame still comes from our preallocated pool.
/// Restore the parent's host-visible state after a vfork child has exited or
/// exec'd. The child shares our address space while it runs, so its
/// `set_current_context`/`jit.use_context` calls hit the same host TLS and the
/// same shared `Jit` object.
unsafe extern "C" fn clone_parent_hook() {
    let ctx = sys::state::current_context();
    if !ctx.is_null() {
        set_current_context(ctx);
    }
    sys::state::clear_restart_args();
    sys::signal::reset_signal_depth();
    let jit = &mut *current_jit();
    jit.use_default_context();
}

unsafe extern "C" fn clone_thread(
    parent: *mut CpuState,
    child_sp: u64,
    flags: u64,
    parent_tid: u64,
    child_tid: u64,
    tls: u64,
) -> i64 {
    // The child's CpuState must stay private for the whole life of the
    // thread. A fixed pool cannot provide that: a JVM starts far more
    // threads than any small pool holds, and reusing a live thread's frame
    // overwrites its registers while it runs (pc=0, x0=<tid> at the first
    // indirect branch). Allocate here, on the parent thread, where malloc is
    // safe. Frames are intentionally never freed; they are small and the
    // number of guest threads is bounded.
    let child_ptr = Box::into_raw(Box::new(unsafe { (*parent).clone() }));
    let child_addr = child_ptr as u64;
    let jit_ctx_ptr = Box::into_raw(Box::new(JitContext::new(std::ptr::null_mut())));
    let jit_ctx_addr = jit_ctx_ptr as u64;
    // Read the parent frame while still on the parent thread: the child must
    // never race with the running parent over its CpuState.
    let parent_pc = unsafe { (*parent).pc };
    if std::env::var_os("PHOENIX_DEBUG_BAD_PC").is_some() {
        let rsp: u64;
        core::arch::asm!("mov {}, rsp", out(reg) rsp);
        eprintln!("[clonetrace] thread spawn child_sp={child_sp:#x} parent_sp={:#x} host_rsp={rsp:#x}", unsafe { (*parent).sp });
    }
    unsafe {
        // The parent's frame can be stale when the clone runs inside a
        // chained JIT block. The syscall shim published the resumed PC at
        // the SVC; the child must start there, never at 0.
        let resume_pc = sys::state::syscall_pc();
        if std::env::var_os("PHOENIX_DEBUG_BAD_PC").is_some() {
            eprintln!(
                "[spawn] flags={flags:#x} tls={:#x} sp={child_sp:#x} parent_pc={:#x} syscall_pc={resume_pc:#x} x0={:#x} x8={:#x} w_before={:#x} w_at={:#x}",
                sys::state::clone_child_tls(),
                unsafe { (*parent).pc },
                unsafe { (*parent).x[0] },
                unsafe { (*parent).x[8] },
                unsafe { core::ptr::read_unaligned((resume_pc.wrapping_sub(4)) as *const u32) },
                unsafe { core::ptr::read_unaligned(resume_pc as *const u32) },
            );
        }
        if resume_pc != 0 {
            (*child_ptr).pc = resume_pc;
        } else if (*child_ptr).pc == 0 {
            (*child_ptr).pc = parent_pc;
        }
        (*child_ptr).x[0] = 0; // clone returns 0 in the child
        if child_sp != 0 {
            (*child_ptr).sp = child_sp;
        }
        record_spawn(child_addr, (*child_ptr).pc, flags, (*child_ptr).tpidr_el0);
        (*child_ptr).tpidr_el0 = tls;
        let jit = &mut *current_jit();
        *jit_ctx_ptr = (*jit.current_context_ptr()).clone();
        (*jit_ctx_ptr).sras_sp = 0;
        // The parent may be inside a translated chain (clone is a syscall);
        // its `live_guest` points at a Rust stack frame the child must not
        // inherit and later treat as its own.
        (*jit_ctx_ptr).live_guest = 0;
        (*jit_ctx_ptr).icache_pc = [u64::MAX; 2];
        (*jit_ctx_ptr).icache_addr = [0; 2];
    }
    // Clone the JIT in the parent: code buffers are shared as Arc, but the
    // child gets its own registry/chain table/RAS and its own invalidate path.
    let parent_altstack = sys::state::altstack();
    let child_jit = {
        let parent_jit = &mut *current_jit();
        let mut clone = parent_jit.clone_for_child();
        clone.use_context(jit_ctx_ptr);
        clone.rebind_context(jit_ctx_ptr);
        Box::into_raw(Box::new(clone)) as u64
    };
    // glibc keys its thread bookkeeping (including the stack cache) on the
    // child TID returned by clone. Returning a fake slot index made
    // pthread_create record an impossible TID and later aborted in
    // allocatestack.c (`freesize < size`). Publish the real host TID from the
    // child and hand it back as the clone result.
    // The kernel publishes CLONE_PARENT_SETTID before the child can exit and
    // clear CLONE_CHILD_CLEARTID. The host thread is started by us, so use a
    // small gate: the child reports its TID, then waits until the parent has
    // stored it before it runs any guest code.
    let sync = Arc::new((AtomicU64::new(0), AtomicU64::new(0)));
    let child_sync = Arc::clone(&sync);
    std::thread::spawn(move || unsafe {
        let child_ptr = child_addr as *mut CpuState;
        let jit_ctx_ptr = jit_ctx_addr as *mut JitContext;
        // The parent's JIT block writes its syscall result into the parent
        // frame after clone returns; the child's private frame was fully
        // published before the host thread started, so it must not read any
        // parent thread-local state here.
        let tid = sys::raw::syscall0(sys::raw::SYS_GETTID) as u64;
        child_sync.0.store(tid, Ordering::Release);
        let _ = set_gs_base(&*child_ptr);
        set_current_context(child_ptr);
        sys::state::set_altstack(parent_altstack.0, parent_altstack.1);
        set_current_jit(child_jit as *mut Jit);
        if flags & sys::state::CLONE_CHILD_SETTID != 0 && child_tid != 0 {
            core::ptr::write_volatile(child_tid as *mut u32, tid as u32);
        }
        sys::state::set_thread_ctid(if flags & sys::state::CLONE_CHILD_CLEARTID != 0 {
            child_tid
        } else {
            0
        });
        while child_sync.1.load(Ordering::Acquire) == 0 {
            std::hint::spin_loop();
        }
        drop(child_sync);
        resume_guest(child_ptr);
    });
    let mut tid = 0u64;
    while tid == 0 {
        tid = unsafe { sync.0.load(Ordering::Acquire) };
        std::hint::spin_loop();
    }
    if flags & sys::state::CLONE_PARENT_SETTID != 0 && parent_tid != 0 {
        core::ptr::write_volatile(parent_tid as *mut u32, tid as u32);
    }
    sync.1.store(1, Ordering::Release);
    tid as i64
}

/// Child half of a guest `clone`: give the new host thread its own register
/// frame, GS base and current context before it re-enters JIT code.
unsafe extern "C" fn clone_child_hook() -> i32 {
    let parent_ptr = sys::state::current_context();
    let parent = unsafe { &*parent_ptr };
    if std::env::var_os("PHOENIX_DEBUG_BAD_PC").is_some() {
        let rsp: u64;
        core::arch::asm!("mov {}, rsp", out(reg) rsp);
        eprintln!("[clonetrace] clone child hook host_rsp={rsp:#x} parent_sp={:#x} child_stack_hint={:#x}",
            unsafe { (*parent).sp }, sys::state::clone_child_stack());
    }
    let frames = CHILD_FRAMES.get().expect("child frames allocated before clone");
    let slot = CHILD_NEXT.fetch_add(1, Ordering::Relaxed) % frames.len();
    let child_ptr = frames[slot] as *mut CpuState;
    let child = unsafe { &mut *child_ptr };
    *child = parent.clone();
    child.x[0] = 0; // clone returns 0 in the child
    let resume_pc = sys::state::syscall_pc();
    if resume_pc != 0 {
        child.pc = resume_pc;
    }
    // Fork/thread children do not inherit the parent's pending signal set.
    // Copying it made a pipeline child deliver the parent's SIGCHLD frame on
    // top of its own exec and land at a bogus PC.
    child.pending_signal = 0;
    let child_stack = sys::state::clone_child_stack();
    sys::state::set_clone_child_stack(0);
    if child_stack != 0 {
        child.sp = child_stack;
    }

    unsafe {
        let _ = set_gs_base(&*child_ptr);
    }
    set_current_context(child_ptr);

    // The new guest thread needs its own VREGS/RAS/indirect cache. The JIT
    // keeps r14 pointing at a JitContext; make it point at this thread's copy.
    let jit_ctx_frames = CHILD_JIT_CTX.get().expect("child JIT contexts allocated");
    let jit_ctx_ptr = jit_ctx_frames[slot] as *mut JitContext;
    let jit = &mut *current_jit();
    let parent_ctx = jit.current_context_ptr();
    unsafe {
        *jit_ctx_ptr = (*parent_ctx).clone();
        // The clone happened inside a block entered with the parent context
        // still in r14. Drop its predictions too before the child re-enters.
        (*parent_ctx).sras_sp = 0;
        (*parent_ctx).icache_pc = [u64::MAX; 2];
        (*parent_ctx).icache_addr = [0; 2];
        // A fresh thread starts with no predicted returns or indirect targets.
        (*jit_ctx_ptr).sras_sp = 0;
        (*jit_ctx_ptr).icache_pc = [u64::MAX; 2];
        (*jit_ctx_ptr).icache_addr = [0; 2];
    }
    jit.use_context(jit_ctx_ptr);
    // A fork child must not share the parent's registry/inline caches any
    // more than a CLONE_VM thread does: the parent keeps compiling into its
    // own maps while the child runs. Give it a cleared copy, like
    // `clone_thread`, so `invalidate_all` never walks inherited entries that
    // the parent is concurrently replacing.
    let child_jit = {
        let parent_jit = &mut *current_jit();
        let mut clone = parent_jit.clone_for_child();
        clone.use_context(jit_ctx_ptr);
        clone.rebind_context(jit_ctx_ptr);
        Box::into_raw(Box::new(clone))
    };
    set_current_jit(child_jit as *mut Jit);

    // clone3 carries the guest TLS pointer; expose it to the child's MRS.
    child.tpidr_el0 = sys::state::clone_child_tls();
    record_spawn(child_ptr as u64, child.pc, 0xdead, child.tpidr_el0);

    // The child inherits the host allocator with any lock the parent held at
    // clone time. Wait until the parent has published clone completion, then
    // it is safe for the dispatcher to allocate again.
    // A vfork child cannot wait for that flag: the kernel keeps the parent
    // suspended inside the clone syscall until this child execs or exits.
    if !sys::state::clone_child_vfork() {
        while sys::state::clone_in_progress() {
            std::hint::spin_loop();
        }
    }

    // Do not return into the parent's JIT block: r14 there still points at
    // the parent's JitContext. Enter the host dispatcher instead, which will
    // call jit.enter with this thread's freshly published context.
    let resume: unsafe extern "C" fn(*mut CpuState) -> ! = resume_guest;
    unsafe { resume(child_ptr) }
}

unsafe extern "C" fn signal_log(msg: *const u8, len: usize) {
    let _ = libc_write_raw(TRACE_FD.load(Ordering::Relaxed), msg, len);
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

/// x86-64 host number. 266 is AArch64's `process_vm_readv`, but on x86-64 it
/// is `symlinkat` — using 266 made every guest-code fetch fail with EFAULT
/// and fall back to a `/proc/self/mem` pread.
const SYS_PROCESS_VM_READV: usize = 310;
static MEM_FD: AtomicI32 = AtomicI32::new(-1);
static HOST_PID: AtomicU32 = AtomicU32::new(0);

fn host_pid() -> u32 {
    let pid = HOST_PID.load(Ordering::Relaxed);
    if pid != 0 {
        return pid;
    }
    let pid = std::process::id();
    HOST_PID.store(pid, Ordering::Relaxed);
    pid
}

/// Guest mmap addresses must be reproducible across runs so the AOT cache
/// can recognise translated blocks. Disable ASLR before any guest mapping is
/// created; failure is harmless (the cache simply misses more often).
fn disable_guest_aslr() {
    const ADDR_NO_RANDOMIZE: usize = 0x004_0000;
    unsafe {
        let _ = libc_syscall3(135, ADDR_NO_RANDOMIZE, 0, 0); // SYS_personality
    }
}

fn drain_pending_invalidations(jit: &mut Jit) {
    if std::env::var_os("PHOENIX_NO_INVALIDATE").is_some() {
        return;
    }
    jit.sync_code_epoch();
}

unsafe fn libc_syscall4(nr: usize, a: usize, b: usize, c: usize, d: usize) -> isize {
    let ret: isize;
    core::arch::asm!(
        "syscall",
        inlateout("rax") nr as isize => ret,
        in("rdi") a, in("rsi") b, in("rdx") c, in("r10") d,
        lateout("rcx") _, lateout("r11") _, options(nostack),
    );
    ret
}

unsafe fn libc_syscall3(nr: usize, a: usize, b: usize, c: usize) -> isize {
    let ret: isize;
    core::arch::asm!(
        "syscall",
        inlateout("rax") nr as isize => ret,
        in("rdi") a,
        in("rsi") b,
        in("rdx") c,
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
        sys::state::set_syscall_pc(state.pc);
        let result = dispatch(ctx, nr);
        trace!("syscall #{nr} -> {result}");
        // AArch64 mmap/mremap/mprotect/munmap can change or publish guest
        // executable bytes. Only the affected ranges are dropped: an
        // anonymous mmap at a fresh address cannot overlap compiled code,
        // and mprotecting data executable is the JIT publishing new code.
        if result >= 0 {
            let a0 = args[0];
            let a1 = args[1];
            let mut range = None;
            match nr {
                215 => range = Some((a0, a0.saturating_add(a1))), // munmap
                216 => range = Some((a0, a0.saturating_add(a1))), // mremap
                222 => {
                    // mmap: only MAP_FIXED (0x10) can replace live code.
                    if args[3] & 0x10 != 0 {
                        range = Some((a0, a0.saturating_add(a1)));
                    }
                }
                226 => {
                    // mprotect: only permission changes to executable.
                    if args[2] & 0x4 != 0 {
                        range = Some((a0, a0.saturating_add(a1)));
                    }
                }
                _ => {}
            }
            if let Some((lo, hi)) = range {
                if hi > lo {
                    // Process-wide: another guest thread may have translated
                    // this range before it was remapped or made executable.
                    jit::note_code_flush(lo, hi);
                }
            }
        }
        result
    }
}

// ---------------------------------------------------------------------------
// JIT dispatch loop
// ---------------------------------------------------------------------------

fn guest_bytes(image: &LoadedImage, pc: GuestVaddr, max: usize) -> Vec<u8> {
    let _ = image;
    // Guest libraries are mapped by the guest's own mmap syscalls, not by
    // LoadedImage, so image.host_ptr() cannot see their executable segments.
    // Read through the guest-memory interface instead: with the flat guest
    // address space process_vm_readv resolves any live guest mapping and
    // reports EFAULT for an unmapped PC instead of faulting the host.
    let mut buf = vec![0u8; max];
    if unsafe { read_guest(pc, buf.as_mut_ptr(), max) } != 0 {
        buf.clear();
    }
    buf
}

fn untag_pc(pc: GuestVaddr) -> GuestVaddr {
    if pc >> 56 != 0 {
        pc & 0x00ff_ffff_ffff_ffff
    } else if pc <= 0xffff_ffff && pc >> 24 >= 0x80 && pc != 0xffff_ffff {
        // JSC compressed code pointers carry only the low 32 bits of a guest
        // address; the upper bits come from the JIT arena base (0x7ffff000...
        // with ASLR disabled). 0xf51b0354 -> 0x7ffff51b0354.
        // 0xffffffff is `-1`, not a code pointer: AArch64 code uses it as a
        // "no return address" sentinel in LR. Expanding it produced the bogus
        // 0x7fffffffffff PC in fastfetch's vfork/execve path.
        pc | 0x0000_7fff_f000_0000
    } else {
        pc
    }
}

fn compile_at(jit: &mut Jit, image: &LoadedImage, pc: GuestVaddr) -> Result<(), String> {
    compile_at_inner(jit, image, pc)
}

fn compile_at_inner(jit: &mut Jit, image: &LoadedImage, pc: GuestVaddr) -> Result<(), String> {
    let _guard = COMPILE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let pc = untag_pc(pc);
    // The signal-resume path compiles on any miss, including a miss whose
    // block is already cached. Recompiling it on every delivered signal
    // replaced thousands of translated blocks per second (Qt hover events
    // drive signals), so the map never grew and the code stayed cold.
    if jit.lookup(pc).is_some() || (jit.has_translator(pc) && !jit.is_native_only(pc)) {
        return Ok(());
    }
    let bytes = guest_bytes(image, pc, 256);
    if bytes.len() < 4 {
        return Err(format!("cannot fetch guest code at {pc:#x}"));
    }
    // Stambha's translator is the primary backend: it is faster and has a
    // wider instruction coverage than the built-in decoder/emitter. The old
    // native path stays reachable with PHOENIX_NATIVE_JIT=1 for A/B testing,
    // and is still the fallback for blocks the translator refuses.
    let native_jit = std::env::var_os("PHOENIX_NATIVE_JIT").is_some();
    if !jit.is_native_only(pc) && !native_jit {
        match jit.compile_translator(&bytes, pc) {
            Ok(()) => {
                if let Some((entry, len)) = jit.translator_block_info(pc) {
                    let map = jit.translator_block_map(pc).unwrap_or_default();
                    let map = map.into_iter().map(|(pc, off)| (off, pc)).collect();
                    record_block(entry as u64, len, pc, map, 1);
                }
                trace!("translator fallback {pc:#x}: {len} host bytes", len = jit.translator_block_info(pc).map(|x| x.1).unwrap_or(0));
                return Ok(());
            }
            Err(e) => {
                // In A/B mode an unsupported encoding must not stop the run:
                // fall through to our original emitter for that one block.
                trace!("translator refused {pc:#x}: {e:?}");
                if let Some(path) = std::env::var_os("PHOENIX_UNSUPPORTED_LOG") {
                    use std::io::Write;
                    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
                        for (i, chunk) in bytes.chunks_exact(4).enumerate() {
                            let word = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                            let _ = writeln!(f, "{:016x} {word:08x}", pc + (i * 4) as u64);
                        }
                    }
                }
                if let Some(path) = std::env::var_os("PHOENIX_TRANSLATOR_LOG") {
                    use std::io::Write;
                    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
                        let _ = writeln!(f, "{pc:016x} # {e}");
                    }
                }
            }
        }
    }
    let block = decode_block(&bytes, pc, 64);
    trace!("decode {pc:#x}: {} instruction(s)", block.ops.len());
    for (index, op) in block.ops.iter().enumerate() {
        trace!("  {index:02} {pc:#x} {op:?}");
    }
    let compiled = jit.compile(&block).map_err(|e| format!("emit failed: {e:?}"))?;
    let key = compiled.key.iter().map(|b| format!("{b:02x}")).collect::<String>();
    trace!("emit   {pc:#x}: {} host bytes at {:#x}, key {key}", compiled.code.len(), compiled.entry_addr());
    let map = compiled.pc_map.iter().map(|(off, pc)| (*off, *pc)).collect();
    record_block(compiled.entry_addr() as u64, compiled.code.len(), pc, map, 2);
    Ok(())
}

// Guest ld.so uses a tiny bump allocator before libc is loaded. Serve it
// directly so link_map/TLS allocations cannot fail.
static mut GUEST_EARLY_HEAP: Option<Box<[u8]>> = None;
static mut GUEST_EARLY_OFF: usize = 0;

fn guest_early_alloc(bytes: usize) -> u64 {
    unsafe {
        if GUEST_EARLY_HEAP.is_none() {
            GUEST_EARLY_HEAP = Some(vec![0u8; 32 * 1024 * 1024].into_boxed_slice());
        }
        let heap = GUEST_EARLY_HEAP.as_ref().unwrap();
        let base = heap.as_ptr() as u64;
        let off = GUEST_EARLY_OFF;
        let need = bytes.max(1);
        let next = match off.checked_add(need).and_then(|n| n.checked_add(15)) {
            Some(n) => n & !15usize,
            None => return 0,
        };
        if next > heap.len() {
            eprintln!("phoenix: early allocator exhausted ({need} bytes at {off:#x})");
            return 0;
        }
        GUEST_EARLY_OFF = next;
        base + off as u64
    }
}

/// Keep AArch64 CNTVCT_EL0 monotonic. AArch64's counter runs at 19.2 MHz,
/// the same frequency qemu uses; guests sample it in libuv timer loops.
const CNTFRQ_EL0: u64 = 19_200_000;

#[inline]
fn rdtsc() -> u64 {
    let lo: u32;
    let hi: u32;
    unsafe {
        core::arch::asm!("rdtsc", out("eax") lo, out("edx") hi, options(nostack));
    }
    ((hi as u64) << 32) | lo as u64
}

fn monotonic_ticks() -> Option<u64> {
    let mut ts = [0u64; 2];
    let rc: i64;
    unsafe {
        core::arch::asm!("syscall", inlateout("rax") 228isize => rc,
            in("rdi") 1usize, in("rsi") ts.as_mut_ptr(),
            lateout("rcx") _, lateout("r11") _);
    }
    (rc == 0).then(|| {
        ts[0].wrapping_mul(CNTFRQ_EL0)
            .wrapping_add((ts[1] as u64).wrapping_mul(CNTFRQ_EL0) / 1_000_000_000)
    })
}

static CNT_LAST_TSC: AtomicU64 = AtomicU64::new(0);
static CNT_LAST_TICKS: AtomicU64 = AtomicU64::new(0);
static CNT_TSC_HZ: AtomicU64 = AtomicU64::new(0);
static CNT_CALLS: AtomicU64 = AtomicU64::new(0);

/// One clock_gettime per 4096 block entries; interpolate in between with the
/// invariant TSC. The ratio is calibrated from two real clock reads at start
/// and refreshed periodically, so the guest counter stays close to wall clock
/// without a syscall on every block.
fn update_virtual_counter(state: &mut CpuState) {
    let tsc = rdtsc();
    let last_tsc = CNT_LAST_TSC.load(Ordering::Relaxed);
    let last_ticks = CNT_LAST_TICKS.load(Ordering::Relaxed);
    let hz = CNT_TSC_HZ.load(Ordering::Relaxed);
    let calls = CNT_CALLS.fetch_add(1, Ordering::Relaxed);

    if hz == 0 || calls % 4096 == 0 {
        let Some(ticks) = monotonic_ticks() else { return };
        let mut hz = hz;
        if hz == 0 && last_tsc != 0 {
            let delta = tsc.wrapping_sub(last_tsc).max(1);
            let dticks = ticks.wrapping_sub(last_ticks).max(1);
            hz = delta.wrapping_mul(CNTFRQ_EL0) / dticks;
        }
        if hz == 0 {
            // First sample: busy-loop briefly to measure the TSC ratio.
            let t0 = rdtsc();
            let s0 = monotonic_ticks();
            for _ in 0..2048 { core::hint::spin_loop(); }
            let t1 = rdtsc();
            let s1 = monotonic_ticks();
            if let (Some(s0), Some(s1)) = (s0, s1) {
                hz = t1.wrapping_sub(t0).wrapping_mul(CNTFRQ_EL0) / s1.wrapping_sub(s0).max(1);
            }
        }
        let hz = hz.max(1);
        CNT_TSC_HZ.store(hz, Ordering::Relaxed);
        CNT_LAST_TSC.store(tsc, Ordering::Relaxed);
        CNT_LAST_TICKS.store(ticks, Ordering::Relaxed);
        state.cntvct_el0 = state.cntvct_el0.max(ticks);
    } else if last_tsc != 0 {
        let delta = tsc.wrapping_sub(last_tsc);
        let ticks = last_ticks.wrapping_add(delta.wrapping_mul(CNTFRQ_EL0) / hz);
        state.cntvct_el0 = state.cntvct_el0.max(ticks);
    }
}

/// Snapshot/restore the guest NEON register file through the active JIT
/// context. Guest signal handlers are ordinary code and clobber caller-saved
/// vector registers; a real kernel saves and restores all 32 of them.
unsafe extern "C" fn save_vregs(dst: *mut u8) {
    let jit_ptr = current_jit();
    if jit_ptr.is_null() || dst.is_null() {
        if !dst.is_null() {
            core::ptr::write_bytes(dst, 0, 512);
        }
        return;
    }
    let jit = &mut *jit_ptr;
    let ctx = jit.current_context_ptr();
    if !ctx.is_null() {
        core::ptr::copy_nonoverlapping((*ctx).vregs.as_ptr(), dst, 512);
    }
}

/// Bring `CpuState` up to date with the translator frame of the block that
/// faulted. `NativeBlock::enter` copies the guest state onto the Rust stack
/// and writes it back only on exit, so the signal handler must recover it
/// before synthesizing the guest signal frame.
unsafe extern "C" fn sync_guest(ctx: *mut CpuState, uc: *mut sys::KernelUContext) {
    if ctx.is_null() {
        return;
    }
    let jit_ptr = current_jit();
    if jit_ptr.is_null() {
        return;
    }
    let jctx = (*jit_ptr).current_context_ptr();
    if jctx.is_null() {
        return;
    }
    let live = (*jctx).live_guest;
    if live != 0 {
        jit::translator::sync_live(&mut *ctx, live, &mut (*jctx).vregs);
        return;
    }
    // Native emitter blocks keep X0-X6, SP and NZCV in host registers. The
    // signal handler runs on the same host thread, so the interrupted
    // ucontext holds the values at the faulting instruction. CpuState only
    // had the values from block entry.
    if uc.is_null() {
        return;
    }
    let gregs = &(*uc).uc_mcontext.gregs;
    let flags = gregs[sys::layout::REG_EFL];
    let c = &mut *ctx;
    c.x[0] = gregs[sys::layout::REG_RBX]; // hot_reg(0)
    c.x[1] = gregs[4];                    // r12
    c.x[2] = gregs[5];                    // r13
    c.x[3] = gregs[sys::layout::REG_R8];
    c.x[4] = gregs[1];                    // r9
    c.x[5] = gregs[2];                    // r10
    c.x[6] = gregs[3];                    // r11
    c.sp = gregs[sys::layout::REG_RBP];
    // Host SF/ZF/CF/OF mirror guest N/Z/C/V. Carry polarity is normally the
    // architectural one; a CMP pending at a faulting load is not observable
    // because the guest re-enters through its exception path.
    c.nzcv = ((((flags >> 7) & 1) << 3)
        | (((flags >> 6) & 1) << 2)
        | ((flags & 1) << 1)
        | ((flags >> 11) & 1)) as u32;
}

unsafe extern "C" fn load_vregs(src: *const u8) {
    let jit_ptr = current_jit();
    if jit_ptr.is_null() || src.is_null() {
        return;
    }
    let jit = &mut *jit_ptr;
    let ctx = jit.current_context_ptr();
    if !ctx.is_null() {
        core::ptr::copy_nonoverlapping(src, (*ctx).vregs.as_mut_ptr(), 512);
    }
}

fn run_image(state_box: Box<CpuState>, image: &LoadedImage) -> i32 {
    set_guest_arch(GuestArch::AArch64);
    // Static AArch64 binaries keep their heap immediately above their last
    // PT_LOAD and can truncate/compress pointers assuming a low address.
    let brk_base = if image.loader_entry.is_none() && image.entry < 0x8000_0000 {
        // Static ET_EXEC: heap must follow its low PT_LOAD segments.
        let image_end = image.segments.iter()
            .map(|s| s.guest_base + s.len as u64)
            .max()
            .unwrap_or(0x0040_0000);
        (image_end + 0x1000) & !0xfff
    } else {
        // Dynamic PIEs live high; keep the existing separate arena.
        0
    };
    set_guest_brk_base(brk_base);
    let state_ptr = Box::into_raw(state_box);
    unsafe {
        if let Err(e) = set_gs_base(&*state_ptr) {
            eprintln!("phoenix: arch_prctl(ARCH_SET_GS) failed: {e:?}");
            return 1;
        }
    }
    set_current_context(state_ptr);
    // One slot per live guest thread, with headroom: a JVM's GC workers can
    // run into the hundreds, and reusing a slot while its thread is alive
    // overwrites that thread's CpuState. Allocate up front, where the
    // allocator is safe; the raw-clone child hook cannot allocate.
    CHILD_FRAMES.get_or_init(|| {
        (0..16)
            .map(|_| Box::into_raw(Box::new(CpuState::new(0, 0, 0))) as u64)
            .collect()
    });
    CHILD_JIT_CTX.get_or_init(|| {
        (0..16)
            .map(|_| Box::into_raw(Box::new(JitContext::new(std::ptr::null_mut()))) as u64)
            .collect()
    });
    sys::state::set_clone_child_hook(clone_child_hook);
    sys::state::set_clone_thread_fn(clone_thread);
    sys::state::set_clone_parent_hook(clone_parent_hook);

    let callbacks = HostCallbacks {
        lookup_pc,
        read_guest,
        write_guest,
        resume_guest,
        log: Some(signal_log),
        save_vregs,
        load_vregs,
        sync_guest,
    };
    if let Err(e) = install_handlers(callbacks) {
        eprintln!("phoenix: cannot install signal handlers: {e:?}");
        return 1;
    }

    // Own the JIT through a raw pointer: signal callbacks also hold this
    // address, so keeping a second Rust reference in scope would be aliasing
    // undefined behaviour. Publish the pointers only after initialization.
    IMAGE_PTR.store(image as *const LoadedImage as *mut LoadedImage, Ordering::Release);
    let jit_ptr = Box::into_raw(Box::new(Jit::new()));
    unsafe {
        (*jit_ptr).set_syscall_handler(syscall_shim);
        set_current_jit(jit_ptr);
        PHOENIX_JIT_ADDR = jit_ptr as u64;
    }


    // Run IFUNC resolvers as guest code before the main dispatch loop. Their
    // results are written straight into the GOT; otherwise PLT calls would
    // jump into the resolver itself and leave X0 as the next target.
    if !image.irelative.is_empty() {
        let saved = unsafe { (*state_ptr).clone() };
        // Bionic's IRELATIVE resolvers take (hwcap, arg) and read feature bits
        // from `*arg` (e.g. `ldrb w9, [x1, #18]` in __dl_strlen_resolver).
        // We have no guest soinfo, so hand them a zeroed scratch block below
        // the initial stack; zero bits select the baseline implementations.
        let ifunc_arg = saved.sp.saturating_sub(256);
        unsafe { std::ptr::write_bytes(ifunc_arg as *mut u8, 0, 128) };
        for &(slot, resolver) in &image.irelative {
            let state = unsafe { &mut *state_ptr };
            state.pc = resolver;
            state.x.fill(0);
            state.x[0] = 3; // AT_HWCAP passed to the resolver
            state.x[1] = ifunc_arg; // Bionic resolver argument block
            state.x[30] = 0; // trap when the resolver returns
            let mut steps = 0usize;
            loop {
                let jit = unsafe { &mut *current_jit() };
                if jit.lookup(state.pc).is_none() {
                    if let Err(e) = compile_at(jit, image, state.pc) {
                        eprintln!("phoenix: IFUNC compile at {:#x}: {e}", state.pc);
                        break;
                    }
                }
                update_virtual_counter(state);
                let reason = jit.enter(state);
                steps += 1;
                match reason {
                    ExitReason::BlockEnd(pc) => state.pc = pc,
                    ExitReason::Svc { .. } => {} // JIT set the post-SVC PC
                    ExitReason::Miss(0) => break, // returned through the zero LR
                    ExitReason::Miss(pc) => state.pc = untag_pc(pc),
                    other => {
                        eprintln!("phoenix: IFUNC resolver {resolver:#x}: unexpected exit {other:?}");
                        break;
                    }
                }
                if steps > 10_000 {
                    eprintln!("phoenix: IFUNC resolver {resolver:#x} exceeded step limit");
                    break;
                }
            }
            let resolved = state.x[0];
            eprintln!("phoenix: IFUNC {resolver:#x} -> {resolved:#x} (GOT {slot:#x})");
            unsafe { std::ptr::write_unaligned(slot as *mut u64, resolved) };
        }
        unsafe { *state_ptr = saved };
    }

    let mut code = 0;
    let mut pending_chain: Option<GuestVaddr> = None;
    loop {
        let at = unsafe { (*state_ptr).pc };
        if at == 0 {
            break;
        }
        if at == image.loader_bias + 0xa540 || at == image.loader_bias + 0xa684 {
            let jit = unsafe { &mut *current_jit() };
            let state = unsafe { &mut *state_ptr };
            let bytes = if at == image.loader_bias + 0xa540 {
                state.x[0] as usize
            } else {
                (state.x[0] as usize).saturating_mul(state.x[1] as usize)
            };
            state.x[0] = guest_early_alloc(bytes);
            // The host thunk returns by writing X30 into PC without executing
            // a guest `ret`, so the RAS entry pushed by the caller's `bl`/`blr`
            // would otherwise survive and the next real `ret` would pop it
            // instead of its own return address.
            // The thunk returns straight to X30 without executing a guest
            // RET. Pop the call's RAS entry only when it actually matches;
            // otherwise a stale entry would corrupt the next real RET.
            if jit.peek_return_address() == Some(state.x[30]) {
                let _ = jit.pop_return_address();
            } else {
                jit.clear_return_addresses();
            }
            state.pc = state.x[30];
            continue;
        }
        let jit = unsafe { &mut *current_jit() };
        if jit.lookup(at).is_none() && !jit.has_translator(at) {
            if let Err(e) = compile_at(jit, image, at) {
                eprintln!("phoenix: {e}");
                break;
            }
        }
        if let Some(from) = pending_chain.take() {
            if std::env::var_os("PHOENIX_NO_CHAIN").is_none() {
                let _ = jit.chain_blocks(from, at);
            }
        }
        let state = unsafe { &mut *state_ptr };


        update_virtual_counter(state);
        if std::env::var_os("PHOENIX_TRACE_REGS").is_some() {
            eprint!("[regs] PC={:016x}", at);
            for (i, v) in state.x.iter().enumerate() {
                if i % 2 == 0 { eprint!(" X{:02}={:016x}", i, v); }
                else { eprint!("\n[regs] X{:02}={:016x}", i, v); }
            }
            eprintln!("\n[regs] SP={:016x} NZCV={:x}", state.sp, state.nzcv);
        }
        if let Ok(spec) = std::env::var("PHOENIX_WATCH_ADDR") {
            static FIRST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(u64::MAX);
            let addr = u64::from_str_radix(spec.trim_start_matches("0x"), 16).unwrap_or(0);
            if addr != 0 {
                let mut bytes = [0u8; 8];
                if unsafe { read_guest(addr, bytes.as_mut_ptr(), 8) } == 0 {
                    let val = u64::from_le_bytes(bytes);
                    let first = FIRST.load(Ordering::Relaxed);
                    if first == u64::MAX {
                        FIRST.store(val, Ordering::Relaxed);
                    } else if val != first {
                        eprintln!("[watch] {addr:#x}: {first:#x} -> {val:#x} before block {at:#x}");
                        FIRST.store(val, Ordering::Relaxed);
                    }
                }
            }
        }
        trace_block!("block {at:#x}: enter");
        sys::state::push_pc(at);
        let reason = jit.enter(state);
        drain_pending_invalidations(jit);
        // Publish the exit PC *before* a deferred signal builds its frame.
        // BlockEnd/Miss carry the next PC in the payload and leave CpuState.pc
        // pointing at the block start; saving that PC in the frame made
        // rt_sigreturn re-execute the whole block with post-block registers,
        // corrupting loop state and return addresses.
        match reason {
            ExitReason::BlockEnd(pc) => state.pc = pc,
            ExitReason::Miss(pc) => state.pc = untag_pc(pc),
            _ => {}
        }
        if state.pending_signal != 0 {
            let signo = state.pending_signal as i32;
            // The handler returns through X30 (the synthetic restorer). Stale
            // software-RAS entries from the interrupted call chain would send
            // its `ret` back to the abort site instead.
            jit.clear_ras();
            if unsafe { sys::signal::deliver_pending_signal(state, signo) } {
                state.pending_signal = 0;
                // The handler PC must survive the exit-reason match below:
                // a BlockEnd/Miss target used to overwrite it and the signal
                // body never ran.
                pending_chain = None;
                continue;
            }
        }
        let next_pc = state.pc;
        trace_block!("block {at:#x}: exit {reason:?} (next pc {next_pc:#x})");
        match reason {
            ExitReason::BlockEnd(pc) => {
                state.pc = pc;
                if jit.lookup(pc).is_some() && std::env::var_os("PHOENIX_NO_CHAIN").is_none() {
                    let r = jit.chain_blocks(at, pc);
                    if std::env::var_os("PHOENIX_DEBUG_CHAIN").is_some() {
                        eprintln!("[chain] {at:#x} -> {pc:#x}: {r:?}");
                    }
                } else {
                    pending_chain = Some(at);
                }
            }
            // The JIT writes the post-SVC instruction address into CpuState.pc;
            // incrementing from the block start here used to re-enter a block
            // in the middle after a syscall.
            ExitReason::Svc { .. } => {}
            ExitReason::Miss(pc) => {
                let pc = untag_pc(pc);
                state.pc = pc;
                if pc != at {
                    pending_chain = Some(at);
                }
            }
            ExitReason::Unsupported(op) => {
                eprintln!("phoenix: unsupported guest opcode {op:#010x} at {:#x}", state.pc);
                log_unsupported(state.pc, op);
                code = 1;
                break;
            }
            ExitReason::Brk(imm) => {
                eprintln!("phoenix: guest BRK #{imm} at {:#x}", state.pc);
                code = 1;
                break;
            }
            ExitReason::Hlt(imm) => {
                if imm == 0xA11C {
                    // No host graphics/audio thunk is installed yet. Skipping
                    // the stub is not a correct emulation: make it loud.
                    eprintln!(
                        "phoenix: skipped graphics/audio thunk stub at {:#x} (no host bridge installed); returning via LR",
                        state.pc
                    );
                    // The stub is a call: control must return to the guest
                    // caller, not fall through to the next instruction. Keep
                    // the RAS in sync exactly like the early-alloc thunk.
                    if jit.peek_return_address() == Some(state.x[30]) {
                        let _ = jit.pop_return_address();
                    } else {
                        jit.clear_return_addresses();
                    }
                    state.pc = state.x[30];
                } else {
                    break;
                }
            }
            ExitReason::Stop => break,
        }
    }
    code
}

// ---------------------------------------------------------------------------
// Entry points
// ---------------------------------------------------------------------------

/// Read just the ELF identification/header fields. Reading a whole 200 MB
/// Electron binary here would be needless I/O on every AppImage run.
fn elf_ident(path: &Path) -> Option<(u16, u16)> {
    let mut file = fs::File::open(path).ok()?;
    let mut header = [0u8; 20];
    file.read_exact(&mut header).ok()?;
    if header[0..4] != [0x7f, b'E', b'L', b'F']
        || header[4] != 2 // ELFCLASS64
        || header[5] != 1 // ELFDATA2LSB
    {
        return None;
    }
    let e_type = u16::from_le_bytes([header[16], header[17]]);
    let e_machine = u16::from_le_bytes([header[18], header[19]]);
    Some((e_type, e_machine))
}

fn is_aarch64_elf(path: &Path) -> bool {
    // ET_EXEC=2, ET_DYN=3 (PIE executables are ET_DYN, same as .so files —
    // those are filtered by name below, not by e_type).
    matches!(elf_ident(path), Some((2 | 3, 183)))
}

fn is_shared_library(path: &Path) -> bool {
    path.file_name()
        .and_then(|n| n.to_str())
        .map_or(false, |n| n.contains(".so"))
}

fn is_executable_file(path: &Path) -> bool {
    if !path.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::metadata(path)
            .map(|m| m.permissions().mode() & 0o111 != 0)
            .unwrap_or(false)
    }
    #[cfg(not(unix))]
    {
        true
    }
}

/// Minimal shell word splitting: enough for the `VAR=/path` assignments and
/// `exec "$VAR" ...` lines used by AppRun scripts.
fn shell_words(line: &str) -> Vec<String> {
    let mut words = Vec::new();
    let mut current = String::new();
    let mut quote = None;
    let mut escaped = false;
    let mut active = false;
    for ch in line.chars() {
        if escaped {
            current.push(ch);
            escaped = false;
            active = true;
            continue;
        }
        match ch {
            '\\' if quote != Some('\'') => escaped = true,
            '\'' | '"' if quote == Some(ch) => quote = None,
            '\'' | '"' if quote.is_none() => {
                quote = Some(ch);
                active = true;
            }
            c if c.is_whitespace() && quote.is_none() => {
                if active {
                    words.push(std::mem::take(&mut current));
                    active = false;
                }
            }
            c => {
                current.push(c);
                active = true;
            }
        }
    }
    if active {
        words.push(current);
    }
    words
}

fn expand_vars(input: &str, root: &Path, vars: &HashMap<String, String>) -> String {
    fn value(name: &str, root: &str, vars: &HashMap<String, String>) -> String {
        match name {
            "APPDIR" | "HERE" => root.to_string(),
            other => vars.get(other).cloned().unwrap_or_default(),
        }
    }

    let root = root.to_string_lossy();
    let mut out = String::new();
    let mut chars = input.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch != '$' {
            out.push(ch);
            continue;
        }
        if chars.peek() == Some(&'{') {
            chars.next();
            let mut name = String::new();
            while let Some(&c) = chars.peek() {
                chars.next();
                if c == '}' {
                    break;
                }
                name.push(c);
            }
            out.push_str(&value(&name, &root, vars));
        } else {
            let mut name = String::new();
            while let Some(&c) = chars.peek() {
                if c.is_ascii_alphanumeric() || c == '_' {
                    name.push(c);
                    chars.next();
                } else {
                    break;
                }
            }
            if name.is_empty() {
                out.push('$');
            } else {
                out.push_str(&value(&name, &root, vars));
            }
        }
    }
    out
}

/// Resolve a (possibly variable-expanded) script token to an AArch64 ELF
/// inside the AppDir. Absolute paths from the expanded AppRun are accepted,
/// but nothing outside the AppDir is considered a guest payload.
fn resolve_script_candidate(root: &Path, token: &str) -> Option<PathBuf> {
    let token = token.trim_matches(|c: char| c == '\'' || c == '"' || c == ',' || c == ';' || c == ')');
    if token.is_empty() || token.contains("$(") || token.contains('`') || is_shared_library(Path::new(token)) {
        return None;
    }
    let candidate = if Path::new(token).is_absolute() {
        PathBuf::from(token)
    } else {
        root.join(token)
    };
    let root = fs::canonicalize(root).ok()?;
    let resolved = fs::canonicalize(&candidate).ok()?;
    if !resolved.starts_with(&root)
        || resolved.file_name().map_or(true, |n| n == "AppRun")
        || is_shared_library(&resolved)
        || !is_aarch64_elf(&resolved)
    {
        return None;
    }
    Some(resolved)
}

fn parse_apprun_target(root: &Path, apprun: &Path) -> Option<PathBuf> {
    let script = fs::read_to_string(apprun).ok()?;
    if script.len() > 4 * 1024 * 1024 {
        return None;
    }
    let lines: Vec<Vec<String>> = script.lines().map(shell_words).collect();

    // First collect simple NAME=value assignments (e.g. BIN="$APPDIR/app").
    let mut vars = HashMap::new();
    for words in &lines {
        for word in words {
            if let Some((name, value)) = word.split_once('=') {
                let valid = !name.is_empty()
                    && !name.as_bytes()[0].is_ascii_digit()
                    && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_');
                if valid {
                    let expanded = expand_vars(value, root, &vars);
                    if expanded.contains('/') {
                        vars.insert(name.to_string(), expanded);
                    }
                }
            }
        }
    }

    // Prefer the explicit exec target, then any other path mentioned in the
    // script (some AppRuns use `LD_PRELOAD=` or a wrapper before exec).
    for words in &lines {
        if let Some(pos) = words.iter().position(|w| w == "exec") {
            for word in &words[pos + 1..] {
                let expanded = expand_vars(word, root, &vars);
                if let Some(p) = resolve_script_candidate(root, &expanded) {
                    return Some(p);
                }
            }
        }
    }
    for words in &lines {
        for word in words {
            let expanded = expand_vars(word, root, &vars);
            if let Some(p) = resolve_script_candidate(root, &expanded) {
                return Some(p);
            }
        }
    }
    None
}

fn largest_elf_in(dir: &Path, require_executable: bool) -> Option<PathBuf> {
    let mut best: Option<(u64, PathBuf)> = None;
    for entry in fs::read_dir(dir).ok()?.flatten() {
        let path = entry.path();
        if !path.is_file()
            || path.file_name().map_or(true, |n| n == "AppRun")
            || is_shared_library(&path)
        {
            continue;
        }
        if require_executable && !is_executable_file(&path) {
            continue;
        }
        if !is_aarch64_elf(&path) {
            continue;
        }
        let len = entry.metadata().map(|m| m.len()).unwrap_or(0);
        if best.as_ref().map_or(true, |(old, _)| len > *old) {
            best = Some((len, path));
        }
    }
    best.map(|(_, path)| path)
}

fn find_guest_elf(root: &Path) -> Option<PathBuf> {
    let apprun = root.join("AppRun");
    if is_aarch64_elf(&apprun) {
        return Some(apprun);
    }
    if let Some(p) = parse_apprun_target(root, &apprun) {
        return Some(p);
    }
    // Electron-style AppImages keep the real PIE in the AppDir root; prefer
    // the largest non-library executable there (`.so` files are skipped).
    if let Some(p) = largest_elf_in(root, true) {
        return Some(p);
    }
    // Legacy layout retained for other AppImages.
    if let Some(p) = largest_elf_in(&root.join("usr/bin"), false) {
        return Some(p);
    }
    largest_elf_in(&root.join("usr/lib"), false)
}


/// Give the guest a Wayland display even when phoenix is started from a
/// context that lacks the session environment (cron, ssh, a bare tty). The
/// socket is discovered at runtime instead of being hard-coded.
fn ensure_graphical_env() {
    let runtime = match std::env::var("XDG_RUNTIME_DIR") {
        Ok(v) if !v.is_empty() => v,
        _ => {
            let uid = unsafe { libc_syscall3(102, 0, 0, 0) };
            let dir = format!("/run/user/{uid}");
            std::env::set_var("XDG_RUNTIME_DIR", &dir);
            dir
        }
    };
    if std::env::var_os("WAYLAND_DISPLAY").is_some() {
        return;
    }
    let Ok(entries) = std::fs::read_dir(&runtime) else { return };
    let mut names: Vec<String> = entries
        .flatten()
        .filter_map(|e| e.file_name().into_string().ok())
        .filter(|n| n.starts_with("wayland-") && !n.ends_with(".lock"))
        .collect();
    names.sort();
    if let Some(name) = names.into_iter().next() {
        std::env::set_var("WAYLAND_DISPLAY", name);
        // Qt 6 prefers xcb when DISPLAY is also present; pin the native
        // Wayland backend so the guest shares the host compositor surface.
        if std::env::var_os("QT_QPA_PLATFORM").is_none() {
            std::env::set_var("QT_QPA_PLATFORM", "wayland");
        }
    }
}

/// Record decode gaps found at runtime: one `pc opcode` pair per event, so a
/// corpus run can be mined and each missing encoding implemented against the
/// ARM ARM and checked with qemu-aarch64.
fn log_unsupported(pc: u64, op: u32) {
    if let Some(path) = std::env::var_os("PHOENIX_UNSUPPORTED_LOG") {
        use std::io::Write;
        if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
            let _ = writeln!(f, "{pc:016x} {op:08x}");
        }
    }
}

fn main() {
    init_trace_fd();
    sys::note_main_tid();
    // Diagnostics: let a same-user debugger attach to a wedged guest thread.
    if std::env::var_os("PHOENIX_ALLOW_PTRACE").is_some() {
        unsafe {
            sys::raw::syscall5(
                sys::raw::SYS_PRCTL,
                0x5961_6d61, // PR_SET_PTRACER
                u64::MAX,    // PR_SET_PTRACER_ANY
                0,
                0,
                0,
            );
        }
    }
    disable_guest_aslr();
    disable_core_dumps();
    // Resolve native Wayland/graphics symbols once at startup via the thunk
    // table; guest programs can be bound to these addresses by the bridge.
    host_thunks();
    let opts = match parse_args() {
        Ok(o) => o,
        Err(e) => {
            eprintln!("phoenix: {e}");
            std::process::exit(2);
        }
    };

    if let Some(module) = &opts.lkm {
        std::process::exit(lkm::run(module.to_str().unwrap_or("")));
    }
    ensure_graphical_env();
    match select_rootfs(&opts) {
        Ok(Some(rootfs)) => std::env::set_var("PHOENIX_ROOTFS", &rootfs),
        Ok(None) => {}
        Err(e) => {
            eprintln!("phoenix: {e}");
            std::process::exit(2);
        }
    }
    // Route Vulkan and OpenGL to the virtual GPU (Venus/zink over the vtest
    // socket) and leave the host's render nodes alone.
    if let Some(root) = std::env::var_os("PHOENIX_ROOTFS") {
        vgpu::install(Path::new(&root));
    }
    if std::env::var_os(sys::exec::INSTALL_ENV).is_some()
        || sys::exec::is_installer_name(
            opts.target.file_name().and_then(|s| s.to_str()).unwrap_or(""))
    {
        std::env::set_var(sys::exec::INSTALL_ENV, "1");
        sys::state::set_install_root(true);
    }

    let target_path = {
        let p = &opts.target;
        // Bare command names are resolved inside the rootfs, like a guest
        // shell would: `phoenix apt install fastfetch` runs guest /usr/bin/apt.
        let mut found = None;
        if !p.to_string_lossy().contains('/') {
            if let Some(root) = std::env::var_os("PHOENIX_ROOTFS") {
                for dir in ["usr/bin", "bin", "usr/sbin", "sbin"] {
                    let candidate = PathBuf::from(&root).join(dir).join(p);
                    if candidate.is_file() {
                        found = Some(candidate);
                        break;
                    }
                }
            }
        }
        if let Some(candidate) = found {
            candidate
        } else {
            let s = p.to_string_lossy();
            match std::env::var_os("PHOENIX_ROOTFS") {
                Some(root) if s.starts_with('/') && !s.starts_with("/proc")
                    && !s.starts_with("/sys") && !s.starts_with("/dev")
                    && !s.starts_with("/run") && !s.starts_with("/tmp")
                    && !s.starts_with("/home") => {
                    let candidate = PathBuf::from(root).join(s.trim_start_matches('/'));
                    if candidate.exists() { candidate } else { p.clone() }
                }
                _ => p.clone(),
            }
        }
    };

    let is_appimage = target_path
        .extension()
        .and_then(|s| s.to_str())
        .map_or(false, |s| s.eq_ignore_ascii_case("AppImage"));
    let app_target = if is_appimage {
        // Real AppImages link glibc IFUNC resolvers that select SVE routines
        // from AT_HWCAP; the translator has no SVE emitter. Hide SVE so the
        // portable NEON paths run instead. The flag survives guest execve.
        std::env::set_var("PHOENIX_NO_SVE", "1");
        let dir = match try_open_appimage(&target_path) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("phoenix: AppImage extract failed: {e}");
                std::process::exit(1);
            }
        };
        for (k, v) in dir.envs() {
            std::env::set_var(k, v);
        }
        match find_guest_elf(dir.appdir()) {
            Some(p) => p,
            None => {
                eprintln!("phoenix: no AArch64 ELF found in {}", dir.appdir().display());
                std::process::exit(1);
            }
        }
    } else {
        target_path.clone()
    };
    // A `#!` script must run through its AArch64 interpreter inside the
    // rootfs. handle_exec already does this for guest execve; the initial
    // command line used to hand the script straight to the ELF loader and
    // fail with "bad ELF magic".
    let mut script_prefix: Vec<String> = Vec::new();
    let target = {
        let mut bytes = app_target.as_os_str().as_encoded_bytes().to_vec();
        bytes.push(0);
        match sys::exec::read_shebang(&bytes) {
            Some((interp, interp_arg)) => {
                let interp_guest = String::from_utf8_lossy(&interp).into_owned();
                let interp_host = match std::env::var_os("PHOENIX_ROOTFS") {
                    Some(root) if interp_guest.starts_with('/') => {
                        PathBuf::from(root).join(interp_guest.trim_start_matches('/'))
                    }
                    _ => PathBuf::from(&interp_guest),
                };
                if !interp_host.is_file() {
                    eprintln!("phoenix: script interpreter not found: {interp_guest}");
                    std::process::exit(1);
                }
                let script_display = match std::env::var_os("PHOENIX_ROOTFS")
                    .map(PathBuf::from)
                    .and_then(|root| app_target.strip_prefix(&root).ok().map(|r| format!("/{}", r.to_string_lossy())))
                {
                    Some(p) => p,
                    None => app_target.to_string_lossy().into_owned(),
                };
                if let Some(arg) = interp_arg {
                    script_prefix.push(String::from_utf8_lossy(&arg).into_owned());
                }
                script_prefix.push(script_display);
                interp_host
            }
            None => app_target,
        }
    };

    // AArch64 ET_REL objects are kernel modules, not userspace executables.
    if elf_ident(&target) == Some((1, 183)) {
        std::process::exit(lkm::run(target.to_str().unwrap_or("")));
    }

    VERBOSE.store(!opts.quiet, Ordering::Relaxed);
    TRACE_BLOCKS.store(opts.trace_blocks, Ordering::Relaxed);
    // A guest execve re-runs this binary without the original CLI flags; keep
    // block tracing on through the environment so post-exec code is visible.
    if opts.trace_blocks {
        std::env::set_var("PHOENIX_TRACE_BLOCKS", "1");
    }

    // Every target passed to the emulator is treated as AArch64 guest code.
    // Never exec an x86-64 host binary: this tool is an emulator, not a
    // passthrough launcher. A non-AArch64 ELF will be rejected by the loader
    // with a clear diagnostic below, which is the correct behaviour.
    trace!("guest: {} {:?}", target.display(), opts.args);
    // AArch64 dynamic loaders need to find guest libraries, not host x86-64
    // ones. The cross sysroot installed on this machine is a useful fallback.
    // Prefer the sysroot next to the AArch64 loader the caller selected. The
    // loader is the authoritative source for which sysroot the guest uses.
    let extra = std::env::var_os("PHOENIX_EMU_LOADER")
        .map(PathBuf::from)
        .and_then(|p| p.parent().map(|d| d.to_path_buf()))
        .filter(|d| d.is_dir())
        .map(|d| d.to_string_lossy().into_owned())
        .unwrap_or_else(|| "/usr/aarch64-linux-gnu/lib".to_string());
    let (extra, rootfs_search) = match std::env::var_os("PHOENIX_ROOTFS") {
        Some(root) => {
            let root = PathBuf::from(root);
            let mut dirs = Vec::new();
            for d in ["usr/lib/aarch64-linux-gnu", "lib/aarch64-linux-gnu", "usr/lib", "lib"] {
                let candidate = root.join(d);
                if candidate.is_dir() {
                    dirs.push(candidate.to_string_lossy().into_owned());
                }
            }
            (dirs.join(":"), true)
        }
        None => (extra, false),
    };
    if rootfs_search || Path::new(&extra).is_dir() {
        let current = std::env::var_os("LD_LIBRARY_PATH").unwrap_or_default();
        let current = current.to_string_lossy();
        let merged = if current.is_empty() {
            extra.clone()
        } else {
            let mut parts: Vec<&str> = current.split(':').filter(|p| !p.is_empty()).collect();
            for p in extra.split(':') {
                if !p.is_empty() && !parts.iter().any(|v| *v == p) {
                    parts.push(p);
                }
            }
            parts.join(":")
        };
        std::env::set_var("LD_LIBRARY_PATH", merged);
    }
    // Do not leak emulator-internal markers or the host's native-architecture
    // toolchain hints into the guest environment.
    let envp: Vec<String> = std::env::vars_os()
        .filter(|(k, _)| !k.to_string_lossy().starts_with("PHOENIX_EMU_")
            && k != std::ffi::OsStr::new(sys::exec::INSTALL_ENV))
        .map(|(k, v)| {
            let mut entry = k.to_string_lossy().into_owned();
            entry.push('=');
            entry.push_str(&v.to_string_lossy());
            entry
        })
        .collect();
    // AArch64 entry ABI requires argc >= 1: argv[0] is the guest path itself.
    // Without it glibc's startup skips a NULL and finds auxv 8 bytes off.
    // `/proc/self/exe` must be an absolute path that the guest can open:
    // rootfs binaries are shown as their in-container path, host binaries as
    // their real absolute path. `_dl_get_origin` asserts linkval[0] == '/'.
    let guest_exe_display = {
        let absolute = |p: &Path| -> String {
            std::fs::canonicalize(p)
                .map(|c| c.to_string_lossy().into_owned())
                .unwrap_or_else(|_| p.to_string_lossy().into_owned())
        };
        match std::env::var_os("PHOENIX_ROOTFS")
            .map(PathBuf::from)
            .and_then(|root| target.strip_prefix(&root).ok().map(|rel| (root, rel.to_path_buf())))
        {
            Some((_root, rel)) => format!("/{}", rel.to_string_lossy()),
            None => absolute(&target),
        }
    };
    let mut guest_argv = vec![guest_exe_display];
    guest_argv.extend(script_prefix);
    guest_argv.extend(opts.args_string());
    set_guest_process_info(&guest_argv[0], &guest_argv[1..]);
    let image = match try_load_elf(&target, &guest_argv, &envp, opts.cores, opts.ram_mb) {
        Ok(i) => i,
        Err(e) => {
            eprintln!("phoenix: ELF load failed: {e}");
            std::process::exit(1);
        }
    };

    if let Some(interp) = &image.interpreter {
        if image.loader_entry.is_some() {
            trace!("PT_INTERP {interp} translated; starting guest at the loader entry");
        } else {
            let override_path = std::env::var_os("PHOENIX_EMU_LOADER")
                .map(|p| PathBuf::from(p).display().to_string())
                .unwrap_or_default();
            eprintln!(
                "phoenix: guest requests dynamic loader {interp}, but no AArch64 ELF was loaded{}",
                if override_path.is_empty() {
                    String::new()
                } else {
                    format!(" from PHOENIX_EMU_LOADER={override_path}")
                }
            );
        }
    }
    {
        let execs: Vec<_> = image
            .segments
            .iter()
            .filter(|s| matches!(s.prot, loader::Prot::ReadExec))
            .collect();
        if let Some((first, rest)) = execs.split_first() {
            let mut lo = first.guest_base;
            let mut hi = first.guest_base + first.len as u64;
            for s in rest {
                lo = lo.min(s.guest_base);
                hi = hi.max(s.guest_base + s.len as u64);
            }
            *GUEST_EXEC_RANGE.lock().unwrap_or_else(|e| e.into_inner()) = (lo, hi);
        }
    }
    sys::set_guest_stack_range(image.stack_top - 8 * 1024 * 1024, image.stack_top);
    // AArch64 kernels supply the signal restorer in LR; guests do not need
    // to provide one (glibc leaves sa_restorer uninitialized). Give every
    // guest handler a real `mov x8,#139; svc 0` stub in the stack headroom.
    let restorer = image.stack_top + 0x40;
    let stub = [0xd2801168u32, 0xd4000001u32]; // mov x8, #139; svc #0
    unsafe {
        core::ptr::copy_nonoverlapping(
            stub.as_ptr() as *const u8,
            restorer as *mut u8,
            core::mem::size_of_val(&stub),
        );
    }
    sys::state::set_guest_restorer(restorer);
    let state = Box::new(image.cpu_state());
    let code = run_image(state, &image);
    std::process::exit(code);
}

impl Options {
    fn args_string(&self) -> Vec<String> {
        self.args.clone()
    }
}


#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    #[test]
    fn resume_rejects_out_of_range_guest_pcs() {
        // Typical guest text and a JSC compressed pointer are valid.
        assert!(guest_pc_in_range(0x0000_7f12_3456_7000));
        assert!(guest_pc_in_range(0x0000_0000_0040_1000));
        assert!(guest_pc_in_range(0xf51b_0354));
        // A stale clone-child frame after wait4/waitid must not reach the JIT.
        assert!(!guest_pc_in_range(0x7fff_ffff_ffff));
        assert!(!guest_pc_in_range(untag_pc(0x7fff_ffff_ffff)));
        assert!(!guest_pc_in_range(untag_pc(u64::MAX)));
        assert_eq!(untag_pc(0xffff_ffff), 0xffff_ffff, "-1 must stay a sentinel");
        assert!(!guest_pc_in_range(0xffff_ffff));
        assert!(!guest_pc_in_range(0));
        assert!(!guest_pc_in_range(0xffff_8000_0000_0000));
    }

    #[test]
    fn virtual_counter_is_monotonic() {
        let mut state = CpuState::new(0x1000, 0x8000, 0);
        update_virtual_counter(&mut state);
        let first = state.cntvct_el0;
        assert!(first > 0, "CNTVCT_EL0 must be initialised from CLOCK_MONOTONIC");
        std::thread::sleep(std::time::Duration::from_millis(5));
        update_virtual_counter(&mut state);
        assert!(state.cntvct_el0 >= first, "CNTVCT_EL0 must not go backwards");
    }

    static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

    fn temp_appdir(tag: &str) -> PathBuf {
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("phoenix-emu-find-{tag}-{}-{n}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_elf(dir: &Path, name: &str, extra: usize) -> PathBuf {
        let path = dir.join(name);
        let mut bytes = vec![0u8; 20 + extra];
        bytes[0..4].copy_from_slice(&[0x7f, b'E', b'L', b'F']);
        bytes[4] = 2;
        bytes[5] = 1;
        bytes[16..18].copy_from_slice(&2u16.to_le_bytes()); // ET_EXEC
        bytes[18..20].copy_from_slice(&183u16.to_le_bytes()); // EM_AACH64
        fs::write(&path, bytes).unwrap();
        fs::set_permissions(&path, fs::Permissions::from_mode(0o755)).unwrap();
        path
    }

    #[test]
    fn apprun_elf_is_preserved() {
        let dir = temp_appdir("elf");
        let apprun = write_elf(&dir, "AppRun", 16);
        write_elf(&dir, "ai.opencode", 1024);
        assert_eq!(find_guest_elf(&dir), Some(apprun));
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn apprun_script_exec_target_is_used() {
        let dir = temp_appdir("script");
        fs::write(
            dir.join("AppRun"),
            "#!/bin/sh\nBIN=\"$APPDIR/ai.opencode\"\nexport LD_LIBRARY_PATH=\"$APPDIR/usr/lib\"\nexec \"$BIN\" \"$@\"\n",
        )
        .unwrap();
        let target = write_elf(&dir, "ai.opencode", 1024);
        write_elf(&dir, "libffmpeg.so", 4096);
        assert_eq!(find_guest_elf(&dir), Some(target));
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn apprun_nested_vars_and_quoted_paths() {
        assert_eq!(
            shell_words("exec \"$TARGET\" --flag 'two words'"),
            vec!["exec", "$TARGET", "--flag", "two words"]
        );
        let dir = temp_appdir("nested");
        // Variable points at another variable, and the final executable name
        // contains a space. Both come from an untrusted AppImage script.
        fs::write(
            dir.join("AppRun"),
            "#!/bin/sh\nBIN=\"$APPDIR/my app\"\nTARGET=\"$BIN\"\nexec \"$TARGET\" --flag 'two words'\n",
        )
        .unwrap();
        let target = write_elf(&dir, "my app", 1024);
        assert_eq!(find_guest_elf(&dir), Some(target));
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn root_executable_wins_over_shared_libraries() {
        let dir = temp_appdir("root");
        fs::write(dir.join("AppRun"), "#!/bin/sh\necho no target here\n").unwrap();
        let target = write_elf(&dir, "ai.opencode", 4096);
        write_elf(&dir, "helper", 100);
        write_elf(&dir, "libvulkan.so.1", 8192);
        assert_eq!(find_guest_elf(&dir), Some(target));
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn falls_back_to_usr_bin_before_usr_lib() {
        let dir = temp_appdir("legacy");
        fs::write(dir.join("AppRun"), "#!/bin/sh\necho no target here\n").unwrap();
        fs::create_dir_all(dir.join("usr/bin")).unwrap();
        fs::create_dir_all(dir.join("usr/lib")).unwrap();
        let target = write_elf(&dir.join("usr/bin"), "app", 32);
        write_elf(&dir.join("usr/lib"), "libpayload.so", 4096);
        assert_eq!(find_guest_elf(&dir), Some(target));
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn untags_compressed_and_pointer_authenticated_targets() {
        assert_eq!(untag_pc(0xf51b_0354), 0x7fff_f51b_0354);
        assert_eq!(untag_pc(0xf6ff_ffff_ffff_ffff), 0x00ff_ffff_ffff_ffff);
        assert_eq!(untag_pc(0x1826_b5c), 0x1826_b5c);
        assert_eq!(untag_pc(0x7fff_f50a_06c4), 0x7fff_f50a_06c4);
    }
}
