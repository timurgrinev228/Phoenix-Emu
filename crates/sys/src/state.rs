//! Globals shared between the dispatcher, the flat guest memory and the
//! signal handlers. Everything the signal path touches is either an atomic or
//! a `thread_local!` `Cell` with no destructor: no allocation, no locks, no
//! formatting in the handler.

#![allow(dead_code)]

use crate::layout::{GuestUContext, KernelUContext};
use crate::raw;
use ir::CpuState;
use core::cell::Cell;
use core::sync::atomic::{AtomicBool, AtomicI32, AtomicPtr, AtomicU64, Ordering};

/// Result of a host-PC → guest-PC lookup performed by the JIT owner.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct PcMapEntry {
    /// Start of the native block containing the faulting host PC, so a trace
    /// can name the exact instruction offset inside it.
    pub block_start: u64,
    /// Guest program counter corresponding to the faulting host PC.
    pub guest_pc: u64,
    /// Length of the faulting host instruction (0 if unknown).
    pub host_insn_len: u32,
    /// Backend that owns the block: 1 = Stela translator, 2 = native emitter.
    pub kind: u32,
}

/// Host callbacks supplied by `main`. All of them must be async-signal-safe
/// (plain loads/stores/syscalls only — no `malloc`, no mutexes).
#[derive(Clone, Copy)]
pub struct HostCallbacks {
    /// Look up the JIT `pc_map` for a host PC. Returns 0 on success.
    pub lookup_pc: unsafe extern "C" fn(host_pc: u64, out: *mut PcMapEntry) -> i32,
    /// Read guest memory. Returns 0 on success, negative errno on failure.
    pub read_guest: unsafe extern "C" fn(addr: u64, dst: *mut u8, len: usize) -> i32,
    /// Write guest memory. Returns 0 on success, negative errno on failure.
    pub write_guest: unsafe extern "C" fn(addr: u64, src: *const u8, len: usize) -> i32,
    /// Re-enter the JIT after a guest signal frame has been installed.
    /// Must not return.
    pub resume_guest: unsafe extern "C" fn(ctx: *mut CpuState) -> !,
    /// Optional async-signal-safe log sink (raw bytes, no NUL required).
    pub log: Option<unsafe extern "C" fn(msg: *const u8, len: usize)>,
    /// Snapshot the JIT's 32 NEON registers (512 bytes) for a signal frame.
    pub save_vregs: unsafe extern "C" fn(dst: *mut u8),
    /// Restore NEON registers from a signal frame.
    pub load_vregs: unsafe extern "C" fn(src: *const u8),
    /// Copy the live register frame of the block that faulted into the
    /// embedder `CpuState` before a fault is examined. `uc` is the host
    /// ucontext; the native emitter keeps X0-X6/SP in host registers and the
    /// translator keeps its frame in a Rust local, so one of them is needed.
    pub sync_guest: unsafe extern "C" fn(ctx: *mut CpuState, uc: *mut crate::layout::KernelUContext),
}

static CALLBACKS: AtomicPtr<HostCallbacks> = AtomicPtr::new(core::ptr::null_mut());

/// Hook run in the child of a guest `clone`, before returning to JIT code.
/// The embedder uses it to give the new guest thread its own register frame.
static CLONE_CHILD_HOOK: core::sync::atomic::AtomicU64 =
    core::sync::atomic::AtomicU64::new(0);
static CLONE_CHILD_TLS: core::sync::atomic::AtomicU64 =
    core::sync::atomic::AtomicU64::new(0);
static CLONE_THREAD_FN: core::sync::atomic::AtomicU64 =
    core::sync::atomic::AtomicU64::new(0);

/// Called in the parent after a raw clone/vfork child has finished. The child
/// shares our address space (and therefore our host TLS) while it runs, so it
/// can leave the current-context pointer, the signal-frame depth and the JIT
/// context pointing at its own copies. Restore the parent's view.
static CLONE_PARENT_HOOK: core::sync::atomic::AtomicUsize =
    core::sync::atomic::AtomicUsize::new(0);

#[inline]
pub fn set_clone_parent_hook(f: unsafe extern "C" fn()) {
    CLONE_PARENT_HOOK.store(f as usize, Ordering::Release);
}

#[inline]
pub fn clone_parent_hook() -> Option<unsafe extern "C" fn()> {
    let f = CLONE_PARENT_HOOK.load(Ordering::Acquire);
    if f == 0 {
        None
    } else {
        Some(unsafe { core::mem::transmute::<usize, unsafe extern "C" fn()>(f) })
    }
}

/// Flags from `clone(2)` that the host-thread implementation must emulate.
pub const CLONE_PARENT_SETTID: u64 = 0x0010_0000;
pub const CLONE_CHILD_CLEARTID: u64 = 0x0020_0000;
pub const CLONE_CHILD_SETTID: u64 = 0x0100_0000;

/// `(parent, stack, flags, parent_tid, child_tid, tls)`: the guest TLS is an
/// argument, not global state, because several guest threads can clone at
/// the same moment (JVM GC workers) and would otherwise install each
/// other's TLS pointer in their children.
pub type CloneThreadFn =
    unsafe extern "C" fn(*mut CpuState, u64, u64, u64, u64, u64) -> i64;

pub fn set_clone_thread_fn(f: CloneThreadFn) {
    CLONE_THREAD_FN.store(f as usize as u64, Ordering::Release);
}

#[inline]
pub fn clone_thread_fn() -> Option<CloneThreadFn> {
    let p = CLONE_THREAD_FN.load(Ordering::Acquire);
    (p != 0).then(|| unsafe { core::mem::transmute::<usize, CloneThreadFn>(p as usize) })
}

thread_local! {
    /// `child_tid` address registered by CLONE_CHILD_CLEARTID for this host
    /// thread. Real host threads created by `std::thread` don't get the
    /// kernel's clear-and-wake on exit, so the emulator performs it before
    /// the thread issues its final `exit` syscall.
    static THREAD_CTID: Cell<u64> = const { Cell::new(0) };
}

#[inline]
pub fn set_thread_ctid(addr: u64) {
    THREAD_CTID.with(|c| c.set(addr));
}

/// Kernel side of CLONE_CHILD_CLEARTID: zero the guest word and wake a
/// joiner waiting on it. Called on every guest thread exit path.
pub fn clear_thread_ctid() {
    let addr = THREAD_CTID.with(|c| c.replace(0));
    if addr == 0 {
        return;
    }
    unsafe {
        // The kernel's clear_child_tid uses put_user() and ignores a fault;
        // a detached thread may already have unmapped its descriptor. Write
        // through process_vm_writev so a bad address returns EFAULT instead
        // of taking down the whole process.
        let value: u32 = 0;
        let local = [(&value as *const u32) as u64, 4u64];
        let remote = [addr, 4u64];
        let _ = raw::syscall6(
            raw::SYS_PROCESS_VM_WRITEV,
            raw::syscall0(raw::SYS_GETPID) as u64,
            local.as_ptr() as u64,
            1,
            remote.as_ptr() as u64,
            1,
            0,
        );
        // FUTEX_WAKE (shared key space, matching glibc's pthread_join).
        let _ = raw::syscall6(raw::SYS_FUTEX, addr, 1, 1, 0, 0, 0);
    }
}

static CLONE_IN_PROGRESS: core::sync::atomic::AtomicBool =
    core::sync::atomic::AtomicBool::new(false);

pub fn clone_begin() {
    CLONE_IN_PROGRESS.store(true, Ordering::Release);
}

pub fn clone_done() {
    CLONE_IN_PROGRESS.store(false, Ordering::Release);
}

#[inline]
pub fn clone_in_progress() -> bool {
    CLONE_IN_PROGRESS.load(Ordering::Acquire)
}

pub fn set_clone_child_tls(tls: u64) {
    CLONE_CHILD_TLS.store(tls, Ordering::Relaxed);
}

#[inline]
pub fn clone_child_tls() -> u64 {
    CLONE_CHILD_TLS.load(Ordering::Relaxed)
}

/// Guest stack published by clone3 for the raw-clone child. The kernel starts
/// the child on this stack; the child's CpuState must match it or its stack
/// arguments (posix_spawn's file actions/argv) are read from the parent's
/// stack and the spawn path diverges before execve.
static CLONE_CHILD_STACK: AtomicU64 = AtomicU64::new(0);

pub fn set_clone_child_stack(sp: u64) {
    CLONE_CHILD_STACK.store(sp, Ordering::Relaxed);
}

#[inline]
pub fn clone_child_stack() -> u64 {
    CLONE_CHILD_STACK.load(Ordering::Relaxed)
}

/// True when the pending raw clone is a `CLONE_VFORK` child. Such a child
/// must not wait for the parent to publish `clone_done`: the parent stays
/// suspended inside the clone syscall until this child execs or exits, so a
/// spin on the parent's progress deadlocks the pair.
static CLONE_CHILD_VFORK: AtomicBool = AtomicBool::new(false);

pub fn set_clone_child_vfork(vfork: bool) {
    CLONE_CHILD_VFORK.store(vfork, Ordering::Release);
}

#[inline]
pub fn clone_child_vfork() -> bool {
    CLONE_CHILD_VFORK.load(Ordering::Acquire)
}

pub fn set_clone_child_hook(hook: unsafe extern "C" fn() -> i32) {
    CLONE_CHILD_HOOK.store(hook as usize as u64, Ordering::Release);
}

#[inline]
pub fn clone_child_hook() -> Option<unsafe extern "C" fn() -> i32> {
    let p = CLONE_CHILD_HOOK.load(Ordering::Acquire);
    (p != 0).then(|| unsafe { core::mem::transmute::<usize, unsafe extern "C" fn() -> i32>(p as usize) })
}

/// Install the host callbacks. The structure is leaked deliberately: it is
/// immutable and lives for the whole process lifetime.
pub fn set_callbacks(cb: HostCallbacks) {
    let boxed = Box::leak(Box::new(cb));
    CALLBACKS.store(boxed as *mut HostCallbacks, Ordering::Release);
}

#[inline]
pub fn callbacks() -> Option<&'static HostCallbacks> {
    let p = CALLBACKS.load(Ordering::Acquire);
    if p.is_null() {
        None
    } else {
        Some(unsafe { &*p })
    }
}

thread_local! {
    static CURRENT_CTX: Cell<u64> = const { Cell::new(0) };
    static CURRENT_SIGRETURN_CTX: Cell<u64> = const { Cell::new(0) };
}

/// Register the `CpuState` that the currently running guest thread is using.
/// The JIT driver calls this before entering generated code and before
/// resuming from a signal, so a host fault finds the right register file.
#[inline]
pub fn set_current_context(ctx: *mut CpuState) {
    CURRENT_CTX.with(|c| c.set(ctx as u64));
}

/// True once `set_gs_base` has proven that the GS base can be read directly.
/// A vfork child shares the parent's thread-local storage (CLONE_SETTLS is
/// stripped), so `CURRENT_CTX` is clobbered by the child. The GS base is
/// per-host-task and survives the parent's resume, which makes it the only
/// reliable register-file pointer across a raw clone.
static GS_BASE_USABLE: core::sync::atomic::AtomicBool =
    core::sync::atomic::AtomicBool::new(false);

#[inline]
pub fn note_gs_base_usable() {
    GS_BASE_USABLE.store(true, Ordering::Release);
}

#[inline]
pub fn current_context() -> *mut CpuState {
    if GS_BASE_USABLE.load(Ordering::Acquire) {
        let addr = unsafe { crate::raw::rdgsbase() };
        if addr != 0 {
            return addr as *mut CpuState;
        }
    }
    CURRENT_CTX.with(|c| c.get()) as *mut CpuState
}

/// Set while `rt_sigreturn` emulation is in progress so the signal handler can
/// distinguish a genuine fault from a deliberately synthesized frame.
#[inline]
pub fn set_sigreturn_context(ctx: *mut CpuState) {
    CURRENT_SIGRETURN_CTX.with(|c| c.set(ctx as u64));
}

#[inline]
pub fn sigreturn_context() -> *mut CpuState {
    CURRENT_SIGRETURN_CTX.with(|c| c.get()) as *mut CpuState
}

/// Signal raised by a guest `tgkill`/`kill`/`raise` while a host syscall is
/// executing. A host signal arriving with this marker belongs to the guest;
/// everything else with a host RIP outside JIT code is a real host fault.
static GUEST_RAISED_SIGNAL: AtomicI32 = AtomicI32::new(0);

/// Root-like credentials for package-manager processes running from the
/// rootfs. Set for apt/dpkg and inherited by every guest child they spawn;
/// ordinary guest programs keep the real host credentials.
static INSTALL_ROOT: AtomicBool = AtomicBool::new(false);

#[inline]
pub fn set_install_root(on: bool) {
    INSTALL_ROOT.store(on, Ordering::Relaxed);
}

#[inline]
pub fn install_root() -> bool {
    INSTALL_ROOT.load(Ordering::Relaxed)
}

/// Last guest syscall number/result, per host thread, for JIT fault traces.
/// A process-global value mixes unrelated guest threads and clone children.
thread_local! {
    static LAST_SYSCALL: Cell<u64> = const { Cell::new(u64::MAX) };
    static LAST_SYSCALL_RET: Cell<i64> = const { Cell::new(0) };
}

#[inline]
pub fn note_syscall(nr: u64) {
    LAST_SYSCALL.with(|c| c.set(nr));
}

#[inline]
pub fn note_syscall_result(ret: i64) {
    LAST_SYSCALL_RET.with(|c| c.set(ret));
}

#[inline]
pub fn last_syscall() -> u64 {
    LAST_SYSCALL.with(|c| c.get())
}

/// PC published by the JIT for the syscall currently being dispatched.
/// It already points past the `svc`, so a clone child resumes here with x0=0.
/// Per host thread: JVM GC threads clone concurrently and a global value
/// let one worker install another worker's resume PC.
thread_local! {
    /// Ring of recently entered guest block PCs, for fault forensics.
    static PC_RING: core::cell::Cell<([u64; 64], usize)> = const { core::cell::Cell::new(([0; 64], 0)) };
    static SYSCALL_PC: core::cell::Cell<u64> = const { core::cell::Cell::new(0) };
    static SIGNAL_PC: core::cell::Cell<u64> = const { core::cell::Cell::new(0) };
}

#[inline]
pub fn set_syscall_pc(pc: u64) {
    SYSCALL_PC.with(|c| c.set(pc));
}

#[inline]
pub fn syscall_pc() -> u64 {
    SYSCALL_PC.with(|c| c.get())
}

/// Best-effort serialization of multi-line diagnostics from concurrent
/// threads. A signal handler must never block on a lock its interrupted
/// thread could hold, so callers only try.
static LOG_LOCK: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);

#[inline]
pub fn log_try_lock() -> bool {
    LOG_LOCK
        .compare_exchange(
            false,
            true,
            Ordering::Acquire,
            Ordering::Relaxed,
        )
        .is_ok()
}

#[inline]
pub fn log_unlock() {
    LOG_LOCK.store(false, Ordering::Release);
}

/// Record one entered block in this thread's ring.
#[inline]
pub fn push_pc(pc: u64) {
    PC_RING.with(|c| {
        let (mut ring, idx) = c.get();
        ring[idx % ring.len()] = pc;
        c.set((ring, idx.wrapping_add(1)));
    });
}

/// Most recent block PCs, oldest first.
pub fn pc_ring() -> ([u64; 64], usize) {
    PC_RING.with(|c| c.get())
}

#[inline]
pub fn set_signal_pc(pc: u64) {
    SIGNAL_PC.with(|c| c.set(pc));
}

#[inline]
pub fn signal_pc() -> u64 {
    SIGNAL_PC.with(|c| c.get())
}

#[inline]
pub fn last_syscall_result() -> i64 {
    LAST_SYSCALL_RET.with(|c| c.get())
}

#[inline]
pub fn set_guest_raised_signal(sig: i32) {
    GUEST_RAISED_SIGNAL.store(sig, Ordering::Release);
}

#[inline]
pub fn take_guest_raised_signal() -> i32 {
    GUEST_RAISED_SIGNAL.swap(0, Ordering::AcqRel)
}

// Guest signal dispositions installed through `rt_sigaction`.
const NSIG: usize = 65;
static GUEST_HANDLERS: [AtomicU64; NSIG] = [const { AtomicU64::new(0) }; NSIG];
static GUEST_HANDLER_FLAGS: [AtomicU64; NSIG] = [const { AtomicU64::new(0) }; NSIG];
static GUEST_HANDLER_MASKS: [AtomicU64; NSIG] = [const { AtomicU64::new(0) }; NSIG];

// Restorer address installed by the guest's libc together with a handler.
// AArch64 kernels put it in X30 when invoking a handler so that a plain `ret`
// lands in `rt_sigreturn`; the synthetic frame must do the same.
static GUEST_RESTORER: AtomicU64 = AtomicU64::new(0);

#[inline]
pub fn set_guest_restorer(addr: u64) {
    if addr != 0 {
        GUEST_RESTORER.store(addr, Ordering::Release);
    }
}

#[inline]
pub fn guest_restorer() -> u64 {
    GUEST_RESTORER.load(Ordering::Acquire)
}

// Alternate signal stack installed by `sigaltstack`. Each guest thread has
// its own stack, so this must be per host thread, not a process global.
thread_local! {
    static ALT_SP: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static ALT_SIZE: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

#[inline]
pub fn set_altstack(sp: u64, size: u64) {
    ALT_SP.with(|c| c.set(sp));
    ALT_SIZE.with(|c| c.set(size));
}

#[inline]
pub fn altstack() -> (u64, u64) {
    (ALT_SP.with(|c| c.get()), ALT_SIZE.with(|c| c.get()))
}

// Disposition replaced by the most recent `set_guest_handler`. The host
// `KernelSigAction` visible to us contains *our* handler and a forced
// SA_SIGINFO, so `translate_host_sigaction` cannot reconstruct the guest's
// `oldact` from it; it needs the previous guest disposition instead.
static LAST_REPLACED_HANDLER: AtomicU64 = AtomicU64::new(0);
static LAST_REPLACED_FLAGS: AtomicU64 = AtomicU64::new(0);

// Set when `translate_guest_sigaction` sees an all-zero guest action (the
// dispatcher passes a zeroed struct for a query-only rt_sigaction). Cleared by
// `set_guest_handler`, which only runs on the install path.
static GUEST_ACTION_QUERY: AtomicU64 = AtomicU64::new(0);

#[inline]
pub fn note_guest_action(is_query: bool) {
    GUEST_ACTION_QUERY.store(is_query as u64, Ordering::Release);
}

#[inline]
pub fn guest_action_is_query() -> bool {
    GUEST_ACTION_QUERY.load(Ordering::Acquire) != 0
}

#[inline]
pub fn last_replaced_guest_action() -> (u64, u64) {
    (
        LAST_REPLACED_HANDLER.load(Ordering::Acquire),
        LAST_REPLACED_FLAGS.load(Ordering::Acquire),
    )
}

#[inline]
pub fn set_guest_handler(signum: usize, handler: u64, flags: u64, mask: u64) -> bool {
    if signum == 0 || signum >= NSIG {
        return false;
    }
    // Snapshot before overwriting: the guest-facing oldact is built from these.
    GUEST_ACTION_QUERY.store(0, Ordering::Release);
    LAST_REPLACED_HANDLER.store(GUEST_HANDLERS[signum].load(Ordering::Acquire), Ordering::Release);
    LAST_REPLACED_FLAGS.store(GUEST_HANDLER_FLAGS[signum].load(Ordering::Acquire), Ordering::Release);
    GUEST_HANDLER_FLAGS[signum].store(flags, Ordering::Release);
    GUEST_HANDLER_MASKS[signum].store(mask, Ordering::Release);
    GUEST_HANDLERS[signum].store(handler, Ordering::Release);
    true
}

#[inline]
pub fn guest_handler_mask(signum: usize) -> u64 {
    if signum == 0 || signum >= NSIG {
        return 0;
    }
    GUEST_HANDLER_MASKS[signum].load(Ordering::Acquire)
}

#[inline]
pub fn guest_handler(signum: usize) -> (u64, u64) {
    if signum == 0 || signum >= NSIG {
        return (0, 0);
    }
    (
        GUEST_HANDLERS[signum].load(Ordering::Acquire),
        GUEST_HANDLER_FLAGS[signum].load(Ordering::Acquire),
    )
}

thread_local! {
    /// Original syscall arguments to restore in the signal frame when a
    /// blocking wait4 is transparently restarted after guest SIGCHLD delivery.
    static RESTART_ARGS: std::cell::RefCell<Option<([u64; 4], u64)>> =
        const { std::cell::RefCell::new(None) };
}

#[inline]
pub fn set_restart_args(args: [u64; 4], nr: u64) {
    RESTART_ARGS.with(|r| *r.borrow_mut() = Some((args, nr)));
}

#[inline]
pub fn take_restart_args() -> Option<([u64; 4], u64)> {
    RESTART_ARGS.with(|r| r.borrow_mut().take())
}

#[inline]
pub fn clear_restart_args() {
    RESTART_ARGS.with(|slot| *slot.borrow_mut() = None);
}

// Host ucontext captured by the most recent guest signal frame; used by
// `rt_sigreturn` to restore EFLAGS/NZCV if no guest-provided frame is found.
static LAST_HOST_UCONTEXT: AtomicU64 = AtomicU64::new(0);

#[inline]
pub fn remember_host_ucontext(uc: *const KernelUContext) {
    LAST_HOST_UCONTEXT.store(uc as u64, Ordering::Release);
}

#[inline]
pub fn last_host_ucontext() -> *const KernelUContext {
    LAST_HOST_UCONTEXT.load(Ordering::Acquire) as *const KernelUContext
}

// Last synthesized guest ucontext address on this host thread, used as a
// fallback for sigreturn. Per thread: concurrent signals in a JVM must not
// make one thread return through another thread's frame.
thread_local! {
    static LAST_GUEST_UCONTEXT: Cell<u64> = const { Cell::new(0) };
}

#[inline]
pub fn remember_guest_ucontext(addr: u64) {
    LAST_GUEST_UCONTEXT.with(|c| c.set(addr));
}

#[inline]
pub fn last_guest_ucontext() -> u64 {
    LAST_GUEST_UCONTEXT.with(|c| c.get())
}

// The address of the guest ucontext shadow used by the async signal path.
static GUEST_UCONTEXT_TEMPLATE: AtomicU64 = AtomicU64::new(0);

#[inline]
pub fn set_guest_ucontext_template(p: *const GuestUContext) {
    GUEST_UCONTEXT_TEMPLATE.store(p as u64, Ordering::Release);
}

#[inline]
pub fn guest_ucontext_template() -> *const GuestUContext {
    GUEST_UCONTEXT_TEMPLATE.load(Ordering::Acquire) as *const GuestUContext
}

// Guest architecture (affects KVM ioctl forwarding and exec rewriting).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum GuestArch {
    AArch64 = 1,
    X86_64 = 2,
}

static GUEST_ARCH: AtomicU64 = AtomicU64::new(GuestArch::AArch64 as u64);

#[inline]
pub fn set_guest_arch(arch: GuestArch) {
    GUEST_ARCH.store(arch as u64, Ordering::Release);
}

#[inline]
pub fn guest_arch() -> GuestArch {
    match GUEST_ARCH.load(Ordering::Acquire) {
        2 => GuestArch::X86_64,
        _ => GuestArch::AArch64,
    }
}

/// Async-signal-safe log: call the host callback if supplied, otherwise write
/// the bytes straight to fd 2 with a raw syscall.
#[inline]
pub fn log_bytes(msg: &[u8]) {
    if let Some(cb) = callbacks() {
        if let Some(log) = cb.log {
            unsafe { log(msg.as_ptr(), msg.len()) };
            return;
        }
    }
    // No host logger (or no callbacks yet): write directly to stderr.
    unsafe {
        raw::syscall3(raw::SYS_WRITE, 2, msg.as_ptr() as u64, msg.len() as u64);
    }
}

#[inline]
pub fn log_str(msg: &str) {
    log_bytes(msg.as_bytes());
}

/// Async-signal-safe ` x<index>=<hex>` register log.
pub fn log_reg(index: usize, value: u64) {
    log_str(" x");
    let mut buf = [0u8; 3];
    if index >= 10 {
        buf[0] = b'0' + (index / 10) as u8;
        buf[1] = b'0' + (index % 10) as u8;
        log_bytes(&buf[..2]);
    } else {
        buf[0] = b'0' + index as u8;
        log_bytes(&buf[..1]);
    }
    log_str("=");
    log_u64(value);
}

/// Async-signal-safe hexadecimal log of a single 64-bit value.
#[inline]
pub fn log_u64(value: u64) {
    let mut buf = [b'0'; 18];
    buf[0] = b'0';
    buf[1] = b'x';
    const HEX: &[u8; 16] = b"0123456789abcdef";
    for i in 0..16 {
        buf[2 + i] = HEX[((value >> (60 - i * 4)) & 0xf) as usize];
    }
    log_bytes(&buf);
}

#[inline]
pub unsafe fn save_vregs(dst: *mut u8) {
    if let Some(cb) = callbacks() {
        (cb.save_vregs)(dst);
    }
}

#[inline]
pub unsafe fn load_vregs(src: *const u8) {
    if let Some(cb) = callbacks() {
        (cb.load_vregs)(src);
    }
}

/// Bring `ctx` up to date with the registers of the block that faulted.
#[inline]
pub unsafe fn sync_guest(ctx: *mut CpuState, uc: *mut crate::layout::KernelUContext) {
    if let Some(cb) = callbacks() {
        (cb.sync_guest)(ctx, uc);
    }
}

impl HostCallbacks {
    /// Read exactly `len` bytes of guest memory using the host callback.
    ///
    /// # Safety
    /// `dst` must be valid for `len` bytes.
    #[inline]
    pub unsafe fn read(self, addr: u64, dst: *mut u8, len: usize) -> i32 {
        (self.read_guest)(addr, dst, len)
    }

    /// Write exactly `len` bytes of guest memory using the host callback.
    ///
    /// # Safety
    /// `src` must be valid for `len` bytes.
    #[inline]
    pub unsafe fn write(self, addr: u64, src: *const u8, len: usize) -> i32 {
        (self.write_guest)(addr, src, len)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;

    #[test]
    fn contexts_are_per_host_thread() {
        let (tx, rx) = mpsc::channel();
        let parent = Box::into_raw(Box::new(CpuState::new(0x1000, 0x2000, 0)));
        set_current_context(parent);
        assert_eq!(current_context(), parent);

        let child = std::thread::spawn(move || {
            let own = Box::into_raw(Box::new(CpuState::new(0x3000, 0x4000, 0)));
            set_current_context(own);
            tx.send(current_context() as u64).unwrap();
        });
        let child_ctx = rx.recv().unwrap() as *mut CpuState;
        child.join().unwrap();
        assert_ne!(child_ctx, parent);
        // The child published its own slot; the parent's slot is untouched.
        assert_eq!(current_context(), parent);
        unsafe {
            drop(Box::from_raw(parent));
            drop(Box::from_raw(child_ctx));
        }
    }
}
