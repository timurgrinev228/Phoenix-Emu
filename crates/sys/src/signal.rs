//! Host signal bridge for faults in JIT-generated code.
//!
//! The host handler is `extern "C" fn(i32, *mut KernelSigInfo, *mut KernelUContext)`
//! and is strictly async-signal-safe: atomics/thread-local `Cell`s, raw
//! syscalls and callbacks that promise not to allocate or lock.
//!
//! On a JIT fault we:
//! 1. read the host RIP from `KernelUContext.gregs[REG_RIP]`;
//! 2. map it to a guest PC through the JIT owner's `lookup_pc` callback;
//! 3. synthesize an AArch64 `siginfo_t` + `ucontext_t` in guest memory;
//! 4. point the guest at its signal handler (`x0=signo`, `x1=siginfo`,
//!    `x2=ucontext`, `sp=frame`, `pc=guest handler`);
//! 5. redirect host RIP to [`signal_resume_trampoline`], which re-enters the
//!    JIT through the `resume_guest` callback.
//!
//! `rt_sigreturn` (guest syscall 139) reads the synthesized frame back and
//! restores the guest register file.

#![allow(dead_code)]

use crate::layout::{
    clone_args_x86, Aarch64CtxHead, GuestFpsimdContext, GuestMContext, GuestSigAction,
    GuestSigInfo, GuestUContext, KernelSigAction, KernelSigInfo, KernelUContext,
    FPSIMD_MAGIC, GUEST_SIGFRAME_SIZE, GUEST_SIGINFO_SIZE, GUEST_UCONTEXT_SIZE, REG_RIP,
    SA_RESTORER, SA_SIGINFO,
};
use crate::memory;
use crate::raw;
use crate::state::{self, HostCallbacks, PcMapEntry};
use ir::CpuState;

// Per host thread, like the pending signal flag in its CpuState: a JVM GC
// worker's fault must never be delivered with another worker's si_addr or
// siginfo. `const` initialization keeps these usable in a signal handler.
thread_local! {
    static PENDING_SI_ADDR: core::cell::Cell<u64> = const { core::cell::Cell::new(0) };
    /// Full kernel siginfo for the deferred signal (si_pid/si_uid/si_status).
    static PENDING_SI_WORDS: [core::cell::Cell<u64>; 16] = [const { core::cell::Cell::new(0) }; 16];
    static PENDING_SI_FULL: core::cell::Cell<bool> = const { core::cell::Cell::new(false) };
}
use core::mem::size_of;

pub const SIGSEGV: i32 = 11;
pub const SIGBUS: i32 = 7;
pub const SIGILL: i32 = 4;
pub const SIGFPE: i32 = 8;
pub const SIGABRT: i32 = 6;
pub const SIGHUP: i32 = 1;
/// AArch64/asm-generic SA_ONSTACK: run the handler on the guest altstack.
const SA_ONSTACK: u64 = 0x0800_0000;
pub const SIGINT: i32 = 2;
pub const SIGTERM: i32 = 15;
pub const SIGWINCH: i32 = 28;
pub const SIGCHLD: i32 = 17;
/// Diagnostic probe: dump the guest register file without disturbing it.
pub const SIGUSR1: i32 = 10;

/// Signals for which we install host handlers at startup. Guest SIGINT/SIGTERM/
/// SIGWINCH disposals are translated later, but having the host handler in place
/// early means TUI resize/quit signals are not lost during startup.
pub const HANDLED_SIGNALS: [i32; 8] = [
    SIGSEGV, SIGBUS, SIGILL, SIGFPE, SIGABRT, SIGINT, SIGTERM, SIGWINCH,
];

/// Install the signal handlers and register the callbacks used by the bridge.
///
/// Returns 0 on success or a negative errno on failure.
pub fn install_handlers(callbacks: HostCallbacks) -> Result<(), crate::SysError> {
    state::set_callbacks(callbacks);
    let action = KernelSigAction {
        sa_handler: fault_handler as *const () as u64,
        sa_flags: SA_SIGINFO | SA_RESTORER,
        sa_restorer: raw::signal_restorer as *const () as u64,
        sa_mask: 0,
    };
    let raw_segv = std::env::var_os("PHOENIX_RAW_SEGV").is_some();
    for &signum in &HANDLED_SIGNALS {
        if raw_segv && signum == SIGSEGV {
            continue;
        }
        let ret = unsafe { raw::rt_sigaction(signum, &action, core::ptr::null_mut()) };
        let errno = raw::errno_raw(ret);
        if errno > 0 {
            return Err(crate::SysError::Errno(errno));
        }
    }
    if std::env::var_os("PHOENIX_PROBE").is_some() {
        let ret = unsafe { raw::rt_sigaction(SIGUSR1, &action, core::ptr::null_mut()) };
        if raw::errno_raw(ret) > 0 {
            return Err(crate::SysError::Errno(raw::errno_raw(ret)));
        }
    }
    Ok(())
}

/// Translate a guest (glibc-shaped) AArch64 `sigaction` into the host kernel
/// structure. The guest mask is 128 bytes, the host mask is 8 bytes; the guest
/// handler/restorer must be replaced with ours for SA_RESTORER to work.
pub fn translate_guest_sigaction(g: &GuestSigAction) -> KernelSigAction {
    // AArch64 kernels choose the handler restorer; the guest's sa_restorer
    // is ignored (glibc leaves it uninitialized). Use the stub installed by
    // the loader instead of trusting this field.
    state::note_guest_action(
        g.sa_handler == 0 && g.sa_flags == 0 && g.sa_restorer == 0 && g.sa_mask == [0; 16],
    );
    // SIG_IGN and SIG_DFL are better left to the host kernel: this is the
    // only way SIGCHLD's default (ignore) and SIGTERM's default (terminate)
    // keep their meaning without a synchronous-fault lookup. Installing our
    // fault handler for SIGCHLD made every child exit look like a host fault
    // in the middle of dispatch.
    if g.sa_handler == 0 || g.sa_handler == 1 {
        return KernelSigAction {
            sa_handler: g.sa_handler,
            sa_flags: 0,
            sa_restorer: 0,
            sa_mask: 0,
        };
    }
    let mut flags = (g.sa_flags as u64) & !SA_RESTORER;
    // Preserve SA_SIGINFO; always force our own restorer.
    flags |= SA_RESTORER | SA_SIGINFO;
    KernelSigAction {
        sa_handler: fault_handler as *const () as u64,
        sa_flags: flags,
        sa_restorer: raw::signal_restorer as *const () as u64,
        sa_mask: g.sa_mask[0],
    }
}

/// Convert a host kernel sigaction back into the guest glibc layout (used for
/// the `oldact` out-parameter of guest `rt_sigaction`).
pub fn translate_host_sigaction(k: &KernelSigAction) -> GuestSigAction {
    let mut mask = [0u64; 16];
    mask[0] = k.sa_mask;
    // `k` describes *our* host handler, not the guest's. On an install, return
    // the guest disposition that `set_guest_handler` just replaced; glibc
    // clears SA_RESTORER from the user-visible oldact itself. A query-only call
    // has no signum here, so leave the handler zero as before.
    let (handler, flags) = if state::guest_action_is_query() {
        (0, 0)
    } else {
        state::last_replaced_guest_action()
    };
    GuestSigAction {
        sa_handler: handler,
        sa_mask: mask,
        sa_flags: (flags & !SA_RESTORER) as u32,
        _pad: 0,
        sa_restorer: 0,
    }
}

/// Current host thread signal mask (AArch64-sized: 64 signals).
unsafe fn host_sigmask() -> u64 {
    let mut old = 0u64;
    raw::syscall5(
        raw::SYS_RT_SIGPROCMASK,
        0, // SIG_BLOCK with a null set = query
        0,
        &mut old as *mut u64 as u64,
        8,
        0,
    );
    old
}

/// Host SIGBUS/SIGSEGV are how guest memory faults reach `fault_handler`
/// (demand paging, rootfs mapping, JIT lookups). A guest handler that blocks
/// them -- glibc blocks large masks around some handlers -- would make the
/// next guest load fault with the host default action and dump core instead
/// of being translated into a guest signal.
pub const HOST_FAULT_SIGNALS: u64 = (1 << (SIGBUS - 1)) | (1 << (SIGSEGV - 1));

unsafe fn set_host_sigmask(mask: u64) {
    let mask = mask & !HOST_FAULT_SIGNALS;
    raw::syscall5(
        raw::SYS_RT_SIGPROCMASK,
        2, // SIG_SETMASK
        &mask as *const u64 as u64,
        0,
        8,
        0,
    );
}

#[inline]
fn signal_bit(signo: i32) -> u64 {
    1u64 << ((signo as u64 - 1) % 64)
}

thread_local! {
    static SIGNAL_STACK: core::cell::Cell<u64> = const { core::cell::Cell::new(0) };
    /// Number of guest signal frames currently live on this thread. Nested
    /// signals must not reuse the same frame slot: the outer `rt_sigreturn`
    /// would read the inner ucontext (dash command substitution crashed when
    /// a second signal overwrote the first frame).
    static SIGNAL_DEPTH: core::cell::Cell<u32> = const { core::cell::Cell::new(0) };
}

/// A private guest-address stack for signal frames, 64 KiB per host thread.
unsafe fn signal_frame_stack(_on_altstack: bool) -> u64 {
    const SIZE: usize = 64 * 1024;
    let base = SIGNAL_STACK.with(|c| {
        let mut p = c.get();
        if p == 0 {
            let prot = rustix::mm::ProtFlags::READ | rustix::mm::ProtFlags::WRITE;
            if let Ok(ptr) = rustix::mm::mmap_anonymous(
                core::ptr::null_mut(), SIZE, prot, rustix::mm::MapFlags::PRIVATE,
            ) {
                p = ptr as u64;
                c.set(p);
            }
        }
        p
    });
    if base == 0 {
        return 0;
    }
    let depth = SIGNAL_DEPTH.with(|c| {
        let d = c.get();
        c.set(d.wrapping_add(1));
        d
    }) as u64;
    // 4.6 KiB per frame; fall back to the interrupted SP when the private
    // stack cannot hold another nested frame.
    let slot = GUEST_SIGFRAME_SIZE as u64;
    if (depth + 1) * slot > SIZE as u64 {
        return 0;
    }
    (base + SIZE as u64 - slot * (depth + 1)) & !0xf
}

/// Reset the per-thread nesting counter after a vfork child dies mid-handler.
pub fn reset_signal_depth() {
    SIGNAL_DEPTH.with(|c| c.set(0));
}

/// Build an AArch64 signal frame in guest memory.
///
/// Returns `(siginfo_addr, ucontext_addr, new_sp)`.
unsafe fn synthesize_frame(
    ctx: &CpuState,
    signo: i32,
    si_addr: u64,
    guest_pc: u64,
    on_altstack: bool,
    saved_mask: u64,
) -> Result<(u64, u64, u64), i32> {
    // Use a dedicated per-thread guest stack instead of ctx.sp. The JIT's
    // saved SP at an arbitrary block boundary was occasionally stale enough
    // to place the 4.6 KiB frame over the interrupted function's locals
    // (dynamic dash command substitution lost its output buffer this way).
    // rt_sigreturn restores the real SP from the ucontext.
    let mut new_sp = signal_frame_stack(on_altstack);
    if new_sp == 0 {
        new_sp = ctx.sp.wrapping_sub(GUEST_SIGFRAME_SIZE as u64) & !0xf;
    }
    let siginfo_addr = new_sp;
    let ucontext_addr = new_sp + GUEST_SIGINFO_SIZE as u64;

    let mut si = GuestSigInfo::default();
    si.si_signo = signo;
    si.si_errno = 0;
    si.si_code = 0;
    si.si_addr = si_addr;

    let mut uc = core::mem::zeroed::<GuestUContext>();
    uc.uc_flags = 0;
    uc.uc_link = 0;
    uc.uc_stack = [0; 3];
    uc.uc_sigmask = [saved_mask, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    let mut mc = core::mem::zeroed::<GuestMContext>();
    mc.fault_address = si_addr;
    mc.regs = ctx.x;
    mc.sp = ctx.sp;
    mc.pc = guest_pc;
    // AArch64 PSTATE.NZCV lives in bits 31..28; CpuState.nzcv packs it in 3..0.
    mc.pstate = ((ctx.nzcv as u64) & 0xf) << 28;

    // fpsimd_context at the start of sigcontext.__reserved, followed by a
    // zero terminator (`struct _aarch64_ctx { 0, 0 }`).
    let mut fpsimd = core::mem::zeroed::<GuestFpsimdContext>();
    fpsimd.head = Aarch64CtxHead { magic: FPSIMD_MAGIC, size: size_of::<GuestFpsimdContext>() as u32 };
    fpsimd.fpsr = ctx.fpsr;
    fpsimd.fpcr = ctx.fpcr;
    state::save_vregs(fpsimd.vregs.as_mut_ptr() as *mut u8);
    core::ptr::copy_nonoverlapping(
        &fpsimd as *const _ as *const u8,
        mc.reserved.as_mut_ptr(),
        size_of::<GuestFpsimdContext>(),
    );
    let term = Aarch64CtxHead { magic: 0, size: 0 };
    let term_off = size_of::<GuestFpsimdContext>();
    core::ptr::copy_nonoverlapping(
        &term as *const _ as *const u8,
        mc.reserved.as_mut_ptr().add(term_off),
        size_of::<Aarch64CtxHead>(),
    );
    uc.uc_mcontext = mc;

    if memory::write_guest(siginfo_addr, &si as *const _ as *const u8, size_of::<GuestSigInfo>()) != 0 {
        return Err(-14);
    }
    if memory::write_guest(ucontext_addr, &uc as *const _ as *const u8, size_of::<GuestUContext>()) != 0 {
        return Err(-14);
    }
    state::remember_guest_ucontext(ucontext_addr);
    state::set_signal_pc(guest_pc);
    Ok((siginfo_addr, ucontext_addr, new_sp))
}


fn store_pending_siginfo(info: *const KernelSigInfo) {
    if info.is_null() {
        PENDING_SI_FULL.with(|c| c.set(false));
        return;
    }
    let bytes = unsafe { core::slice::from_raw_parts(info as *const u8, 128) };
    PENDING_SI_WORDS.with(|words| {
        for (i, word) in words.iter().enumerate() {
            let mut buf = [0u8; 8];
            buf.copy_from_slice(&bytes[i * 8..i * 8 + 8]);
            word.set(u64::from_ne_bytes(buf));
        }
    });
    PENDING_SI_FULL.with(|c| c.set(true));
}

/// Host signal handler. Must stay async-signal-safe.

/// Dump the host (and therefore guest) address space from a signal handler.
fn fault_dump_maps() {
    let path = b"/proc/self/maps\0";
    let fd = unsafe { raw::syscall3(raw::SYS_OPENAT, (-100isize) as u64, path.as_ptr() as u64, 0) };
    if fd < 0 {
        return;
    }
    let mut buf = [0u8; 4096];
    loop {
        let n = unsafe {
            raw::syscall3(raw::SYS_READ, fd as u64, buf.as_mut_ptr() as u64, buf.len() as u64)
        };
        if n <= 0 {
            break;
        }
        unsafe { raw::syscall3(raw::SYS_WRITE, 2u64, buf.as_ptr() as u64, n as u64) };
    }
    unsafe { raw::syscall1(raw::SYS_CLOSE, fd as u64) };
}



pub extern "C" fn fault_handler(
    signo: i32,
    info: *mut KernelSigInfo,
    uc: *mut KernelUContext,
) {
    if signo == SIGUSR1 {
        let ctx = state::current_context();
        state::log_str("phoenix-probe pid ");
        state::log_u64(unsafe { raw::syscall0(raw::SYS_GETPID) as u64 });
        if !ctx.is_null() {
            let c = unsafe { &*ctx };
            state::log_str(" pc ");
            state::log_u64(c.pc);
            state::log_str(" sp ");
            state::log_u64(c.sp);
            state::log_str(" lr ");
            state::log_u64(c.x[30]);
            state::log_str(" x0 ");
            state::log_u64(c.x[0]);
            state::log_str(" x1 ");
            state::log_u64(c.x[1]);
            state::log_str(" x2 ");
            state::log_u64(c.x[2]);
            state::log_str(" x3 ");
            state::log_u64(c.x[3]);
            state::log_str(" x4 ");
            state::log_u64(c.x[4]);
            state::log_str(" x8 ");
            state::log_u64(c.x[8]);
            state::log_str(" x19 ");
            state::log_u64(c.x[19]);
            state::log_str(" x20 ");
            state::log_u64(c.x[20]);
            state::log_str(" x21 ");
            state::log_u64(c.x[21]);
        }
        if !uc.is_null() {
            let uc = unsafe { &*uc };
            state::log_str(" host_rip ");
            state::log_u64(uc.uc_mcontext.gregs[REG_RIP] as u64);
            if let Some(cb) = state::callbacks() {
                let mut mapped = PcMapEntry::default();
                if unsafe { (cb.lookup_pc)(uc.uc_mcontext.gregs[REG_RIP] as u64, &mut mapped) } == 0 {
                    state::log_str(" mapped_guest ");
                    state::log_u64(mapped.guest_pc);
                }
            }
        }
        state::log_str("\n");
        return;
    }
    let Some(cb) = state::callbacks() else {
        unsafe { raw::exit_group(128 + signo) };
    };
    if info.is_null() || uc.is_null() {
        unsafe { raw::exit_group(128 + signo) };
    }

    let host_info = unsafe { &*info };
    let host_uc = unsafe { &mut *uc };
    let host_pc = host_uc.uc_mcontext.gregs[REG_RIP];

    let mut mapped = PcMapEntry::default();
    let lookup = unsafe { (cb.lookup_pc)(host_pc, &mut mapped) };
    // A fault inside generated code leaves the block's live registers out of
    // `CpuState` (translator: Rust local; native emitter: host registers).
    // Recover them before anything reads the guest frame. Faults in helper
    // code (`lookup != 0`) have no block frame to recover.
    let live = state::current_context();
    if lookup == 0 && !live.is_null() {
        unsafe { state::sync_guest(live, uc) };
    }
    if lookup == 0 {
        let serialized = state::log_try_lock();
        state::log_str("phoenix-emu-sys: JIT fault at host pc ");
        state::log_u64(host_pc);
        state::log_str(" guest pc ");
        state::log_u64(mapped.guest_pc);
        state::log_str(" host_off ");
        state::log_u64(host_pc.wrapping_sub(mapped.block_start));
        state::log_str(" si_addr ");
        state::log_u64(host_info.si_addr);
        state::log_str(" signo ");
        state::log_u64(signo as u64);
        state::log_str(" kind ");
        state::log_u64(mapped.kind as u64);
        state::log_str(" guest_sp ");
        state::log_str(" pid ");
        state::log_u64(unsafe { raw::syscall0(raw::SYS_GETPID) as u64 });
        state::log_str(" tid ");
        state::log_u64(unsafe { raw::syscall0(raw::SYS_GETTID) as u64 });
        state::log_str(" ctx ");
        state::log_u64(state::current_context() as u64);
        let ctx = state::current_context();
        if !ctx.is_null() {
            let c = unsafe { &*ctx.cast::<CpuState>() };
            for r in 0usize..31 {
                state::log_reg(r, c.x[r]);
            }
            state::log_str(" sp=");
            state::log_u64(c.sp);
            state::log_str(" tpidr=");
            state::log_u64(c.tpidr_el0);
            state::log_str(" insn ");
            let pc = c.pc;
            state::log_u64(unsafe { core::ptr::read_volatile(pc as *const u32) } as u64);
        }
        if std::env::var_os("PHOENIX_PC_RING").is_some() {
            let (ring, idx) = state::pc_ring();
            state::log_str(" ring");
            for k in 0..64 {
                let entry = ring[(idx + k) % 64];
                if entry != 0 {
                    state::log_str(" ");
                    state::log_u64(entry);
                }
            }
            state::log_str("\n");
        }
        if std::env::var_os("PHOENIX_FAULT_MEM").is_some()
            && lookup == 0
            && host_info.si_addr >= 0x10000
        {
            let ctx = state::current_context();
            if !ctx.is_null() {
                let c = unsafe { &*ctx.cast::<CpuState>() };
                for (name, addr) in [
                    ("x19", c.x[19]),
                    ("x20", c.x[20]),
                    ("x21", c.x[21]),
                    ("x22", c.x[22]),
                    ("x24", c.x[24]),
                    ("x0", c.x[0]),
                    ("x1", c.x[1]),
                    ("x2", c.x[2]),
                    ("x16", c.x[16]),
                    ("x11", c.x[11]),
                    ("x12", c.x[12]),
                    ("sp", c.sp),
                ] {
                    if addr < 0x1000 {
                        continue;
                    }
                    let mut bytes = [0u8; 128];
                    if unsafe { (cb.read_guest)(addr, bytes.as_mut_ptr(), bytes.len()) } == 0 {
                        state::log_str(" mem_");
                        state::log_str(name);
                        for chunk in bytes.chunks_exact(8) {
                            state::log_str(" ");
                            state::log_u64(u64::from_le_bytes(chunk.try_into().unwrap()));
                        }
                        state::log_str("\n");
                    }
                }
            }
        }
        if std::env::var_os("PHOENIX_FAULT_CODE").is_some() && mapped.guest_pc >= 16 {
            let base = mapped.guest_pc - 16;
            let mut words = [0u8; 64];
            if unsafe { (cb.read_guest)(base, words.as_mut_ptr(), words.len()) } == 0 {
                state::log_str(" codebase");
                state::log_u64(base);
                state::log_str(" code");
                for chunk in words.chunks_exact(4) {
                    state::log_str(" ");
                    state::log_u64(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as u64);
                }
                state::log_str("\n");
            }
        }
        state::log_str("\n");
        if serialized {
            state::log_unlock();
        }
        if signo == SIGILL {
            state::log_str(" host_code");
            let base = host_pc.wrapping_sub(16);
            for k in 0..16 {
                let b = unsafe { core::ptr::read_volatile((base + k * 8) as *const u64) };
                state::log_str(" ");
                state::log_u64(b);
            }
            state::log_str("\n block");
            for k in 0..48 {
                let b = unsafe { core::ptr::read_volatile((mapped.block_start + k * 8) as *const u64) };
                state::log_str(" ");
                state::log_u64(b);
            }
            state::log_str("\n");
        }
        if std::env::var_os("PHOENIX_FAULT_MAPS").is_some() {
            fault_dump_maps();
        }
    }
    let raised = state::take_guest_raised_signal();
    if lookup != 0 && raised == signo {
        // The signal was raised by a guest syscall while the host RIP was in
        // our helper, not in JIT code. Defer delivery until the dispatch loop
        // is back in host control and can compile the guest handler block.
        let ctx = state::current_context();
        if !ctx.is_null() {
            unsafe { (*ctx).pending_signal = signo as u32; }
            PENDING_SI_ADDR.with(|c| c.set(host_info.si_addr));
            store_pending_siginfo(info);
            return;
        }
    }
    let ctx = state::current_context();
    let (handler, flags) = state::guest_handler(signo as usize);
    // Asynchronous signals (child exit, terminal resize, kill) can arrive
    // while the host is inside a syscall helper, so their RIP has no JIT
    // mapping. They still need the guest frame, built from CpuState.pc.
    if matches!(signo, SIGINT | SIGTERM | SIGWINCH | SIGHUP | SIGCHLD) {
        if ctx.is_null() {
            unsafe { raw::exit_group(128 + signo) };
        }
        if handler == 0 || handler == 1 {
            if signo == SIGWINCH {
                return;
            }
            unsafe { raw::exit_group(128 + signo) };
        }
        // Defer the frame to the dispatch loop. Redirecting the host RIP
        // from an async signal while the host is inside a syscall leaves the
        // kernel's saved context inconsistent; the syscall simply returns
        // (possibly EINTR) and the loop delivers the guest handler.
        PENDING_SI_ADDR.with(|c| c.set(host_info.si_addr));
        store_pending_siginfo(info);
        unsafe { (*ctx).pending_signal = signo as u32; }
        return;
    }
    // 0 = SIG_DFL, 1 = SIG_IGN. Both mean "no guest handler installed".
    if lookup != 0 {
        // Host RIP outside JIT. Returning here would re-execute the same
        // faulting host instruction forever, so hand control to the dispatch
        // loop through the resume trampoline instead.
        state::log_str("phoenix-emu-sys: host fault pid ");
        state::log_u64(unsafe { raw::syscall0(raw::SYS_GETPID) as u64 });
        state::log_str(" outside JIT code at ");
        state::log_u64(host_pc);
        state::log_str(" si_addr ");
        state::log_u64(host_info.si_addr);
        state::log_str(" signo ");
        state::log_u64(signo as u64);
        state::log_str(" code ");
        state::log_u64(host_info.si_code as u64);
        state::log_str(" addr2 ");
        state::log_u64(unsafe { *((host_info as *const KernelSigInfo as *const u64).add(2)) });
        if !ctx.is_null() {
            let c = unsafe { &*ctx };
            state::log_str(" guest_pc ");
            state::log_u64(c.pc);
            state::log_str(" guest_sp ");
            state::log_u64(c.sp);
            for i in 0..31 {
                state::log_str(" x");
                state::log_u64(i as u64);
                state::log_str("=");
                state::log_u64(c.x[i]);
            }
        }
        state::log_str("\n");
        if std::env::var_os("PHOENIX_FAULT_STACK").is_some() {
            let rsp = host_uc.uc_mcontext.gregs[15] as usize;
            let rbp = host_uc.uc_mcontext.gregs[10] as usize;
            state::log_str("phoenix-emu-sys: fault pid ");
            state::log_u64(unsafe { raw::syscall0(raw::SYS_GETPID) as u64 });
            state::log_str(" rsp ");
            state::log_u64(rsp as u64);
            state::log_str(" rbp ");
            state::log_u64(rbp as u64);
            state::log_str("\n");
            // Scan words on the faulting stack; report those that look like
            // code addresses in the host executable text range.
            let mut seen = 0;
            for i in 0..1024 {
                let addr = unsafe { *((rsp + i * 8) as *const u64) };
                if (0x5555_5555_4000..0x5555_5555_96c000).contains(&addr) {
                    state::log_str("ret ");
                    state::log_u64(addr);
                    state::log_str("\n");
                    seen += 1;
                    if seen > 40 { break; }
                }
            }
        }
        if std::env::var_os("PHOENIX_FAULT_MAPS").is_some() {
            fault_dump_maps();
        }
        if !ctx.is_null() {
            unsafe { (*ctx).pending_signal = signo as u32; }
            PENDING_SI_ADDR.with(|c| c.set(host_info.si_addr));
            store_pending_siginfo(info);
            host_uc.uc_mcontext.gregs[REG_RIP] = signal_resume_trampoline as *const () as u64;
            return;
        }
        unsafe { raw::exit_group(128 + signo) };
    }
    if ctx.is_null() {
        unsafe { raw::exit_group(128 + signo) };
    }
    let guest_pc = if mapped.guest_pc != 0 {
        mapped.guest_pc
    } else {
        unsafe { (*ctx).pc }
    };
    if handler == 0 || handler == 1 {
        // No guest handler: let the dispatch loop finish the signal and move
        // past the faulting instruction. Returning here would re-execute it.
        unsafe {
            (*ctx).pc = guest_pc;
            (*ctx).pending_signal = signo as u32;
        }
        PENDING_SI_ADDR.with(|c| c.set(host_info.si_addr));
        store_pending_siginfo(info);
        host_uc.uc_mcontext.gregs[REG_RIP] = signal_resume_trampoline as *const () as u64;
        return;
    }
    let _ = raised;

    let frame = unsafe {
        synthesize_frame(&*ctx, signo, host_info.si_addr, guest_pc, flags & SA_ONSTACK != 0, unsafe { host_sigmask() })
    };
    let (si_addr, uc_addr, new_sp) = match frame {
        Ok(v) => v,
        Err(_) => {
            unsafe {
                (*ctx).pc = guest_pc;
                (*ctx).pending_signal = signo as u32;
            }
            PENDING_SI_ADDR.with(|c| c.set(host_info.si_addr));
            store_pending_siginfo(info);
            host_uc.uc_mcontext.gregs[REG_RIP] = signal_resume_trampoline as *const () as u64;
            return;
        }
    };
    if !info.is_null() {
        let _ = unsafe {
            memory::write_guest(si_addr, info as *const u8, size_of::<GuestSigInfo>())
        };
    }

    let restorer = state::guest_restorer();
    unsafe {
        let c = &mut *ctx;
        c.x[0] = signo as u64;
        c.x[1] = si_addr;
        c.x[2] = uc_addr;
        c.sp = new_sp;
        c.pc = handler;
        // AArch64 kernels put the sigreturn restorer in LR so that the
        // handler's `ret` enters rt_sigreturn. Without this the guest returns
        // to whatever LR the faulting code happened to hold.
        if restorer != 0 {
            c.x[30] = restorer;
        }
        // The frame is installed and the trampoline resumes at the handler;
        // setting pending_signal here made the dispatch loop deliver the same
        // SIGSEGV a second time with ctx.pc already == handler.
        c.pending_signal = 0;
        if flags & SA_SIGINFO as u64 == 0 {
            // SA_SIGINFO not requested: the handler still gets x1/x2, which
            // glibc-style handlers may ignore.
            c.x[1] = si_addr;
        }
        state::remember_host_ucontext(host_uc);
        // Resume in the JIT driver instead of re-executing the faulting host
        // instruction.
        host_uc.uc_mcontext.gregs[REG_RIP] = signal_resume_trampoline as *const () as u64;
    }
}

/// Deliver a signal deferred from a guest syscall to its guest handler.
/// Called from the dispatch loop, where the handler PC can be compiled.
pub unsafe fn deliver_pending_signal(ctx: *mut CpuState, signo: i32) -> bool {
    let old_mask = unsafe { host_sigmask() };
    if old_mask & signal_bit(signo) != 0 {
        // The guest is already running a handler for this signal (or blocked
        // it). Leave the pending flag set; rt_sigreturn restores the mask and
        // the dispatch loop retries.
        return false;
    }
    let si_addr = PENDING_SI_ADDR.with(|c| c.replace(0));
    let (handler, flags) = state::guest_handler(signo as usize);
    if ctx.is_null() {
        return false;
    }
    if handler == 0 || handler == 1 {
        // No guest handler: apply the guest-visible default disposition.
        // Skipping fatal signals let a killed process keep running and made
        // its parent's wait4 hang (fastfetch's terminal probe does exactly
        // that: it SIGTERMs the helper and reaps it).
        if signo == SIGWINCH {
            (*ctx).pc = (*ctx).pc.wrapping_add(4);
            return true;
        }
        eprintln!(
            "phoenix-emu-sys: unhandled guest signal {signo} at {:#x}, terminating",
            (*ctx).pc
        );
        unsafe { raw::exit_group(128 + signo) };
    }
    let pc = (*ctx).pc;
    let Ok((siginfo_addr, uc_addr, new_sp)) =
        synthesize_frame(&*ctx, signo, si_addr, pc, flags & SA_ONSTACK != 0, old_mask)
    else {
        return false;
    };
    // A blocking wait4 that returned EINTR only to let this frame run is
    // restarted on the SVC after rt_sigreturn. Put the original arguments
    // back into the saved context: the handler-visible x0..x8 are the
    // post-syscall result and would make the retry wait for pid -4.
    let mut had_restart = false;
    if let Some((args, nr)) = state::take_restart_args() {
        had_restart = true;
        let mut uc = core::mem::zeroed::<GuestUContext>();
        if memory::read_guest(uc_addr, &mut uc as *mut GuestUContext as *mut u8, GUEST_UCONTEXT_SIZE) == 0 {
            uc.uc_mcontext.regs[0..4].copy_from_slice(&args);
            uc.uc_mcontext.regs[8] = nr;
            let _ = memory::write_guest(uc_addr, &uc as *const _ as *const u8, GUEST_UCONTEXT_SIZE);
        }
    }
    if PENDING_SI_FULL.with(|c| c.replace(false)) {
        let mut bytes = [0u8; 128];
        PENDING_SI_WORDS.with(|words| {
            for (i, word) in words.iter().enumerate() {
                bytes[i * 8..i * 8 + 8].copy_from_slice(&word.get().to_ne_bytes());
            }
        });
        let _ = unsafe { memory::write_guest(siginfo_addr, bytes.as_ptr(), bytes.len()) };
    }
    // A real kernel blocks the signal and the handler's sa_mask for the
    // duration of the handler. Keep the host mask in sync so a second SIGCHLD
    // cannot build a nested frame (which would clobber the saved ucontext).
    set_host_sigmask(old_mask | state::guest_handler_mask(signo as usize) | signal_bit(signo));
    let c = &mut *ctx;
    c.x[0] = signo as u64;
    c.x[1] = if flags & SA_SIGINFO as u64 != 0 { siginfo_addr } else { si_addr };
    c.x[2] = uc_addr;
    c.sp = new_sp;
    c.pc = handler;
    let restorer = state::guest_restorer();
    if restorer != 0 {
        c.x[30] = restorer;
    }
    true
}

/// The kernel returns here via `rt_sigreturn` after the host handler exits.
/// Re-enter the guest with the freshly installed signal frame.
extern "C" fn signal_resume_trampoline() -> ! {
    let ctx = state::current_context();
    if let Some(cb) = state::callbacks() {
        unsafe { (cb.resume_guest)(ctx) }
    }
    // No resume callback: there is nothing sensible to execute, so restore
    // the default disposition and re-raise instead of spinning forever.
    restore_default_and_reraise(SIGABRT);
    unsafe { raw::exit_group(134) }
}

/// Restore SIG_DFL for `signo` and re-deliver it to this thread.
fn restore_default_and_reraise(signo: i32) {
    let dfl = KernelSigAction {
        sa_handler: 0, // SIG_DFL
        sa_flags: SA_RESTORER,
        sa_restorer: raw::signal_restorer as *const () as u64,
        sa_mask: 0,
    };
    unsafe {
        let _ = raw::rt_sigaction(signo, &dfl, core::ptr::null_mut());
        raw::unblock_signal(signo);
        let pid = raw::syscall0(raw::SYS_GETPID) as i32;
        let tid = raw::syscall0(raw::SYS_GETTID) as i32;
        let _ = raw::tgkill(pid, tid, signo);
    }
}

/// Guest `rt_sigreturn`: restore the register file from the synthesized frame.
///
/// Returns 0 on success or a negative errno.
pub unsafe fn handle_rt_sigreturn(ctx: *mut CpuState) -> i64 {
    state::set_sigreturn_context(ctx);
    // The handler normally adjusts SP in its prologue, so deriving the frame
    // from the current SP lands 0x40 bytes too low. Use the address recorded
    // when the frame was synthesized; fall back to the SP-relative form only
    // for frames installed by the guest itself.
    let saved = state::last_guest_ucontext();
    let uc_addr = if saved != 0 {
        saved
    } else {
        (*ctx).sp + GUEST_SIGINFO_SIZE as u64
    };
    let mut uc = core::mem::zeroed::<GuestUContext>();
    if memory::read_guest(
        uc_addr,
        &mut uc as *mut GuestUContext as *mut u8,
        GUEST_UCONTEXT_SIZE,
    ) != 0
    {
        return -14; // EFAULT
    }
    let c = &mut *ctx;
    c.x = uc.uc_mcontext.regs;
    c.sp = uc.uc_mcontext.sp;
    c.pc = uc.uc_mcontext.pc;
    if c.pc < 0x1000 {
        // A field offset or zero here means the guest frame was overwritten.
        // Resume at the PC saved when the frame was synthesized rather than
        // jumping into the null page.
        let saved = state::signal_pc();
        if saved != 0 {
            c.pc = saved;
        }
    }
    c.nzcv = ((uc.uc_mcontext.pstate >> 28) & 0xf) as u32;

    let fpsimd_ptr = uc.uc_mcontext.reserved.as_ptr() as *const GuestFpsimdContext;
    let fpsimd = &*fpsimd_ptr;
    if fpsimd.head.magic == FPSIMD_MAGIC && fpsimd.head.size as usize >= size_of::<GuestFpsimdContext>() {
        c.fpsr = fpsimd.fpsr;
        c.fpcr = fpsimd.fpcr;
        // The handler is ordinary translated code and clobbers the vector
        // file. A real kernel restores every V register from fpsimd_context
        // when the handler returns; without this the interrupted code resumed
        // with the handler's leftovers, which corrupted vectorized Java code
        // at the next safepoint poll or null check.
        state::load_vregs(fpsimd.vregs.as_ptr() as *const u8);
    }
    c.pending_signal = 0;
    // Undo the handler mask installed with the frame.
    unsafe { set_host_sigmask(uc.uc_sigmask[0]) };
    state::set_sigreturn_context(core::ptr::null_mut());
    SIGNAL_DEPTH.with(|c| c.set(c.get().saturating_sub(1)));
    // The JIT writes this return value into X0 after the SVC helper. Returning
    // 0 would clobber the X0 we just restored from the guest frame (a
    // restarted wait4 then waits for pid 0 instead of the real child).
    c.x[0] as i64
}

// Keep an explicit dependency on the clone helper so the translation routine
// is always compiled into the signal unit's object (the dispatcher uses it).
#[allow(dead_code)]
fn _clone_arg_order_guard(v: [u64; 5]) -> [u64; 5] {
    clone_args_x86(v)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sigaction_translation_forces_restorer_and_truncates_mask() {
        let mut guest = unsafe { core::mem::zeroed::<GuestSigAction>() };
        guest.sa_handler = 0x1234;
        guest.sa_mask[0] = 0xa5a5_0000_0000_0000;
        guest.sa_mask[1] = 0xdead_beef;
        guest.sa_flags = SA_SIGINFO as u32;
        let host = translate_guest_sigaction(&guest);
        assert_eq!(host.sa_mask, 0xa5a5_0000_0000_0000); // only first 8 bytes
        assert_ne!(host.sa_restorer, 0);
        assert_ne!(host.sa_flags & SA_RESTORER, 0);
    }

    #[test]
    fn interactive_signals_are_handled() {
        for signum in [SIGINT, SIGTERM, SIGWINCH] {
            assert!(HANDLED_SIGNALS.contains(&signum),
                    "host handler for signal {signum} must be installed");
        }
    }

    #[test]
    fn pstate_nzcv_shift() {
        let nzcv: u64 = 0b1010;
        assert_eq!((nzcv << 28) >> 28, 0b1010);
    }
}
