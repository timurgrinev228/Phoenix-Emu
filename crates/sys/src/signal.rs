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
use core::sync::atomic::{AtomicU64, Ordering};

static PENDING_SI_ADDR: AtomicU64 = AtomicU64::new(0);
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
    for &signum in &HANDLED_SIGNALS {
        let ret = unsafe { raw::rt_sigaction(signum, &action, core::ptr::null_mut()) };
        let errno = raw::errno_raw(ret);
        if errno > 0 {
            return Err(crate::SysError::Errno(errno));
        }
    }
    Ok(())
}

/// Translate a guest (glibc-shaped) AArch64 `sigaction` into the host kernel
/// structure. The guest mask is 128 bytes, the host mask is 8 bytes; the guest
/// handler/restorer must be replaced with ours for SA_RESTORER to work.
pub fn translate_guest_sigaction(g: &GuestSigAction) -> KernelSigAction {
    // The guest's restorer is where AArch64 kernels send X30 on handler entry.
    // Remember it so the synthetic frame gives the guest handler a valid `ret`.
    state::set_guest_restorer(g.sa_restorer);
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

/// Build an AArch64 signal frame in guest memory.
///
/// Returns `(siginfo_addr, ucontext_addr, new_sp)`.
unsafe fn synthesize_frame(
    ctx: &CpuState,
    signo: i32,
    si_addr: u64,
    guest_pc: u64,
    on_altstack: bool,
) -> Result<(u64, u64, u64), i32> {
    let new_sp = if on_altstack {
        let (alt_sp, alt_size) = state::altstack();
        if alt_sp != 0 && alt_size >= GUEST_SIGFRAME_SIZE as u64 {
            (alt_sp + alt_size - GUEST_SIGFRAME_SIZE as u64) & !0xf
        } else {
            ctx.sp.wrapping_sub(GUEST_SIGFRAME_SIZE as u64) & !0xf
        }
    } else {
        ctx.sp.wrapping_sub(GUEST_SIGFRAME_SIZE as u64) & !0xf
    };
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
    uc.uc_sigmask = [0; 16];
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
    Ok((siginfo_addr, ucontext_addr, new_sp))
}

/// Raw, callback-independent record of a fault that arrives before any guest
/// context is available. Uses only syscalls and stack buffers.
unsafe fn silent_dump(sig: i32, info: *mut KernelSigInfo, uc: *mut KernelUContext) {
    let path = b"/dev/null\0";
    let fd: i64;
    unsafe {
        core::arch::asm!(
            "syscall", inlateout("rax") 257isize => fd,
            in("rdi") -100isize, in("rsi") path.as_ptr(),
            in("rdx") (1i32 | 64 | 512) as usize, in("r10") 0o600usize,
            lateout("rcx") _, lateout("r11") _);
    }
    if fd < 0 { return; }
    let (code, addr) = if info.is_null() {
        (0u64, 0u64)
    } else {
        unsafe { ((*info).si_code as u64, (*info).si_addr) }
    };
    let (rip, rsp, r14, r15) = if uc.is_null() {
        (0u64, 0u64, 0u64, 0u64)
    } else {
        let g = unsafe { &(*uc).uc_mcontext.gregs };
        (g[REG_RIP] as u64, g[15] as u64, g[6] as u64, g[7] as u64)
    };
    let tid: i64;
    unsafe {
        core::arch::asm!("syscall", inlateout("rax") 186isize => tid,
            lateout("rcx") _, lateout("r11") _);
    }
    let mut guest_pc = 0u64;
    if let Some(cb) = state::callbacks() {
        let mut m = PcMapEntry::default();
        if unsafe { (cb.lookup_pc)(rip, &mut m) } == 0 {
            guest_pc = m.guest_pc;
        }
    }
    let mut line = [b'0'; 1024];
    let mut len = 0usize;
    for (tag, v) in [
        (b" sig ".as_slice(), sig as u64), (b" code ".as_slice(), code),
        (b" addr ".as_slice(), addr), (b" rip ".as_slice(), rip),
        (b" rsp ".as_slice(), rsp), (b" r14 ".as_slice(), r14),
        (b" r15 ".as_slice(), r15), (b" tid ".as_slice(), tid as u64),
        (b" gpc ".as_slice(), guest_pc),
    ] {
        for &b in tag { line[len] = b; len += 1; }
        let mut d = [b'0'; 16];
        let mut n = 0usize;
        let mut x = v;
        while x != 0 { d[n] = b"0123456789abcdef"[(x & 15) as usize]; n += 1; x >>= 4; }
        if n == 0 { n = 1; }
        while n > 0 { n -= 1; line[len] = d[n]; len += 1; }
    }
    if !uc.is_null() {
        line[len] = b' '; len += 1;
        let g = unsafe { &(*uc).uc_mcontext.gregs };
        for i in 0..17usize {
            let mut d = [b'0'; 16];
            let mut n = 0usize;
            let mut x = g[i] as u64;
            while x != 0 { d[n] = b"0123456789abcdef"[(x & 15) as usize]; n += 1; x >>= 4; }
            if n == 0 { n = 1; }
            while n > 0 { n -= 1; line[len] = d[n]; len += 1; }
            line[len] = b' '; len += 1;
        }
    }
    line[len] = b'\n'; len += 1;
    unsafe {
        core::arch::asm!("syscall", inlateout("rax") 1isize => _,
            in("rdi") fd as usize, in("rsi") line.as_ptr(), in("rdx") len,
            lateout("rcx") _, lateout("r11") _);
        core::arch::asm!("syscall", inlateout("rax") 3isize => _,
            in("rdi") fd as usize, lateout("rcx") _, lateout("r11") _);
    }
}

/// Host signal handler. Must stay async-signal-safe.
pub extern "C" fn fault_handler(
    signo: i32,
    info: *mut KernelSigInfo,
    uc: *mut KernelUContext,
) {
    unsafe { silent_dump(signo, info, uc) };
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
    if lookup == 0 {
        state::log_str("phoenix-emu-sys: JIT fault at host pc ");
        state::log_u64(host_pc);
        state::log_str(" guest pc ");
        state::log_u64(mapped.guest_pc);
        state::log_str(" si_addr ");
        state::log_u64(host_info.si_addr);
        state::log_str(" guest_sp ");
        let ctx = state::current_context();
        state::log_u64(if ctx.is_null() { 0 } else { unsafe { (*ctx).sp } });
        state::log_str("\n");
    }
    let raised = state::take_guest_raised_signal();
    if lookup != 0 && raised == signo {
        // The signal was raised by a guest syscall while the host RIP was in
        // our helper, not in JIT code. Defer delivery until the dispatch loop
        // is back in host control and can compile the guest handler block.
        let ctx = state::current_context();
        if !ctx.is_null() {
            unsafe { (*ctx).pending_signal = signo as u32; }
            PENDING_SI_ADDR.store(host_info.si_addr, Ordering::Release);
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
        let c = unsafe { &*ctx };
        let guest_pc = c.pc;
        let (si_addr, uc_addr, new_sp) = match unsafe {
            synthesize_frame(c, signo, host_info.si_addr, guest_pc, flags & SA_ONSTACK != 0)
        } {
            Ok(v) => v,
            Err(_) => return,
        };
        // Keep the kernel's si_pid/si_uid/si_status for SIGCHLD.
        if !info.is_null() {
            let _ = unsafe {
                memory::write_guest(si_addr, info as *const u8, size_of::<GuestSigInfo>())
            };
        }
        let restorer = state::guest_restorer();
        unsafe {
            let c = &mut *ctx;
            c.x[0] = signo as u64;
            c.x[1] = if flags & SA_SIGINFO as u64 != 0 { si_addr } else { host_info.si_addr };
            c.x[2] = uc_addr;
            c.sp = new_sp;
            c.pc = handler;
            if restorer != 0 {
                c.x[30] = restorer;
            }
            state::remember_host_ucontext(host_uc);
            host_uc.uc_mcontext.gregs[REG_RIP] = signal_resume_trampoline as *const () as u64;
        }
        return;
    }
    // 0 = SIG_DFL, 1 = SIG_IGN. Both mean "no guest handler installed".
    if lookup != 0 {
        // Host RIP outside JIT. Returning here would re-execute the same
        // faulting host instruction forever, so hand control to the dispatch
        // loop through the resume trampoline instead.
        state::log_str("phoenix-emu-sys: host fault outside JIT code at ");
        state::log_u64(host_pc);
        state::log_str(" si_addr ");
        state::log_u64(host_info.si_addr);
        state::log_str(" signo ");
        state::log_u64(signo as u64);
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
        if !ctx.is_null() {
            unsafe { (*ctx).pending_signal = signo as u32; }
            PENDING_SI_ADDR.store(host_info.si_addr, Ordering::Release);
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
        PENDING_SI_ADDR.store(host_info.si_addr, Ordering::Release);
        host_uc.uc_mcontext.gregs[REG_RIP] = signal_resume_trampoline as *const () as u64;
        return;
    }
    let _ = raised;

    let frame = unsafe {
        synthesize_frame(&*ctx, signo, host_info.si_addr, guest_pc, flags & SA_ONSTACK != 0)
    };
    let (si_addr, uc_addr, new_sp) = match frame {
        Ok(v) => v,
        Err(_) => {
            unsafe {
                (*ctx).pc = guest_pc;
                (*ctx).pending_signal = signo as u32;
            }
            PENDING_SI_ADDR.store(host_info.si_addr, Ordering::Release);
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
        c.pending_signal = signo as u32;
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
    let si_addr = PENDING_SI_ADDR.swap(0, Ordering::AcqRel);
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
        synthesize_frame(&*ctx, signo, si_addr, pc, flags & SA_ONSTACK != 0)
    else {
        return false;
    };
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
    c.nzcv = ((uc.uc_mcontext.pstate >> 28) & 0xf) as u32;

    let fpsimd_ptr = uc.uc_mcontext.reserved.as_ptr() as *const GuestFpsimdContext;
    let fpsimd = &*fpsimd_ptr;
    if fpsimd.head.magic == FPSIMD_MAGIC && fpsimd.head.size as usize >= size_of::<GuestFpsimdContext>() {
        c.fpsr = fpsimd.fpsr;
        c.fpcr = fpsimd.fpcr;
    }
    c.pending_signal = 0;
    state::set_sigreturn_context(core::ptr::null_mut());
    0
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
