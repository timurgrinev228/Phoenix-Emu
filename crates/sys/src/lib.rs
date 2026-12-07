//! `sys` — Linux system-call, signal and device-ioctl bridge for the
//! pure-Rust AArch64 → x86-64 user-mode runner.
//!
//! # What lives here
//! * [`dispatch`] — AArch64 `svc` dispatcher. Errors are returned as negative
//!   errno in X0; `CpuState.nzcv` is never the error channel (AArch64 Linux has
//!   no carry-flag error convention).
//! * [`install_handlers`] — raw-`sigaction` handlers for SIGSEGV/SIGBUS/SIGILL/
//!   SIGFPE/SIGABRT. Faults in JIT code are turned into guest signal frames.
//! * [`set_gs_base`] — raw `arch_prctl(ARCH_SET_GS)` for JIT register spills.
//! * [`FlatGuestMemory`] — a flat anonymous-mmap guest address space.
//! * execve rewriting for AArch64 ELFs and an x86-only nested-KVM ioctl bridge.
//!
//! No `libc` crate and no C compiler are used. Everything that rustix does
//! not wrap (`rt_sigaction`, `arch_prctl`, `rt_sigreturn`, `epoll`, `futex`,
//! `ioctl`) is implemented with `core::arch::asm!` `syscall` instructions in
//! [`raw`].

#![allow(clippy::missing_safety_doc)]

#[cfg(not(target_os = "linux"))]
compile_error!("phoenix-emu-sys only supports Linux");
#[cfg(not(target_arch = "x86_64"))]
compile_error!("phoenix-emu-sys requires an x86_64 host (syscall inline asm)");

extern crate alloc;

pub mod exec;
pub mod kvm;
pub mod layout;
pub mod memory;
pub mod raw;
pub mod signal;
pub mod state;
pub mod syscalls;

pub use exec::{handle_exec, is_aarch64_elf, ARGV_ENV, ENVP_ENV};
pub use kvm::{forward_ioctl, is_drm_request, is_kvm_request, kvm_create_vm, EOPNOTSUPP, ENOTSUP, KVM_CREATE_VM};
pub use memory::{in_range, FlatGuestMemory};
pub use signal::{
    handle_rt_sigreturn, install_handlers, translate_guest_sigaction, HANDLED_SIGNALS,
};
pub use state::{
    guest_handler, set_callbacks, set_current_context, set_guest_arch, set_guest_handler, GuestArch,
    HostCallbacks, PcMapEntry,
};
pub use syscalls::{dispatch, map_syscall, note_main_tid, set_guest_brk_base, set_guest_process_info, set_guest_stack_range, SyscallAction};

// Re-export the kernel structures under the names used in the task statement.
pub use layout::{
    GuestEpollEvent, GuestFpsimdContext, GuestMContext, GuestSigAction, GuestSigInfo, GuestStat,
    GuestUContext, KernelMContext, KernelSigAction, KernelSigInfo, KernelUContext,
};

use ir::{CpuState, Fault};

/// Errors produced by this crate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SysError {
    /// Positive Linux errno value.
    Errno(i32),
    /// The requested operation is not implemented on this architecture.
    Unsupported(&'static str),
    /// Invalid argument.
    InvalidArgument,
    /// A guest-memory fault.
    Fault(Fault),
}

impl From<rustix::io::Errno> for SysError {
    fn from(e: rustix::io::Errno) -> Self {
        SysError::Errno(e.raw_os_error())
    }
}

impl From<Fault> for SysError {
    fn from(f: Fault) -> Self {
        SysError::Fault(f)
    }
}

impl From<SysError> for i64 {
    fn from(e: SysError) -> Self {
        match e {
            SysError::Errno(n) => -(n as i64),
            SysError::Unsupported(_) => -38, // ENOSYS
            SysError::InvalidArgument => -22, // EINVAL
            SysError::Fault(_) => -14, // EFAULT
        }
    }
}

/// Set the host `GS` base to `ctx`, so the JIT can access spilled guest
/// registers as `gs:[offset_of!(CpuState, ..)]`.
///
/// Uses the raw `arch_prctl(ARCH_SET_GS, addr)` syscall (number 158 on
/// x86-64). `ARCH_SET_GS` is `0x1003`.
///
/// # Safety
/// `ctx` must outlive every JIT access through `GS`; moving or dropping it
/// before the JIT is finished is undefined behavior.
pub unsafe fn set_gs_base(ctx: &CpuState) -> Result<(), SysError> {
    let addr = ctx as *const CpuState as u64;

    // Some kernels reject ARCH_SET_GS with EFAULT even for a valid userspace
    // address. FSGSBASE lets us set the base from ring 3 without a syscall.
    if raw::has_fsgsbase() {
        raw::wrgsbase(addr);
        if raw::rdgsbase() == addr {
            state::note_gs_base_usable();
            return Ok(());
        }
    }

    let ret = raw::arch_prctl(raw::ARCH_SET_GS, addr);
    if raw::errno_raw(ret) == 0 {
        Ok(())
    } else {
        Err(SysError::Errno(raw::errno_raw(ret)))
    }
}

/// Set `GS` base to an arbitrary host address (used by thread-local JIT
/// contexts that do not store a bare `CpuState` at offset 0).
///
/// # Safety
/// The address must remain valid for the lifetime of JIT execution.
pub unsafe fn set_gs_base_raw(addr: u64) -> Result<(), SysError> {
    let ret = raw::arch_prctl(raw::ARCH_SET_GS, addr);
    if raw::errno_raw(ret) == 0 {
        Ok(())
    } else {
        Err(SysError::Errno(raw::errno_raw(ret)))
    }
}

/// Log a message through the registered host callback or raw `write(2, ...)`.
pub fn log(msg: &str) {
    state::log_str(msg);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn error_to_errno() {
        assert_eq!(i64::from(SysError::Errno(2)), -2);
        assert_eq!(i64::from(SysError::Unsupported("kvm")), -38);
        assert_eq!(i64::from(SysError::InvalidArgument), -22);
    }

    #[test]
    fn gs_constant() {
        assert_eq!(raw::ARCH_SET_GS, 0x1003);
        assert_eq!(raw::SYS_ARCH_PRCTL, 158);
    }
}
