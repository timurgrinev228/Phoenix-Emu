//! ABI structures with **different layouts** on AArch64 (guest) and x86-64
//! (host). Every size/offset below was verified against GCC/glibc headers for
//! both architectures (`aarch64-linux-gnu-gcc` + qemu), and is enforced with
//! compile-time assertions.
//!
//! * `GuestKernelSigAction` — the AArch64 kernel `struct sigaction` (32 bytes,
//!                            8-byte mask) actually passed to `rt_sigaction`.
//!                            glibc converts its own 152-byte `GuestSigAction`
//!                            to this layout before the syscall.
//! * `GuestSigAction`   — glibc AArch64 `struct sigaction` (152 bytes), used by
//!                        the signal-frame translator, not by the syscall ABI.
//! * `GuestStat`        — AArch64 `struct stat` (128 bytes) vs x86-64 (144).
//! * `GuestEpollEvent`  — AArch64 (16 bytes, data @8) vs x86-64 (12, data @4).
//! * `GuestUContext`    — the AArch64 signal frame we synthesize for a guest
//!                        `rt_sigreturn`; `KernelUContext` is the host frame
//!                        delivered to our signal handler.
//! * `CloneArgs`        — identical on both architectures (generic UAPI).

#![allow(dead_code)]

use core::mem::{offset_of, size_of};

// ---------------------------------------------------------------------------
// Signals: host (x86-64 kernel) vs guest (AArch64 glibc/kernel)
// ---------------------------------------------------------------------------

/// Host kernel `struct sigaction` used by `rt_sigaction` on x86-64.
///
/// Layout: handler @0, flags @8, restorer @16, 8-byte sigset @24.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct KernelSigAction {
    pub sa_handler: u64,
    pub sa_flags: u64,
    pub sa_restorer: u64,
    pub sa_mask: u64,
}
const _: () = assert!(size_of::<KernelSigAction>() == 32);
const _: () = assert!(offset_of!(KernelSigAction, sa_mask) == 24);

/// AArch64 kernel `struct sigaction` — identical to the x86-64 kernel layout:
/// handler @0, flags @8, restorer @16, 8-byte mask @24. `SA_RESTORER` is
/// defined in arm64 UAPI for AArch32 compatibility, so the restorer field is
/// present. This is what a guest libc passes in X1/X2 to `rt_sigaction`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GuestKernelSigAction {
    pub sa_handler: u64,
    pub sa_flags: u64,
    pub sa_restorer: u64,
    pub sa_mask: u64,
}
const _: () = assert!(size_of::<GuestKernelSigAction>() == 32);
const _: () = assert!(offset_of!(GuestKernelSigAction, sa_mask) == 24);

/// Guest AArch64 glibc `struct sigaction` (mask is 128 bytes, `sa_flags` is a
/// 32-bit int before the 8-byte `sa_restorer`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GuestSigAction {
    pub sa_handler: u64,
    pub sa_mask: [u64; 16],
    pub sa_flags: u32,
    pub _pad: u32,
    pub sa_restorer: u64,
}
const _: () = assert!(size_of::<GuestSigAction>() == 152);
const _: () = assert!(offset_of!(GuestSigAction, sa_mask) == 8);
const _: () = assert!(offset_of!(GuestSigAction, sa_flags) == 136);
const _: () = assert!(offset_of!(GuestSigAction, sa_restorer) == 144);

/// `SA_RESTORER` must be set on x86-64; the original restorer is replaced by
/// our own so that returning from a host handler restores the host context.
pub const SA_RESTORER: u64 = 0x0400_0000;
pub const SA_SIGINFO: u64 = 0x0000_0004;

/// Host `siginfo_t` (x86-64) — 128 bytes, `si_addr` at offset 16.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct KernelSigInfo {
    pub si_signo: i32,
    pub si_errno: i32,
    pub si_code: i32,
    pub _pad0: i32,
    pub si_addr: u64,
    pub _rest: [u8; 104],
}
const _: () = assert!(size_of::<KernelSigInfo>() == 128);
const _: () = assert!(offset_of!(KernelSigInfo, si_addr) == 16);

/// Guest AArch64 `siginfo_t` — same offsets for the fields we fill.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GuestSigInfo {
    pub si_signo: i32,
    pub si_errno: i32,
    pub si_code: i32,
    pub _pad0: i32,
    pub si_addr: u64,
    pub _rest: [u8; 104],
}
const _: () = assert!(size_of::<GuestSigInfo>() == 128);
const _: () = assert!(offset_of!(GuestSigInfo, si_addr) == 16);

impl Default for GuestSigInfo {
    fn default() -> Self {
        // SAFETY: all fields are integer/byte arrays; all-zero is valid.
        unsafe { core::mem::zeroed() }
    }
}

/// Host `mcontext_t` general registers (x86-64), 23 * 8 bytes + FPU pointer.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct KernelMContext {
    pub gregs: [u64; 23],
    pub fpregs: u64,
    pub reserved: [u64; 8],
}
const _: () = assert!(size_of::<KernelMContext>() == 256);
pub const REG_R8: usize = 0;
pub const REG_RBP: usize = 10;
pub const REG_RBX: usize = 11;
pub const REG_RSP: usize = 15;
pub const REG_RIP: usize = 16;
pub const REG_EFL: usize = 17;

/// Host `ucontext_t` (x86-64) — 968 bytes. We only touch `gregs[REG_RIP]`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct KernelUContext {
    pub uc_flags: u64,
    pub uc_link: u64,
    pub uc_stack: [u64; 3],
    pub uc_mcontext: KernelMContext,
    pub uc_sigmask: [u64; 16],
    pub fpregs_mem: [u8; 512],
    pub ssp: [u64; 4],
}
const _: () = assert!(size_of::<KernelUContext>() == 968);
const _: () = assert!(offset_of!(KernelUContext, uc_mcontext) == 40);
const _: () = assert!(offset_of!(KernelUContext, uc_sigmask) == 296);

/// Extension-record header used inside the AArch64 `sigcontext.__reserved`
/// area (`struct _aarch64_ctx` from the kernel UAPI).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Aarch64CtxHead {
    pub magic: u32,
    pub size: u32,
}
const _: () = assert!(size_of::<Aarch64CtxHead>() == 8);
pub const FPSIMD_MAGIC: u32 = 0x4650_8001;

/// `struct fpsimd_context` — 528 bytes, 16-byte aligned.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug)]
pub struct GuestFpsimdContext {
    pub head: Aarch64CtxHead,
    pub fpsr: u32,
    pub fpcr: u32,
    /// 32 x 128-bit NEON registers, represented as 64 u64 words.
    pub vregs: [u64; 64],
}
const _: () = assert!(size_of::<GuestFpsimdContext>() == 528);
const _: () = assert!(offset_of!(GuestFpsimdContext, vregs) == 16);

/// AArch64 `mcontext_t` / kernel `struct sigcontext` — 4384 bytes.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug)]
pub struct GuestMContext {
    pub fault_address: u64,
    pub regs: [u64; 31],
    pub sp: u64,
    pub pc: u64,
    pub pstate: u64,
    /// 8 bytes inserted because `__reserved` is 16-byte aligned in the kernel
    /// UAPI `struct sigcontext` (confirmed with aarch64-linux-gnu-gcc).
    pub _pad: [u8; 8],
    /// Extension records (fpsimd_context followed by a zero terminator).
    pub reserved: [u8; 4096],
}
const _: () = assert!(size_of::<GuestMContext>() == 4384);
const _: () = assert!(offset_of!(GuestMContext, regs) == 8);
const _: () = assert!(offset_of!(GuestMContext, sp) == 256);
const _: () = assert!(offset_of!(GuestMContext, pc) == 264);
const _: () = assert!(offset_of!(GuestMContext, pstate) == 272);
const _: () = assert!(offset_of!(GuestMContext, reserved) == 288);

/// Guest AArch64 `ucontext_t` — 4560 bytes. `uc_mcontext` is 16-byte aligned,
/// hence 8 bytes of implicit padding after the 128-byte signal mask.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug)]
pub struct GuestUContext {
    pub uc_flags: u64,
    pub uc_link: u64,
    pub uc_stack: [u64; 3],
    pub uc_sigmask: [u64; 16],
    pub uc_mcontext: GuestMContext,
}
const _: () = assert!(size_of::<GuestUContext>() == 4560);
const _: () = assert!(offset_of!(GuestUContext, uc_sigmask) == 40);
const _: () = assert!(offset_of!(GuestUContext, uc_mcontext) == 176);

/// Guest signal frame: `siginfo_t` followed by `ucontext_t`, 16-byte aligned.
pub const GUEST_SIGINFO_SIZE: usize = size_of::<GuestSigInfo>(); // 128
pub const GUEST_UCONTEXT_SIZE: usize = size_of::<GuestUContext>(); // 4560
pub const GUEST_SIGFRAME_SIZE: usize = GUEST_SIGINFO_SIZE + GUEST_UCONTEXT_SIZE + 16; // 4704

// ---------------------------------------------------------------------------
// struct stat
// ---------------------------------------------------------------------------

/// AArch64 `struct stat` — 128 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GuestStat {
    pub st_dev: u64,
    pub st_ino: u64,
    pub st_mode: u32,
    pub st_nlink: u32,
    pub st_uid: u32,
    pub st_gid: u32,
    pub st_rdev: u64,
    pub _pad1: u64,
    pub st_size: i64,
    pub st_blksize: i32,
    pub _pad2: i32,
    pub st_blocks: i64,
    pub st_atime: i64,
    pub st_atime_nsec: u64,
    pub st_mtime: i64,
    pub st_mtime_nsec: u64,
    pub st_ctime: i64,
    pub st_ctime_nsec: u64,
    pub _unused4: u32,
    pub _unused5: u32,
}
const _: () = assert!(size_of::<GuestStat>() == 128);
const _: () = assert!(offset_of!(GuestStat, st_mode) == 16);
const _: () = assert!(offset_of!(GuestStat, st_blksize) == 56);
const _: () = assert!(offset_of!(GuestStat, st_blocks) == 64);

// ---------------------------------------------------------------------------
// struct statfs
// ---------------------------------------------------------------------------

/// AArch64 `struct statfs` (`asm-generic/statfs.h`, `__NR3264_statfs`).
/// All words are 64-bit; `f_fsid` is `__kernel_fsid_t` (two 32-bit values).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GuestStatfs {
    pub f_type: u64,
    pub f_bsize: u64,
    pub f_blocks: u64,
    pub f_bfree: u64,
    pub f_bavail: u64,
    pub f_files: u64,
    pub f_ffree: u64,
    pub f_fsid: [i32; 2],
    pub f_namelen: u64,
    pub f_frsize: u64,
    pub f_flags: u64,
    pub f_spare: [u64; 4],
}
const _: () = assert!(size_of::<GuestStatfs>() == 120);
const _: () = assert!(offset_of!(GuestStatfs, f_fsid) == 56);
const _: () = assert!(offset_of!(GuestStatfs, f_namelen) == 64);
const _: () = assert!(offset_of!(GuestStatfs, f_spare) == 88);

/// x86-64 `struct statfs` (`asm/statfs.h`). `f_type`, `f_bsize`, `f_namelen`,
/// `f_frsize`, `f_flags` and `f_spare` are `long`, i.e. 64-bit; block counts
/// are `u64`. Same field offsets as [`GuestStatfs`], but conversion is done
/// field-by-field so a future ABI difference cannot be silently forwarded.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct HostStatfs {
    pub f_type: i64,
    pub f_bsize: i64,
    pub f_blocks: u64,
    pub f_bfree: u64,
    pub f_bavail: u64,
    pub f_files: u64,
    pub f_ffree: u64,
    pub f_fsid: [i32; 2],
    pub f_namelen: i64,
    pub f_frsize: i64,
    pub f_flags: i64,
    pub f_spare: [i64; 4],
}
const _: () = assert!(size_of::<HostStatfs>() == 120);
const _: () = assert!(offset_of!(HostStatfs, f_fsid) == 56);
const _: () = assert!(offset_of!(HostStatfs, f_namelen) == 64);

// ---------------------------------------------------------------------------
// epoll_event
// ---------------------------------------------------------------------------

/// AArch64 `struct epoll_event` — 16 bytes, `data` at offset 8.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GuestEpollEvent {
    pub events: u32,
    pub data: u64,
}
const _: () = assert!(size_of::<GuestEpollEvent>() == 16);
const _: () = assert!(offset_of!(GuestEpollEvent, data) == 8);

/// x86-64 `struct epoll_event` — 12 bytes, `data` at offset 4 (packed).
#[repr(C, packed)]
#[derive(Clone, Copy, Debug, Default)]
pub struct HostEpollEvent {
    pub events: u32,
    pub data: u64,
}
const _: () = assert!(size_of::<HostEpollEvent>() == 12);

#[inline]
pub fn guest_epoll_to_host(e: GuestEpollEvent) -> HostEpollEvent {
    HostEpollEvent { events: e.events, data: e.data }
}

#[inline]
pub fn host_epoll_to_guest(e: HostEpollEvent) -> GuestEpollEvent {
    GuestEpollEvent { events: e.events, data: e.data }
}

// ---------------------------------------------------------------------------
// clone / clone3
// ---------------------------------------------------------------------------

/// `struct clone_args` (generic UAPI, identical on both architectures).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct CloneArgs {
    pub flags: u64,
    pub pidfd: u64,
    pub child_tid: u64,
    pub parent_tid: u64,
    pub exit_signal: u64,
    pub stack: u64,
    pub stack_size: u64,
    pub tls: u64,
    pub set_tid: u64,
    pub set_tid_size: u64,
    pub cgroup: u64,
}
const _: () = assert!(size_of::<CloneArgs>() == 88);

/// Convert AArch64 `clone()` argument order into x86-64 `clone()` order.
///
/// AArch64: (flags, stack, ptid, **tls**, **ctid**)
/// x86-64 : (flags, stack, ptid, **ctid**, **tls**)
#[inline]
pub const fn clone_args_x86(guest: [u64; 5]) -> [u64; 5] {
    [guest[0], guest[1], guest[2], guest[4], guest[3]]
}

/// `struct timespec` / `struct iovec` are 16 bytes on both architectures.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Timespec {
    pub tv_sec: i64,
    pub tv_nsec: i64,
}
const _: () = assert!(size_of::<Timespec>() == 16);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Iovec {
    pub iov_base: u64,
    pub iov_len: u64,
}
const _: () = assert!(size_of::<Iovec>() == 16);

/// ELF constants used by the execve interceptor.
pub const ELF_MAGIC: [u8; 4] = [0x7f, b'E', b'L', b'F'];
pub const EM_AARCH64: u16 = 183;
pub const ELFCLASS64: u8 = 2;
pub const EI_CLASS: usize = 4;
pub const EI_DATA: usize = 5;
pub const E_MACHINE_OFFSET: usize = 18;
pub const ELFDATA2LSB: u8 = 1;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stat_layouts_are_different_sizes() {
        assert_eq!(size_of::<GuestStat>(), 128);
        // x86-64 glibc/kernel struct stat is 144 bytes.
        assert_ne!(size_of::<GuestStat>(), 144);
    }

    #[test]
    fn epoll_event_layout_differs() {
        assert_eq!(offset_of!(GuestEpollEvent, data), 8);
        // Verified with native GCC: offsetof(struct epoll_event, data) == 4.
        assert_eq!(offset_of!(HostEpollEvent, data), 4);
    }

    #[test]
    fn clone_swaps_tls_and_ctid() {
        let guest = [10, 0x1000, 0x2000, 0x3000, 0x4000];
        assert_eq!(clone_args_x86(guest), [10, 0x1000, 0x2000, 0x4000, 0x3000]);
    }

    #[test]
    fn signal_struct_sizes() {
        assert_eq!(size_of::<KernelSigAction>(), 32);
        assert_eq!(size_of::<GuestKernelSigAction>(), 32);
        assert_eq!(offset_of!(GuestKernelSigAction, sa_mask), 24);
        assert_eq!(size_of::<GuestSigAction>(), 152);
        assert_eq!(size_of::<KernelSigInfo>(), 128);
        assert_eq!(size_of::<GuestSigInfo>(), 128);
        assert_eq!(size_of::<KernelUContext>(), 968);
        assert_eq!(size_of::<GuestUContext>(), 4560);
        assert_eq!(size_of::<GuestFpsimdContext>(), 528);
        assert_eq!(size_of::<GuestMContext>(), 4384);
        assert_eq!(GUEST_SIGFRAME_SIZE, 4704);
    }
}
