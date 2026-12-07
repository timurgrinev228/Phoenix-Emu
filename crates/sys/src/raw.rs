//! Raw Linux syscalls that rustix does not wrap (`rt_sigaction`, `arch_prctl`,
//! `rt_sigreturn`, `epoll`, `futex`, ...), implemented with x86-64 `syscall`
//! inline assembly. No libc crate and no C code is involved.
//!
//! Linux x86-64 returns a negative errno in `RAX` directly (unlike the
//! carry-flag convention used by some other ABI variants). [`errno_raw`]
//! converts that into a positive errno.

#![allow(dead_code)]

use core::arch::asm;

// ---- x86-64 host syscall numbers (from asm/unistd_64.h) -------------------
pub const SYS_READ: u64 = 0;
/// x86-64 `uname`; AArch64 guest number is 160.
pub const SYS_UNAME: u64 = 63;
pub const SYS_WRITE: u64 = 1;
/// x86-64 `pread64` / `pwrite64`; AArch64 generic numbers are 67 / 68.
pub const SYS_PREAD64: u64 = 17;
pub const SYS_PWRITE64: u64 = 18;
pub const SYS_READV: u64 = 19;
pub const SYS_WRITEV: u64 = 20;
/// x86-64 `getdents64`; AArch64 generic number is 61. Layouts are identical.
pub const SYS_GETDENTS64: u64 = 217;
/// x86-64 `dup`; AArch64 generic number is 23.
pub const SYS_DUP: u64 = 32;
pub const SYS_OPENAT: u64 = 257;
pub const SYS_CHDIR: u64 = 80;
pub const SYS_FCHDIR: u64 = 81;
pub const SYS_CLOSE: u64 = 3;
pub const SYS_FSTAT: u64 = 5;
pub const SYS_MMAP: u64 = 9;
pub const SYS_MPROTECT: u64 = 10;
pub const SYS_MUNMAP: u64 = 11;
pub const SYS_BRK: u64 = 12;
pub const SYS_RT_SIGACTION: u64 = 13;
pub const SYS_RT_SIGPROCMASK: u64 = 14;
pub const SYS_RT_SIGRETURN: u64 = 15;
pub const SYS_IOCTL: u64 = 16;
pub const SYS_FCNTL: u64 = 72;
pub const SYS_CLOSE_RANGE: u64 = 436;
pub const SYS_SCHED_GETAFFINITY: u64 = 204;
pub const SYS_FALLOCATE: u64 = 285;
pub const SYS_GETCPU: u64 = 309;
pub const SYS_SCHED_SETPARAM: u64 = 142;
pub const SYS_SCHED_GETPARAM: u64 = 143;
pub const SYS_SCHED_SETSCHEDULER: u64 = 144;
pub const SYS_SCHED_GETSCHEDULER: u64 = 145;
pub const SYS_SCHED_GET_PRIORITY_MAX: u64 = 146;
pub const SYS_SCHED_GET_PRIORITY_MIN: u64 = 147;
pub const SYS_SCHED_RR_GET_INTERVAL: u64 = 148;
pub const SYS_SYSINFO: u64 = 99;
pub const SYS_READLINKAT: u64 = 267;
pub const SYS_MADVISE: u64 = 28;
pub const SYS_LSEEK: u64 = 8;
pub const SYS_MEMFD_CREATE: u64 = 319;
pub const SYS_MREMAP: u64 = 25;
pub const SYS_EVENTFD2: u64 = 290;
pub const SYS_INOTIFY_INIT1: u64 = 294;
pub const SYS_INOTIFY_ADD_WATCH: u64 = 254;
pub const SYS_INOTIFY_RM_WATCH: u64 = 255;
pub const SYS_NANOSLEEP: u64 = 35;
pub const SYS_CLOCK_NANOSLEEP: u64 = 230;
pub const SYS_SCHED_YIELD: u64 = 24;
pub const SYS_PRLIMIT64: u64 = 302;
pub const SYS_TGKILL: u64 = 234;
pub const SYS_SETSID: u64 = 112;
pub const SYS_SETPGID: u64 = 109;
pub const SYS_GETPGID: u64 = 121;
pub const SYS_GETSID: u64 = 124;
pub const SYS_GETRUSAGE: u64 = 98;
pub const SYS_MSYNC: u64 = 26;
pub const SYS_PROCESS_VM_READV: u64 = 310;
pub const SYS_PROCESS_VM_WRITEV: u64 = 311;
pub const SYS_SYNC_FILE_RANGE: u64 = 277;
pub const SYS_GETPID: u64 = 39;
/// x86-64 `getuid` / `getppid` (`unistd_64.h` 102 / 110); AArch64 uses 174 / 173.
pub const SYS_GETUID: u64 = 102;
pub const SYS_GETGID: u64 = 104;
pub const SYS_GETEUID: u64 = 107;
pub const SYS_GETEGID: u64 = 108;
pub const SYS_GETPPID: u64 = 110;
/// x86-64 `umask` is 95; AArch64 generic is 166.
pub const SYS_UMASK: u64 = 95;
/// x86-64 `pipe2` is **293** (`unistd_64.h`). 59 is `execve`; AArch64 `pipe2`
/// is 59, so the two architectures collide and must not be forwarded 1:1.
pub const SYS_PIPE2: u64 = 293;
/// x86-64 `socket` / `statfs` / `statx` (41 / 137 / 332). AArch64 generic
/// numbers are 198 / 43 / 291; 138 is `fstatfs`, not `statfs`.
pub const SYS_SOCKET: u64 = 41;
pub const SYS_CONNECT: u64 = 42;
/// x86-64 path-mutating syscalls used by the rootfs overlay.
pub const SYS_MKDIRAT: u64 = 258;
pub const SYS_UNLINKAT: u64 = 263;
pub const SYS_RENAMEAT: u64 = 264;
pub const SYS_RENAMEAT2: u64 = 316;
pub const SYS_SYMLINKAT: u64 = 266;
pub const SYS_LINKAT: u64 = 265;
pub const SYS_FCHMODAT: u64 = 268;
pub const SYS_FCHMOD: u64 = 91;
pub const SYS_GETGROUPS: u64 = 115;
pub const SYS_SETGROUPS: u64 = 116;
pub const SYS_FLOCK: u64 = 73;
pub const SYS_PSELECT6: u64 = 270;
pub const SYS_SENDMMSG: u64 = 307;
pub const SYS_RECVMMSG: u64 = 299;
pub const SYS_FTRUNCATE: u64 = 77;
pub const SYS_FSYNC: u64 = 74;
pub const SYS_FDATASYNC: u64 = 75;
pub const SYS_FACCESSAT2: u64 = 439;
pub const SYS_UTIMENSAT: u64 = 280;
pub const SYS_GETTIMEOFDAY: u64 = 96;
pub const SYS_ACCEPT: u64 = 43;
pub const SYS_SENDTO: u64 = 44;
pub const SYS_RECVFROM: u64 = 45;
pub const SYS_SENDMSG: u64 = 46;
pub const SYS_RECVMSG: u64 = 47;
pub const SYS_SHUTDOWN: u64 = 48;
pub const SYS_BIND: u64 = 49;
pub const SYS_LISTEN: u64 = 50;
pub const SYS_GETSOCKNAME: u64 = 51;
pub const SYS_GETPEERNAME: u64 = 52;
pub const SYS_SOCKETPAIR: u64 = 53;
pub const SYS_SETSOCKOPT: u64 = 54;
pub const SYS_GETSOCKOPT: u64 = 55;
pub const SYS_STATFS: u64 = 137;
pub const SYS_FSTATFS: u64 = 138;
pub const SYS_FADVISE64: u64 = 221;
pub const SYS_STATX: u64 = 332;
pub const SYS_CLONE: u64 = 56;
pub const SYS_EXECVE: u64 = 59;
pub const SYS_EXIT: u64 = 60;
pub const SYS_KILL: u64 = 62;
pub const SYS_GETTID: u64 = 186;
pub const SYS_FUTEX: u64 = 202;
pub const SYS_CLOCK_GETTIME: u64 = 228;
pub const SYS_CLOCK_GETRES: u64 = 229;
pub const SYS_SETRESUID: u64 = 117;
pub const SYS_GETRESUID: u64 = 118;
pub const SYS_SETRESGID: u64 = 119;
pub const SYS_GETRESGID: u64 = 120;
pub const SYS_EPOLL_WAIT: u64 = 232;
pub const SYS_EPOLL_CTL: u64 = 233;
pub const SYS_EPOLL_PWAIT: u64 = 281;
pub const SYS_PREADV: u64 = 327;
pub const SYS_PWRITEV: u64 = 328;
pub const SYS_EXIT_GROUP: u64 = 231;
pub const SYS_SET_TID_ADDRESS: u64 = 218;
pub const SYS_ARCH_PRCTL: u64 = 158;
pub const SYS_PRCTL: u64 = 157;
pub const SYS_GETRANDOM: u64 = 318;
pub const SYS_EXECVEAT: u64 = 322;
pub const SYS_EPOLL_CREATE1: u64 = 291;
pub const SYS_CLONE3: u64 = 435;
pub const SYS_DUP3: u64 = 292;
pub const SYS_PPOLL: u64 = 271;
pub const SYS_WAITID: u64 = 247;
pub const SYS_WAIT4: u64 = 61;

/// `ARCH_SET_GS` — non-standard Linux extension used by the AOT/JIT backend
/// to address the spilled guest `CpuState` through `gs:[offset]`.
pub const ARCH_SET_GS: u64 = 0x1003;
pub const ARCH_GET_GS: u64 = 0x1004;

/// Extract a positive errno from a raw Linux return value.
#[inline(always)]
pub fn errno_raw(ret: i64) -> i32 {
    if (-4095..0).contains(&ret) {
        (-ret) as i32
    } else {
        0
    }
}

/// Invoke a Linux syscall with up to six arguments.
///
/// # Safety
/// The arguments must be valid for the chosen syscall; this bypasses every
/// rustix safety check.
#[inline(always)]
pub unsafe fn syscall6(nr: u64, a0: u64, a1: u64, a2: u64, a3: u64, a4: u64, a5: u64) -> i64 {
    let ret: i64;
    asm!(
        "syscall",
        inlateout("rax") nr as i64 => ret,
        in("rdi") a0,
        in("rsi") a1,
        in("rdx") a2,
        in("r10") a3,
        in("r8") a4,
        in("r9") a5,
        lateout("rcx") _, // syscall clobbers RCX (return address)
        lateout("r11") _, // syscall clobbers R11 (saved RFLAGS)
        options(nostack),
    );
    ret
}

#[inline(always)]
pub unsafe fn syscall5(nr: u64, a0: u64, a1: u64, a2: u64, a3: u64, a4: u64) -> i64 {
    syscall6(nr, a0, a1, a2, a3, a4, 0)
}

#[inline(always)]
pub unsafe fn syscall0(nr: u64) -> i64 {
    syscall6(nr, 0, 0, 0, 0, 0, 0)
}

#[inline(always)]
pub unsafe fn syscall1(nr: u64, a0: u64) -> i64 {
    syscall6(nr, a0, 0, 0, 0, 0, 0)
}

#[inline(always)]
pub unsafe fn syscall2(nr: u64, a0: u64, a1: u64) -> i64 {
    syscall6(nr, a0, a1, 0, 0, 0, 0)
}

#[inline(always)]
pub unsafe fn syscall3(nr: u64, a0: u64, a1: u64, a2: u64) -> i64 {
    syscall6(nr, a0, a1, a2, 0, 0, 0)
}

#[inline(always)]
pub unsafe fn syscall4(nr: u64, a0: u64, a1: u64, a2: u64, a3: u64) -> i64 {
    syscall6(nr, a0, a1, a2, a3, 0, 0)
}

/// Install a host signal action using the *kernel* `struct sigaction` layout
/// (32 bytes on x86-64, `sigsetsize == 8`).
///
/// # Safety
/// `act` / `old` must point to correctly aligned kernel sigaction structures.
#[inline]
pub unsafe fn rt_sigaction(
    signum: i32,
    act: *const crate::layout::KernelSigAction,
    old: *mut crate::layout::KernelSigAction,
) -> i64 {
    syscall5(
        SYS_RT_SIGACTION,
        signum as u64,
        act as u64,
        old as u64,
        8, // sizeof(host kernel sigset_t)
        0,
    )
}

/// Unblock `signo` in the calling thread's signal mask.
///
/// Needed before re-raising a fatal signal: guest `rt_sigprocmask` is forwarded
/// to the host, so a blocked SIGSEGV would otherwise leave the re-raise queued
/// while the faulting instruction keeps faulting.
#[inline]
pub unsafe fn unblock_signal(signo: i32) {
    if signo <= 0 || signo >= 65 {
        return;
    }
    let mut set: u64 = 1u64 << ((signo as u64 - 1) % 64);
    syscall5(
        SYS_RT_SIGPROCMASK,
        1, // SIG_UNBLOCK
        &mut set as *mut u64 as u64,
        0,
        8,
        0,
    );
}

/// `arch_prctl(option, addr)` — used for `ARCH_SET_GS`.
#[inline]
pub unsafe fn arch_prctl(option: u64, addr: u64) -> i64 {
    syscall5(SYS_ARCH_PRCTL, option, addr, 0, 0, 0)
}

/// CPUID leaf 7 / EBX bit 0: the FSGSBASE instructions are available.
#[inline]
pub unsafe fn has_fsgsbase() -> bool {
    let info = core::arch::x86_64::__cpuid_count(7, 0);
    info.ebx & 1 != 0
}

/// Set the GS base directly. Ring 3 may use this when CR4.FSGSBASE is enabled.
#[inline]
pub unsafe fn wrgsbase(addr: u64) {
    asm!("wrgsbase {}", in(reg) addr, options(nomem, nostack));
}

/// Read the current GS base directly.
#[inline]
pub unsafe fn rdgsbase() -> u64 {
    let value: u64;
    asm!("rdgsbase {}", out(reg) value, options(nomem, nostack));
    value
}

/// The SA_RESTORER trampoline: the kernel jumps here when a signal handler
/// returns, and we immediately ask it to restore the host context.
///
/// This function never returns; the guest context is restored separately by
/// `phoenix-emu`'s `rt_sigreturn` emulation.
pub unsafe extern "C" fn signal_restorer() -> ! {
    asm!(
        "mov rax, {nr}",
        "syscall",
        "ud2",
        nr = const SYS_RT_SIGRETURN,
        options(noreturn, nostack),
    );
}

#[inline]
pub unsafe fn rt_sigreturn() -> ! {
    asm!(
        "mov rax, {nr}",
        "syscall",
        "ud2",
        nr = const SYS_RT_SIGRETURN,
        options(noreturn, nostack),
    );
}

#[inline]
pub unsafe fn tgkill(tgid: i32, tid: i32, sig: i32) -> i64 {
    syscall5(SYS_TGKILL, tgid as u64, tid as u64, sig as u64, 0, 0)
}

#[inline]
pub unsafe fn exit(code: i32) -> ! {
    asm!(
        "syscall",
        in("rax") SYS_EXIT as i64,
        in("rdi") code as i64,
        options(noreturn, nostack),
    );
}

#[inline]
pub unsafe fn exit_group(code: i32) -> ! {
    asm!(
        "syscall",
        in("rax") SYS_EXIT_GROUP as i64,
        in("rdi") code as i64,
        options(noreturn, nostack),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn errno_conversion() {
        assert_eq!(errno_raw(-38), 38);
        assert_eq!(errno_raw(-4095), 4095);
        assert_eq!(errno_raw(0), 0);
        assert_eq!(errno_raw(42), 0);
        assert_eq!(errno_raw(-4096), 0); // outside the kernel errno range
    }

    #[test]
    fn clone_arg_order_constants_differ() {
        // AArch64: flags, stack, ptid, tls, ctid
        // x86-64 : flags, stack, ptid, ctid, tls
        // The dispatcher must swap x[3] and x[4]; see syscalls::clone_args_x86.
        assert_eq!(SYS_CLONE, 56);
    }
}
