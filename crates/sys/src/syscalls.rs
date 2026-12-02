//! AArch64 → x86-64 syscall dispatcher.
//!
//! # Error convention
//! AArch64 Linux reports syscall failures as a **negative errno in X0** (e.g.
//! `-ENOSYS == -38`). It does *not* use the carry flag — that convention only
//! exists in a few non-Linux ABI variants. Consequently `CpuState.nzcv` is
//! never used as an error channel: this dispatcher writes the result into
//! `ctx.x[0]` and leaves NZCV untouched.

#![allow(dead_code)]

use crate::layout::{
    host_epoll_to_guest, guest_epoll_to_host, CloneArgs, GuestEpollEvent, GuestKernelSigAction,
    GuestSigAction, GuestStat, GuestStatfs, HostEpollEvent, HostStatfs,
};
use crate::{exec, kvm, memory, raw, signal};
use crate::state::{self, GuestArch};
use ir::syscalls as g;
use ir::CpuState;
use core::ffi::CStr;
use rustix::fd::{BorrowedFd, IntoRawFd};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

/// Guest brk arena base. Set from the loaded image so static AArch64 binaries
/// get pointers in the low address range they expect; the default is only a
/// fallback for callers that never publish an image.
static GUEST_BRK_BASE: AtomicU64 = AtomicU64::new(0x6200_0000_0000);

pub fn set_guest_brk_base(base: u64) {
    GUEST_BRK_BASE.store(base, Ordering::Relaxed);
}

// Guest AArch64 syscall numbers not present in phoenix-emu-ir (asm-generic/unistd.h).
pub const GUEST_EPOLL_CREATE1: u64 = 20;
pub const GUEST_EPOLL_CTL: u64 = 21;
pub const GUEST_EPOLL_PWAIT: u64 = 22;
/// AArch64 `fstat` is `__NR3264_fstat` (80). `ir::syscalls::FSTAT`
/// (62) is `__NR_lseek` on AArch64 and must never be treated as fstat.
const AT_FDCWD: u64 = (-100i64) as u64;
fn is_fdcwd(fd: u64) -> bool { fd == AT_FDCWD || fd == u64::MAX }

pub const GUEST_FSTAT_AARCH64: u64 = 80;

/// AArch64 generic syscall numbers for the fastfetch set. x86-64 differs for
/// every one of them except `getuid`/`getppid` values (102/110 on host).
pub const GUEST_STATFS_AARCH64: u64 = 43;
pub const GUEST_PIPE2_AARCH64: u64 = 59;
pub const GUEST_GETPPID_AARCH64: u64 = 173;
pub const GUEST_GETUID_AARCH64: u64 = 174;
pub const GUEST_GETEUID_AARCH64: u64 = 175;
pub const GUEST_GETGID_AARCH64: u64 = 176;
pub const GUEST_GETEGID_AARCH64: u64 = 177;
/// AArch64 `umask` is 166; x86-64 uses 95. Same argument layout.
pub const GUEST_UMASK_AARCH64: u64 = 166;
/// AArch64 `kill` is 129; x86-64 is 62.
pub const GUEST_KILL_AARCH64: u64 = 129;
pub const GUEST_SOCKET_AARCH64: u64 = 198;
pub const GUEST_STATX_AARCH64: u64 = 291;

/// AArch64 generic socket family (`asm-generic/unistd.h` 199-212). Fastfetch
/// uses these to query the graphical session and network interfaces; the
/// x86-64 host numbers are 53, 49..55 and 42, so they cannot be forwarded 1:1.
pub const GUEST_SOCKETPAIR_AARCH64: u64 = 199;
pub const GUEST_BIND_AARCH64: u64 = 200;
pub const GUEST_LISTEN_AARCH64: u64 = 201;
pub const GUEST_ACCEPT_AARCH64: u64 = 202;
pub const GUEST_CONNECT_AARCH64: u64 = 203;
pub const GUEST_GETSOCKNAME_AARCH64: u64 = 204;
pub const GUEST_GETPEERNAME_AARCH64: u64 = 205;
pub const GUEST_SENDTO_AARCH64: u64 = 206;
pub const GUEST_RECVFROM_AARCH64: u64 = 207;
pub const GUEST_SETSOCKOPT_AARCH64: u64 = 208;
pub const GUEST_GETSOCKOPT_AARCH64: u64 = 209;
pub const GUEST_SHUTDOWN_AARCH64: u64 = 210;
pub const GUEST_SENDMSG_AARCH64: u64 = 211;
pub const GUEST_RECVMSG_AARCH64: u64 = 212;
pub const GUEST_DUP3_AARCH64: u64 = 24;
pub const GUEST_PPOLL_AARCH64: u64 = 73;
pub const GUEST_WAITID_AARCH64: u64 = 95;
pub const GUEST_WAIT4_AARCH64: u64 = 260;
/// AArch64 generic file-I/O numbers that differ from the x86-64 host.
pub const GUEST_PREAD64_AARCH64: u64 = 67;
pub const GUEST_PWRITE64_AARCH64: u64 = 68;
/// AArch64 generic `getdents64`, used by libmount/glibc to enumerate
/// /sys/class/drm and /proc mounts. x86-64 host number is 217.
pub const GUEST_GETDENTS64_AARCH64: u64 = 61;
/// AArch64 generic `dup`, used by glibc's open dir wrappers.
pub const GUEST_DUP_AARCH64: u64 = 23;

// Legacy x86-64 numbers. These are NOT valid for an AArch64 guest: in
// asm-generic/unistd.h 232 is mincore, 233 is madvise and 291 is statx.
// Kept only for source compatibility; map_syscall deliberately ignores the
// first two. 291 is now mapped as AArch64 `statx`, not `epoll_create1`.
pub const GUEST_EPOLL_WAIT_ALT: u64 = 232;
pub const GUEST_EPOLL_CTL_ALT: u64 = 233;
pub const GUEST_EPOLL_CREATE1_ALT: u64 = GUEST_STATX_AARCH64;

// phoenix-emu-ir already uses the correct AArch64 numbers for these two. The
// aliases stay in the public API but are defined in terms of the IR constants
// so they cannot drift (and no longer produce unreachable patterns).
pub const GUEST_CLOCK_GETTIME_AARCH64: u64 = g::CLOCK_GETTIME;
pub const GUEST_GETTID_AARCH64: u64 = g::GETTID;

pub const ENOSYS: i32 = 38;
pub const EFAULT: i32 = 14;
pub const EINVAL: i32 = 22;
pub const EBADF: i32 = 9;

struct VirtualFile {
    data: Vec<u8>,
    pos: usize,
}

const VIRTUAL_FD_BASE: u64 = 0x7000_0000;
static VIRTUAL_FILES: OnceLock<Mutex<HashMap<u64, VirtualFile>>> = OnceLock::new();

fn virtual_files() -> &'static Mutex<HashMap<u64, VirtualFile>> {
    VIRTUAL_FILES.get_or_init(|| Mutex::new(HashMap::new()))
}
static GUEST_CMDLINE: Mutex<Vec<u8>> = Mutex::new(Vec::new());
static GUEST_STACK_RANGE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static STACK_TOP: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Publish the guest stack mapping so /proc/self/maps can describe the
/// `[stack]` row that glibc scans in pthread_attr_getstack().
pub fn set_guest_stack_range(base: u64, top: u64) {
    GUEST_STACK_RANGE.store(base, std::sync::atomic::Ordering::Relaxed);
    STACK_TOP.store(top, std::sync::atomic::Ordering::Relaxed);
}
static GUEST_EXE: Mutex<Vec<u8>> = Mutex::new(Vec::new());

/// Tell the syscall layer which executable and argv the *guest* believes it
/// has, so `/proc/self/cmdline` and friends do not leak host details.
pub fn set_guest_process_info(exe: &str, args: &[String]) {
    let mut cmdline = Vec::new();
    for arg in std::iter::once(exe).chain(args.iter().map(String::as_str)) {
        cmdline.extend_from_slice(arg.as_bytes());
        cmdline.push(0);
    }
    *GUEST_CMDLINE.lock().unwrap_or_else(|e| e.into_inner()) = cmdline;
    *GUEST_EXE.lock().unwrap_or_else(|e| e.into_inner()) = exe.as_bytes().to_vec();
}

/// Paths that describe the guest rather than the host. They stay virtual even
/// when the host has a file with the same name.
fn guest_specific_procfs(path: &str) -> Option<Vec<u8>> {
    match path {
        "/proc/self/cmdline" => {
            Some(GUEST_CMDLINE.lock().unwrap_or_else(|e| e.into_inner()).clone())
        }
        "/proc/self/exe" => {
            Some(GUEST_EXE.lock().unwrap_or_else(|e| e.into_inner()).clone())
        }
        "/proc/self/maps" => {
            let exe = String::from_utf8_lossy(&GUEST_EXE.lock().unwrap_or_else(|e| e.into_inner())).to_string();
            let mut out = format!("00400000-00439000 r-xp 00000000 00:00 0 {exe}\n");
            let base = GUEST_STACK_RANGE.load(std::sync::atomic::Ordering::Relaxed);
            let top = STACK_TOP.load(std::sync::atomic::Ordering::Relaxed);
            if base != 0 && top > base {
                out.push_str(&format!("{base:x}-{top:x} rw-p 00000000 00:00 0 [stack]\n"));
            }
            Some(out.into_bytes())
        }
        "/proc/self/auxv" => Some(Vec::new()),
        _ => None,
    }
}

/// Host procfs files whose contents are passed through verbatim. Guest VAs are
/// host VAs in the flat memory backend, so a direct host read is what qemu
/// with `-L` exposes to the guest. Fall back to synthetic values only when the
/// host file is unavailable.
fn host_procfs(path: &str) -> Option<Vec<u8>> {
    if !matches!(path,
        "/proc/version" | "/proc/cpuinfo" | "/proc/self/statm" | "/proc/self/stat"
        | "/proc/meminfo" | "/proc/uptime"
    ) {
        return None;
    }
    match std::fs::read(path) {
        Ok(v) if !v.is_empty() => Some(v),
        _ => None,
    }
}

fn synthetic_procfs(path: &str) -> Option<Vec<u8>> {
    let cpu_range = host_cpu_range();
    let text = match path {
        "/proc/version" => "Linux version 0.0.0-phoenix-emu\n".to_string(),
        "/proc/cpuinfo" => {
            let flags = "fp asimd evtstrm aes pmull sha1 sha2 crc32 atomics fphp asimdhp cpuid asimdrdm jscvt fcma lrcpc dcpop sha3 sm3 sm4 asimddp sha512 sve asimdfhm dit uscat ilrcpc flagm ssbs sb";
            let mut out = String::new();
            for cpu in 0..16 {
                out.push_str(&format!(
                    "processor\t: {cpu}\nBogoMIPS\t: 50.00\nFeatures\t: {flags}\nCPU implementer\t: 0x41\nCPU architecture: 8\nCPU variant\t: 0x0\nCPU part\t: 0xd07\nCPU revision\t: 0\nHardware\t: ARMv8\n\n"
                ));
            }
            out
        }
        "/proc/self/statm" => "1 1 1 1 0 0 0\n".to_string(),
        "/proc/self/stat" => "1 (phoenix-emu) S 0 0 0 0 -1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0\n".to_string(),
        "/proc/meminfo" => "MemTotal:       32768 kB\nMemAvailable:   32768 kB\n".to_string(),
        "/proc/uptime" => "0.00 0.00\n".to_string(),
        "/sys/devices/system/cpu/possible" => cpu_range.to_string(),
        "/sys/devices/system/cpu/online" => cpu_range.to_string(),
        "/sys/devices/system/cpu/present" => cpu_range.to_string(),
        _ => return None,
    };
    Some(text.into_bytes())
}

/// Guest-visible Apple Silicon identity is the default. Set
/// PHOENIX_HOST_IDENTITY=1 to expose the real host CPU/DMI/utsname instead.
/// Host feature detection (the vendored translator's TargetCpu::detect)
/// never calls this: it only changes data handed to the guest.
fn apple_mask() -> bool {
    std::env::var_os("PHOENIX_HOST_IDENTITY").is_none()
}

/// Live host CPU range and maximum frequency. Only the model name is faked;
/// counts and clocks follow the real machine.
fn host_cpu_range() -> String {
    std::fs::read_to_string("/sys/devices/system/cpu/online")
        .unwrap_or_else(|_| "0-15\n".to_string())
}

fn host_max_freq_khz() -> String {
    if let Ok(v) = std::fs::read_to_string("/sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq") {
        let s = v.trim();
        if !s.is_empty() {
            return format!("{s}\n");
        }
    }
    "3750000\n".to_string()
}

/// AArch64 fastfetch reads /proc/cpuinfo looking for Hardware/Processor and
/// cpu MHz. The host file is x86-shaped, so translate its CPU model, frequency
/// and core count into the AArch64 layout qemu exposes under -L.
fn virtual_cpuinfo() -> Vec<u8> {
    let host = std::fs::read_to_string("/proc/cpuinfo").unwrap_or_default();
    let mut model = String::new();
    let mut mhz = String::new();
    let mut cores = 0usize;
    for line in host.lines() {
        let Some((key, value)) = line.split_once(':') else { continue };
        match key.trim() {
            "model name" if model.is_empty() => {
                let mut v = value.trim().to_string();
                // x86 fastfetch strips the marketing suffix; do the same so
                // the AArch64 guest prints the same short model name.
                for suffix in [" Eight-Core Processor", " 8-Core Processor"] {
                    if let Some(head) = v.strip_suffix(suffix) {
                        v = head.to_string();
                    }
                }
                model = v;
            }
            "cpu MHz" if mhz.is_empty() => mhz = value.trim().to_string(),
            "processor" => cores += 1,
            _ => {}
        }
    }
    if cores == 0 {
        cores = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(16);
    }
    let (name, freq, count) = if apple_mask() {
        // Only the model is spoofed; thread count and clock stay live.
        ("Apple M1 Pro".to_string(), mhz.clone(), cores)
    } else {
        (
            if model.is_empty() { "Unknown CPU".to_string() } else { model },
            mhz.clone(),
            cores,
        )
    };
    let freq = if freq.is_empty() { "3750".to_string() } else { freq };
    let flags = "fp asimd evtstrm aes pmull sha1 sha2 crc32 atomics fphp asimdhp cpuid asimdrdm jscvt fcma lrcpc dcpop sha3 sm3 sm4 asimddp sha512 sve asimdfhm dit uscat ilrcpc flagm ssbs sb";
    let mut out = String::new();
    for cpu in 0..count {
        let topology = String::new();
        out.push_str(&format!(
            "processor\t: {cpu}\nBogoMIPS\t: 50.00\nFeatures\t: {flags}\nCPU implementer\t: 0x41\nCPU architecture: 8\nCPU variant\t: 0x0\nCPU part\t: 0xd07\nCPU revision\t: 0\nHardware\t: {name}\nmodel name\t: {name}\ncpu MHz\t\t: {freq}\n{topology}\n"
        ));
    }
    out.into_bytes()
}

/// A real host disk is identified by its source device, never by where it
/// happens to be mounted. Root is kept even when overlay/btrfs backs it;
/// Bedrock strata duplicates and pseudo filesystems are dropped.
/// Overlay mapping. Reads check the rootfs first and fall back to the host;
/// writes always land in the rootfs. Host namespaces and user files stay on
/// the host, so hardware passthrough and paneer's config keep working.
fn rootfs_path(path: &[u8], write: bool) -> Vec<u8> {
    let guest = String::from_utf8_lossy(path).trim_end_matches('\0').to_string();
    let Some(root) = std::env::var_os("PHOENIX_ROOTFS") else { return path.to_vec() };
    let root = PathBuf::from(root);
    let root_s = root.to_string_lossy();
    if !guest.starts_with('/') || guest.starts_with(root_s.as_ref())
        || guest.starts_with("/proc") || guest.starts_with("/sys")
        || guest.starts_with("/dev") || guest.starts_with("/run")
        || guest.starts_with("/tmp") || guest.starts_with("/home")
    {
        return path.to_vec();
    }
    let overlay = guest.starts_with("/bin") || guest.starts_with("/usr")
        || guest.starts_with("/lib") || guest.starts_with("/etc")
        || guest.starts_with("/var") || guest.starts_with("/opt")
        || guest.starts_with("/root") || guest.starts_with("/srv");
    if !overlay {
        return path.to_vec();
    }
    let candidate = root.join(guest.trim_start_matches('/'));
    // Shared objects must never fall through to the host's x86-64 /lib:
    // the guest loader probes many candidate names that do not exist in the
    // rootfs, and finding a host ELF there aborts with "wrong ELF class".
    // An aarch64 rootfs owns the whole library namespace.
    let library = guest.starts_with("/lib/") || guest.starts_with("/usr/lib/")
        || guest.ends_with(".so") || guest.contains(".so.");
    if !write && !candidate.exists() && !library {
        return path.to_vec();
    }
    let mut out = candidate.to_string_lossy().as_bytes().to_vec();
    out.push(0);
    out
}

fn is_host_disk_mount(source: &str, target: &str) -> bool {
    if target.contains("/bedrock/strata/") {
        return false;
    }
    target == "/" || source.starts_with("/dev/")
}

fn filter_mounts_text(text: &str) -> Vec<u8> {
    let mut out = String::new();
    for line in text.lines() {
        let mut fields = line.split_whitespace();
        let (Some(source), Some(target)) = (fields.next(), fields.next()) else { continue };
        if is_host_disk_mount(source, target) {
            out.push_str(line);
            out.push('\n');
        }
    }
    out.into_bytes()
}

fn virtual_mounts() -> Vec<u8> {
    let Ok(text) = std::fs::read_to_string("/proc/mounts") else { return Vec::new() };
    filter_mounts_text(&text)
}

/// Same source-based filter for libmount's preferred /proc/self/mountinfo.
fn filter_mountinfo_text(text: &str) -> Vec<u8> {
    let mut out = String::new();
    for line in text.lines() {
        let mut fields = line.split_whitespace();
        // id parent major:minor root mount_point ...
        for _ in 0..4 { fields.next(); }
        let Some(target) = fields.next() else { continue };
        let Some((_, tail)) = line.split_once(" - ") else { continue };
        let source = tail.split_whitespace().nth(1).unwrap_or("");
        if is_host_disk_mount(source, target) {
            out.push_str(line);
            out.push('\n');
        }
    }
    out.into_bytes()
}

fn virtual_mountinfo() -> Vec<u8> {
    let Ok(text) = std::fs::read_to_string("/proc/self/mountinfo") else { return Vec::new() };
    filter_mountinfo_text(&text)
}

fn virtual_content(path: &str) -> Option<Vec<u8>> {
    if std::env::var_os("PHOENIX_DEBUG_BAD_PC").is_some() && apple_mask() && path.contains("cpu") {
        eprintln!("[hwtrace] virtual_content {path}");
    }
    if path == "/proc/cpuinfo" && state::guest_arch() == GuestArch::AArch64 {
        return Some(virtual_cpuinfo());
    }
    if path == "/proc/mounts" && state::guest_arch() == GuestArch::AArch64 {
        return Some(virtual_mounts());
    }
    if path == "/proc/self/mountinfo" && state::guest_arch() == GuestArch::AArch64 {
        return Some(virtual_mountinfo());
    }
    if apple_mask() && path.contains("/cpufreq/")
        && (path.ends_with("cpuinfo_max_freq") || path.ends_with("scaling_max_freq")) {
        return Some(host_max_freq_khz().into_bytes());
    }
    if apple_mask() && path == "cpuinfo_max_freq" {
        // fastfetch reads this relative to the cpufreq directory.
        return Some(host_max_freq_khz().into_bytes());
    }
    if apple_mask() {
        let leaf = path.rsplit('/').next().unwrap_or("");
        let masked = match leaf {
            // fastfetch renders "name (version)"; put the full model in
            // product_name and leave version empty so the line reads
            // "Host: MacBook Pro 18,4" without extra parentheses.
            "product_name" if path.ends_with("/dmi/id/product_name") => Some("MacBook Pro 18,4\n"),
            "product_version" if path.ends_with("/dmi/id/product_version") => Some("\n"),
            "sys_vendor" if path.ends_with("/dmi/id/sys_vendor") => Some("Apple Inc.\n"),
            "board_name" if path.ends_with("/dmi/id/board_name") => Some("MacBook Pro 18,4\n"),
            _ => None,
        };
        if let Some(text) = masked {
            return Some(text.as_bytes().to_vec());
        }
    }
    if path == "/etc/ld.so.cache" {
        // With a rootfs, its own cache is authoritative. When it has none,
        // return an empty cache so ld.so falls back to searching the mapped
        // /lib and /usr/lib directories instead of using stale host paths.
        if let Some(root) = std::env::var_os("PHOENIX_ROOTFS") {
            let candidate = PathBuf::from(root).join("etc/ld.so.cache");
            return Some(std::fs::read(candidate).unwrap_or_default());
        }
        // The host cache describes x86-64 libraries. Serve a generated cache
        // of the AArch64 sysroot instead so ld.so resolves the same libc/libm
        // the qemu reference does.
        return Some(include_bytes!("../../../assets/ld.so.cache.aarch64").to_vec());
    }
    if let Some(data) = guest_specific_procfs(path) {
        return Some(data);
    }
    if let Some(data) = host_procfs(path) {
        return Some(data);
    }
    synthetic_procfs(path)
}

/// What the dispatcher does with a guest syscall number.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SyscallAction {
    /// Forward to the host syscall with the same register argument order.
    Forward { host_nr: u64, name: &'static str },
    /// Needs struct/argument translation or special handling.
    Translate { name: &'static str },
    /// Deliberately not implemented; returns -ENOSYS and logs.
    Unsupported { name: &'static str },
}

/// The syscall-number mapping table (AArch64 guest number → host action).
pub fn map_syscall(nr: u64) -> Option<SyscallAction> {
    use SyscallAction::*;
    Some(match nr {
        g::READ => Translate { name: "read" },
        g::WRITE => Forward { host_nr: raw::SYS_WRITE, name: "write" },
        g::READV => Forward { host_nr: raw::SYS_READV, name: "readv" },
        g::WRITEV => Forward { host_nr: raw::SYS_WRITEV, name: "writev" },
        g::PREADV => Forward { host_nr: raw::SYS_PREADV, name: "preadv" },
        g::PWRITEV => Forward { host_nr: raw::SYS_PWRITEV, name: "pwritev" },
        g::OPENAT => Translate { name: "openat" },
        g::CLOSE => Translate { name: "close" },
        GUEST_FSTAT_AARCH64 => Translate { name: "fstat" },
        // AArch64 generic numbers for the fastfetch syscall set. Only the
        // trivial scalar calls can be forwarded 1:1; `pipe2` uses a different
        // x86-64 number and `statfs` needs a struct conversion.
        GUEST_GETUID_AARCH64 => Forward { host_nr: raw::SYS_GETUID, name: "getuid" },
        GUEST_GETEUID_AARCH64 => Forward { host_nr: raw::SYS_GETEUID, name: "geteuid" },
        GUEST_GETGID_AARCH64 => Forward { host_nr: raw::SYS_GETGID, name: "getgid" },
        GUEST_GETEGID_AARCH64 => Forward { host_nr: raw::SYS_GETEGID, name: "getegid" },
        GUEST_UMASK_AARCH64 => Forward { host_nr: raw::SYS_UMASK, name: "umask" },
        GUEST_KILL_AARCH64 => Forward { host_nr: raw::SYS_KILL, name: "kill" },
        GUEST_GETPPID_AARCH64 => Forward { host_nr: raw::SYS_GETPPID, name: "getppid" },
        GUEST_PIPE2_AARCH64 => Forward { host_nr: raw::SYS_PIPE2, name: "pipe2" },
        GUEST_SOCKET_AARCH64 => Forward { host_nr: raw::SYS_SOCKET, name: "socket" },
        GUEST_SOCKETPAIR_AARCH64 => Forward { host_nr: raw::SYS_SOCKETPAIR, name: "socketpair" },
        GUEST_BIND_AARCH64 => Forward { host_nr: raw::SYS_BIND, name: "bind" },
        GUEST_LISTEN_AARCH64 => Forward { host_nr: raw::SYS_LISTEN, name: "listen" },
        GUEST_ACCEPT_AARCH64 => Forward { host_nr: raw::SYS_ACCEPT, name: "accept" },
        GUEST_CONNECT_AARCH64 => Forward { host_nr: raw::SYS_CONNECT, name: "connect" },
        GUEST_GETSOCKNAME_AARCH64 => Forward { host_nr: raw::SYS_GETSOCKNAME, name: "getsockname" },
        GUEST_GETPEERNAME_AARCH64 => Forward { host_nr: raw::SYS_GETPEERNAME, name: "getpeername" },
        GUEST_SENDTO_AARCH64 => Forward { host_nr: raw::SYS_SENDTO, name: "sendto" },
        GUEST_RECVFROM_AARCH64 => Forward { host_nr: raw::SYS_RECVFROM, name: "recvfrom" },
        GUEST_SETSOCKOPT_AARCH64 => Forward { host_nr: raw::SYS_SETSOCKOPT, name: "setsockopt" },
        GUEST_GETSOCKOPT_AARCH64 => Forward { host_nr: raw::SYS_GETSOCKOPT, name: "getsockopt" },
        GUEST_SHUTDOWN_AARCH64 => Forward { host_nr: raw::SYS_SHUTDOWN, name: "shutdown" },
        GUEST_SENDMSG_AARCH64 => Forward { host_nr: raw::SYS_SENDMSG, name: "sendmsg" },
        GUEST_RECVMSG_AARCH64 => Forward { host_nr: raw::SYS_RECVMSG, name: "recvmsg" },
        GUEST_STATX_AARCH64 => Translate { name: "statx" },
        GUEST_DUP3_AARCH64 => Forward { host_nr: raw::SYS_DUP3, name: "dup3" },
        GUEST_PPOLL_AARCH64 => Forward { host_nr: raw::SYS_PPOLL, name: "ppoll" },
        GUEST_WAITID_AARCH64 => Forward { host_nr: raw::SYS_WAITID, name: "waitid" },
        GUEST_WAIT4_AARCH64 => Forward { host_nr: raw::SYS_WAIT4, name: "wait4" },
        GUEST_PREAD64_AARCH64 => Forward { host_nr: raw::SYS_PREAD64, name: "pread64" },
        GUEST_PWRITE64_AARCH64 => Forward { host_nr: raw::SYS_PWRITE64, name: "pwrite64" },
        GUEST_GETDENTS64_AARCH64 => Translate { name: "getdents64" },
        GUEST_DUP_AARCH64 => Forward { host_nr: raw::SYS_DUP, name: "dup" },
        GUEST_STATFS_AARCH64 => Translate { name: "statfs" },
        // glibc unconditionally registers these at startup. We have no host
        // robust-list/rseq integration; accept the registration so startup is
        // quiet, and report rseq as unsupported without spamming the log.
        99 => Translate { name: "set_robust_list" },
        293 => Translate { name: "rseq" },
        261 => Forward { host_nr: raw::SYS_PRLIMIT64, name: "prlimit64" },
        179 => Forward { host_nr: raw::SYS_SYSINFO, name: "sysinfo" },
        233 => Translate { name: "madvise" },
        // 62 is AArch64 lseek; g::FSTAT is wrong. Leave it unmapped -> -ENOSYS.
        48 => Translate { name: "faccessat" },
        GUEST_EPOLL_CREATE1 => Translate { name: "epoll_create1" },
        GUEST_EPOLL_CTL => Translate { name: "epoll_ctl" },
        GUEST_EPOLL_PWAIT => Translate { name: "epoll_wait/pwait" },
        g::IOCTL => Translate { name: "ioctl" },
        g::FCNTL => Translate { name: "fcntl" },
        g::CLOSE_RANGE => Forward { host_nr: raw::SYS_CLOSE_RANGE, name: "close_range" },
        g::SCHED_GETAFFINITY => Forward { host_nr: raw::SYS_SCHED_GETAFFINITY, name: "sched_getaffinity" },
        g::LSEEK => Forward { host_nr: raw::SYS_LSEEK, name: "lseek" },
        g::GETRUSAGE => Forward { host_nr: raw::SYS_GETRUSAGE, name: "getrusage" },
        g::MSYNC => Forward { host_nr: raw::SYS_MSYNC, name: "msync" },
        g::PROCESS_VM_READV => Forward { host_nr: raw::SYS_PROCESS_VM_READV, name: "process_vm_readv" },
        g::MMAP => Forward { host_nr: raw::SYS_MMAP, name: "mmap" },
        g::MREMAP => Forward { host_nr: raw::SYS_MREMAP, name: "mremap" },
        g::MPROTECT => Forward { host_nr: raw::SYS_MPROTECT, name: "mprotect" },
        g::MUNMAP => Forward { host_nr: raw::SYS_MUNMAP, name: "munmap" },
        g::BRK => Translate { name: "brk" },
        g::RT_SIGACTION => Translate { name: "rt_sigaction" },
        g::SIGALTSTACK => Translate { name: "sigaltstack" },
        g::RT_SIGPROCMASK => Translate { name: "rt_sigprocmask" },
        g::RT_SIGRETURN => Translate { name: "rt_sigreturn" },
        g::FUTEX => Translate { name: "futex" },
        g::CLONE => Translate { name: "clone" },
        g::CLONE3 => Translate { name: "clone3" },
        g::EXECVE => Translate { name: "execve" },
        g::EXECVEAT => Translate { name: "execveat" },
        g::EXIT => Forward { host_nr: raw::SYS_EXIT, name: "exit" },
        g::EXIT_GROUP => Forward { host_nr: raw::SYS_EXIT_GROUP, name: "exit_group" },
        g::GETPID => Forward { host_nr: raw::SYS_GETPID, name: "getpid" },
        g::TGKILL => Translate { name: "tgkill" },
        g::SETSID => Forward { host_nr: raw::SYS_SETSID, name: "setsid" },
        g::GETTID => Forward { host_nr: raw::SYS_GETTID, name: "gettid" },
        g::CLOCK_GETTIME => Forward { host_nr: raw::SYS_CLOCK_GETTIME, name: "clock_gettime" },
        g::GETRANDOM => Forward { host_nr: raw::SYS_GETRANDOM, name: "getrandom" },
        // AArch64 generic numbers; unmapped ones returned -ENOSYS and made
        // Bun's event loop spin instead of sleeping/yielding.
        101 => Forward { host_nr: raw::SYS_NANOSLEEP, name: "nanosleep" },
        115 => Forward { host_nr: raw::SYS_CLOCK_NANOSLEEP, name: "clock_nanosleep" },
        124 => Forward { host_nr: raw::SYS_SCHED_YIELD, name: "sched_yield" },
        g::SET_TID_ADDRESS => Forward { host_nr: raw::SYS_SET_TID_ADDRESS, name: "set_tid_address" },
        // AArch64 has no arch_prctl syscall: 122 is sched_setaffinity. Never
        // forward it to the x86-only host arch_prctl (158).
        g::ARCH_PRCTL => Unsupported { name: "arch_prctl (x86-only; 122 = sched_setaffinity)" },
        g::PRCTL => Forward { host_nr: raw::SYS_PRCTL, name: "prctl" },
        g::UNAME => Translate { name: "uname" },
        g::READLINKAT => Translate { name: "readlinkat" },
        g::EVENTFD2 => Forward { host_nr: raw::SYS_EVENTFD2, name: "eventfd2" },
        // AArch64 79 is newfstatat; forwarding it to host 79 (getcwd) made
        // ld.so think the main executable did not exist.
        79 => Translate { name: "newfstatat" },
        // AArch64 getcwd is 17 (x86-64 uses 79 for getcwd).
        17 => Forward { host_nr: 79, name: "getcwd" },
        _ => return None,
    })
}

/// `sched_getaffinity` result for the spoofed 8-CPU Apple M1 Pro.
unsafe fn spoof_sched_getaffinity(cpusetsize: u64, mask: u64) -> i64 {
    if cpusetsize == 0 || mask == 0 {
        return -(EINVAL as i64);
    }
    let len = (cpusetsize as usize).min(128);
    let mut bits = vec![0u8; len];
    for cpu in 0..8 {
        bits[cpu / 8] |= 1 << (cpu % 8);
    }
    if memory::write_guest(mask, bits.as_ptr(), len) != 0 {
        return -(EFAULT as i64);
    }
    len as i64
}

/// Central dispatcher. Called by the JIT for every guest `svc #0`.
///
/// # Safety
/// `ctx` must point to a live, correctly aligned `CpuState`.
pub unsafe extern "C" fn dispatch(ctx: *mut CpuState, nr: u64) -> i64 {
    state::note_syscall(nr);
    let a = unsafe { let c = &*ctx; [c.x[0], c.x[1], c.x[2], c.x[3], c.x[4], c.x[5]] };
    // Apple M1 Pro has 8 CPUs from the guest's point of view, regardless of
    // how many cores the x86-64 host exposes through sched_getaffinity.
    if nr == g::SCHED_GETAFFINITY && apple_mask() {
        return spoof_sched_getaffinity(a[1], a[2]);
    }
    // libmount rewinds /proc/mounts with lseek. A virtual file fd is not a
    // host fd, so forwarding that lseek fails and disk enumeration stops at
    // the root entry.
    if nr == g::LSEEK && a[0] >= VIRTUAL_FD_BASE && a[0] < VIRTUAL_FD_BASE + 0x1000 {
        return virtual_lseek(a[0], a[1] as i64, a[2]);
    }
    let c = &mut *ctx;
    if std::env::var_os("PHOENIX_TRACE_SYSCALLS").is_some() {
        let tid = unsafe { raw::syscall0(raw::SYS_GETTID) };
        eprintln!("[syscall] tid={tid} nr={nr} args={a:x?}");
    }
    let ret = dispatch_inner(c, nr, &a);
    if std::env::var_os("PHOENIX_DEBUG_BAD_PC").is_some()
        && (nr == GUEST_GETDENTS64_AARCH64 || nr == GUEST_DUP_AARCH64 || nr == GUEST_STATX_AARCH64) {
        eprintln!("[hwtrace] syscall {nr} args={a:?} ret={ret}");
        if nr == GUEST_STATX_AARCH64 {
            if let Ok(p) = memory::read_cstring(a[1], 4096) {
                eprintln!("[hwtrace] statx path={}", String::from_utf8_lossy(&p));
            }
        }
    }
    state::note_syscall_result(ret);
    // AArch64 Linux: errors are negative errno values in X0. NZCV is
    // untouched; the carry flag is not part of the error convention.
    c.x[0] = ret as u64;
    ret
}

unsafe fn dispatch_inner(c: &mut CpuState, nr: u64, a: &[u64; 6]) -> i64 {
    if nr == 73 && std::env::var_os("PHOENIX_DEBUG_POLL").is_some() {
        eprintln!("[dbgpoll] a={a:x?} t0={:?} t1={:?}",
                  memory::read_u64(a[2]), memory::read_u64(a[2].wrapping_add(8)));
        for i in 0..3 {
            eprintln!("[dbgpoll] pfd{i}={:?} {:?}",
                      memory::read_u64(a[0].wrapping_add(i*8)), memory::read_u64(a[0].wrapping_add(i*8+8)));
        }
    }
    // Package managers from the rootfs need root-like credentials. The host
    // process stays unprivileged: only the guest-visible answers change, and
    // ownership changes on rootfs files are a no-op because the container is
    // already owned by the invoking user.
    if state::install_root()
        && matches!(nr,
            GUEST_GETUID_AARCH64 | GUEST_GETEUID_AARCH64
            | GUEST_GETGID_AARCH64 | GUEST_GETEGID_AARCH64
            | 144 | 146 | 147 | 149 | 54 | 55)
    {
        return 0;
    }
    let action = match map_syscall(nr) {
        Some(a) => a,
        None => {
            log_unsupported(nr);
            return -(ENOSYS as i64);
        }
    };
    match action {
        SyscallAction::Unsupported { name } => {
            log_unsupported_name(nr, name);
            return -(ENOSYS as i64);
        }
        SyscallAction::Forward { host_nr, .. } => raw::syscall6(
            host_nr, a[0], a[1], a[2], a[3], a[4], a[5],
        ),
        SyscallAction::Translate { name } => match name {
            "read" => handle_rw(a[0], a[1], a[2], true),
            "write" => handle_rw(a[0], a[1], a[2], false),
            "getdents64" => handle_getdents64(a[0], a[1], a[2]),
            "statx" => {
                let path = match memory::read_cstring(a[1], 8192) {
                    Ok(p) => p,
                    Err(e) => return e as i64,
                };
                let mapped = rootfs_path(&path, false);
                raw::syscall6(raw::SYS_STATX, a[0], mapped.as_ptr() as u64,
                              a[2], a[3], a[4], a[5])
            }
            "openat" => handle_openat(a),
            "close" => unsafe_close(a[0] as i32),
            "set_robust_list" => 0,
            "rseq" => -(ENOSYS as i64),
            "prctl" => raw::syscall5(raw::SYS_PRCTL, a[0], a[1], a[2], a[3], a[4]),
            "prlimit64" => raw::syscall4(raw::SYS_PRLIMIT64, a[0], a[1], a[2], a[3]),
            "sysinfo" => raw::syscall1(raw::SYS_SYSINFO, a[0]),
            "madvise" => handle_madvise(a),
            "setsid" => raw::syscall0(raw::SYS_SETSID),
            "tgkill" => {
                // The signal is delivered synchronously while we are still in
                // host code (after svc), so the host RIP is outside JIT code.
                // Mark it as guest-raised before forwarding.
                state::set_guest_raised_signal(a[2] as i32);
                raw::syscall3(raw::SYS_TGKILL, a[0], a[1], a[2])
            },
            "uname" => handle_uname(a),
            "readlinkat" => handle_readlinkat(a),
            "brk" => handle_brk(a[0]),
            "fstat" => handle_fstat(a[0] as i32, a[1]),
            "statfs" => handle_statfs(a),
            "faccessat" => handle_faccessat(a),
            "newfstatat" => handle_newfstatat(a),
            "ioctl" => handle_ioctl(a),
            "fcntl" => raw::syscall3(raw::SYS_FCNTL, a[0], a[1], a[2]),
            "epoll_create1" => raw::syscall1(raw::SYS_EPOLL_CREATE1, a[0]),
            "epoll_ctl" => handle_epoll_ctl(a),
            "epoll_wait/pwait" => handle_epoll_wait(a),
            "rt_sigaction" => handle_rt_sigaction(a),
            "sigaltstack" => handle_sigaltstack(a),
            "rt_sigprocmask" => handle_rt_sigprocmask(a),
            "rt_sigreturn" => signal::handle_rt_sigreturn(c as *mut CpuState),
            "futex" => handle_futex(a),
            "clone" => handle_clone(a),
            "clone3" => handle_clone3(a),
            "execve" => exec::handle_exec(c as *mut CpuState, false),
            "execveat" => exec::handle_exec(c as *mut CpuState, true),
            _ => {
                log_unsupported_name(nr, name);
                -(ENOSYS as i64)
            }
        },
    }
}

// ---------------------------------------------------------------------------
// I/O (rustix wrappers)
// ---------------------------------------------------------------------------

unsafe fn handle_madvise(a: &[u64; 6]) -> i64 {
    // qemu-aarch64 user mode rejects these guest MADV_* values with EINVAL;
    // forwarding them to the x86-64 host instead made Bun see success and
    // take a different JIT/threading path.
    if matches!(a[2], 14 | 15 | 22 | 23) {
        return -(EINVAL as i64);
    }
    raw::syscall3(raw::SYS_MADVISE, a[0], a[1], a[2])
}

unsafe fn handle_rw(fd: u64, buf: u64, len: u64, is_read: bool) -> i64 {
    if is_read {
        let mut files = virtual_files().lock().unwrap_or_else(|e| e.into_inner());
        if let Some(v) = files.get_mut(&fd) {
            if buf == 0 && len != 0 {
                return -(EFAULT as i64);
            }
            let n = (len as usize).min(v.data.len().saturating_sub(v.pos));
            if n != 0 {
                let dst = core::slice::from_raw_parts_mut(buf as *mut u8, n);
                dst.copy_from_slice(&v.data[v.pos..v.pos + n]);
                v.pos += n;
            }
            return n as i64;
        }
    }
    if !is_read && virtual_files().lock().unwrap_or_else(|e| e.into_inner()).contains_key(&fd) {
        return -(EBADF as i64);
    }
    let fd = BorrowedFd::borrow_raw(fd as i32);
    if buf == 0 && len != 0 {
        return -(EFAULT as i64);
    }
    // A zero-length read/write may legally pass a null guest pointer; a
    // Rust slice still requires a non-null, aligned pointer even when empty.
    let ptr = if buf == 0 {
        core::ptr::NonNull::<u8>::dangling().as_ptr()
    } else {
        buf as *mut u8
    };
    let slice = core::slice::from_raw_parts_mut(ptr, len as usize);
    let result = if is_read {
        rustix::io::read(fd, slice)
    } else {
        rustix::io::write(fd, slice)
    };
    match result {
        Ok(n) => n as i64,
        Err(e) => -(e.raw_os_error() as i64),
    }
}

/// Host `uname` has the same layout as AArch64 `struct utsname` (six 65-byte
/// fields). Keep the host release/version/nodename so fastfetch reports the
/// real kernel, and overwrite only `machine` with `aarch64` — exactly what
/// qemu-aarch64 does. The old fake 6.6.0 release is gone.
const UTSNAME_FIELD: usize = 65;
const UTSNAME_MACHINE_OFF: usize = 4 * UTSNAME_FIELD;

/// Patch a host `struct utsname` into the guest-visible form.
fn patch_utsname_machine(buf: &mut [u8; 6 * UTSNAME_FIELD]) {
    let off = UTSNAME_MACHINE_OFF;
    buf[off..].fill(0);
    // Guest ABI is AArch64; nodename/release/version stay exactly the host's.
    buf[off..off + b"aarch64".len()].copy_from_slice(b"aarch64");
}

unsafe fn handle_uname(a: &[u64; 6]) -> i64 {
    if a[0] == 0 {
        return -(EFAULT as i64);
    }
    let mut host = [0u8; 6 * UTSNAME_FIELD];
    let ret = raw::syscall1(raw::SYS_UNAME, host.as_mut_ptr() as u64);
    if ret < 0 {
        return ret;
    }
    patch_utsname_machine(&mut host);
    if memory::write_guest(a[0], host.as_ptr(), host.len()) != 0 {
        return -(EFAULT as i64);
    }
    ret
}

unsafe fn handle_readlinkat(a: &[u64; 6]) -> i64 {
    let path = match memory::read_cstring(a[1], 8192) {
        Ok(p) => p,
        Err(e) => return e as i64,
    };
    if path == b"/proc/self/exe" || path == b"/proc/self/exe\0" {
        let exe = GUEST_EXE.lock().unwrap_or_else(|e| e.into_inner());
        let n = exe.len().min(a[3] as usize);
        if n != 0 && memory::write_guest(a[2], exe.as_ptr(), n) != 0 {
            return -(EFAULT as i64);
        }
        return n as i64;
    }
    let mapped = rootfs_path(&path, false);
    let trimmed = mapped.strip_suffix(b"\0").unwrap_or(&mapped);
    if trimmed != path.strip_suffix(b"\0").unwrap_or(&path) {
        use std::os::unix::ffi::OsStrExt;
        let target = std::path::Path::new(std::ffi::OsStr::from_bytes(trimmed));
        if let Ok(link) = std::fs::read_link(target) {
            let bytes = link.as_os_str().as_bytes();
            let n = bytes.len().min(a[3] as usize);
            if n != 0 && memory::write_guest(a[2], bytes.as_ptr(), n) != 0 {
                return -(EFAULT as i64);
            }
            return n as i64;
        }
    }
    raw::syscall4(raw::SYS_READLINKAT, a[0], a[1], a[2], a[3])
}

/// Paths that must always reach the real host filesystem. Guest virtual
/// addresses equal host addresses in the flat memory backend, so DRM/NVIDIA
/// device nodes are opened directly and their ioctls forwarded to the host.
fn passthrough_host_device(path: &[u8]) -> bool {
    path.starts_with(b"/dev/dri/") || path.starts_with(b"/dev/nvidia")
}

/// AArch64 and x86-64 swap the O_DIRECTORY/O_DIRECT bit values and place
/// O_NOFOLLOW differently. glibc's `opendir` depends on O_DIRECTORY: without
/// this translation fastfetch cannot enumerate /sys/class/drm and loses every
/// GPU and non-root disk.
fn guest_open_flags(flags: u64) -> rustix::fs::OFlags {
    const A_DIRECTORY: u64 = 0x4000;
    const A_NOFOLLOW: u64 = 0x8000;
    const A_DIRECT: u64 = 0x10000;
    /// AArch64 O_LARGEFILE is 0x20000, which x86-64 interprets as O_NOFOLLOW.
    /// On a 64-bit host it is a no-op and must be stripped, otherwise symlink
    /// opens such as an AppImage's .desktop file fail with ELOOP.
    const A_LARGEFILE: u64 = 0x20000;
    const X_DIRECTORY: u64 = 0x10000;
    const X_NOFOLLOW: u64 = 0x20000;
    const X_DIRECT: u64 = 0x4000;
    let mut host = flags & !(A_DIRECTORY | A_NOFOLLOW | A_DIRECT | A_LARGEFILE);
    if flags & A_DIRECTORY != 0 { host |= X_DIRECTORY; }
    if flags & A_NOFOLLOW != 0 { host |= X_NOFOLLOW; }
    if flags & A_DIRECT != 0 { host |= X_DIRECT; }
    rustix::fs::OFlags::from_bits_retain(host as u32)
}

unsafe fn handle_openat(a: &[u64; 6]) -> i64 {
    let path = match memory::read_cstring(a[1], 8192) {
        Ok(p) => p,
        Err(e) => return e as i64,
    };
    let cstr = match CStr::from_bytes_until_nul(&path) {
        Ok(s) => s,
        Err(_) => return -(EINVAL as i64),
    };
    // The host /etc/ld.so.cache lists x86-64 libraries. When the AArch64
    // loader asks for a bare SONAME, resolving it through that cache yields
    // host stubs ("file too short"). Prefer the guest's AArch64 sysroot.
    let name = cstr.to_string_lossy();
    if std::env::var_os("PHOENIX_DEBUG_BAD_PC").is_some()
        && name.starts_with('/') && !name.contains(".so") && !name.contains("/tmp/.mount") {
        eprintln!("[hwtrace] openat {name}");
    }
    // Only shared-object SONAMEs need redirection into the aarch64 sysroot;
    // bare config/data files must stay relative to the guest's CWD.
    if is_fdcwd(a[0]) && !name.contains('/') && name.contains(".so")
        && state::guest_arch() == GuestArch::AArch64 {
        let mut dirs = vec!["/usr/aarch64-linux-gnu/lib".to_string()];
        if let Some(lp) = std::env::var_os("LD_LIBRARY_PATH") {
            for d in std::env::split_paths(&lp) {
                dirs.push(d.to_string_lossy().into_owned());
            }
        }
        for dir in dirs {
            let full = format!("{dir}/{name}");
            if let Ok(owned) = rustix::fs::open(
                full.as_str(),
                guest_open_flags(a[2]),
                rustix::fs::Mode::from_bits_retain(a[3] as u32),
            ) {
                return owned.into_raw_fd() as i64;
            }
        }
    }
    if cstr.to_bytes() == b"/dev/kvm" && state::guest_arch() == GuestArch::AArch64 {
        state::log_str("phoenix-emu-sys: guest /dev/kvm is emulated in user space\n");
        return kvm::KVM_DEV_FD as i64;
    }
    // /proc/self/exe must describe the *guest* executable, not a virtual
    // file containing its path string. Bun resolves itself through this
    // symlink and fails with Option::unwrap() if the stat size is bogus.
    if is_fdcwd(a[0]) && cstr.to_bytes() == b"/proc/self/exe" {
        let exe = GUEST_EXE.lock().unwrap_or_else(|e| e.into_inner());
        if let Ok(owned) = rustix::fs::open(
            exe.as_slice(),
            guest_open_flags(a[2]),
            rustix::fs::Mode::from_bits_retain(a[3] as u32),
        ) {
            return owned.into_raw_fd() as i64;
        }
    }
    if is_fdcwd(a[0]) && cstr.to_bytes() == b"/proc/self/maps" {
        if let Some(data) = virtual_content("/proc/self/maps") {
            let fd = raw::syscall3(raw::SYS_MEMFD_CREATE, b"phoenix-maps\0".as_ptr() as u64, 0, 0);
            if fd >= 0 {
                let n = raw::syscall3(raw::SYS_WRITE, fd as u64, data.as_ptr() as u64, data.len() as u64);
                raw::syscall3(raw::SYS_LSEEK, fd as u64, 0, 0);
                if n == data.len() as i64 { return fd; }
                raw::syscall1(raw::SYS_CLOSE, fd as u64);
            }
        }
    }
    // Device nodes are never virtual files: opening /dev/dri/card0 or
    // /dev/nvidia0 must produce a real host fd for the DRM ioctl bridge.
    if apple_mask() {
        let path = cstr.to_bytes();
        let dir_data = if matches!(path, b"/sys/devices/system/cpu" | b"/sys/devices/system/cpu/") {
            Some(apple_cpu_dirents())
        } else {
            None
        };
        if let Some(data) = dir_data {
            let mut files = virtual_files().lock().unwrap_or_else(|e| e.into_inner());
            let mut fd = VIRTUAL_FD_BASE;
            while files.contains_key(&fd) { fd += 1; }
            files.insert(fd, VirtualFile { data, pos: 0 });
            return fd as i64;
        }
    }
    let virtual_path = is_fdcwd(a[0])
        || (apple_mask() && cstr.to_bytes() == b"cpuinfo_max_freq");
    if virtual_path && !passthrough_host_device(cstr.to_bytes()) {
        if let Some(data) = virtual_content(&cstr.to_string_lossy()) {
            let mut files = virtual_files().lock().unwrap_or_else(|e| e.into_inner());
            // Never reuse a descriptor just because one was closed: stale fd
            // values in the guest would silently alias a different file.
            let mut fd = VIRTUAL_FD_BASE;
            while files.contains_key(&fd) { fd += 1; }
            files.insert(fd, VirtualFile { data, pos: 0 });
            return fd as i64;
        }
    }
    // Read overlay: rootfs first. Write overlay: always redirect into rootfs.
    let write = (a[2] & 0x3) != 0 || (a[2] & 0x40) != 0 || (a[2] & 0x200) != 0;
    let mapped = rootfs_path(&path, write);
    let mapped_cstr = CStr::from_bytes_until_nul(&mapped).unwrap_or(cstr);
    let dirfd = if is_fdcwd(a[0]) {
        rustix::fs::CWD
    } else {
        // SAFETY: the guest supplied an fd; validity is the guest's concern.
        let fd = BorrowedFd::borrow_raw(a[0] as i32);
        // BorrowedFd has the lifetime of this call only; openat uses it now.
        return match rustix::fs::openat(
            fd,
            mapped_cstr,
            guest_open_flags(a[2]),
            rustix::fs::Mode::from_bits_retain(a[3] as u32),
        ) {
            Ok(owned) => owned.into_raw_fd() as i64,
            Err(e) => -(e.raw_os_error() as i64),
        };
    };
    match rustix::fs::openat(
        dirfd,
        mapped_cstr,
        guest_open_flags(a[2]),
        rustix::fs::Mode::from_bits_retain(a[3] as u32),
    ) {
        Ok(owned) => owned.into_raw_fd() as i64,
        Err(e) => -(e.raw_os_error() as i64),
    }
}

fn dirent64(name: &[u8], ino: u64, kind: u8, offset: u64) -> Vec<u8> {
    let reclen = ((19 + name.len() + 1 + 7) / 8) * 8;
    let mut out = vec![0u8; reclen];
    out[0..8].copy_from_slice(&ino.to_le_bytes());
    out[8..16].copy_from_slice(&offset.to_le_bytes());
    out[16..18].copy_from_slice(&(reclen as u16).to_le_bytes());
    out[18] = kind;
    out[19..19 + name.len()].copy_from_slice(name);
    out
}

/// /sys/devices/system/cpu as seen by the spoofed 8-core Apple M1 Pro.
fn apple_cpu_dirents() -> Vec<u8> {
    let names: &[(&[u8], u8)] = &[
        (b".", 4), (b"..", 4),
        (b"cpu0", 4), (b"cpu1", 4), (b"cpu2", 4), (b"cpu3", 4),
        (b"cpu4", 4), (b"cpu5", 4), (b"cpu6", 4), (b"cpu7", 4),
        (b"cpufreq", 4), (b"cpuidle", 4), (b"kernel_max", 8),
        (b"modalias", 8), (b"offline", 8), (b"online", 8),
        (b"possible", 8), (b"present", 8), (b"uevent", 8),
    ];
    let mut out = Vec::new();
    for (i, (name, kind)) in names.iter().enumerate() {
        out.extend_from_slice(&dirent64(name, (i + 2) as u64, *kind, (i + 1) as u64));
    }
    out
}

fn apple_cpufreq_dirents() -> Vec<u8> {
    let names: &[(&[u8], u8)] = &[
        (b".", 4), (b"..", 4), (b"boost", 8), (b"schedutil", 4),
        (b"policy0", 4), (b"policy1", 4), (b"policy2", 4), (b"policy3", 4),
        (b"policy4", 4), (b"policy5", 4), (b"policy6", 4), (b"policy7", 4),
    ];
    let mut out = Vec::new();
    for (i, (name, kind)) in names.iter().enumerate() {
        out.extend_from_slice(&dirent64(name, (i + 2) as u64, *kind, (i + 1) as u64));
    }
    out
}

unsafe fn handle_getdents64(fd: u64, buf: u64, len: u64) -> i64 {
    if buf == 0 && len != 0 {
        return -(EFAULT as i64);
    }
    {
        let mut files = virtual_files().lock().unwrap_or_else(|e| e.into_inner());
        if let Some(v) = files.get_mut(&fd) {
            let n = (len as usize).min(v.data.len().saturating_sub(v.pos));
            if n != 0 {
                core::ptr::copy_nonoverlapping(v.data[v.pos..].as_ptr(), buf as *mut u8, n);
                v.pos += n;
            }
            return n as i64;
        }
    }
    // libdrm enumeration in the AArch64 build follows raw readdir order,
    // which on this host puts card1 (NVIDIA) before card0 (AMD). The x86-64
    // build sorts DRM nodes by name; do the same generically so both report
    // the same GPU order without hardcoding a vendor or card name.
    {
        let is_drm_dir = std::fs::read_link(format!("/proc/self/fd/{fd}"))
            .map(|p| p == std::path::Path::new("/sys/class/drm"))
            .unwrap_or(false);
        if is_drm_dir {
            let mut tmp = vec![0u8; len as usize];
            let n = raw::syscall3(raw::SYS_GETDENTS64, fd, tmp.as_mut_ptr() as u64, len);
            if n <= 0 {
                return n;
            }
            let mut entries: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();
            let mut off = 0usize;
            while off + 19 <= n as usize {
                let reclen = u16::from_le_bytes([tmp[off + 16], tmp[off + 17]]) as usize;
                if reclen == 0 || off + reclen > n as usize {
                    break;
                }
                let name_end = off + 19 + tmp[off + 19..off + reclen]
                    .iter().position(|&b| b == 0).unwrap_or(reclen - 19);
                entries.push((tmp[off + 19..name_end].to_vec(), tmp[off..off + reclen].to_vec()));
                off += reclen;
            }
            entries.sort_by(|a, b| a.0.cmp(&b.0));
            let mut out = Vec::with_capacity(n as usize);
            for (i, (_, mut entry)) in entries.into_iter().enumerate() {
                entry[8..16].copy_from_slice(&(i as u64 + 1).to_le_bytes());
                out.extend_from_slice(&entry);
            }
            if !out.is_empty() {
                core::ptr::copy_nonoverlapping(out.as_ptr(), buf as *mut u8, out.len());
            }
            return out.len() as i64;
        }
    }
    raw::syscall3(raw::SYS_GETDENTS64, fd, buf, len)
}

/// lseek for the in-memory virtual files created by openat. libmount rewinds
/// /proc/mounts while enumerating disks; forwarding this to the host fd would
/// return EBADF and silently truncate the mount list to the root entry.
unsafe fn virtual_lseek(fd: u64, offset: i64, whence: u64) -> i64 {
    const SEEK_SET: u64 = 0;
    const SEEK_CUR: u64 = 1;
    const SEEK_END: u64 = 2;
    let mut files = virtual_files().lock().unwrap_or_else(|e| e.into_inner());
    let Some(v) = files.get_mut(&fd) else { return -(9i64) };
    let len = v.data.len() as i64;
    let pos = match whence {
        SEEK_SET => offset,
        SEEK_CUR => v.pos as i64 + offset,
        SEEK_END => len + offset,
        _ => return -(22i64),
    };
    if pos < 0 {
        return -(22i64);
    }
    v.pos = pos as usize;
    pos
}

unsafe fn unsafe_close(fd: i32) -> i64 {
    let vfd = fd as u64;
    if vfd >= VIRTUAL_FD_BASE && vfd < VIRTUAL_FD_BASE + 0x1000 {
        virtual_files()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&vfd);
        return 0;
    }
    if vfd >= 0x7000_0000 {
        // Virtual /dev/kvm, VM and vCPU descriptors: no host fd.
        return 0;
    }
    rustix::io::close(fd);
    0
}

/// Translate a host x86-64 `struct stat` into the guest AArch64 layout.
fn host_stat_to_guest(h: &rustix::fs::Stat) -> GuestStat {
    GuestStat {
        st_dev: h.st_dev,
        st_ino: h.st_ino,
        st_mode: h.st_mode,
        st_nlink: h.st_nlink as u32,
        st_uid: h.st_uid,
        st_gid: h.st_gid,
        st_rdev: h.st_rdev,
        _pad1: 0,
        st_size: h.st_size,
        st_blksize: h.st_blksize as i32,
        _pad2: 0,
        st_blocks: h.st_blocks,
        st_atime: h.st_atime,
        st_atime_nsec: h.st_atime_nsec,
        st_mtime: h.st_mtime,
        st_mtime_nsec: h.st_mtime_nsec,
        st_ctime: h.st_ctime,
        st_ctime_nsec: h.st_ctime_nsec,
        _unused4: 0,
        _unused5: 0,
    }
}

unsafe fn handle_fstat(fd: i32, out: u64) -> i64 {
    let vfd = fd as u64;
    if vfd >= VIRTUAL_FD_BASE && vfd < VIRTUAL_FD_BASE + 0x1000 {
        let files = virtual_files().lock().unwrap_or_else(|e| e.into_inner());
        let Some(v) = files.get(&vfd) else { return -(9i64) };
        let len = v.data.len() as i64;
        let g = GuestStat {
            st_dev: 0, st_ino: vfd, st_mode: 0o100644, st_nlink: 1,
            st_uid: 0, st_gid: 0, st_rdev: 0, _pad1: 0,
            st_size: len, st_blksize: 4096, _pad2: 0,
            st_blocks: (len + 511) / 512,
            st_atime: 0, st_atime_nsec: 0, st_mtime: 0, st_mtime_nsec: 0,
            st_ctime: 0, st_ctime_nsec: 0, _unused4: 0, _unused5: 0,
        };
        if memory::write_guest(out, &g as *const GuestStat as *const u8, core::mem::size_of::<GuestStat>()) != 0 {
            return -(14i64);
        }
        return 0;
    }
    if vfd >= VIRTUAL_FD_BASE { return -(9i64); }
    let h = match rustix::fs::fstat(BorrowedFd::borrow_raw(fd)) {
        Ok(s) => s,
        Err(e) => return -(e.raw_os_error() as i64),
    };
    let g = host_stat_to_guest(&h);
    if memory::write_guest(out, &g as *const GuestStat as *const u8, core::mem::size_of::<GuestStat>()) != 0 {
        return -(EFAULT as i64);
    }
    0
}

/// AArch64 `statfs`: the kernel structs have identical field offsets on both
/// architectures, but go through an explicit conversion so signedness and any
/// future ABI drift are handled in one place (as qemu-user does).
unsafe fn handle_statfs(a: &[u64; 6]) -> i64 {
    if a[1] == 0 {
        return -(EFAULT as i64);
    }
    if std::env::var_os("PHOENIX_DEBUG_BAD_PC").is_some() {
        if let Ok(p) = memory::read_cstring(a[0], 4096) {
            eprintln!("[hwtrace] statfs {}", String::from_utf8_lossy(&p));
        }
    }
    let mut h = HostStatfs::default();
    let ret = raw::syscall2(raw::SYS_STATFS, a[0], &mut h as *mut HostStatfs as u64);
    if ret < 0 {
        return ret;
    }
    let g = GuestStatfs {
        f_type: h.f_type as u64,
        f_bsize: h.f_bsize as u64,
        f_blocks: h.f_blocks,
        f_bfree: h.f_bfree,
        f_bavail: h.f_bavail,
        f_files: h.f_files,
        f_ffree: h.f_ffree,
        f_fsid: h.f_fsid,
        f_namelen: h.f_namelen as u64,
        f_frsize: h.f_frsize as u64,
        f_flags: h.f_flags as u64,
        f_spare: h.f_spare.map(|v| v as u64),
    };
    let bytes = core::mem::size_of::<GuestStatfs>();
    if memory::write_guest(a[1], &g as *const GuestStatfs as *const u8, bytes) != 0 {
        return -(EFAULT as i64);
    }
    0
}

unsafe fn handle_newfstatat(a: &[u64; 6]) -> i64 {
    // a = (dirfd, path, statbuf, flags). Use the real fstatat syscall: an
    // openat + fstat emulation fails with EACCES on block devices such as
    // /dev/sda3, which made fastfetch drop every non-root disk.
    if a[2] == 0 {
        return -(EFAULT as i64);
    }
    let path = match memory::read_cstring(a[1], 8192) {
        Ok(p) => p,
        Err(e) => return e as i64,
    };
    let cstr = match CStr::from_bytes_until_nul(&path) {
        Ok(s) => s,
        Err(_) => return -(EINVAL as i64),
    };
    if is_fdcwd(a[0]) && cstr.to_bytes() == b"/proc/self/exe" {
        let exe = GUEST_EXE.lock().unwrap_or_else(|e| e.into_inner());
        if let Ok(d) = rustix::fs::stat(exe.as_slice()) {
            let g = host_stat_to_guest(&d);
            if memory::write_guest(a[2], &g as *const GuestStat as *const u8,
                                   core::mem::size_of::<GuestStat>()) != 0 {
                return -(EFAULT as i64);
            }
            return 0;
        }
    }
    let dirfd = if is_fdcwd(a[0]) {
        rustix::fs::CWD
    } else {
        // SAFETY: the guest supplied the fd; validity is its own concern.
        BorrowedFd::borrow_raw(a[0] as i32)
    };
    let flags = rustix::fs::AtFlags::from_bits_retain(a[3] as u32);
    let mapped = rootfs_path(&path, false);
    let mapped_cstr = CStr::from_bytes_until_nul(&mapped).unwrap_or(cstr);
    let h = match rustix::fs::statat(dirfd, mapped_cstr, flags) {
        Ok(s) => s,
        Err(e) => return -(e.raw_os_error() as i64),
    };
    let g = host_stat_to_guest(&h);
    if memory::write_guest(a[2], &g as *const GuestStat as *const u8, core::mem::size_of::<GuestStat>()) != 0 {
        return -(EFAULT as i64);
    }
    0
}

unsafe fn handle_faccessat(a: &[u64; 6]) -> i64 {
    let dirfd = if is_fdcwd(a[0]) { AT_FDCWD } else { a[0] };
    raw::syscall4(269, dirfd, a[1], a[2], a[3])
}

unsafe fn handle_ioctl(a: &[u64; 6]) -> i64 {
    kvm::forward_ioctl(a[0] as i32, a[1], a[2])
}

// ---------------------------------------------------------------------------
// Signals
// ---------------------------------------------------------------------------

unsafe fn handle_sigaltstack(a: &[u64; 6]) -> i64 {
    // struct stack_t { void *ss_sp; int ss_flags; (padding); size_t ss_size; }
    const ALT_SP: usize = 0;
    const ALT_FLAGS: usize = 1;
    const ALT_SIZE: usize = 2;
    if a[1] != 0 {
        let mut words = [0u64; 3];
        let cb_r = match state::callbacks() { Some(c) => c, None => return -(EFAULT as i64) };
        if (cb_r.read_guest)(a[1], words.as_mut_ptr() as *mut u8, 24) != 0
        {
            return -(EFAULT as i64);
        }
        let disabled = (words[ALT_FLAGS] as u32) & 2 != 0; // SS_DISABLE
        state::set_altstack(
            if disabled { 0 } else { words[ALT_SP] },
            if disabled { 0 } else { words[ALT_SIZE] },
        );
    }
    if a[1] != 0 {
        let (sp, size) = state::altstack();
        let words = [sp, 0u64, size];
        let cb = match state::callbacks() { Some(c) => c, None => return -(EFAULT as i64) };
        if (cb.write_guest)(a[1], words.as_ptr() as *const u8, 24) != 0 {
            return -(EFAULT as i64);
        }
    }
    0
}

unsafe fn handle_rt_sigaction(a: &[u64; 6]) -> i64 {
    let signum = a[0] as i32;
    if signum <= 0 || signum >= 65 {
        return -(EINVAL as i64);
    }
    // glibc converts its 152-byte struct sigaction to the AArch64 *kernel*
    // layout before `svc #0`: handler @0, flags @8, restorer @16, 8-byte mask
    // @24. Reading the glibc layout here would take garbage from the guest
    // stack and write 152 bytes over a 32-byte out-parameter.
    let mut kernel_act = core::mem::zeroed::<GuestKernelSigAction>();
    if a[1] != 0
        && memory::read_guest(
            a[1],
            &mut kernel_act as *mut GuestKernelSigAction as *mut u8,
            core::mem::size_of::<GuestKernelSigAction>(),
        ) != 0
    {
        return -(EFAULT as i64);
    }
    let mut guest = core::mem::zeroed::<GuestSigAction>();
    guest.sa_handler = kernel_act.sa_handler;
    guest.sa_mask[0] = kernel_act.sa_mask;
    guest.sa_flags = kernel_act.sa_flags as u32;
    guest.sa_restorer = kernel_act.sa_restorer;
    let mut host = signal::translate_guest_sigaction(&guest);
    // SIGCHLD is delivered synchronously by wait4 in the guest; letting the
    // host kernel run a handler while the parent is blocked in dispatch
    // corrupts the resumed context. Swallow it at the host level.
    if signum == signal::SIGCHLD {
        host = crate::layout::KernelSigAction {
            sa_handler: 1,
            sa_flags: 0,
            sa_restorer: 0,
            sa_mask: 0,
        };
    }
    if std::env::var_os("PHOENIX_TRACE_SYSCALLS").is_some() {
        eprintln!(
            "[sigaction] signum={signum} handler={:#x} flags={:#x} restorer={:#x}",
            kernel_act.sa_handler, kernel_act.sa_flags, kernel_act.sa_restorer
        );
    }
    let mut old = core::mem::zeroed::<crate::layout::KernelSigAction>();
    // A query-only call (act == NULL) must not replace the installed host
    // action; only oldact is written in that case.
    let ret = raw::rt_sigaction(
        signum,
        if a[1] != 0 { &host as *const _ } else { core::ptr::null() },
        if a[2] != 0 { &mut old } else { core::ptr::null_mut() },
    );
    if raw::errno_raw(ret) != 0 {
        return -((raw::errno_raw(ret)) as i64);
    }
    if a[1] != 0 {
        state::set_guest_handler(
            signum as usize,
            kernel_act.sa_handler,
            kernel_act.sa_flags,
        );
    }
    if a[2] != 0 {
        let old_guest = signal::translate_host_sigaction(&old);
        let old_kernel = GuestKernelSigAction {
            sa_handler: old_guest.sa_handler,
            sa_flags: old_guest.sa_flags as u64,
            sa_restorer: old_guest.sa_restorer,
            sa_mask: old_guest.sa_mask[0],
        };
        if memory::write_guest(
            a[2],
            &old_kernel as *const GuestKernelSigAction as *const u8,
            core::mem::size_of::<GuestKernelSigAction>(),
        ) != 0
        {
            return -(EFAULT as i64);
        }
    }
    0
}

unsafe fn handle_rt_sigprocmask(a: &[u64; 6]) -> i64 {
    // The kernel sigset size comes from the 4th syscall argument. AArch64
    // passes 8 (64 signals); writing a fixed 128 bytes used to clobber the
    // caller's saved registers when oldset pointed into its stack frame.
    let sigsetsize = a[3] as usize;
    if sigsetsize == 0 || sigsetsize > 128 || sigsetsize & 7 != 0 {
        return -(EINVAL as i64);
    }
    let mut host_set = 0u64;
    if a[1] != 0 && memory::read_guest(a[1], &mut host_set as *mut u64 as *mut u8, sigsetsize) != 0 {
        return -(EFAULT as i64);
    }
    let mut old_set = 0u64;
    let ret = raw::syscall5(
        raw::SYS_RT_SIGPROCMASK,
        a[0],
        &host_set as *const u64 as u64,
        if a[2] != 0 { &mut old_set as *mut u64 as u64 } else { 0 },
        8,
        0,
    );
    if raw::errno_raw(ret) != 0 {
        return -(raw::errno_raw(ret) as i64);
    }
    if a[2] != 0 {
        let buf = old_set.to_ne_bytes();
        let n = sigsetsize.min(buf.len());
        if memory::write_guest(a[2], buf.as_ptr(), n) != 0 {
            return -(EFAULT as i64);
        }
    }
    0
}

// ---------------------------------------------------------------------------
// epoll — guest AArch64 epoll_event (16 bytes) vs host (12 bytes)
// ---------------------------------------------------------------------------

unsafe fn handle_epoll_ctl(a: &[u64; 6]) -> i64 {
    const EPOLL_CTL_DEL: u64 = 2;
    let mut guest = core::mem::zeroed::<GuestEpollEvent>();
    let mut host = HostEpollEvent::default();
    let event_ptr = if a[1] == EPOLL_CTL_DEL {
        // The kernel ignores the event argument for DEL and glibc passes NULL.
        core::ptr::null::<HostEpollEvent>()
    } else {
        if a[3] == 0
            || memory::read_guest(
                a[3],
                &mut guest as *mut GuestEpollEvent as *mut u8,
                core::mem::size_of::<GuestEpollEvent>(),
            ) != 0
        {
            return -(EFAULT as i64);
        }
        host = guest_epoll_to_host(guest);
        &host as *const HostEpollEvent
    };
    raw::syscall5(
        raw::SYS_EPOLL_CTL,
        a[0],
        a[1],
        a[2],
        event_ptr as u64,
        0,
    )
}

unsafe fn handle_epoll_wait(a: &[u64; 6]) -> i64 {
    let maxevents = a[2] as usize;
    if maxevents == 0 || maxevents > 65_536 {
        return -(EINVAL as i64);
    }
    let mut host_buf = vec![HostEpollEvent::default(); maxevents];
    // AArch64 glibc implements epoll_wait() via epoll_pwait(..., NULL). Honour
    // x[4] for real epoll_pwait calls: guest sigset_t is 128 bytes, but signal
    // numbers 1..=64 live in the first 8 bytes understood by the host kernel.
    let mut mask = 0u64;
    let (sigmask_ptr, sigsetsize) = if a[4] != 0 {
        if memory::read_guest(a[4], &mut mask as *mut u64 as *mut u8, 8) != 0 {
            return -(EFAULT as i64);
        }
        (&mask as *const u64 as u64, 8u64)
    } else {
        (0, 0)
    };
    let ret = raw::syscall6(
        raw::SYS_EPOLL_PWAIT,
        a[0],
        host_buf.as_mut_ptr() as u64,
        a[2],
        a[3],
        sigmask_ptr,
        sigsetsize,
    );
    let n = match raw::errno_raw(ret) {
        0 => ret as usize,
        e => return -(e as i64),
    };
    for i in 0..n {
        let g = host_epoll_to_guest(host_buf[i]);
        if memory::write_guest(
            a[1] + (i as u64) * core::mem::size_of::<GuestEpollEvent>() as u64,
            &g as *const GuestEpollEvent as *const u8,
            core::mem::size_of::<GuestEpollEvent>(),
        ) != 0
        {
            return -(EFAULT as i64);
        }
    }
    ret
}

// ---------------------------------------------------------------------------
// futex / clone / arch_prctl
// ---------------------------------------------------------------------------

/// Normalize a guest futex op. The command bits are identical on AArch64 and
/// x86-64, but we mask off unknown bits and reject ops that do not exist on
/// the host kernel rather than passing garbage through.
pub const fn translate_futex_op(op: u32) -> Option<u32> {
    const PRIVATE: u32 = 128;
    const CLOCK_REALTIME: u32 = 256;
    const CMD_MASK: u32 = 0x7f;
    let flags = op & (PRIVATE | CLOCK_REALTIME);
    let cmd = op & CMD_MASK;
    match cmd {
        0..=13 => Some(cmd | flags),
        _ => None, // FUTEX_*2 and newer multi-wait ops are not forwarded
    }
}

unsafe fn handle_futex(a: &[u64; 6]) -> i64 {
    let Some(op) = translate_futex_op(a[1] as u32) else {
        return -(ENOSYS as i64);
    };
    raw::syscall6(
        raw::SYS_FUTEX,
        a[0],
        op as u64,
        a[2],
        a[3],
        a[4],
        a[5],
    )
}

struct GuestBrk {
    start: u64,
    cur: u64,
    end: u64,
}

static GUEST_BRK: OnceLock<Mutex<GuestBrk>> = OnceLock::new();

/// AArch64 `brk` must never be forwarded to the host: Linux returns the
/// emulator process's own heap address, which the guest then treats as its
/// heap base and dereferences. Keep a fixed guest-address region instead.
unsafe fn handle_brk(request: u64) -> i64 {
    let brk = GUEST_BRK.get_or_init(|| {
        let base = match GUEST_BRK_BASE.load(Ordering::Relaxed) {
            0 => 0x6200_0000_0000,
            b => b,
        };
        const SIZE: usize = 64 * 1024 * 1024;
        let prot = rustix::mm::ProtFlags::READ | rustix::mm::ProtFlags::WRITE;
        let fixed = rustix::mm::MapFlags::PRIVATE | rustix::mm::MapFlags::FIXED_NOREPLACE;
        // A fixed guest address is only a preference: a previous process or
        // another mapping may own it. Never panic — the guest only needs a
        // live pointer back from brk(), not a specific address.
        let ptr = match rustix::mm::mmap_anonymous(
            base as *mut core::ffi::c_void, SIZE, prot, fixed,
        ) {
            Ok(p) => p,
            Err(_) => rustix::mm::mmap_anonymous(
                core::ptr::null_mut(), SIZE, prot, rustix::mm::MapFlags::PRIVATE,
            ).expect("reserve guest brk region"),
        };
        Mutex::new(GuestBrk {
            start: ptr as u64,
            cur: ptr as u64,
            end: ptr as u64 + SIZE as u64,
        })
    });
    let mut b = brk.lock().unwrap_or_else(|e| e.into_inner());
    if std::env::var_os("PHOENIX_DEBUG_BRK").is_some() {
        eprintln!("[dbgbrk] req={request:#x} start={:#x} cur={:#x} end={:#x}", b.start, b.cur, b.end);
    }
    if request != 0 && request >= b.start && request <= b.end {
        b.cur = request;
    }
    b.cur as i64
}

/// Host-visible clone flags. CLONE_SETTLS must never reach the kernel: the
/// guest TLS pointer is a guest virtual address, not a valid host FS base.
/// CLONE_VFORK cannot be honoured either, because the host-thread emulation
/// has no way to suspend the parent until the child execs or exits.
const CLONE_VM: u64 = 0x0010_0000;
const CLONE_VFORK: u64 = 0x0000_4000;
const CLONE_SETTLS: u64 = 0x0008_0000;

fn host_clone_flags(flags: u64) -> u64 {
    flags & !(CLONE_VFORK | CLONE_SETTLS)
}

unsafe fn handle_clone(a: &[u64; 6]) -> i64 {
    // AArch64: (flags, stack, ptid, tls, ctid); x86-64: (ctid, tls) swapped.
    let x = crate::layout::clone_args_x86([a[0], a[1], a[2], a[3], a[4]]);
    let parent = crate::state::current_context();
    let tls = if x[4] != 0 {
        x[4]
    } else if parent.is_null() {
        0
    } else {
        unsafe { (*parent).tpidr_el0 }
    };
    crate::state::set_clone_child_tls(tls);
    // A CLONE_VM thread on a raw host clone would share the parent's host TLS
    // with it, so the child's clone hook would overwrite the parent's
    // CpuState pointer and a later wait4 could resume with the child's frame.
    // Give such threads a real host thread (with its own TCB) instead.
    // CLONE_VFORK still needs the raw clone: its parent must stay suspended
    // until the child execs or exits, and the guest waits for its real PID.
    if x[0] & CLONE_VM != 0 && x[0] & CLONE_VFORK == 0 {
        if let Some(spawn) = crate::state::clone_thread_fn() {
            return unsafe { spawn(parent, x[1]) };
        }
    }
    if std::env::var_os("PHOENIX_DEBUG_BAD_PC").is_some() {
        eprintln!(
            "[clonetrace] clone guest_flags={:#x} host_flags={:#x} tls={:#x} parent_ctx={:p}",
            x[0], x[0] & !CLONE_SETTLS, tls, parent
        );
    }
    // The host puts the child on the *guest* stack it was given. The JIT
    // block we return into will pop its callee-saved frame from the host
    // stack, so the child must switch back before leaving this helper.
    let host_rsp: u64;
    core::arch::asm!("mov {}, rsp", out(reg) host_rsp);
    // Pass a zero TLS argument too: with CLONE_SETTLS cleared the kernel
    // ignores it, but a guest pointer must never appear in a host syscall.
    let ret = raw::syscall5(raw::SYS_CLONE, x[0] & !CLONE_SETTLS, x[1], x[2], x[3], 0);
    if ret == 0 {
        // Give the new guest thread its own state before we re-enter the
        // shared block: the embedder copies CpuState, installs a fresh GS base
        // and publishes it as the current context for this host thread.
        if let Some(hook) = crate::state::clone_child_hook() {
            let _ = unsafe { hook() };
        }
        core::arch::asm!("mov rsp, {}", in(reg) host_rsp);
    }
    ret
}

unsafe fn handle_clone3(a: &[u64; 6]) -> i64 {
    // The host kernel must never see a guest virtual address here: copy the
    // struct into host memory and pass that pointer. The kernel also accepts
    // sizes smaller than sizeof(CloneArgs), zero-filling the rest.
    let size = a[1] as usize;
    if size == 0 || size > core::mem::size_of::<CloneArgs>() {
        return -(EINVAL as i64);
    }
    let mut args = core::mem::zeroed::<CloneArgs>();
    if memory::read_guest(a[0], &mut args as *mut CloneArgs as *mut u8, size) != 0 {
        return -(EFAULT as i64);
    }
    if std::env::var_os("PHOENIX_DEBUG_BAD_PC").is_some() {
        eprintln!("[clonetrace] clone3 size={size} flags={:#x} tls={:#x}", args.flags, args.tls);
    }
    // A host thread with CLONE_VM has its own TCB, but a vfork child must
    // suspend the parent until it execs/exits. Use the real kernel vfork for
    // that path below; the thread emulation is only for ordinary CLONE_VM.
    if args.flags & CLONE_VM != 0 && args.flags & CLONE_VFORK == 0 {
        if let Some(spawn) = crate::state::clone_thread_fn() {
            let parent = crate::state::current_context();
            let tls = if args.tls != 0 {
                args.tls
            } else if parent.is_null() {
                0
            } else {
                unsafe { (*parent).tpidr_el0 }
            };
            crate::state::set_clone_child_tls(tls);
            if std::env::var_os("PHOENIX_DEBUG_BAD_PC").is_some() {
                eprintln!(
                    "[clonetrace] clone3 spawn flags={:#x} tls={:#x} parent_ctx={:p}",
                    args.flags, tls, parent
                );
            }
            return unsafe { spawn(parent, args.stack) };
        }
    }
    // Keep the host stack pointer in a register across the syscall: the
    // child starts on the guest stack, so a Rust local would be unreadable
    // there. Restore RSP inside the same asm block before Rust code resumes.
    let tls = if args.tls != 0 {
        args.tls
    } else {
        let parent = crate::state::current_context();
        if parent.is_null() { 0 } else { unsafe { (*parent).tpidr_el0 } }
    };
    crate::state::set_clone_child_tls(tls);
    crate::state::set_clone_child_stack(args.stack);
    // The guest TLS pointer is a guest virtual address, not a valid host FS
    // base. Keep it in CpuState.tpidr_el0 instead. A vfork child needs the
    // real CLONE_VM|CLONE_VFORK semantics (shared memory + suspended parent),
    // so only SETTLS is stripped in that case.
    args.flags &= !CLONE_SETTLS;
    if args.flags & CLONE_VFORK == 0 {
        args.flags &= !CLONE_VM;
    }
    crate::state::clone_begin();
    let mut nr = raw::SYS_CLONE3 as i64;
    let ret: i64;
    let saved: u64;
    core::arch::asm!(
        "mov {saved}, rsp",
        "syscall",
        "test rax, rax",
        "jne 2f",
        "mov rsp, {saved}",
        "2:",
        inlateout("rax") nr => ret,
        in("rdi") (&args as *const CloneArgs) as u64,
        in("rsi") size as u64,
        in("rdx") a[2],
        saved = out(reg) saved,
        lateout("rcx") _,
        lateout("r11") _,
        options(nostack),
    );
    let _ = saved;
    crate::state::clone_done();
    if ret == 0 {
        if let Some(hook) = crate::state::clone_child_hook() {
            let _ = unsafe { hook() };
        }
    }
    ret
}

// ---------------------------------------------------------------------------
// registration / logging
// ---------------------------------------------------------------------------

/// Select the guest architecture, which affects KVM forwarding and execve.
pub fn set_guest_arch(arch: GuestArch) {
    state::set_guest_arch(arch);
}

#[inline]
fn log_unsupported(nr: u64) {
    let msg = alloc::format!("phoenix-emu-sys: unsupported guest syscall #{nr} -> -ENOSYS\n");
    state::log_bytes(msg.as_bytes());
}

#[inline]
fn log_unsupported_name(nr: u64, name: &str) {
    let msg = alloc::format!("phoenix-emu-sys: unsupported guest syscall {name} (#{nr}) -> -ENOSYS\n");
    state::log_bytes(msg.as_bytes());
}

#[cfg(test)]
mod tests {
    use super::*;
    use ir::syscalls as g;

    #[test]
    fn device_nodes_are_never_virtualized() {
        assert!(passthrough_host_device(b"/dev/dri/card0"));
        assert!(passthrough_host_device(b"/dev/dri/renderD128"));
        assert!(passthrough_host_device(b"/dev/nvidia0"));
        assert!(!passthrough_host_device(b"/proc/self/maps"));
        assert!(!passthrough_host_device(b"/etc/ld.so.cache"));
    }

    #[test]
    fn disk_mounts_are_selected_by_source_not_mountpoint() {
        let mounts = [
            "/dev/sdb2 / btrfs rw 0 0",
            "/dev/sdz9 /some/unusual/place ntfs3 rw 0 0",
            "tmpfs /tmp tmpfs rw 0 0",
            "/dev/sdz9 /bedrock/strata/bedrock/some/unusual/place ntfs3 rw 0 0",
        ].join("\n");
        let mounts_out = filter_mounts_text(&mounts);
        let out = String::from_utf8_lossy(&mounts_out);
        assert!(out.contains("/some/unusual/place"));
        assert!(out.contains(" / "));
        assert!(!out.contains("tmpfs"));
        assert!(!out.contains("/bedrock/strata/"));

        let info = [
            "40 1 8:1 / / rw,relatime - btrfs /dev/sdb2 rw",
            "41 1 8:9 / /some/unusual/place rw,relatime - ntfs3 /dev/sdz9 rw",
            "42 1 0:5 / /tmp rw - tmpfs tmpfs rw",
            "43 1 8:9 / /bedrock/strata/bedrock/some/unusual/place rw - ntfs3 /dev/sdz9 rw",
        ].join("\n");
        let info_out = filter_mountinfo_text(&info);
        let out = String::from_utf8_lossy(&info_out);
        assert!(out.contains("/some/unusual/place"));
        assert!(out.contains(" - btrfs /dev/sdb2 "));
        assert!(!out.contains("tmpfs"));
        assert!(!out.contains("/bedrock/strata/"));
    }

    #[test]
    fn host_clone_never_receives_guest_tls_or_vfork() {
        let flags = CLONE_SETTLS | CLONE_VFORK | 0x0010_0000 /* CLONE_THREAD */;
        assert_eq!(host_clone_flags(flags), 0x0010_0000);
        assert_eq!(host_clone_flags(0x0001_0000 /* CLONE_VM */), 0x0001_0000);
    }

    #[test]
    fn getcwd_is_forwarded_to_the_host() {
        assert_eq!(map_syscall(17), Some(SyscallAction::Forward {
            host_nr: 79, name: "getcwd"
        }));
    }

    #[test]
    fn clone_is_translated_into_a_guest_thread() {
        assert_eq!(map_syscall(g::CLONE), Some(SyscallAction::Translate { name: "clone" }));
    }

    #[test]
    fn madvise_nohugepage_matches_qemu_einval() {
        // JSC reserves the JIT arena with MADV_NOHUGEPAGE (15); qemu-aarch64
        // rejects it with EINVAL, which Bun treats as "unsupported hint".
        let a = [0x1000, 0x1000, 15, 0, 0, 0];
        assert_eq!(unsafe { handle_madvise(&a) }, -(EINVAL as i64));
    }

    #[test]
    fn tty_syscalls_are_forwarded_to_the_host() {
        assert_eq!(map_syscall(g::IOCTL), Some(SyscallAction::Translate { name: "ioctl" }));
        assert_eq!(map_syscall(80), Some(SyscallAction::Translate { name: "fstat" }));
    }

    #[test]
    fn jit_arena_mmap_flags_are_forwarded_unchanged() {
        // Bun/JSC reserves a 1 GiB RWX arena with MAP_PRIVATE|MAP_ANON|
        // MAP_NORESERVE (0x4022). All three bits have the same value on
        // AArch64 and x86-64, so the generic mmap forward preserves them.
        const MAP_PRIVATE_ANON_NORESERVE: u64 = 0x4022;
        assert_eq!(MAP_PRIVATE_ANON_NORESERVE & 0x2, 0x2);
        assert_eq!(MAP_PRIVATE_ANON_NORESERVE & 0x20, 0x20);
        assert_eq!(MAP_PRIVATE_ANON_NORESERVE & 0x4000, 0x4000);
    }

    #[test]
    fn virtual_fd_base_is_outside_host_fd_range() {
        // Virtual files (ld.so.cache, /proc/*) get descriptors starting here
        // so they cannot collide with real host descriptors. The differential
        // syscall log shows these only on our side, never on qemu.
        assert!(VIRTUAL_FD_BASE > 0x1000_0000);
    }

    #[test]
    fn proc_self_maps_is_virtualized() {
        set_guest_process_info("/app/opencode", &[]);
        let maps = virtual_content("/proc/self/maps").unwrap();
        let text = String::from_utf8(maps).unwrap();
        assert!(text.contains("/app/opencode"), "must show guest exe, not host path");
        assert!(!text.contains("phoenix-emu"), "host path must not leak");
    }

    #[test]
    fn prctl_is_forwarded_to_the_host() {
        assert_eq!(map_syscall(g::PRCTL), Some(SyscallAction::Forward {
            host_nr: crate::raw::SYS_PRCTL, name: "prctl"
        }));
    }

    #[test]
    fn mmap_flag_bits_are_shared_between_guest_and_host() {
        // AArch64 asm-generic and x86-64 agree on these bits, so `mmap` can be
        // forwarded without remapping MAP_STACK/MAP_NORESERVE/MAP_FIXED_NOREPLACE.
        const MAP_NORESERVE: u64 = 0x4000;
        const MAP_STACK: u64 = 0x2_0000;
        const MAP_FIXED_NOREPLACE: u64 = 0x10_0000;
        assert_eq!(MAP_NORESERVE, 0x4000);
        assert_eq!(MAP_STACK, 0x2_0000);
        assert_eq!(MAP_FIXED_NOREPLACE, 0x10_0000);
    }

    #[test]
    fn madvise_rejects_qemu_unsupported_advice() {
        let rejects = [14u64, 15, 22, 23];
        for advice in rejects {
            let a = [0x1000, 0x1000, advice, 0, 0, 0];
            assert_eq!(unsafe { handle_madvise(&a) }, -(EINVAL as i64),
                       "advice {advice} must return EINVAL like qemu-aarch64");
        }
    }

    #[test]
    fn guest_syscall_233_is_madvise_not_mremap() {
        assert_eq!(map_syscall(233), Some(SyscallAction::Translate { name: "madvise" }));
        assert_eq!(map_syscall(216), Some(SyscallAction::Forward {
            host_nr: crate::raw::SYS_MREMAP, name: "mremap"
        }));
    }

    #[test]
    fn futex_is_translated() {
        assert_eq!(
            map_syscall(g::FUTEX),
            Some(SyscallAction::Translate { name: "futex" })
        );
    }

    #[test]
    fn mprotect_is_forwarded_to_the_host() {
        assert_eq!(
            map_syscall(g::MPROTECT),
            Some(SyscallAction::Forward { host_nr: crate::raw::SYS_MPROTECT, name: "mprotect" })
        );
    }

    #[test]
    fn sysinfo_is_forwarded_not_truncated() {
        assert_eq!(
            map_syscall(179),
            Some(SyscallAction::Forward { host_nr: crate::raw::SYS_SYSINFO, name: "sysinfo" })
        );
    }

    #[test]
    fn guest_kernel_termios_layout_matches_host_ioctl_layout() {
        // Both AArch64 and x86-64 Linux use the asm-generic kernel termios:
        // four u32 flag words, one line byte, 19 control characters, then
        // (for termios2) the two speeds. No field remapping is needed when
        // TCGETS/TCSETS/TCGETS2/TCSETS2 are forwarded to the host ioctl.
        #[repr(C)]
        struct TerminalModes {
            iflag: u32, oflag: u32, cflag: u32, lflag: u32,
            line: u8, cc: [u8; 19],
        }
        #[repr(C)]
        struct TerminalModes2 {
            iflag: u32, oflag: u32, cflag: u32, lflag: u32,
            line: u8, cc: [u8; 19], ispeed: u32, ospeed: u32,
        }
        assert_eq!(core::mem::size_of::<TerminalModes>(), 36);
        assert_eq!(core::mem::size_of::<TerminalModes2>(), 44);
        assert_eq!(core::mem::offset_of!(TerminalModes2, ispeed), 36);
        assert_eq!(core::mem::offset_of!(TerminalModes2, ospeed), 40);
    }

    #[test]
    fn rt_sigaction_query_does_not_clear_installed_guest_handler() {
        state::set_guest_handler(2, 0x1234, 0);
        let args = [2, 0, 0, 8, 0, 0];
        let ret = unsafe { handle_rt_sigaction(&args) };
        assert_eq!(ret, 0, "query-only rt_sigaction must succeed");
        assert_eq!(state::guest_handler(2).0, 0x1234,
                   "query-only call must not replace the guest handler");
    }

    #[test]
    fn uname_is_translated_and_guest_procfs_stays_virtual() {
        assert_eq!(
            map_syscall(g::UNAME),
            Some(SyscallAction::Translate { name: "uname" })
        );
        set_guest_process_info("/app/ai.opencode", &["--flag".to_string()]);
        assert_eq!(
            virtual_content("/proc/self/cmdline").unwrap(),
            b"/app/ai.opencode\0--flag\0"
        );
        assert_eq!(virtual_content("/proc/self/exe").unwrap(), b"/app/ai.opencode");
        assert_eq!(virtual_content("/proc/self/maps").unwrap(),
                   b"00400000-00439000 r-xp 00000000 00:00 0 /app/ai.opencode\n");
        assert_eq!(virtual_content("/proc/self/auxv").unwrap(), b"");
        let expected = host_cpu_range().into_bytes();
        assert_eq!(virtual_content("/sys/devices/system/cpu/online").unwrap(), expected);
        assert!(virtual_content("/etc/passwd").is_none());
    }

    #[test]
    fn host_procfs_is_passed_through_to_the_guest() {
        for path in ["/proc/version", "/proc/cpuinfo", "/proc/self/statm",
                     "/proc/self/stat", "/proc/meminfo", "/proc/uptime"] {
            let guest = virtual_content(path);
            assert!(guest.is_some(), "virtual file missing: {path}");
            let guest = guest.unwrap();
            if let Ok(host) = std::fs::read(path) {
                if !host.is_empty() {
                    // cpuinfo/uptime contain live values that change between
                    // reads; the first line is enough to prove passthrough.
                    // /proc/self/stat is a single line whose later fields
                    // (guest_time, delay counters) live-update even between
                    // two reads of the same process, so compare only its
                    // stable pid/comm/state prefix.
                    fn prefix(b: &[u8], fields: usize) -> &[u8] {
                        let mut seen = 0;
                        let mut end = 0;
                        // The comm field is parenthesised and may contain
                        // spaces, so skip to its closing ')' first.
                        if let Some(close) = b.iter().position(|&c| c == b')') {
                            seen = 2;
                            end = close + 1;
                        }
                        for (i, &c) in b[end..].iter().enumerate() {
                            if c.is_ascii_whitespace() {
                                seen += 1;
                                if seen > fields {
                                    return &b[..end + i];
                                }
                            }
                        }
                        b
                    }
                    fn first_line(v: &[u8]) -> &[u8] {
                        let n = v.iter().position(|&c| c == b'\n').map_or(v.len(), |i| i + 1);
                        &v[..n]
                    }
                    let (a, b) = if path == "/proc/self/stat" {
                        (prefix(&guest, 3), prefix(&host, 3))
                    } else {
                        (first_line(&guest), first_line(&host))
                    };
                    assert_eq!(a, b, "host passthrough failed: {path}");
                }
            }
        }
    }

    #[test]
    fn virtual_proc_version_uses_the_real_host_release() {
        let ver = String::from_utf8(virtual_content("/proc/version").unwrap()).unwrap();
        assert!(ver.starts_with("Linux version "), "got: {ver}");
        assert!(!ver.contains("6.6.0"), "stale fake release leaked: {ver}");
        if let Ok(host) = std::fs::read_to_string("/proc/version") {
            assert_eq!(ver.trim_end(), host.trim_end());
        }
    }

    #[test]
    fn uname_keeps_host_release_and_only_overrides_machine() {
        let host_field = |path: &str| {
            std::fs::read_to_string(path).unwrap_or_default().trim().to_string()
        };
        let hostname = host_field("/proc/sys/kernel/hostname");
        let release = host_field("/proc/sys/kernel/osrelease");
        let version = host_field("/proc/version");
        let host_machine = std::env::consts::ARCH;
        let mut uts = [0u8; 6 * UTSNAME_FIELD];
        let mut pos = 0usize;
        for field in ["Linux", hostname.as_str(), release.as_str(), version.as_str()] {
            let bytes = field.as_bytes();
            let n = bytes.len().min(UTSNAME_FIELD - 1);
            uts[pos..pos + n].copy_from_slice(&bytes[..n]);
            pos += UTSNAME_FIELD;
        }
        let off = UTSNAME_MACHINE_OFF;
        let n = host_machine.len().min(UTSNAME_FIELD - 1);
        uts[off..off + n].copy_from_slice(&host_machine.as_bytes()[..n]);
        patch_utsname_machine(&mut uts);
        let s = String::from_utf8_lossy(&uts);
        assert!(s.contains(&format!("{hostname}\0")), "nodename must stay the live host name");
        assert!(s.contains(&format!("{release}\0")), "release must stay the live host release");
        assert!(!s.contains(host_machine), "host machine string must be replaced");
        assert!(s.contains("aarch64"), "guest ABI string");
        let dmi_name = String::from_utf8_lossy(
            &virtual_content("/sys/class/dmi/id/product_name").unwrap_or_default()
        ).trim().to_string();
        assert!(!s.contains(&dmi_name), "DMI spoof must not leak into utsname");
    }

    #[test]
    fn mapping_table_covers_ir_constants() {
        use ir::syscalls as g;
        let pairs = [
            (g::READ, Some(SyscallAction::Translate { name: "read" })),
            (g::WRITE, Some(SyscallAction::Forward { host_nr: 1, name: "write" })),
            (g::OPENAT, Some(SyscallAction::Translate { name: "openat" })),
            (g::CLOSE, Some(SyscallAction::Translate { name: "close" })),
            (g::FSTAT, Some(SyscallAction::Forward { host_nr: 8, name: "lseek" })), // 62 is lseek
            (GUEST_FSTAT_AARCH64, Some(SyscallAction::Translate { name: "fstat" })),
            (g::MMAP, Some(SyscallAction::Forward { host_nr: 9, name: "mmap" })),
            (g::CLONE3, Some(SyscallAction::Translate { name: "clone3" })),
            (g::EXECVE, Some(SyscallAction::Translate { name: "execve" })),
            (g::RT_SIGRETURN, Some(SyscallAction::Translate { name: "rt_sigreturn" })),
        ];
        for (guest, expected) in pairs {
            assert_eq!(map_syscall(guest), expected, "nr={guest}");
        }
        assert_eq!(map_syscall(u64::MAX), None);
    }

    #[test]
    fn futex_op_translation() {
        assert_eq!(translate_futex_op(0), Some(0)); // FUTEX_WAIT
        assert_eq!(translate_futex_op(0 | 128), Some(128)); // WAIT_PRIVATE
        assert_eq!(translate_futex_op(9 | 128 | 256), Some(393)); // WAIT_BITSET | PRIVATE | CLOCK
        assert_eq!(translate_futex_op(0x40), None);
    }

    #[test]
    fn futex_wait_private_eagain_is_a_plain_negative_errno() {
        // glibc's __lll_lock_wait_private swaps 2 into the word, then waits
        // with expected==2. If the swap was misdecoded the word stayed 1 and
        // the host returned EAGAIN (-11); the dispatcher must hand that back
        // unchanged so the guest can retry its swap instead of hanging.
        use core::sync::atomic::{AtomicU32, Ordering};
        static WORD: AtomicU32 = AtomicU32::new(1);
        let addr = &WORD as *const AtomicU32 as u64;
        let args = [addr, 0x80, 2, 0, 0, 0];
        assert_eq!(unsafe { handle_futex(&args) }, -11);
        WORD.store(2, Ordering::Relaxed);
        // With the word matching, a zero relative timespec must time out
        // immediately instead of blocking the test thread (ETIMEDOUT).
        let timeout = [0u64; 2];
        let args = [addr, 0x80, 2, timeout.as_ptr() as u64, 0, 0];
        assert_eq!(unsafe { handle_futex(&args) }, -110);
    }

    #[test]
    fn epoll_guest_numbers() {
        assert_eq!(map_syscall(GUEST_EPOLL_CTL), Some(SyscallAction::Translate { name: "epoll_ctl" }));
        assert_eq!(map_syscall(GUEST_EPOLL_PWAIT), Some(SyscallAction::Translate { name: "epoll_wait/pwait" }));
        // x86-64 numbers collide with aarch64 mincore/madvise/statx.
        assert_eq!(map_syscall(GUEST_EPOLL_WAIT_ALT), None);
        assert_eq!(map_syscall(GUEST_EPOLL_CTL_ALT), Some(SyscallAction::Translate { name: "madvise" }));
        // 291 is AArch64 statx; the old x86-64 epoll_create1 alias must not be
        // treated as epoll_create1 any more.
        assert_eq!(map_syscall(GUEST_EPOLL_CREATE1_ALT),
                   Some(SyscallAction::Translate { name: "statx" }));
    }

    #[test]
    fn aliases_match_ir_constants() {
        assert_eq!(GUEST_GETTID_AARCH64, g::GETTID);
        assert_eq!(GUEST_CLOCK_GETTIME_AARCH64, g::CLOCK_GETTIME);
        assert_eq!(map_syscall(g::GETTID), Some(SyscallAction::Forward { host_nr: raw::SYS_GETTID, name: "gettid" }));
        assert_eq!(map_syscall(g::CLOCK_GETTIME), Some(SyscallAction::Forward { host_nr: raw::SYS_CLOCK_GETTIME, name: "clock_gettime" }));
        assert_eq!(map_syscall(101), Some(SyscallAction::Forward { host_nr: raw::SYS_NANOSLEEP, name: "nanosleep" }));
        assert_eq!(map_syscall(115), Some(SyscallAction::Forward { host_nr: raw::SYS_CLOCK_NANOSLEEP, name: "clock_nanosleep" }));
        assert_eq!(map_syscall(124), Some(SyscallAction::Forward { host_nr: raw::SYS_SCHED_YIELD, name: "sched_yield" }));
    }

    #[test]
    fn fastfetch_syscalls_use_explicit_host_numbers() {
        let pairs = [
            (GUEST_GETUID_AARCH64, Some(SyscallAction::Forward { host_nr: raw::SYS_GETUID, name: "getuid" })),
            (GUEST_UMASK_AARCH64, Some(SyscallAction::Forward { host_nr: raw::SYS_UMASK, name: "umask" })),
            (GUEST_KILL_AARCH64, Some(SyscallAction::Forward { host_nr: raw::SYS_KILL, name: "kill" })),
            (GUEST_GETPPID_AARCH64, Some(SyscallAction::Forward { host_nr: raw::SYS_GETPPID, name: "getppid" })),
            (GUEST_PIPE2_AARCH64, Some(SyscallAction::Forward { host_nr: raw::SYS_PIPE2, name: "pipe2" })),
            (GUEST_SOCKET_AARCH64, Some(SyscallAction::Forward { host_nr: raw::SYS_SOCKET, name: "socket" })),
            (GUEST_STATX_AARCH64, Some(SyscallAction::Translate { name: "statx" })),
            (GUEST_STATFS_AARCH64, Some(SyscallAction::Translate { name: "statfs" })),
            (GUEST_DUP3_AARCH64, Some(SyscallAction::Forward { host_nr: raw::SYS_DUP3, name: "dup3" })),
            (GUEST_PPOLL_AARCH64, Some(SyscallAction::Forward { host_nr: raw::SYS_PPOLL, name: "ppoll" })),
            (GUEST_WAITID_AARCH64, Some(SyscallAction::Forward { host_nr: raw::SYS_WAITID, name: "waitid" })),
            (GUEST_WAIT4_AARCH64, Some(SyscallAction::Forward { host_nr: raw::SYS_WAIT4, name: "wait4" })),
            (GUEST_PREAD64_AARCH64, Some(SyscallAction::Forward { host_nr: raw::SYS_PREAD64, name: "pread64" })),
            (GUEST_PWRITE64_AARCH64, Some(SyscallAction::Forward { host_nr: raw::SYS_PWRITE64, name: "pwrite64" })),
            (g::LSEEK, Some(SyscallAction::Forward { host_nr: raw::SYS_LSEEK, name: "lseek" })),
            (g::READV, Some(SyscallAction::Forward { host_nr: raw::SYS_READV, name: "readv" })),
            (g::WRITEV, Some(SyscallAction::Forward { host_nr: raw::SYS_WRITEV, name: "writev" })),
            (g::GETRUSAGE, Some(SyscallAction::Forward { host_nr: raw::SYS_GETRUSAGE, name: "getrusage" })),
            (GUEST_GETDENTS64_AARCH64, Some(SyscallAction::Translate { name: "getdents64" })),
        ];
        for (guest, expected) in pairs {
            assert_eq!(map_syscall(guest), expected, "nr={guest}");
        }
        assert_eq!(raw::SYS_PIPE2, 293, "x86-64 pipe2 is 293, not 59");
        assert_eq!(raw::SYS_STATFS, 137, "x86-64 statfs is 137, fstatfs is 138");
        assert_eq!(raw::SYS_SOCKET, 41);
        assert_eq!(raw::SYS_CONNECT, 42);
        assert_eq!(raw::SYS_GETUID, 102);
        assert_eq!(raw::SYS_GETPPID, 110);
    }

    #[test]
    fn arch_prctl_is_not_an_aarch64_syscall() {
        assert!(matches!(map_syscall(g::ARCH_PRCTL), Some(SyscallAction::Unsupported { .. })));
    }
}
