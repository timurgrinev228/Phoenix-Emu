//! `execve` / `execveat` interception for AArch64 ELF targets.
//!
//! When the guest asks to execute an AArch64 ELF we rewrite argv so the host
//! launches `<phoenix_self> <target> [original args...]`. The original argv and
//! envp are passed through `PHOENIX_EMU_GUEST_ARGV` / `PHOENIX_EMU_GUEST_ENVP` as
//! hex-encoded, NUL-separated lists (environment variables cannot contain
//! NUL bytes). stdio (fds 0, 1, 2) is left completely untouched.

#![allow(dead_code)]

use crate::layout::{ELFCLASS64, ELFDATA2LSB, ELF_MAGIC, E_MACHINE_OFFSET, EI_CLASS, EI_DATA, EM_AARCH64};
use crate::memory;
use crate::raw;
use crate::state::{self, GuestArch};
use core::ffi::CStr;

const AT_FDCWD: i64 = -100;

pub const ARGV_ENV: &str = "PHOENIX_EMU_GUEST_ARGV";
pub const ENVP_ENV: &str = "PHOENIX_EMU_GUEST_ENVP";
pub const INSTALL_ENV: &str = "PHOENIX_INSTALL_ROOT";

/// AArch64 package tools from the rootfs get root-like guest credentials.
pub fn is_installer_name(name: &str) -> bool {
    matches!(name, "apt" | "apt-get" | "apt-cache" | "dpkg" | "ldconfig"
        | "update-alternatives" | "debconf" | "dpkg-reconfigure")
}

/// Return true if the file begins with an ELF64 little-endian header whose
/// `e_machine` is `EM_AARCH64`.
pub fn is_aarch64_elf(path: &[u8]) -> bool {
    unsafe { is_aarch64_elf_at(AT_FDCWD, path) }
}

/// `execveat` resolves relative paths against `dirfd`, not the current
/// directory. Detection must use the same directory or a relative AArch64
/// target is misclassified and handed to the host kernel unchanged.
unsafe fn is_aarch64_elf_at(dirfd: i64, path: &[u8]) -> bool {
    let cstr = match CStr::from_bytes_until_nul(path) {
        Ok(s) => s,
        Err(_) => return false,
    };
    // Raw syscalls here keep this helper independent of rustix fd traits.
    let fd = raw::syscall4(
        raw::SYS_OPENAT,
        dirfd as u64,
        cstr.as_ptr() as u64,
        0, // O_RDONLY
        0, // mode
    );
    if fd < 0 {
        return false;
    }
    let mut hdr = [0u8; 64];
    let n = unsafe { raw::syscall3(raw::SYS_READ, fd as u64, hdr.as_mut_ptr() as u64, 64) };
    unsafe { raw::syscall3(raw::SYS_CLOSE, fd as u64, 0, 0) };
    if n < 20 {
        return false;
    }
    let _n = n as usize;
    hdr[0..4] == ELF_MAGIC
        && hdr[EI_CLASS] == ELFCLASS64
        && hdr[EI_DATA] == ELFDATA2LSB
        && u16::from_le_bytes([hdr[E_MACHINE_OFFSET], hdr[E_MACHINE_OFFSET + 1]]) == EM_AARCH64
}

#[inline]
fn hex(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(DIGITS[(b >> 4) as usize] as char);
        out.push(DIGITS[(b & 0xf) as usize] as char);
    }
    out
}

/// Decode a guest `char **`. Each entry is a NUL-terminated string in guest
/// memory; the array itself is NUL-terminated.
unsafe fn read_string_array(base: u64, max_items: usize) -> Result<Vec<Vec<u8>>, i32> {
    // Linux accepts NULL argv/envp; treat them as empty arrays instead of
    // faulting on address 0.
    if base == 0 {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    for i in 0..max_items {
        let slot = base
            .checked_add((i as u64) * 8)
            .ok_or(-14)?; // EFAULT
        let p = memory::read_u64(slot)?;
        if p == 0 {
            break;
        }
        let s = memory::read_cstring(p, 8192)?;
        out.push(s);
    }
    Ok(out)
}

fn as_cstring(bytes: Vec<u8>) -> Result<std::ffi::CString, i32> {
    // `read_cstring` always terminates with NUL; strip it for CString::new.
    let body = if bytes.last() == Some(&0) { &bytes[..bytes.len() - 1] } else { &bytes[..] };
    std::ffi::CString::new(body).map_err(|_| -22) // EINVAL
}

fn encode_array(items: &[Vec<u8>]) -> String {
    let mut flat = Vec::new();
    for item in items {
        flat.extend_from_slice(item);
        if flat.last() != Some(&0) {
            flat.push(0);
        }
    }
    hex(&flat)
}

/// True for an internal marker entry (`NAME=value`), including a stale one
/// inherited from a previous translation.
fn is_internal_env(item: &[u8], name: &str) -> bool {
    let body = item.strip_suffix(b"\0").unwrap_or(item);
    let prefix = name.as_bytes();
    body.len() > prefix.len()
        && &body[..prefix.len()] == prefix
        && body[prefix.len()] == b'='
}

/// Read a `#!interpreter [arg]` line from a host path.
pub fn read_shebang(path: &[u8]) -> Option<(Vec<u8>, Option<Vec<u8>>)> {
    let cstr = CStr::from_bytes_until_nul(path).ok()?;
    let fd = unsafe { raw::syscall4(raw::SYS_OPENAT, AT_FDCWD as u64, cstr.as_ptr() as u64, 0, 0) };
    if fd < 0 {
        return None;
    }
    let mut buf = [0u8; 256];
    let n = unsafe { raw::syscall3(raw::SYS_READ, fd as u64, buf.as_mut_ptr() as u64, buf.len() as u64) };
    unsafe { raw::syscall3(raw::SYS_CLOSE, fd as u64, 0, 0) };
    if n < 3 {
        return None;
    }
    let line = &buf[..n as usize];
    if !line.starts_with(b"#!") {
        return None;
    }
    let end = line.iter().position(|&b| b == b'\n').unwrap_or(line.len());
    let mut fields = line[2..end].split(|&b| b == b' ' || b == b'\t').filter(|f| !f.is_empty());
    let interp = fields.next()?.to_vec();
    let arg = fields.next().map(|a| a.to_vec());
    Some((interp, arg))
}

/// Handle a guest `execve`/`execveat`. Returns a syscall-style result; on
/// success this never returns because the host process is replaced.
pub unsafe fn handle_exec(ctx: *mut ir::CpuState, is_execveat: bool) -> i64 {
    let c = &*ctx;
    let path_addr = c.x[0];
    let argv_addr = c.x[1];
    let envp_addr = c.x[2];

    let path = match memory::read_cstring(path_addr, 8192) {
        Ok(p) => p,
        Err(e) => return e as i64,
    };
    // A guest rootfs maps absolute guest paths onto real AArch64 binaries.
    // Recursive exec must use the resolved path: fastfetch then runs the
    // actual guest `fish --version` through the JIT instead of a host helper.
    let guest_path = String::from_utf8_lossy(&path).trim_end_matches('\0').to_string();
    if std::env::var_os("PHOENIX_TRACE_SYSCALLS").is_some() {
        eprintln!("[exec] {guest_path}");
    }
    let resolved: Vec<u8> = match std::env::var_os("PHOENIX_ROOTFS") {
        Some(root) if guest_path.starts_with('/') => {
            let candidate = std::path::Path::new(&root).join(guest_path.trim_start_matches('/'));
            if candidate.is_file() {
                let mut bytes = candidate.to_string_lossy().as_bytes().to_vec();
                bytes.push(0);
                bytes
            } else {
                // Executables come from the rootfs. Falling back to the host
                // path here leaked host x86 tools (apt-key's optional
                // `gpgconf --kill all` found /usr/bin/gpgconf and ran the
                // host binary inside the emulator, which aborted).
                return -2; // ENOENT
            }
        }
        Some(root) => {
            // A bare name: dpkg and other tools execvp() helper programs such
            // as `rm` and `dpkg-split`. The host kernel does not search PATH,
            // so look in the guest's standard directories. Resolving inside
            // the rootfs keeps host x86 tools out of the guest.
            let mut found = None;
            for dir in ["/usr/bin", "/bin", "/usr/sbin", "/sbin", "/usr/local/bin"] {
                let candidate = std::path::Path::new(&root)
                    .join(dir.trim_start_matches('/'))
                    .join(&guest_path);
                if candidate.is_file() {
                    found = Some(candidate);
                    break;
                }
            }
            match found {
                Some(candidate) => {
                    let mut bytes = candidate.to_string_lossy().as_bytes().to_vec();
                    bytes.push(0);
                    bytes
                }
                None => return -2, // ENOENT
            }
        }
        _ => path.clone(),
    };

    // `execveat` resolves a relative path against dirfd; detection must do the
    // same or the child is misclassified and never rewrapped.
    let dirfd = if is_execveat { c.x[3] as i64 } else { AT_FDCWD };
    let script = read_shebang(&resolved);
    let aarch64 = state::guest_arch() == GuestArch::AArch64
        && unsafe { is_aarch64_elf_at(dirfd, &resolved) };
    if !aarch64 && script.is_none() {
        // A path that exists inside the rootfs but is not AArch64 must not
        // silently fall back to host execution.
        if std::env::var_os("PHOENIX_ROOTFS").is_some() && guest_path.starts_with('/') {
            return -8; // ENOEXEC
        }
        // Not our binary: hand it straight to the host kernel with the
        // original argv/envp. Reading them first would fault on pointers the
        // kernel accepts (e.g. NULL argv/envp).
        if is_execveat {
            return raw::syscall5(
                raw::SYS_EXECVEAT,
                c.x[3], // dirfd
                path_addr,
                argv_addr,
                envp_addr,
                c.x[4], // flags
            );
        }
        return raw::syscall3(raw::SYS_EXECVE, path_addr, argv_addr, envp_addr);
    }

    let argv = match read_string_array(argv_addr, 4096) {
        Ok(v) => v,
        Err(e) => return e as i64,
    };
    let envp = match read_string_array(envp_addr, 4096) {
        Ok(v) => v,
        Err(e) => return e as i64,
    };
    // Internal markers are ours. Drop stale ones so the child gets exactly
    // one fresh pair, in both the environment and the encoded snapshot.
    let envp: Vec<Vec<u8>> = envp
        .into_iter()
        .filter(|item| !is_internal_env(item, ARGV_ENV) && !is_internal_env(item, ENVP_ENV))
        .collect();

    // Package managers need root-like guest credentials for themselves and
    // every child (maintainer scripts, helper binaries, dpkg forks). The
    // marker lives in the re-exec environment, not in the guest's envp.
    let installer = is_installer_name(
        std::path::Path::new(&guest_path).file_name().and_then(|s| s.to_str()).unwrap_or("")
    );
    let install_root = installer || state::install_root()
        || std::env::var_os(INSTALL_ENV).is_some();
    state::set_install_root(install_root);

    let self_path = match std::env::current_exe() {
        Ok(p) => p,
        Err(_) => return -2, // ENOENT
    };
    let self_c = match std::ffi::CString::new(self_path.as_os_str().as_encoded_bytes()) {
        Ok(s) => s,
        Err(_) => return -22,
    };
    // A `#!` script runs through its AArch64 interpreter, not the host's
    // /bin/sh. argv becomes: phoenix, interpreter, [interp arg], script, ...
    let mut exec_target = resolved.clone();
    let mut script_args: Vec<Vec<u8>> = Vec::new();
    if let Some((interp, interp_arg)) = script {
        let interp_path = match std::env::var_os("PHOENIX_ROOTFS") {
            Some(root) if interp.starts_with(b"/") => {
                let mut p = std::path::PathBuf::from(root)
                    .join(String::from_utf8_lossy(&interp[1..]).as_ref())
                    .to_string_lossy().into_owned().into_bytes();
                p.push(0);
                p
            }
            _ => {
                let mut p = interp.clone();
                p.push(0);
                p
            }
        };
        exec_target = interp_path;
        if let Some(arg) = interp_arg {
            let mut a = arg;
            a.push(0);
            script_args.push(a);
        }
        // The script path the shell should see is the guest-absolute one.
        let mut s = if std::env::var_os("PHOENIX_ROOTFS").is_some() {
            guest_path.clone().into_bytes()
        } else {
            resolved.clone()
        };
        s.push(0);
        script_args.push(s);
    }
    let target_c = match as_cstring(exec_target) {
        Ok(s) => s,
        Err(e) => return e as i64,
    };

    let mut new_argv: Vec<std::ffi::CString> = Vec::with_capacity(argv.len() + 2);
    new_argv.push(self_c.clone());
    new_argv.push(target_c.clone());
    for arg in script_args {
        match as_cstring(arg) {
            Ok(s) => new_argv.push(s),
            Err(e) => return e as i64,
        }
    }
    for arg in argv.iter().skip(1) {
        match as_cstring(arg.clone()) {
            Ok(s) => new_argv.push(s),
            Err(e) => return e as i64,
        }
    }

    let argv_env = format!("{}={}", ARGV_ENV, encode_array(&argv));
    let envp_env = format!("{}={}", ENVP_ENV, encode_array(&envp));
    let mut new_env: Vec<std::ffi::CString> = Vec::with_capacity(envp.len() + 3);
    for item in &envp {
        match as_cstring(item.clone()) {
            Ok(s) => new_env.push(s),
            Err(e) => return e as i64,
        }
    }
    if install_root {
        new_env.push(std::ffi::CString::new(format!("{INSTALL_ENV}=1")).unwrap());
    }
    // The re-exec has no `--rootfs` argument: carry the selected rootfs in
    // the environment so the child translates the same tree.
    if let Some(root) = std::env::var_os("PHOENIX_ROOTFS") {
        if let Ok(item) = std::ffi::CString::new(format!(
            "PHOENIX_ROOTFS={}",
            root.to_string_lossy()
        )) {
            new_env.push(item);
        }
    }
    new_env.push(std::ffi::CString::new(argv_env).unwrap());
    new_env.push(std::ffi::CString::new(envp_env).unwrap());

    let mut argv_ptrs: Vec<*const u8> = new_argv.iter().map(|s| s.as_ptr() as *const u8).collect();
    argv_ptrs.push(core::ptr::null());
    let mut envp_ptrs: Vec<*const u8> = new_env.iter().map(|s| s.as_ptr() as *const u8).collect();
    envp_ptrs.push(core::ptr::null());

    // stdio (0/1/2) is inherited unchanged. No fd is closed here.
    let ret = if is_execveat {
        raw::syscall5(
            raw::SYS_EXECVEAT,
            c.x[3], // dirfd
            self_c.as_ptr() as u64,
            argv_ptrs.as_ptr() as u64,
            envp_ptrs.as_ptr() as u64,
            c.x[4], // AT_EMPTY_PATH etc.
        )
    } else {
        raw::syscall3(
            raw::SYS_EXECVE,
            self_c.as_ptr() as u64,
            argv_ptrs.as_ptr() as u64,
            envp_ptrs.as_ptr() as u64,
        )
    };
    // execve only returns on error.
    raw::errno_raw(ret) as i64 * -1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hex_is_lowercase_and_complete() {
        assert_eq!(hex(&[0x00, 0x0f, 0xab]), "000fab");
    }

    #[test]
    fn encode_array_is_nul_separated() {
        assert_eq!(encode_array(&[b"a\0".to_vec(), b"bc\0".to_vec()]), "6100626300");
    }

    #[test]
    fn non_elf_path_is_not_aarch64() {
        assert!(!is_aarch64_elf(b"/definitely/not/a/file\0"));
    }

    #[test]
    fn internal_env_markers_are_recognized_exactly() {
        assert!(is_internal_env(b"PHOENIX_EMU_GUEST_ARGV=00\0", ARGV_ENV));
        assert!(is_internal_env(b"PHOENIX_EMU_GUEST_ENVP=\0", ENVP_ENV));
        assert!(!is_internal_env(b"PHOENIX_EMU_GUEST_ARGVX=00\0", ARGV_ENV));
        assert!(!is_internal_env(b"XPHOENIX_EMU_GUEST_ARGV=00\0", ARGV_ENV));
    }
}
