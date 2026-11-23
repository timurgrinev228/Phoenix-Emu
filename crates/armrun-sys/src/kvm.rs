//! Nested KVM bridge.
//!
//! * `/dev/kvm` ioctls from an **x86-64** guest are forwarded straight to the
//!   host via `rustix::ioctl::ioctl`.
//! * For an **AArch64** guest, `KVM_CREATE_VM` (and any other KVM ioctl) is
//!   rejected with a clear `Unsupported` error pointing at our JIT backend.
//!
//! There is deliberately **no VFIO support** in this crate.

#![allow(dead_code)]

use crate::raw;
use crate::state::{self, GuestArch};
use core::ffi::c_void;
use rustix::fd::BorrowedFd;
use rustix::ioctl::{Ioctl, IoctlOutput, Opcode};
use rustix::io::Result as RustixResult;

pub const KVMIO: u32 = 0xAE;
/// `_IO(KVMIO, 0x01)` — create a virtual machine.
pub const KVM_CREATE_VM: u32 = 0xAE01;
pub const ENOTSUP: i32 = 95;
pub const EOPNOTSUPP: i32 = 95;

#[inline]
pub fn is_kvm_request(request: u64) -> bool {
    // Linux _IOC encodes the group in bits 8..15.
    ((request >> 8) & 0xff) as u32 == KVMIO
}

/// Opaque ioctl descriptor for a raw KVM request, implemented on top of the
/// safe-ish `rustix::ioctl::ioctl` API.
struct RawKvmIoctl {
    request: u32,
    arg: u64,
}

// SAFETY: the caller guarantees that `arg` is valid for the KVM request. We
// always mark the call as mutating, which is the conservative choice.
unsafe impl Ioctl for RawKvmIoctl {
    type Output = i32;
    const IS_MUTATING: bool = true;

    fn opcode(&self) -> Opcode {
        // `Opcode` is u32 with rustix's linux_raw backend and u64 with libc.
        self.request as Opcode
    }

    fn as_ptr(&mut self) -> *mut c_void {
        self.arg as *mut c_void
    }

    unsafe fn output_from_ptr(out: IoctlOutput, _ptr: *mut c_void) -> RustixResult<Self::Output> {
        Ok(out)
    }
}

/// Forward a guest `ioctl`. `request` is the guest's raw ioctl number and
/// `arg` is the raw argument register.
///
/// Returns a Linux-style syscall result: >= 0 on success, negative errno
/// otherwise.
pub unsafe fn forward_ioctl(fd: i32, request: u64, arg: u64) -> i64 {
    if is_kvm_request(request) {
        if state::guest_arch() == GuestArch::AArch64 {
            state::log_str(
                "armrun-sys: KVM ioctls for an AArch64 guest are unsupported \
                 (KVM_CREATE_VM needs a matching host architecture); \
                 use armrun's JIT backend instead of KVM\n",
            );
            return -(ENOTSUP as i64);
        }
        // x86-64 KVM guest: pass the ioctl through unchanged.
        let borrowed = BorrowedFd::borrow_raw(fd);
        let ctl = RawKvmIoctl { request: request as u32, arg };
        return match rustix::ioctl::ioctl(borrowed, ctl) {
            Ok(v) => v as i64,
            Err(e) => -(e.raw_os_error() as i64),
        };
    }

    // Non-KVM device ioctls are architecture-independent for the subset we
    // support (TIOC*, FION*, ...): invoke the host syscall directly.
    raw::syscall3(raw::SYS_IOCTL, fd as u64, request, arg)
}

/// Explicit entry point used by the dispatcher for `/dev/kvm` file descriptors.
pub unsafe fn kvm_create_vm(fd: i32, arg: u64) -> i64 {
    forward_ioctl(fd, KVM_CREATE_VM as u64, arg)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kvm_request_detection() {
        assert!(is_kvm_request(KVM_CREATE_VM as u64));
        assert!(is_kvm_request(0x8000_ae03)); // KVM_RUN = _IO(0xAE, 3) | dir
        assert!(!is_kvm_request(0x5412)); // FIONREAD group 'T'... actually 0x5412
    }

    #[test]
    fn create_vm_opcode() {
        assert_eq!(KVM_CREATE_VM, 0xae01);
    }
}
