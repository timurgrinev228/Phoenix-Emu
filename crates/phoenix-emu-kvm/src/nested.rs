//! Nested `/dev/kvm` façade.
//!
//! QEMU's x86 KVM accelerator talks to `/dev/kvm` with ioctls.  We expose a
//! KVM handle that forwards those requests to the real host `/dev/kvm`.  In
//! this process-local (non-device-node) implementation the "KVM-like fd"
//! handed to the guest is the real VM/system fd itself, so every subsequent
//! ioctl QEMU issues on it is handled by the host kernel unchanged — zero
//! translation overhead for x86.
//!
//! **The single Unsupported path is a direct AArch64 `KVM_CREATE_VM`**, which
//! returns the exact message `"use JIT backend"` as required.  Every other
//! request is forwarded.  (AArch64 guests are executed by the JIT backend in
//! this project, not by KVM.)

use crate::driver::{Kvm, KVM_VM_X86_64};
use crate::ioctl::CreateVm;
use crate::{Error, Result};
use core::ffi::c_void;
use rustix::fd::{AsRawFd, BorrowedFd, OwnedFd};
use rustix::ioctl::{ioctl, Ioctl, IoctlOutput, Opcode};
use std::os::fd::FromRawFd;

/// Guest architecture requested by the nested hypervisor caller.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GuestArch {
    X86_64,
    AArch64,
    Riscv64,
}

/// The one and only unsupported operation.
pub fn check_create_vm_arch(arch: GuestArch) -> Result<()> {
    if arch == GuestArch::AArch64 {
        Err(Error::Unsupported("use JIT backend"))
    } else {
        Ok(())
    }
}

/// A generic ioctl wrapper used for raw opcode passthrough.
pub struct RawIoctl {
    opcode: Opcode,
    arg: *mut c_void,
}

unsafe impl Ioctl for RawIoctl {
    type Output = i32;
    const IS_MUTATING: bool = true;
    #[inline]
    fn opcode(&self) -> Opcode {
        self.opcode
    }
    #[inline]
    fn as_ptr(&mut self) -> *mut c_void {
        self.arg
    }
    #[inline]
    unsafe fn output_from_ptr(out: IoctlOutput, _p: *mut c_void) -> rustix::io::Result<i32> {
        Ok(out)
    }
}

/// Nested KVM façade owning the real host `/dev/kvm` handle.
pub struct NestedKvm {
    real: Kvm,
}

impl NestedKvm {
    pub fn open() -> Result<Self> {
        Ok(Self { real: Kvm::open()? })
    }

    #[inline]
    pub fn api_version(&self) -> Result<i32> {
        self.real.api_version()
    }

    #[inline]
    pub fn check_extension(&self, ext: u32) -> Result<bool> {
        self.real.check_extension(ext)
    }

    /// Create a VM for `arch`.
    ///
    /// Only `GuestArch::AArch64` is rejected, with the exact message
    /// `"use JIT backend"`.  All other architectures forward `KVM_CREATE_VM`
    /// to the host and return the resulting real VM fd.
    pub fn create_vm(&self, machine_type: u32, arch: GuestArch) -> Result<OwnedFd> {
        check_create_vm_arch(arch)?;
        let raw = unsafe { ioctl(self.real.fd(), CreateVm(machine_type)) }?;
        // Safety: `KVM_CREATE_VM` returns a fresh fd owned by us.
        Ok(unsafe { OwnedFd::from_raw_fd(raw) })
    }

    /// Convenience: create a default x86-64 VM.
    pub fn create_x86_vm(&self) -> Result<OwnedFd> {
        self.create_vm(KVM_VM_X86_64, GuestArch::X86_64)
    }

    /// Forward an arbitrary already-encoded ioctl opcode to any fd.  Used by
    /// the nested shim when a caller supplies an opcode QEMU constructed.
    ///
    /// # Safety
    /// `arg` must be valid for whatever the driver at `opcode` expects.
    pub unsafe fn forward_ioctl(fd: BorrowedFd<'_>, opcode: Opcode, arg: *mut c_void) -> Result<i32> {
        Ok(ioctl(fd, RawIoctl { opcode, arg })?)
    }

    #[inline]
    pub fn host_fd(&self) -> BorrowedFd<'_> {
        self.real.fd()
    }

    /// Borrow the raw host fd number (for logging / fd passing only).
    #[inline]
    pub fn host_raw_fd(&self) -> i32 {
        self.host_fd().as_raw_fd()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_aarch64_create_vm_is_unsupported() {
        assert!(check_create_vm_arch(GuestArch::X86_64).is_ok());
        assert!(check_create_vm_arch(GuestArch::Riscv64).is_ok());
        match check_create_vm_arch(GuestArch::AArch64) {
            Err(Error::Unsupported(msg)) => assert_eq!(msg, "use JIT backend"),
            other => panic!("expected exact Unsupported error, got {other:?}"),
        }
    }

    #[test]
    fn unsupported_error_display() {
        let e = check_create_vm_arch(GuestArch::AArch64).unwrap_err();
        assert_eq!(e.to_string(), "unsupported: use JIT backend");
    }

    #[test]
    fn raw_ioctl_wrapper_forwards_opcode_and_arg() {
        let mut w = RawIoctl { opcode: 0xae00, arg: core::ptr::null_mut() };
        assert_eq!(w.opcode(), 0xae00);
        assert!(w.as_ptr().is_null());
        assert_eq!(unsafe { RawIoctl::output_from_ptr(7, core::ptr::null_mut()) }.unwrap(), 7);
    }
}
