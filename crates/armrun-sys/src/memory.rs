//! Flat, mmap-backed guest memory and the global range used by the signal
//! path when the host supplies no custom guest-memory callbacks.

#![allow(dead_code)]

use crate::raw;
use crate::state;
use armrun_ir::{Fault, FaultKind, GuestMemory, GuestVaddr, Result as GuestResult};
use core::ffi::c_void;
use core::sync::atomic::{AtomicU64, Ordering};
use rustix::mm::{MapFlags, MprotectFlags, ProtFlags};

static FLAT_BASE: AtomicU64 = AtomicU64::new(0);
static FLAT_LEN: AtomicU64 = AtomicU64::new(0);

/// A single anonymous mapping that serves as the guest address space.
///
/// Guest virtual addresses are host virtual addresses in this backend, which
/// keeps JIT memory operands and syscall buffers trivial to translate.
pub struct FlatGuestMemory {
    base: *mut u8,
    len: usize,
    registered: bool,
}

impl FlatGuestMemory {
    /// Allocate `size` bytes of anonymous read/write guest memory.
    pub fn new(size: usize) -> Result<Self, crate::SysError> {
        if size == 0 {
            return Err(crate::SysError::InvalidArgument);
        }
        // SAFETY: null base + anonymous mapping, no existing references.
        let ptr = unsafe {
            rustix::mm::mmap_anonymous(
                core::ptr::null_mut::<c_void>(),
                size,
                ProtFlags::READ | ProtFlags::WRITE,
                MapFlags::PRIVATE,
            )
        }
        .map_err(crate::SysError::from)?;
        let mut mem = Self { base: ptr as *mut u8, len: size, registered: false };
        mem.register();
        Ok(mem)
    }

    pub fn base(&self) -> u64 {
        self.base as u64
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn as_slice(&self) -> &[u8] {
        unsafe { core::slice::from_raw_parts(self.base, self.len) }
    }

    pub fn as_slice_mut(&mut self) -> &mut [u8] {
        unsafe { core::slice::from_raw_parts_mut(self.base, self.len) }
    }

    fn register(&mut self) {
        FLAT_BASE.store(self.base as u64, Ordering::Release);
        FLAT_LEN.store(self.len as u64, Ordering::Release);
        self.registered = true;
    }

    /// Change protection of the whole region (used by guest `mprotect` when
    /// it targets the flat arena).
    pub fn protect(&self, flags: MprotectFlags) -> Result<(), crate::SysError> {
        unsafe { rustix::mm::mprotect(self.base as *mut c_void, self.len, flags) }
            .map_err(crate::SysError::from)
    }
}

impl Drop for FlatGuestMemory {
    fn drop(&mut self) {
        if self.registered {
            FLAT_BASE.store(0, Ordering::Release);
            FLAT_LEN.store(0, Ordering::Release);
            // SAFETY: mapping created by `new`, no outstanding references.
            unsafe {
                let _ = rustix::mm::munmap(self.base as *mut c_void, self.len);
            }
        }
    }
}

impl GuestMemory for FlatGuestMemory {
    fn read_bytes(&self, addr: GuestVaddr, out: &mut [u8]) -> GuestResult<()> {
        if !in_range(addr, out.len() as u64) {
            return Err(fault(addr, FaultKind::Unmapped));
        }
        // SAFETY: range checked against the live anonymous mapping.
        unsafe { core::ptr::copy_nonoverlapping(addr as *const u8, out.as_mut_ptr(), out.len()) };
        Ok(())
    }

    fn write_bytes(&mut self, addr: GuestVaddr, data: &[u8]) -> GuestResult<()> {
        if !in_range(addr, data.len() as u64) {
            return Err(fault(addr, FaultKind::Unmapped));
        }
        // SAFETY: range checked against the live anonymous mapping.
        unsafe { core::ptr::copy_nonoverlapping(data.as_ptr(), addr as *mut u8, data.len()) };
        Ok(())
    }
}

#[inline]
fn fault(addr: GuestVaddr, kind: FaultKind) -> Fault {
    Fault { addr, kind }
}

#[inline]
pub fn in_range(addr: u64, len: u64) -> bool {
    let base = FLAT_BASE.load(Ordering::Acquire);
    let total = FLAT_LEN.load(Ordering::Acquire);
    if base == 0 || total == 0 {
        return false;
    }
    addr >= base && len <= total && addr - base <= total - len
}

/// Guest-memory read used by both the dispatcher and the signal handler.
/// Returns 0 on success, negative errno on failure.
#[inline]
pub unsafe fn read_guest(addr: u64, dst: *mut u8, len: usize) -> i32 {
    if let Some(cb) = state::callbacks() {
        return cb.read(addr, dst, len);
    }
    if !in_range(addr, len as u64) {
        return -14; // EFAULT
    }
    core::ptr::copy_nonoverlapping(addr as *const u8, dst, len);
    0
}

/// Guest-memory write used by both the dispatcher and the signal handler.
#[inline]
pub unsafe fn write_guest(addr: u64, src: *const u8, len: usize) -> i32 {
    if let Some(cb) = state::callbacks() {
        return cb.write(addr, src, len);
    }
    if !in_range(addr, len as u64) {
        return -14; // EFAULT
    }
    core::ptr::copy_nonoverlapping(src, addr as *mut u8, len);
    0
}

#[inline]
pub fn read_u64(addr: u64) -> Result<u64, i32> {
    let mut b = [0u8; 8];
    let r = unsafe { read_guest(addr, b.as_mut_ptr(), 8) };
    if r != 0 {
        return Err(r);
    }
    Ok(u64::from_le_bytes(b))
}

#[inline]
pub fn write_u64(addr: u64, value: u64) -> Result<(), i32> {
    let r = unsafe { write_guest(addr, value.to_le_bytes().as_ptr(), 8) };
    if r != 0 {
        Err(r)
    } else {
        Ok(())
    }
}

/// Read a NUL-terminated guest string (up to `max` bytes, including the NUL).
pub fn read_cstring(addr: u64, max: usize) -> Result<Vec<u8>, i32> {
    let mut out = Vec::with_capacity(64);
    let mut pos = addr;
    let mut remaining = max;
    let mut chunk = [0u8; 64];
    while remaining > 0 {
        let n = remaining.min(chunk.len());
        let r = unsafe { read_guest(pos, chunk.as_mut_ptr(), n) };
        if r != 0 {
            return Err(r);
        }
        for &b in &chunk[..n] {
            out.push(b);
            remaining -= 1;
            if b == 0 {
                return Ok(out);
            }
        }
        pos += n as u64;
    }
    out.push(0);
    Ok(out)
}

/// `mmap` forwarding for guest `mmap` when the host syscall is required.
#[inline]
pub unsafe fn host_mmap(
    addr: u64,
    len: u64,
    prot: u64,
    flags: u64,
    fd: u64,
    offset: u64,
) -> i64 {
    raw::syscall6(raw::SYS_MMAP, addr, len, prot, flags, fd, offset)
}
