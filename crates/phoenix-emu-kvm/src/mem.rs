//! Zero-copy shared memory and DMA-BUF fd lifecycle — pure Rust.
//!
//! Guest RAM is a `memfd_create` file mapped `MAP_SHARED` into the host and
//! handed to KVM as a userspace memory region.  Guest frames are separate
//! `memfd`s which can, on kernels exposing `/dev/udmabuf`, be converted into
//! real DMA-BUF fds for Vulkan import and Wayland/X11 presentation.  When
//! udmabuf is unavailable we keep the memfd and import it as an `OPAQUE_FD`
//! through `VK_KHR_external_memory_fd`; this is explicitly reported by
//! [`DmaBuf::is_udmabuf`].

use crate::ioctl::{udmabuf_create, UdmabufCreate};
use crate::Error;
use core::ffi::CStr;
use core::ptr::NonNull;
use rustix::fd::{AsFd, AsRawFd, BorrowedFd, OwnedFd};
use rustix::fs::{ftruncate, fcntl_add_seals, memfd_create, open, MemfdFlags, Mode, OFlags, SealFlags};
use rustix::io::fcntl_dupfd_cloexec;
use rustix::ioctl::ioctl;
use rustix::mm::{mmap, munmap, MapFlags, ProtFlags};
use std::os::fd::FromRawFd;

const UDMABUF_PATH: &str = "/dev/udmabuf";

/// A `memfd_create` + `mmap(MAP_SHARED)` region shared between host and guest.
///
/// The mapping is owned: dropping it calls `munmap`, dropping the fd closes
/// the memfd.  The guest physical base is recorded for `KVM_SET_USER_MEMORY_REGION`.
pub struct SharedRam {
    fd: OwnedFd,
    ptr: NonNull<u8>,
    len: usize,
    guest_phys: u64,
}

// Safety: the mapping is heap-independent, owned by this struct, and only
// handed out as raw pointers; callers must synchronize concurrent mutation.
unsafe impl Send for SharedRam {}
unsafe impl Sync for SharedRam {}

impl SharedRam {
    /// Create a zero-filled shared RAM region of `len` bytes mapped at
    /// guest physical address `guest_phys`.
    pub fn new(len: usize, guest_phys: u64) -> Result<Self, Error> {
        if len == 0 {
            return Err(Error::InvalidConfig("RAM size must be non-zero".into()));
        }
        let name = CStr::from_bytes_with_nul(b"phoenix-emu-guest-ram\0").unwrap();
        let fd = memfd_create(
            name,
            MemfdFlags::CLOEXEC | MemfdFlags::ALLOW_SEALING,
        )?;
        ftruncate(&fd, len as u64)?;
        // Safety: null ptr lets the kernel choose an aligned address; `fd` is
        // a live memfd and `len` is the mapping length we later munmap.
        let raw = unsafe {
            mmap(
                core::ptr::null_mut(),
                len,
                ProtFlags::READ | ProtFlags::WRITE,
                MapFlags::SHARED,
                &fd,
                0,
            )?
        };
        let ptr = NonNull::new(raw as *mut u8)
            .ok_or_else(|| Error::InvalidConfig("mmap returned NULL".into()))?;
        Ok(Self { fd, ptr, len, guest_phys })
    }

    #[inline]
    pub fn as_ptr(&self) -> *mut u8 {
        self.ptr.as_ptr()
    }

    /// Expose the shared bytes as a slice.  The caller must ensure no
    /// concurrent guest vCPU is writing the same range.
    #[inline]
    pub unsafe fn as_mut_slice(&mut self) -> &mut [u8] {
        core::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len)
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn guest_phys(&self) -> u64 {
        self.guest_phys
    }

    /// Userspace address passed in `kvm_userspace_memory_region`.
    #[inline]
    pub fn userspace_addr(&self) -> u64 {
        self.ptr.as_ptr() as usize as u64
    }

    #[inline]
    pub fn fd(&self) -> BorrowedFd<'_> {
        self.fd.as_fd()
    }
}

impl Drop for SharedRam {
    fn drop(&mut self) {
        // Safety: `ptr`/`len` are exactly the values from mmap.
        unsafe {
            let _ = munmap(self.ptr.as_ptr() as *mut core::ffi::c_void, self.len);
        }
    }
}

/// A DMA-BUF-capable frame fd plus bookkeeping.
///
/// `try_new_udmabuf` uses `/dev/udmabuf` when the host exposes it, producing a
/// genuine DMA-BUF.  `from_memfd` is the portable fallback: the memfd itself
/// is passed to Vulkan through `VK_EXT_external_memory_dma_buf`.
pub struct DmaBuf {
    fd: OwnedFd,
    len: usize,
    is_udmabuf: bool,
}

impl DmaBuf {
    /// Wrap an existing fd (ownership is transferred).
    pub fn from_fd(fd: OwnedFd, len: usize, is_udmabuf: bool) -> Self {
        Self { fd, len, is_udmabuf }
    }

    /// Create a plain memfd frame. Import it as `OPAQUE_FD` through
    /// `VK_KHR_external_memory_fd`, or convert it with `try_new_udmabuf`.
    pub fn from_memfd(name: &CStr, len: usize) -> Result<Self, Error> {
        let fd = memfd_create(name, MemfdFlags::CLOEXEC | MemfdFlags::ALLOW_SEALING)?;
        ftruncate(&fd, len as u64)?;
        Ok(Self { fd, len, is_udmabuf: false })
    }

    /// Try to turn a memfd-backed frame into a real DMA-BUF via udmabuf.
    ///
    /// Returns `Error::Io(Errno::NOSYS/NOENT/...)` when `/dev/udmabuf` is not
    /// available or the kernel lacks CONFIG_UDMABUF; callers should fall back
    /// to [`DmaBuf::from_memfd`].
    pub fn try_new_udmabuf(source: &OwnedFd, len: usize) -> Result<Self, Error> {
        let udmabuf = open(UDMABUF_PATH, OFlags::RDWR | OFlags::CLOEXEC, Mode::from_bits_truncate(0))?;
        let memfd = fcntl_dupfd_cloexec(source, 0)?;
        // udmabuf rejects memfds without F_SEAL_SHRINK (check_memfd_seals).
        fcntl_add_seals(&memfd, SealFlags::SHRINK)?;
        let req = udmabuf_create {
            memfd: memfd.as_raw_fd() as u32,
            flags: 0,
            offset: 0,
            size: len as u64,
        };
        // UDMABUF_CREATE returns a NEW dma-buf fd as the ioctl result; the
        // /dev/udmabuf fd is only the control handle and is dropped here.
        // Safety: UdmabufCreate's Ioctl impl pins the exact kernel ABI.
        let dmabuf_fd = unsafe { ioctl(&udmabuf, UdmabufCreate(req)) }?;
        Ok(Self { fd: unsafe { OwnedFd::from_raw_fd(dmabuf_fd) }, len, is_udmabuf: true })
    }

    #[inline]
    pub fn fd(&self) -> BorrowedFd<'_> {
        self.fd.as_fd()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_udmabuf(&self) -> bool {
        self.is_udmabuf
    }

    /// Duplicate the fd.  Vulkan takes ownership of the fd passed to
    /// `ImportMemoryFdInfoKHR` on success, so import paths use this to hand
    /// over a copy while retaining ours.
    pub fn try_clone_fd(&self) -> Result<OwnedFd, Error> {
        Ok(fcntl_dupfd_cloexec(&self.fd, 0)?)
    }

    /// Consume and close the fd explicitly (Drop also closes it).
    pub fn close(self) {
        drop(self);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::ffi::CStr;

    #[test]
    fn memfd_mmap_shared_region() {
        // memfd_create + mmap works in any Linux container; no /dev/kvm needed.
        let mut ram = match SharedRam::new(64 * 1024, 0) {
            Ok(r) => r,
            Err(Error::Io(e)) if e == rustix::io::Errno::NOSYS => return,
            Err(e) => panic!("SharedRam::new failed: {e:?}"),
        };
        assert_eq!(ram.len(), 64 * 1024);
        unsafe {
            let s = ram.as_mut_slice();
            assert!(s.iter().all(|&b| b == 0));
            s[0] = 0xAB;
            s[4095] = 0xCD;
            assert_eq!(s[0], 0xAB);
            assert_eq!(s[4095], 0xCD);
        }
        // Guest physical / userspace addresses must be page-aligned.
        assert_eq!(ram.userspace_addr() & 0xfff, 0);
        assert_eq!(ram.guest_phys(), 0);
    }

    #[test]
    fn dma_buf_fd_lifecycle() {
        let name = CStr::from_bytes_with_nul(b"phoenix-emu-test-frame\0").unwrap();
        let buf = match DmaBuf::from_memfd(name, 4096) {
            Ok(b) => b,
            Err(Error::Io(e)) if e == rustix::io::Errno::NOSYS => return,
            Err(e) => panic!("DmaBuf::from_memfd failed: {e:?}"),
        };
        assert!(!buf.is_udmabuf());
        assert_eq!(buf.len(), 4096);
        assert!(buf.fd().as_raw_fd() >= 0);
        let dup = buf.try_clone_fd().expect("dup");
        assert_ne!(dup.as_raw_fd(), buf.fd().as_raw_fd());
        drop(dup);
        // `close` consumes and drops the fd; no double-close on drop.
        buf.close();
    }

    #[test]
    fn udmabuf_absence_is_graceful() {
        // On hosts without /dev/udmabuf this must be an Io error, not a panic.
        let name = CStr::from_bytes_with_nul(b"phoenix-emu-udmabuf-probe\0").unwrap();
        let mem = DmaBuf::from_memfd(name, 4096).unwrap();
        let dup = fcntl_dupfd_cloexec(mem.fd(), 0).unwrap();
        match DmaBuf::try_new_udmabuf(&dup, 4096) {
            Ok(b) => assert!(b.is_udmabuf()),
            Err(Error::Io(_)) => {}
            Err(e) => panic!("unexpected: {e:?}"),
        }
    }
}
