//! `phoenix-emu-kvm` — pure-Rust KVM driver, nested-KVM shim and Venus/Virgl GPU
//! host backend for the phoenix-emu AArch64 -> x86_64 JIT runner.
//!
//! No C dependencies: every kernel interface is reached either through
//! `rustix` (which uses raw syscalls on the `linux_raw` backend) or through
//! hand-written `#[repr(C)]` structures plus `rustix::ioctl::Ioctl`.

//! ## AArch64 system guests
//!
//! The x86-64 `driver` below talks to a real host `/dev/kvm` and is only for
//! x86 guests. When an AArch64 system binary such as `qemu-system-aarch64`
//! runs under phoenix-emu, its `KVM_*` ioctls are intercepted by `phoenix-emu-sys` and
//! emulated in user space; no AArch64 ioctl is ever forwarded to the x86-64
//! host device. This crate currently provides only the shared ioctl layouts
//! for that path. Software stage-1 translation, EL1 system-register modeling
//! and virtio-gpu BLOB/dmabuf export are not implemented yet.

#![allow(clippy::doc_markdown)]

pub mod driver;
pub mod ioctl;
pub mod mem;
pub mod nested;
pub mod gpu;

use core::fmt;

/// Crate-wide error type.
#[derive(Debug)]
pub enum Error {
    /// A syscall or ioctl failed.
    Io(rustix::io::Errno),
    /// An operation is unsupported on the current guest architecture.
    Unsupported(&'static str),
    /// Invalid configuration supplied by the caller.
    InvalidConfig(String),
    /// A host exit callback failed.
    Callback(String),
    /// Vulkan/Virgl/Venus backend error.
    Vulkan(String),
    /// Wayland/X11 protocol error.
    Protocol(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Io(e) => write!(f, "os error: {e}"),
            Error::Unsupported(s) => write!(f, "unsupported: {s}"),
            Error::InvalidConfig(s) => write!(f, "invalid configuration: {s}"),
            Error::Callback(s) => write!(f, "host callback: {s}"),
            Error::Vulkan(s) => write!(f, "vulkan: {s}"),
            Error::Protocol(s) => write!(f, "protocol: {s}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<rustix::io::Errno> for Error {
    #[inline]
    fn from(e: rustix::io::Errno) -> Self {
        Error::Io(e)
    }
}

pub type Result<T> = core::result::Result<T, Error>;
