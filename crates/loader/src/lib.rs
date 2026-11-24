//! ELF64/AArch64 loader, AppImage type-2 reader and resource isolation.
//!
//! Pure Rust: no FUSE, no fusermount3/libfuse, no C/C++ compression backends.
//!
//! The two entry points requested by the rest of the workspace are:
//!
//! * [`load_elf`] / [`try_load_elf`]
//! * [`open_appimage`] / [`try_open_appimage`]
//!
//! `load_elf` and `open_appimage` keep the exact signatures used by `main`;
//! the `try_*` variants are the fallible equivalents that return a `Result`
//! instead of panicking with a diagnostic.

pub mod appimage;
pub mod cgroup;
pub mod elf;

use std::fmt;

pub use appimage::{try_open_appimage, AppImage, AppImageError};
pub use cgroup::{apply_resource_limits, cgroup_path, CgroupGuard};
pub use elf::{try_load_elf, ImageKind, LoadError, LoadedImage, Prot, SegmentInfo};

/// Load an ELF64 AArch64 image.
///
/// Equivalent to [`try_load_elf`] but panics with a human-readable message on
/// failure. `main` should normally use [`try_load_elf`].
pub fn load_elf(
    path: impl AsRef<std::path::Path>,
    argv: &[String],
    envp: &[String],
    cores: usize,
    ram: usize,
) -> LoadedImage {
    match try_load_elf(path, argv, envp, cores, ram) {
        Ok(image) => image,
        Err(e) => panic!("phoenix-emu-loader: failed to load ELF: {e}"),
    }
}

/// Open (extract) an AppImage type-2 image.
///
/// Equivalent to [`try_open_appimage`] but panics with a human-readable
/// message on failure. `main` should normally use [`try_open_appimage`].
pub fn open_appimage(path: impl AsRef<std::path::Path>) -> AppImageDir {
    match try_open_appimage(path) {
        Ok(dir) => dir,
        Err(e) => panic!("phoenix-emu-loader: failed to open AppImage: {e}"),
    }
}

/// Result type used by [`load_elf`] and [`try_load_elf`].
pub type LoadResult = Result<LoadedImage, LoadError>;

/// Result type used by [`open_appimage`] and [`try_open_appimage`].
pub type AppImageResult = Result<AppImageDir, AppImageError>;

/// Alias kept for callers that only need the successfully extracted AppDir.
pub type AppImageDir = AppImage;

/// Thread-safe wrapper for an owned anonymous mapping.
#[derive(Debug)]
pub(crate) struct Mapping {
    pub base: usize,
    pub len: usize,
}

impl Mapping {
    pub fn new(len: usize, prot: rustix::mm::ProtFlags, fixed: Option<usize>) -> Result<Self, LoadError> {
        let flags = rustix::mm::MapFlags::PRIVATE
            | match fixed {
                Some(_) => rustix::mm::MapFlags::FIXED,
                None => rustix::mm::MapFlags::empty(),
            };
        let ptr = unsafe {
            rustix::mm::mmap_anonymous(
                fixed.map_or(std::ptr::null_mut(), |a| a as *mut std::ffi::c_void),
                len,
                prot,
                flags,
            )
        }
        .map_err(|e| LoadError::Io(e.into()))?;
        Ok(Self { base: ptr as usize, len })
    }
}

impl Drop for Mapping {
    fn drop(&mut self) {
        if self.base != 0 && self.len != 0 {
            // SAFETY: `base`/`len` come from a successful mmap_anonymous and
            // are never handed out as Rust references.
            unsafe {
                let _ = rustix::mm::munmap(self.base as *mut std::ffi::c_void, self.len);
            }
        }
    }
}

impl fmt::Display for LoadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LoadError::Io(e) => write!(f, "I/O error: {e}"),
            LoadError::Parse(s) => write!(f, "parse error: {s}"),
            LoadError::Unsupported(s) => write!(f, "unsupported: {s}"),
            LoadError::Overflow => write!(f, "integer overflow"),
        }
    }
}

impl std::error::Error for LoadError {}

impl fmt::Display for AppImageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AppImageError::Io(e) => write!(f, "I/O error: {e}"),
            AppImageError::Invalid(s) => write!(f, "invalid AppImage: {s}"),
            AppImageError::Squashfs(s) => write!(f, "squashfs error: {s}"),
        }
    }
}

impl std::error::Error for AppImageError {}
