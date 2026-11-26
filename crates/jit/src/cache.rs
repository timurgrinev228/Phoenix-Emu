//! Executable code cache with strict W^X.
//!
//! A region is allocated `PROT_READ | PROT_WRITE`, filled with emitted bytes,
//! then switched to `PROT_READ | PROT_EXEC`. It is *never* RWX. Jump slots are
//! patched by temporarily switching the mapping back to RW and immediately
//! restoring RX; access is serialized by `Jit`'s `&mut self`.
//!
//! FlushInstructionCache: on Linux/x86-64 the instruction cache is coherent
//! with stores (no explicit flush is required after writing code or patching a
//! jump slot). On architectures that need it, call
//! `rustix::mm::cacheflush(ptr, len, CacheFlushFlags::INSTRUCTION)` here after
//! each write/mprotect pair. This crate only targets x86-64 hosts.

use rustix::mm::{mprotect, mmap_anonymous, MapFlags, MprotectFlags, ProtFlags};
use std::ffi::c_void;
use std::ptr;

/// Restores `PROT_READ | PROT_EXEC` even if patching fails midway.
struct RxRestore {
    raw: *mut c_void,
    len: usize,
    armed: bool,
}

impl Drop for RxRestore {
    fn drop(&mut self) {
        if self.armed {
            // Best effort: the mapping must not be left writable.
            unsafe {
                let _ = mprotect(
                    self.raw,
                    self.len,
                    MprotectFlags::READ | MprotectFlags::EXEC,
                );
            }
        }
    }
}

/// Reserved region for generated code, far away from guest virtual addresses.
///
/// The guest address space is identity-mapped into our process, and guest JIT
/// uses `mmap(MAP_FIXED)` around `0x7ffff...`. Allocating our code buffers with
/// `mmap(NULL)` put them in exactly that range, so a guest MAP_FIXED could
/// silently replace a compiled block (or a heap arena) and produce random
/// faults. Code buffers now come from a reserved high arena the guest cannot
/// reach with its own mmap hints.
const ARENA_BASE: usize = 0x0000_6000_0000_0000;
const ARENA_LEN: usize = 0x0000_0002_0000_0000; // 8 GiB reservation, pages on demand

struct Arena {
    next: usize,
    end: usize,
}

static ARENA: std::sync::Mutex<Option<Arena>> = std::sync::Mutex::new(None);

/// One page-aligned RW->RX subrange of the reserved code arena.
pub struct CodeBuffer {
    ptr: *mut u8,
    len: usize,
    map_len: usize,
    owned: bool,
}

// SAFETY: the mapping is owned exclusively by this struct; generated code only
// reads its own bytes and writes through the CpuState pointer passed at entry.
unsafe impl Send for CodeBuffer {}
unsafe impl Sync for CodeBuffer {}

impl CodeBuffer {
    /// Allocate, copy `code`, seal RX.
    pub(crate) fn new(code: &[u8]) -> Result<Self, crate::JitError> {
        if code.is_empty() {
            return Err(crate::JitError::EmptyCode);
        }
        let page = 4096usize;
        let map_len = code
            .len()
            .checked_add(page - 1)
            .and_then(|n| n.checked_div(page).and_then(|q| q.checked_mul(page)))
            .ok_or(crate::JitError::Mmap(None))?;
        let mut guard = ARENA.lock().map_err(|_| crate::JitError::Mmap(None))?;
        if guard.is_none() {
            // MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE via raw syscall
            // (rustix::mm::mmap needs a BorrowedFd; anonymous maps pass -1).
            let ret: isize;
            unsafe {
                core::arch::asm!(
                    "syscall",
                    inlateout("rax") 9isize => ret,
                    in("rdi") ARENA_BASE,
                    in("rsi") ARENA_LEN,
                    in("rdx") 3usize, // PROT_READ | PROT_WRITE
                    in("r10") 0x02 | 0x20 | 0x10_0000usize,
                    in("r8") usize::MAX,
                    in("r9") 0usize,
                    lateout("rcx") _, lateout("r11") _,
                );
            }
            let base = if ret < 0 {
                // Fallback: let the kernel choose an address. Guest MAP_FIXED
                // cannot target a mapping it did not pick, so this is still
                // safer than the old NULL-mapped-per-block scheme.
                match unsafe {
                    mmap_anonymous(
                        ptr::null_mut(),
                        ARENA_LEN,
                        ProtFlags::READ | ProtFlags::WRITE,
                        MapFlags::PRIVATE,
                    )
                } {
                    Ok(p) => p as usize,
                    Err(e) => return Err(crate::JitError::Mmap(Some(e.raw_os_error()))),
                }
            } else {
                ret as usize
            };
            *guard = Some(Arena {
                next: base,
                end: base + ARENA_LEN,
            });
        }
        let arena = guard.as_mut().unwrap();
        let aligned = (arena.next + page - 1) & !(page - 1);
        let raw = aligned as *mut c_void;
        let after = aligned
            .checked_add(map_len)
            .ok_or(crate::JitError::Mmap(None))?;
        if after > arena.end {
            // Arena exhausted: fall back to a private mapping owned by this
            // block rather than failing the whole guest run.
            let raw = unsafe {
                mmap_anonymous(
                    ptr::null_mut(),
                    map_len,
                    ProtFlags::READ | ProtFlags::WRITE,
                    MapFlags::PRIVATE,
                )
            }
            .map_err(|e| crate::JitError::Mmap(Some(e.raw_os_error())))?;
            drop(guard);
            let ptr = raw as *mut u8;
            unsafe { ptr::copy_nonoverlapping(code.as_ptr(), ptr, code.len()) };
            unsafe {
                mprotect(raw, map_len, MprotectFlags::READ | MprotectFlags::EXEC)
                    .map_err(|e| crate::JitError::Mprotect(Some(e.raw_os_error())))?;
            }
            return Ok(Self { ptr, len: code.len(), map_len, owned: true });
        }
        arena.next = after;
        let ptr = raw as *mut u8;
        unsafe { ptr::copy_nonoverlapping(code.as_ptr(), ptr, code.len()) };
        if let Err(e) = unsafe {
            mprotect(raw, map_len, MprotectFlags::READ | MprotectFlags::EXEC)
        } {
            return Err(crate::JitError::Mprotect(Some(e.raw_os_error())));
        }
        Ok(Self { ptr, len: code.len(), map_len, owned: false })
    }

    pub(crate) fn addr(&self) -> usize {
        self.ptr as usize
    }

    pub(crate) fn as_fn(&self) -> crate::context::RawEntry {
        unsafe { std::mem::transmute::<*const u8, crate::context::RawEntry>(self.ptr) }
    }

    /// Overwrite a 5-byte `E9 cd`/`0F 8x cd` displacement in place.
    ///
    /// `field_off` is the byte offset of the 4-byte little-endian displacement
    /// inside the mapping. The displacement is relative to the end of that
    /// field, i.e. standard x86 rel32 semantics.
    pub(crate) fn patch_rel32(&self, field_off: usize, target: usize) -> Result<(), crate::JitError> {
        let end = field_off
            .checked_add(4)
            .ok_or(crate::JitError::BadPatchOffset(field_off))?;
        if end > self.len {
            return Err(crate::JitError::BadPatchOffset(field_off));
        }
        let next = (self.ptr as usize)
            .checked_add(field_off)
            .and_then(|p| p.checked_add(4))
            .ok_or(crate::JitError::BadPatchOffset(field_off))?;
        // Reject displacements that do not fit in rel32 instead of silently
        // truncating them into a jump to an unrelated address.
        let delta = target as i128 - next as i128;
        if delta < i32::MIN as i128 || delta > i32::MAX as i128 {
            return Err(crate::JitError::BadPatchOffset(field_off));
        }
        let disp = delta as i32;

        let raw = self.ptr as *mut c_void;
        if let Err(e) = unsafe {
            mprotect(raw, self.map_len, MprotectFlags::READ | MprotectFlags::WRITE)
        } {
            // Still RX: nothing to roll back.
            return Err(crate::JitError::Mprotect(Some(e.raw_os_error())));
        }
        let mut guard = RxRestore { raw, len: self.map_len, armed: true };
        unsafe { ptr::copy_nonoverlapping(disp.to_le_bytes().as_ptr(), self.ptr.add(field_off), 4) };
        if let Err(e) = unsafe {
            mprotect(raw, self.map_len, MprotectFlags::READ | MprotectFlags::EXEC)
        } {
            // `guard` retries the RX restore on drop; never return while RW.
            return Err(crate::JitError::Mprotect(Some(e.raw_os_error())));
        }
        guard.armed = false;
        // Linux x86-64: no icache flush needed. See module docs.
        Ok(())
    }
}

impl Drop for CodeBuffer {
    fn drop(&mut self) {
        if self.owned {
            unsafe {
                let _ = rustix::mm::munmap(self.ptr as *mut c_void, self.map_len);
            }
        }
    }
}

/// Patch a rel32 field in a *not yet mapped* byte vector, using base 0.
/// Local stubs are position-independent, so this can be done at compile time
/// and the resulting bytes stored in the AOT cache.
pub(crate) fn patch_rel32_local(code: &mut [u8], field_off: usize, target_off: usize) -> Result<(), crate::JitError> {
    let end = field_off
        .checked_add(4)
        .ok_or(crate::JitError::BadPatchOffset(field_off))?;
    if end > code.len() || target_off > code.len() {
        return Err(crate::JitError::BadPatchOffset(field_off));
    }
    let next = (field_off + 4) as i64;
    let disp = (target_off as i64).wrapping_sub(next) as i32;
    code[field_off..end].copy_from_slice(&disp.to_le_bytes());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn code_buffers_are_page_aligned_and_disjoint() {
        let a = CodeBuffer::new(&[0x90; 16]).unwrap();
        let b = CodeBuffer::new(&[0x90; 4096]).unwrap();
        assert_eq!(a.addr() % 4096, 0);
        assert_eq!(b.addr() % 4096, 0);
        assert!(a.addr() != b.addr());
        let a_end = a.addr() + a.map_len;
        let b_end = b.addr() + b.map_len;
        assert!(a_end <= b.addr() || b_end <= a.addr());
    }
}
