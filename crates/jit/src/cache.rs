//! Executable code cache.
//!
//! Generated code lives in one reserved arena that is mapped twice, from a
//! shared memfd: a writable alias and an executable alias of the same pages.
//! Emitting a block copies its bytes through the writable alias; patching a
//! jump slot writes it there too. Executing uses the read-execute alias. No
//! `mprotect` runs per block, which used to cost two syscalls (and a TLB
//! shootdown) for every translated block and every chain patch.
//!
//! If the dual mapping is unavailable the cache falls back to a private
//! anonymous mapping that is switched `PROT_READ | PROT_WRITE` ->
//! `PROT_READ | PROT_EXEC` per block, and patched by flipping it back and
//! forth; access is serialized by `Jit`'s `&mut self`.
//!
//! FlushInstructionCache: on Linux/x86-64 the instruction cache is coherent
//! with stores (no explicit flush is required after writing code or patching a
//! jump slot). Publishing a block happens under the JIT's lock, so another
//! thread only executes bytes after the stores that wrote them are visible.
//! On architectures that need an explicit flush, call
//! `rustix::mm::cacheflush(ptr, len, CacheFlushFlags::INSTRUCTION)` here after
//! each write. This crate only targets x86-64 hosts.

use rustix::fs::{ftruncate, memfd_create, MemfdFlags};
use rustix::mm::{mmap, mmap_anonymous, mprotect, MapFlags, MprotectFlags, ProtFlags};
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
const ARENA_RW: usize = 0x0000_6000_0000_0000;
/// The executable alias, far enough from [`ARENA_RW`] that the two 8 GiB
/// mappings cannot overlap.
const ARENA_RX: usize = 0x0000_6004_0000_0000;
const ARENA_LEN: usize = 0x0000_0002_0000_0000; // 8 GiB reservation, pages on demand

struct Arena {
    /// Offset of the next free byte, from both aliases.
    next: usize,
    end: usize,
    rw: usize,
    rx: usize,
    /// Released page runs, keyed by length. A bump allocator that never
    /// reclaimed space exhausted the 8 GiB reservation during JVM startup:
    /// every invalidation drops blocks, and recompiling the same guest PCs
    /// consumed fresh pages each time. Reuse keeps live-code memory bounded
    /// by the peak block set instead of total compile count.
    free: std::collections::BTreeMap<usize, Vec<usize>>,
}

enum ArenaState {
    Uninit,
    Ready(Arena),
    Unavailable,
}

static ARENA: std::sync::Mutex<ArenaState> = std::sync::Mutex::new(ArenaState::Uninit);

/// Live bytes held by fallback (owned) mappings, i.e. after the arena ran out.
static OWNED_LIVE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Arena allocations and releases, for leak triage with PHOENIX_STATS.
static ARENA_ALLOCS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static ARENA_FREES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static ARENA_FREE_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// `(bump offset, free bytes, free runs, live owned bytes, allocs, frees,
/// released bytes)` for PHOENIX_STATS diagnostics.
pub(crate) fn arena_stats() -> (usize, usize, usize, u64, u64, u64, u64) {
    let owned = OWNED_LIVE.load(std::sync::atomic::Ordering::Relaxed);
    let (allocs, frees, released) = (
        ARENA_ALLOCS.load(std::sync::atomic::Ordering::Relaxed),
        ARENA_FREES.load(std::sync::atomic::Ordering::Relaxed),
        ARENA_FREE_BYTES.load(std::sync::atomic::Ordering::Relaxed),
    );
    let Ok(guard) = ARENA.lock() else {
        return (0, 0, 0, owned, allocs, frees, released);
    };
    match &*guard {
        ArenaState::Ready(arena) => {
            let free: usize = arena.free.iter().map(|(&len, v)| len * v.len()).sum();
            let runs: usize = arena.free.values().map(|v| v.len()).sum();
            (arena.next, free, runs, owned, allocs, frees, released)
        }
        _ => (0, 0, 0, owned, allocs, frees, released),
    }
}

fn init_arena() -> ArenaState {
    let attempt = (|| {
        let fd = memfd_create("phoenix-jit2", MemfdFlags::CLOEXEC).ok()?;
        ftruncate(&fd, ARENA_LEN as u64).ok()?;
        // SAFETY: fixed addresses are reserved for this arena, and the fd
        // outlives neither mapping (MAP_SHARED keeps the file alive).
        let rw = unsafe {
            mmap(
                ARENA_RW as *mut c_void,
                ARENA_LEN,
                ProtFlags::READ | ProtFlags::WRITE,
                MapFlags::SHARED | MapFlags::FIXED_NOREPLACE,
                &fd,
                0,
            )
        }
        .ok()? as usize;
        let rx = unsafe {
            mmap(
                ARENA_RX as *mut c_void,
                ARENA_LEN,
                ProtFlags::READ | ProtFlags::EXEC,
                MapFlags::SHARED | MapFlags::FIXED_NOREPLACE,
                &fd,
                0,
            )
        }
        .ok()? as usize;
        Some(Arena {
            next: 0,
            end: ARENA_LEN,
            rw,
            rx,
            free: std::collections::BTreeMap::new(),
        })
    })();
    match attempt {
        Some(arena) => {
            if std::env::var_os("PHOENIX_ARENA_DEBUG").is_some() {
                eprintln!("[arena] rw={:#x} rx={:#x}", arena.rw, arena.rx);
            }
            ArenaState::Ready(arena)
        }
        None => {
            if std::env::var_os("PHOENIX_ARENA_DEBUG").is_some() {
                eprintln!("[arena] dual mapping unavailable: {:?}", std::io::Error::last_os_error());
            }
            ArenaState::Unavailable
        }
    }
}

/// One aligned subrange of the code arena.
///
/// `ptr` is always the executable address. With `owned == false`, `rw` is the
/// writable alias of the same pages and no `mprotect` is ever needed. With
/// `owned == true` (arena unavailable or exhausted) the buffer is a private
/// anonymous mapping, `rw == ptr`, and sealing/patched flips its protection.
pub struct CodeBuffer {
    ptr: *mut u8,
    rw: *mut u8,
    len: usize,
    /// Arena run length (16-byte aligned) or, for `owned` buffers, the page
    /// rounded mapping length. The whole arena is RW through one alias and RX
    /// through the other, so small blocks share pages instead of each burning
    /// a 4 KiB page: the launcher compiles hundreds of thousands of blocks
    /// and page granularity reached multiple gigabytes of resident memory.
    map_len: usize,
    owned: bool,
}

// SAFETY: the mapping is owned exclusively by this struct; generated code only
// reads its own bytes and writes through the CpuState pointer passed at entry.
unsafe impl Send for CodeBuffer {}
unsafe impl Sync for CodeBuffer {}

impl CodeBuffer {
    /// Allocate, copy `code`, and make it executable.
    pub(crate) fn new(code: &[u8]) -> Result<Self, crate::JitError> {
        if code.is_empty() {
            return Err(crate::JitError::EmptyCode);
        }
        // Blocks are usually a few hundred bytes. The arena is RW/RX through
        // two aliases of the same pages, so sub-allocating 16-byte runs is
        // safe and avoids one page of resident code per translated block.
        const ALIGN: usize = 16;
        let map_len = code
            .len()
            .checked_add(ALIGN - 1)
            .map(|n| n & !(ALIGN - 1))
            .ok_or(crate::JitError::Mmap(None))?;
        let mut guard = ARENA.lock().map_err(|_| crate::JitError::Mmap(None))?;
        if matches!(*guard, ArenaState::Uninit) {
            *guard = init_arena();
        }
        if let ArenaState::Ready(arena) = &mut *guard {
            // Reuse a released run of at least this size; split the remainder
            // at 16-byte granularity.
            let reuse = arena
                .free
                .range_mut(map_len..)
                .next()
                .map(|(&len, offs)| (len, offs.pop().expect("empty free bucket")));
            if let Some((len, off)) = reuse {
                if arena.free.get(&len).is_some_and(|v| v.is_empty()) {
                    arena.free.remove(&len);
                }
                ARENA_ALLOCS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let extra = len - map_len;
                if extra != 0 {
                    arena.free.entry(extra).or_default().push(off + map_len);
                }
                let ptr = (arena.rx + off) as *mut u8;
                let rw = (arena.rw + off) as *mut u8;
                // SAFETY: the run is owned by this allocation now.
                unsafe { ptr::copy_nonoverlapping(code.as_ptr(), rw, code.len()) };
                return Ok(Self {
                    ptr,
                    rw,
                    len: code.len(),
                    map_len,
                    owned: false,
                });
            }
            let start = (arena.next + ALIGN - 1) & !(ALIGN - 1);
            let after = start.checked_add(map_len).ok_or(crate::JitError::Mmap(None))?;
            if after <= arena.end {
                let off = start;
                arena.next = after;
                ARENA_ALLOCS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let ptr = (arena.rx + off) as *mut u8;
                let rw = (arena.rw + off) as *mut u8;
                // SAFETY: the range is reserved and exclusively handed out.
                unsafe { ptr::copy_nonoverlapping(code.as_ptr(), rw, code.len()) };
                return Ok(Self {
                    ptr,
                    rw,
                    len: code.len(),
                    map_len,
                    owned: false,
                });
            }
            if std::env::var_os("PHOENIX_ARENA_DEBUG").is_some() {
                use std::sync::atomic::AtomicBool;
                static ONCE: AtomicBool = AtomicBool::new(false);
                if !ONCE.swap(true, std::sync::atomic::Ordering::Relaxed) {
                    eprintln!(
                        "[arena] exhausted next={:#x} end={:#x} requested={map_len}",
                        arena.next, arena.end
                    );
                }
            }
        }
        // Arena unavailable or exhausted: a private mapping owned by this
        // block rather than failing the whole guest run.
        drop(guard);
        let raw = unsafe {
            mmap_anonymous(
                ptr::null_mut(),
                map_len,
                ProtFlags::READ | ProtFlags::WRITE,
                MapFlags::PRIVATE,
            )
        }
        .map_err(|e| crate::JitError::Mmap(Some(e.raw_os_error())))?;
        let ptr = raw as *mut u8;
        OWNED_LIVE.fetch_add(map_len as u64, std::sync::atomic::Ordering::Relaxed);
        if std::env::var_os("PHOENIX_ARENA_DEBUG").is_some() {
            eprintln!("[owned] {ptr:p} len={map_len}");
        }
        // SAFETY: fresh private mapping of map_len bytes.
        unsafe { ptr::copy_nonoverlapping(code.as_ptr(), ptr, code.len()) };
        unsafe {
            mprotect(raw, map_len, MprotectFlags::READ | MprotectFlags::EXEC)
                .map_err(|e| crate::JitError::Mprotect(Some(e.raw_os_error())))?;
        }
        Ok(Self {
            ptr,
            rw: ptr,
            len: code.len(),
            map_len,
            owned: true,
        })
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

        if !self.owned {
            // Writable alias: the patch is a plain store, no protection flip.
            // SAFETY: field_off..field_off+4 lies inside the mapping.
            unsafe {
                ptr::copy_nonoverlapping(disp.to_le_bytes().as_ptr(), self.rw.add(field_off), 4)
            };
            return Ok(());
        }

        let raw = self.ptr as *mut c_void;
        if let Err(e) =
            unsafe { mprotect(raw, self.map_len, MprotectFlags::READ | MprotectFlags::WRITE) }
        {
            // Still RX: nothing to roll back.
            return Err(crate::JitError::Mprotect(Some(e.raw_os_error())));
        }
        let mut guard = RxRestore {
            raw,
            len: self.map_len,
            armed: true,
        };
        // SAFETY: the mapping is RW again for its whole length.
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
            OWNED_LIVE.fetch_sub(self.map_len as u64, std::sync::atomic::Ordering::Relaxed);
            if std::env::var_os("PHOENIX_ARENA_DEBUG").is_some() {
                eprintln!("[owned-drop] {:p} len={}", self.ptr, self.map_len);
            }
            unsafe {
                let _ = rustix::mm::munmap(self.ptr as *mut c_void, self.map_len);
            }
            return;
        }
        // Arena-backed: return the page run instead of leaking it. The arena
        // is bump-allocated across the whole process lifetime; without reuse
        // a workload that keeps invalidating and recompiling blocks exhausts
        // the 8 GiB reservation long before the guest finishes starting.
        let mut guard = match ARENA.lock() {
            Ok(guard) => guard,
            Err(_) => return,
        };
        if let ArenaState::Ready(arena) = &mut *guard {
            let off = self.ptr as usize - arena.rx;
            if off < arena.end {
                ARENA_FREES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                ARENA_FREE_BYTES.fetch_add(self.map_len as u64, std::sync::atomic::Ordering::Relaxed);
                arena.free.entry(self.map_len).or_default().push(off);
            }
        }
    }
}

/// Patch a rel32 field in a *not yet mapped* byte vector, using base 0.
/// Local stubs are position-independent, so this can be done at compile time
/// and the resulting bytes stored in the AOT cache.
pub(crate) fn patch_rel32_local(
    code: &mut [u8],
    field_off: usize,
    target_off: usize,
) -> Result<(), crate::JitError> {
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
    fn code_buffers_are_aligned_and_disjoint() {
        let a = CodeBuffer::new(&[0x90; 16]).unwrap();
        let b = CodeBuffer::new(&[0x90; 4096]).unwrap();
        assert_eq!(a.addr() % 16, 0);
        assert_eq!(b.addr() % 16, 0);
        assert!(a.addr() != b.addr());
        let a_end = a.addr() + a.map_len;
        let b_end = b.addr() + b.map_len;
        assert!(a_end <= b.addr() || b_end <= a.addr());
    }

    #[test]
    fn patched_bytes_are_visible_through_the_executable_alias() {
        // mov eax, 0; nop; nop
        let buffer = CodeBuffer::new(&[0xb8, 0, 0, 0, 0, 0x90, 0x90]).unwrap();
        let target = buffer.addr() + 0x100;
        buffer.patch_rel32(1, target).unwrap();
        let bytes = unsafe { std::slice::from_raw_parts(buffer.ptr, 8) };
        let disp = i32::from_le_bytes(bytes[1..5].try_into().unwrap());
        assert_eq!((buffer.addr() as i64 + 5 + i64::from(disp)) as usize, target);
    }
}
