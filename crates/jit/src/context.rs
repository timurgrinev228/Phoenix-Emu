//! Host-side runtime context shared with generated code.
//!
//! Generated code receives two SysV-ABI arguments:
//!   `rdi = *mut CpuState` (guest architectural state),
//!   `rsi = *mut JitContext` (this structure).
//!
//! It keeps both in callee-saved registers (`r15` = state, `r14` = context),
//! so no absolute host addresses ever need to be embedded in emitted bytes.
//! That is what makes the emitted bytes relocatable and AOT-cacheable.

use ir::CpuState;
use std::cell::Cell;
use std::collections::HashMap;
use std::ops::Deref;

/// Numeric exit reasons returned in `rax` by generated code.
pub(crate) mod exit {
    pub const BLOCK_END: u64 = 0;
    pub const SVC: u64 = 1;
    pub const BRK: u64 = 2;
    pub const HLT: u64 = 3;
    pub const UNSUPPORTED: u64 = 4;
    pub const MISS: u64 = 5;
    pub const STOP: u64 = 6;
}

/// Result of entering a compiled block. `receiver` holds the second return
/// register (`rdx`), e.g. the guest target PC for `BlockEnd` or the syscall
/// return value for `Svc`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExitInfo {
    pub reason: u64,
    pub payload: u64,
}

/// Handle for one compiled block in the dispatch registry.
#[derive(Clone, Copy, Debug)]
pub struct BlockHandle {
    pub entry: usize,
    pub pc_start: u64,
}

/// Guest-PC -> host-code registry. Owned by `Jit`, pointed to from
/// `JitContext` so generated code can call the dispatch helper without
/// carrying an absolute address of the registry.
#[derive(Default)]
pub struct BlockRegistry {
    pub by_pc: PcMap,
}

/// `HashMap` wrapper whose `insert` invalidates the context's inline indirect
/// branch cache. Every recompilation of a PC replaces the registry entry;
/// without this hook the 1-of-2 inline cache would keep jumping to the old,
/// possibly already unmapped, native block.
///
/// Read-only `HashMap` APIs stay available through `Deref`; mutation is only
/// possible through `insert` so the cache cannot be bypassed.
#[derive(Default)]
pub struct PcMap {
    map: HashMap<u64, BlockHandle>,
    ctx: Cell<*mut JitContext>,
}

impl PcMap {
    /// Called by the Rust dispatch helper once a live context is known.
    pub(crate) fn set_ctx(&self, ctx: *mut JitContext) {
        self.ctx.set(ctx);
    }

    /// Insert/replace a block and drop all inline-cache entries.
    pub fn insert(&mut self, pc: u64, handle: BlockHandle) -> Option<BlockHandle> {
        let ctx = self.ctx.get();
        if !ctx.is_null() {
            // SAFETY: `ctx` was installed by `dispatch` and points to the live
            // `JitContext` that owns this registry; `Jit::compile` holds
            // `&mut Jit`, so no generated code can be running here.
            unsafe { (*ctx).clear_icache() };
        }
        self.map.insert(pc, handle)
    }

    pub fn get(&self, pc: &u64) -> Option<&BlockHandle> {
        self.map.get(pc)
    }
}

impl Deref for PcMap {
    type Target = HashMap<u64, BlockHandle>;

    fn deref(&self) -> &Self::Target {
        &self.map
    }
}

/// Detail stored for a compiled block. Kept in the registry via `BlockHandle`
/// only as the entry address; full metadata lives in `crate::CompiledBlock`.
pub(crate) type RawEntry = extern "C" fn(*mut CpuState, *mut JitContext) -> ExitInfo;

/// Sentinel stored in unused inline-cache slots. Guest targets are untagged
/// with `shl 8; shr 8`, so bits 56..63 are always zero and this value can
/// never collide with a real target (unlike 0, which is a valid guest PC).
const ICACHE_EMPTY: u64 = u64::MAX;

/// Runtime scratch state not present in the shared `CpuState` (which must not
/// be edited by this crate). Contains the software return-address stack, the
/// indirect-branch cache, helper function pointers and the NEON register file.
#[repr(C)]
pub struct JitContext {
    /// Software return-address stack (64 entries, ARM `BL` pushes here).
    pub sras: [u64; 64],
    /// Index of the next free sRAS slot.
    pub sras_sp: u64,
    /// Host syscall dispatcher installed by the embedder.
    pub syscall_fn: extern "C" fn(*mut CpuState, u64) -> i64,
    /// Interpreter fallback for `IrOp::Raw`.
    pub raw_fn: extern "C" fn(u32, *mut CpuState),
    /// Interpreter fallback for unsupported NEON variants.
    pub neon_fn: extern "C" fn(u32, *mut CpuState, *mut JitContext),
    /// Indirect-branch lookup helper.
    pub dispatch_fn: extern "C" fn(*mut JitContext, u64) -> usize,
    /// One-entry inline target cache for indirect branches (2 slots).
    pub icache_pc: [u64; 2],
    pub icache_addr: [u64; 2],
    /// Round-robin replacement pointer.
    pub icache_next: u64,
    /// Detected host CPU features (see `crate::CpuFeatures`).
    pub features: u32,
    pub _pad0: u32,
    /// NEON register file: 32 x 16 bytes (V0..V31), local extension.
    pub vregs: [u8; 512],
    /// Pointer to the block registry owned by `Jit`.
    pub registry: *mut BlockRegistry,
}

// --- Offsets baked into emitted instructions. `repr(C)` keeps them stable. ---
pub(crate) const CTX_SRAS: usize = core::mem::offset_of!(JitContext, sras);
pub(crate) const CTX_SRAS_SP: usize = core::mem::offset_of!(JitContext, sras_sp);
pub(crate) const CTX_SYSCALL_FN: usize = core::mem::offset_of!(JitContext, syscall_fn);
pub(crate) const CTX_RAW_FN: usize = core::mem::offset_of!(JitContext, raw_fn);
pub(crate) const CTX_NEON_FN: usize = core::mem::offset_of!(JitContext, neon_fn);
pub(crate) const CTX_DISPATCH_FN: usize = core::mem::offset_of!(JitContext, dispatch_fn);
pub(crate) const CTX_ICACHE_PC: usize = core::mem::offset_of!(JitContext, icache_pc);
pub(crate) const CTX_ICACHE_ADDR: usize = core::mem::offset_of!(JitContext, icache_addr);
pub(crate) const CTX_VREGS: usize = core::mem::offset_of!(JitContext, vregs);

extern "C" fn default_syscall(_: *mut CpuState, _: u64) -> i64 {
    // -ENOSYS, matching Linux AArch64 errno conventions.
    -38
}

extern "C" fn default_raw(_: u32, _: *mut CpuState) {
    // No interpreter was installed: unsupported instructions become a no-op.
    // The embedder should install a real helper via `Jit::set_raw_handler`.
}

extern "C" fn default_neon(_: u32, _: *mut CpuState, _: *mut JitContext) {
    // Same policy as `default_raw`; install a helper to get real semantics.
}

extern "C" fn dispatch(ctx: *mut JitContext, target: u64) -> usize {
    unsafe {
        if ctx.is_null() {
            return 0;
        }
        let registry_ptr = (*ctx).registry;
        if registry_ptr.is_null() {
            return 0;
        }
        let reg = &*registry_ptr;
        // The registry lives in its own allocation, so this does not alias the
        // `&mut JitContext` taken below.
        reg.by_pc.set_ctx(ctx);
        let c = &mut *ctx;
        // Re-check entries already installed by earlier misses: a block may
        // have been recompiled or removed since then.
        c.reconcile_icache();
        // First try the exact 64-bit address, then the standard AArch64
        // top-byte-ignore form. Both forms must stay full 64-bit — any cast to
        // u32 here would turn 0x0000_7fff_f7ed_cd58 into 0xf7ed_cd58.
        let mut found = reg.by_pc.get(&target);
        if found.is_none() {
            let untagged = target & 0x00ff_ffff_ffff_ffff;
            if untagged != target {
                found = reg.by_pc.get(&untagged);
            }
        }
        let Some(h) = found else {
            return 0;
        };
        let entry = h.entry;
        let idx = (c.icache_next & 1) as usize;
        c.icache_pc[idx] = target;
        c.icache_addr[idx] = entry as u64;
        c.icache_next = c.icache_next.wrapping_add(1);
        entry
    }
}

impl JitContext {
    pub(crate) fn new(registry: *mut BlockRegistry) -> Self {
        Self {
            sras: [0; 64],
            sras_sp: 0,
            syscall_fn: default_syscall,
            raw_fn: default_raw,
            neon_fn: default_neon,
            dispatch_fn: dispatch,
            icache_pc: [ICACHE_EMPTY; 2],
            icache_addr: [0; 2],
            icache_next: 0,
            features: crate::CpuFeatures::detect().bits(),
            _pad0: 0,
            vregs: [0; 512],
            registry,
        }
    }

    /// Make both inline-cache slots unable to match any guest target.
    fn clear_icache(&mut self) {
        self.icache_pc = [ICACHE_EMPTY; 2];
        self.icache_addr = [0; 2];
        self.icache_next = 0;
    }

    /// Drop or refresh inline-cache entries whose block changed or vanished.
    fn reconcile_icache(&mut self) {
        let registry_ptr = self.registry;
        if registry_ptr.is_null() {
            self.clear_icache();
            return;
        }
        let reg = unsafe { &*registry_ptr };
        for i in 0..2 {
            let pc = self.icache_pc[i];
            if pc == ICACHE_EMPTY {
                continue;
            }
            match reg.by_pc.get(&pc) {
                Some(h) => self.icache_addr[i] = h.entry as u64,
                None => {
                    self.icache_pc[i] = ICACHE_EMPTY;
                    self.icache_addr[i] = 0;
                }
            }
        }
    }

    /// Push a guest return address onto the software RAS.
    pub(crate) fn push_ras(&mut self, pc: u64) {
        if self.sras_sp < self.sras.len() as u64 {
            self.sras[self.sras_sp as usize] = pc;
            self.sras_sp += 1;
        } else {
            // Overflow: drop the oldest entry (circular buffer semantics).
            // `sras_sp` stays at the fixed capacity so the emitted `Ret`
            // path sees a full, valid stack.
            for i in 1..self.sras.len() {
                self.sras[i - 1] = self.sras[i];
            }
            self.sras[self.sras.len() - 1] = pc;
        }
    }

    /// Pop a guest return address from the software RAS, if any.
    pub(crate) fn pop_ras(&mut self) -> Option<u64> {
        if self.sras_sp == 0 {
            return None;
        }
        self.sras_sp -= 1;
        Some(self.sras[self.sras_sp as usize])
    }

    pub(crate) fn peek_ras(&self) -> Option<u64> {
        if self.sras_sp == 0 {
            return None;
        }
        Some(self.sras[self.sras_sp as usize - 1])
    }

    pub(crate) fn clear_ras(&mut self) {
        self.sras_sp = 0;
    }
}
