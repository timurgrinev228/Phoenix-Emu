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
#[derive(Default, Clone)]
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
#[derive(Default, Clone)]
pub struct PcMap {
    map: HashMap<u64, BlockHandle>,
    ctx: Cell<*mut JitContext>,
}

impl PcMap {
    /// Called by the Rust dispatch helper once a live context is known.
    pub fn set_ctx(&self, ctx: *mut JitContext) {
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

    /// Forget every block, e.g. after guest code was rewritten by mprotect.
    pub fn clear(&mut self) {
        self.map.clear();
        self.ctx.set(core::ptr::null_mut());
    }

    pub fn get(&self, pc: &u64) -> Option<&BlockHandle> {
        self.map.get(pc)
    }

    /// Forget the blocks whose start the predicate rejects and drop the
    /// inline caches that may point at them.
    pub fn retain(&mut self, mut keep: impl FnMut(&u64, &BlockHandle) -> bool) {
        let before = self.map.len();
        self.map.retain(|pc, handle| keep(pc, handle));
        if self.map.len() != before {
            let ctx = self.ctx.get();
            if !ctx.is_null() {
                // SAFETY: as `insert`; the caller holds `&mut Jit`.
                unsafe { (*ctx).clear_icache() };
            }
        }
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

/// Host helper addresses used by generated code.
///
/// Generated blocks must never embed an absolute host address: with a fixed
/// PIE load bias (`setarch -R`) a cached block compiled by an older binary can
/// survive a rebuild and then call whatever now occupies that address. The
/// emitter loads these pointers from `JitContext` at run time instead, so a
/// block blob is position independent and safe to cache across processes.
#[repr(C)]
pub struct HostHelpers {
    pub phoenix_ccmp_reg: u64,
    pub phoenix_movi16: u64,
    pub phoenix_vfrint: u64,
    pub phoenix_vfdiv: u64,
    pub phoenix_fcvtzu: u64,
    pub phoenix_fcvtzs: u64,
    pub phoenix_fcvt_int: u64,
    pub phoenix_frint: u64,
    pub phoenix_ucvtf: u64,
    pub phoenix_vushl: u64,
    pub phoenix_fmul_elem: u64,
    pub phoenix_ld1r: u64,
    pub phoenix_xtn: u64,
    pub phoenix_vshl: u64,
    pub phoenix_vshr: u64,
    pub phoenix_umlal: u64,
    pub phoenix_umaxv: u64,
    pub phoenix_trunc_f64: u64,
    pub phoenix_fminmax_f64: u64,
    pub phoenix_fminmax_f32: u64,
    pub phoenix_mops_copy: u64,
    pub phoenix_mops_set: u64,
    pub phoenix_fccmp: u64,
    pub phoenix_fcvtz_fixed: u64,
    pub phoenix_scvtf_fixed: u64,
    pub phoenix_tbl: u64,
    pub phoenix_fmla_elem: u64,
    pub phoenix_recip_step: u64,
    pub phoenix_int_to_fp: u64,
    pub phoenix_fcvtz_fixed_vec: u64,
    pub phoenix_scvtf_fixed_vec: u64,
    pub phoenix_shrn: u64,
    pub phoenix_uzp: u64,
    pub phoenix_zip: u64,
    pub phoenix_recip_estimate: u64,
    pub phoenix_vec_log_imm: u64,
    pub phoenix_ic_ivau: u64,
}

impl HostHelpers {
    fn new() -> Self {
        macro_rules! addr {
            ($f:ident) => { $f as *const () as u64 };
        }
        Self {
            phoenix_ccmp_reg: addr!(phoenix_ccmp_reg),
            phoenix_movi16: addr!(phoenix_movi16),
            phoenix_vfrint: addr!(phoenix_vfrint),
            phoenix_vfdiv: addr!(phoenix_vfdiv),
            phoenix_fcvtzu: addr!(phoenix_fcvtzu),
            phoenix_fcvtzs: addr!(phoenix_fcvtzs),
            phoenix_fcvt_int: addr!(phoenix_fcvt_int),
            phoenix_frint: addr!(phoenix_frint),
            phoenix_ucvtf: addr!(phoenix_ucvtf),
            phoenix_vushl: addr!(phoenix_vushl),
            phoenix_fmul_elem: addr!(phoenix_fmul_elem),
            phoenix_ld1r: addr!(phoenix_ld1r),
            phoenix_xtn: addr!(phoenix_xtn),
            phoenix_vshl: addr!(phoenix_vshl),
            phoenix_vshr: addr!(phoenix_vshr),
            phoenix_umlal: addr!(phoenix_umlal),
            phoenix_umaxv: addr!(phoenix_umaxv),
            phoenix_trunc_f64: addr!(phoenix_trunc_f64),
            phoenix_fminmax_f64: addr!(phoenix_fminmax_f64),
            phoenix_fminmax_f32: addr!(phoenix_fminmax_f32),
            phoenix_mops_copy: addr!(phoenix_mops_copy),
            phoenix_mops_set: addr!(phoenix_mops_set),
            phoenix_fccmp: addr!(phoenix_fccmp),
            phoenix_fcvtz_fixed: addr!(phoenix_fcvtz_fixed),
            phoenix_scvtf_fixed: addr!(phoenix_scvtf_fixed),
            phoenix_tbl: addr!(phoenix_tbl),
            phoenix_fmla_elem: addr!(phoenix_fmla_elem),
            phoenix_recip_step: addr!(phoenix_recip_step),
            phoenix_int_to_fp: addr!(phoenix_int_to_fp),
            phoenix_fcvtz_fixed_vec: addr!(phoenix_fcvtz_fixed_vec),
            phoenix_scvtf_fixed_vec: addr!(phoenix_scvtf_fixed_vec),
            phoenix_shrn: addr!(phoenix_shrn),
            phoenix_uzp: addr!(phoenix_uzp),
            phoenix_zip: addr!(phoenix_zip),
            phoenix_recip_estimate: addr!(phoenix_recip_estimate),
            phoenix_vec_log_imm: addr!(phoenix_vec_log_imm),
            phoenix_ic_ivau: addr!(phoenix_ic_ivau),
        }
    }
}

/// Runtime scratch state not present in the shared `CpuState` (which must not
/// be edited by this crate). Contains the software return-address stack, the
/// indirect-branch cache, host helper addresses and the NEON register file.
#[repr(C)]
#[derive(Clone)]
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
    /// Host helper addresses, resolved at run time rather than baked into
    /// generated code (which is AOT-cached and may outlive a rebuild).
    pub helpers: *const HostHelpers,
    /// Byte population count table used by NEON CNT, kept here so emitted
    /// code never needs a static host address.
    pub cnt_lut: [u8; 16],
    /// Pointer to the block registry owned by `Jit`.
    pub registry: *mut BlockRegistry,
    /// Address of the translator's live `GuestState` while a block runs.
    /// A host fault inside generated code leaves the embedder's `CpuState`
    /// at the block entry; the signal handler syncs it back from here so the
    /// guest sees the registers at the faulting instruction.
    pub live_guest: u64,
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
pub(crate) const CTX_HELPERS: usize = core::mem::offset_of!(JitContext, helpers);
pub(crate) const CTX_CNT_LUT: usize = core::mem::offset_of!(JitContext, cnt_lut);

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
        if found.is_none() {
            // Bun/V8 use 32-bit compressed code pointers with a non-zero
            // high half (e.g. 0xac30_0000_01ad4b40). The low word is the real
            // guest PC; accept it as a final fallback.
            let compressed = target & 0xffff_ffff;
            if compressed != target {
                found = reg.by_pc.get(&compressed);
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
    pub fn new(registry: *mut BlockRegistry) -> Self {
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
            helpers: Box::into_raw(Box::new(HostHelpers::new())),
            cnt_lut: [0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4],
            registry,
            live_guest: 0,
        }
    }

    /// Make both inline-cache slots unable to match any guest target.
    pub(crate) fn clear_icache(&mut self) {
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

#[no_mangle]
pub extern "C" fn phoenix_trunc_f64(x: f64) -> f64 { x.trunc() }

#[no_mangle]
pub extern "C" fn phoenix_umaxv(v: *const u8, elem: u64) -> u64 {
    unsafe {
        let p = core::slice::from_raw_parts(v, 16);
        match elem {
            1 => p.iter().copied().max().unwrap_or(0) as u64,
            2 => p.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).max().unwrap_or(0) as u64,
            4 => p.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).max().unwrap_or(0) as u64,
            _ => 0,
        }
    }
}

#[no_mangle]
pub extern "C" fn phoenix_umlal(dst: *mut u8, a: *const u8, b: *const u8, elem: u64, flags: u64) {
    let high = flags & 1 != 0;
    let sub = flags & 2 != 0;
    unsafe {
        let off = if high { 8usize } else { 0 };
        let pa = core::slice::from_raw_parts(a.add(off), 8);
        let pb = core::slice::from_raw_parts(b.add(off), 8);
        match elem {
            2 => for i in 0..4 {
                let x = u16::from_le_bytes([pa[i*2], pa[i*2+1]]) as u32;
                let y = u16::from_le_bytes([pb[i*2], pb[i*2+1]]) as u32;
                let p = dst.add(i*4) as *mut u32;
                let v = core::ptr::read_unaligned(p);
                core::ptr::write_unaligned(p, if sub { v.wrapping_sub(x*y) } else { v.wrapping_add(x*y) });
            },
            4 => for i in 0..2 {
                let x = u32::from_le_bytes([pa[i*4],pa[i*4+1],pa[i*4+2],pa[i*4+3]]) as u64;
                let y = u32::from_le_bytes([pb[i*4],pb[i*4+1],pb[i*4+2],pb[i*4+3]]) as u64;
                let p = dst.add(i*8) as *mut u64;
                let v = core::ptr::read_unaligned(p);
                core::ptr::write_unaligned(p, if sub { v.wrapping_sub(x*y) } else { v.wrapping_add(x*y) });
            },
            _ => {}
        }
    }
}

#[no_mangle]
pub extern "C" fn phoenix_vshr(dst: *mut u8, src: *const u8, elem: u64, amount: u64) {
    unsafe {
        let b = core::slice::from_raw_parts(src, 16);
        let out = core::slice::from_raw_parts_mut(dst, 16);
        match elem {
            1 => for i in 0..16 { out[i] = b[i] >> amount.min(7) },
            2 => for i in 0..8 { let v=u16::from_le_bytes([b[i*2],b[i*2+1]]) >> amount.min(15); out[i*2..i*2+2].copy_from_slice(&v.to_le_bytes()); },
            4 => for i in 0..4 { let v=u32::from_le_bytes([b[i*4],b[i*4+1],b[i*4+2],b[i*4+3]]) >> amount.min(31); out[i*4..i*4+4].copy_from_slice(&v.to_le_bytes()); },
            8 => for i in 0..2 { let mut a=[0u8;8]; a.copy_from_slice(&b[i*8..i*8+8]); let v=u64::from_le_bytes(a) >> amount.min(63); out[i*8..i*8+8].copy_from_slice(&v.to_le_bytes()); },
            _ => {}
        }
    }
}

#[no_mangle]
pub extern "C" fn phoenix_xtn(dst: *mut u8, src: *const u8, elem: u64, high: bool) {
    unsafe {
        // XTN reads the full 128-bit source vector: the previous 8-byte
        // window panicked (bounds check) for 8B/8H, which aborted libzstd
        // decompression on high-ratio frames.
        let b = core::slice::from_raw_parts(src, 16);
        let out = core::slice::from_raw_parts_mut(dst, 16);
        let elem = elem as usize;
        let n = 16 / (elem * 2); // narrowed elements in eight output bytes
        let mut narrowed = [0u8; 8];
        for i in 0..n {
            let se = i * elem * 2;
            // Keep the low half of each source element; the old byte-wise copy
            // dropped the remaining bytes for 4H/2S narrowing.
            narrowed[i * elem..(i + 1) * elem]
                .copy_from_slice(&b[se..se + elem]);
        }
        if high {
            // XTN2: destination lower 64 bits are preserved.
            out[8..16].copy_from_slice(&narrowed);
        } else {
            // XTN writes a 64-bit vector and therefore zeroes the upper half.
            out[..8].copy_from_slice(&narrowed);
            out[8..16].fill(0);
        }
    }
}

#[no_mangle]
pub extern "C" fn phoenix_ld1r(dst: *mut u8, src: *const u8, elem: u64) {
    unsafe {
        let b=core::slice::from_raw_parts(src, elem as usize);
        let out=core::slice::from_raw_parts_mut(dst,16);
        for i in 0..(16/elem as usize) { out[i*b.len()..(i+1)*b.len()].copy_from_slice(b); }
    }
}

#[no_mangle]
pub extern "C" fn phoenix_fmul_elem(dst: *mut u8, a: *const u8, b: *const u8, elem: u64, lane: u64) {
    unsafe {
        let av=core::slice::from_raw_parts(a,16);
        let bv=core::slice::from_raw_parts(b,16);
        let out=core::slice::from_raw_parts_mut(dst,16);
        let n=16/elem as usize;
        let se=(lane as usize % n)*elem as usize;
        match elem {
            4 => { let s=f32::from_le_bytes(bv[se..se+4].try_into().unwrap()); for i in 0..n { let v=f32::from_le_bytes(av[i*4..i*4+4].try_into().unwrap())*s; out[i*4..i*4+4].copy_from_slice(&v.to_le_bytes()); } },
            8 => { let s=f64::from_le_bytes(bv[se..se+8].try_into().unwrap()); for i in 0..n { let v=f64::from_le_bytes(av[i*8..i*8+8].try_into().unwrap())*s; out[i*8..i*8+8].copy_from_slice(&v.to_le_bytes()); } },
            _ => {}
        }
    }
}

/// FMLA/FMLS by element: `dst = dst +/- vn * vm[lane]`.
#[no_mangle]
pub extern "C" fn phoenix_fmla_elem(dst: *mut u8, vn: *const u8, vm: *const u8, flags: u64) {
    let elem = (flags & 0xFF) as usize;
    let sub = (flags >> 8) & 1 != 0;
    let lane = (flags >> 16) as usize;
    unsafe {
        let av = core::slice::from_raw_parts(vn, 16);
        let bv = core::slice::from_raw_parts(vm, 16);
        let out = core::slice::from_raw_parts_mut(dst, 16);
        let n = 16 / elem;
        let se = (lane % n) * elem;
        match elem {
            4 => {
                let s = f32::from_le_bytes(bv[se..se + 4].try_into().unwrap());
                for i in 0..n {
                    let d = f32::from_le_bytes(out[i * 4..i * 4 + 4].try_into().unwrap());
                    let v = f32::from_le_bytes(av[i * 4..i * 4 + 4].try_into().unwrap());
                    let r = if sub { d - v * s } else { d + v * s };
                    out[i * 4..i * 4 + 4].copy_from_slice(&r.to_le_bytes());
                }
            }
            8 => {
                let s = f64::from_le_bytes(bv[se..se + 8].try_into().unwrap());
                for i in 0..n {
                    let d = f64::from_le_bytes(out[i * 8..i * 8 + 8].try_into().unwrap());
                    let v = f64::from_le_bytes(av[i * 8..i * 8 + 8].try_into().unwrap());
                    let r = if sub { d - v * s } else { d + v * s };
                    out[i * 8..i * 8 + 8].copy_from_slice(&r.to_le_bytes());
                }
            }
            _ => {}
        }
    }
}

#[no_mangle]
pub extern "C" fn phoenix_frint(x: f64, mode: u64) -> f64 {
    match mode {
        0 => x.floor(), 1 => x.ceil(), 2 => x.trunc(),
        3 => x.round(), 4 => x.round_ties_even(), _ => x,
    }
}

#[no_mangle]
pub extern "C" fn phoenix_vfdiv(dst: *mut u8, a: *const u8, b: *const u8, elem: u64, lanes: u64) {
    unsafe {
        let av=core::slice::from_raw_parts(a,16); let bv=core::slice::from_raw_parts(b,16);
        let out=core::slice::from_raw_parts_mut(dst,16);
        let elem = elem as usize;
        let n = (lanes as usize).min(16 / elem);
        match elem {
            8 => for i in 0..n { let x=f64::from_le_bytes(av[i*8..i*8+8].try_into().unwrap()); let y=f64::from_le_bytes(bv[i*8..i*8+8].try_into().unwrap()); out[i*8..i*8+8].copy_from_slice(&(x/y).to_le_bytes()); },
            4 => for i in 0..n { let x=f32::from_le_bytes(av[i*4..i*4+4].try_into().unwrap()); let y=f32::from_le_bytes(bv[i*4..i*4+4].try_into().unwrap()); out[i*4..i*4+4].copy_from_slice(&(x/y).to_le_bytes()); },
            _ => return,
        }
        // A 64-bit vector result zeroes the upper half of the register.
        for byte in &mut out[n*elem..] { *byte = 0; }
    }
}








#[no_mangle]
/// Vector ORR/BIC with a replicated immediate. `flags` is
/// imm8 | cmode << 8 | q << 16 | bic << 24.
pub extern "C" fn phoenix_vec_log_imm(dst: *mut u8, flags: u64) {
    let imm8 = flags & 0xFF;
    let cmode = ((flags >> 8) & 0xF) as u32;
    let q = (flags >> 16) & 1 != 0;
    let bic = (flags >> 24) & 1 != 0;
    let (elem, shift) = match cmode {
        1 | 2 => (4usize, 0u32),
        3 | 4 => (4, 8),
        5 | 6 => (4, 16),
        7 => (4, 24),
        9 | 10 => (2, 0),
        11 => (2, 8),
        13 | 14 => (8, 0),
        15 => (8, 8),
        _ => return,
    };
    unsafe {
        let out = core::slice::from_raw_parts_mut(dst, 16);
        let lanes = if q { 16 / elem } else { 8 / elem };
        let value = imm8.wrapping_shl(shift);
        for i in 0..lanes {
            let off = i * elem;
            let mut cur = 0u64;
            for b in 0..elem { cur |= (out[off + b] as u64) << (8 * b); }
            let mask = if elem == 8 { value } else { value & ((1u64 << (8 * elem)) - 1) };
            let next = if bic { cur & !mask } else { cur | mask };
            for b in 0..elem { out[off + b] = ((next >> (8 * b)) & 0xFF) as u8; }
        }
        if !q {
            out[8..16].fill(0);
        }
    }
}

#[no_mangle]
/// FRECPE/FRSQRTE. `flags` is elem_bytes | q << 8 | rsqrt << 16.
pub extern "C" fn phoenix_recip_estimate(dst: *mut u8, src: *const u8, flags: u64) {
    let elem = (flags & 0xFF) as usize;
    let q = (flags >> 8) & 1 != 0;
    let rsqrt = (flags >> 16) & 1 != 0;
    unsafe {
        let sv = core::slice::from_raw_parts(src, 16);
        let out = core::slice::from_raw_parts_mut(dst, 16);
        if elem == 8 {
            let n = if q { 2 } else { 1 };
            for i in 0..n {
                let x = f64::from_le_bytes(sv[i*8..i*8+8].try_into().unwrap());
                let r = if rsqrt { 1.0 / x.sqrt() } else { 1.0 / x };
                out[i*8..i*8+8].copy_from_slice(&r.to_le_bytes());
            }
            if n == 1 { out[8..16].fill(0); }
        } else {
            let n = if q { 4 } else { 2 };
            for i in 0..n {
                let x = f32::from_le_bytes(sv[i*4..i*4+4].try_into().unwrap());
                let r = if rsqrt { 1.0 / x.sqrt() } else { 1.0 / x };
                out[i*4..i*4+4].copy_from_slice(&r.to_le_bytes());
            }
            if n == 2 { out[8..16].fill(0); }
        }
    }
}

#[no_mangle]
/// UZP1/UZP2: take even/odd lanes from the concatenation of Vn and Vm.
/// `flags` is elem_bytes | q << 8 | part << 16.
pub extern "C" fn phoenix_uzp(dst: *mut u8, vn: *const u8, vm: *const u8, flags: u64) {
    let elem = (flags & 0xFF) as usize;
    let q = (flags >> 8) & 1 != 0;
    // `part` is 1 for UZP1 (even lanes) or 2 for UZP2 (odd lanes).
    let part = (flags >> 16) & 0x3;
    unsafe {
        let a = core::slice::from_raw_parts(vn, 16);
        let b = core::slice::from_raw_parts(vm, 16);
        let out = core::slice::from_raw_parts_mut(dst, 16);
        let operand_lanes = 16 / elem;
        let result_lanes = if q { 16 / elem } else { 8 / elem };
        for i in 0..result_lanes {
            let src_lane = 2 * i + (part.saturating_sub(1)) as usize;
            let (buf, lane) = if src_lane < operand_lanes {
                (a, src_lane)
            } else {
                (b, src_lane - operand_lanes)
            };
            let off = lane * elem;
            out[i * elem..i * elem + elem].copy_from_slice(&buf[off..off + elem]);
        }
        if !q {
            out[8..16].fill(0);
        }
    }
}

#[no_mangle]
/// ZIP1/ZIP2: interleave the lower or upper halves of two vectors.
/// `flags` is elem_bytes | q << 8 | part << 16.
pub extern "C" fn phoenix_zip(dst: *mut u8, vn: *const u8, vm: *const u8, flags: u64) {
    let elem = (flags & 0xFF) as usize;
    let q = (flags >> 8) & 1 != 0;
    let part = (flags >> 16) & 0x3;
    unsafe {
        let a = core::slice::from_raw_parts(vn, 16);
        let b = core::slice::from_raw_parts(vm, 16);
        let out = core::slice::from_raw_parts_mut(dst, 16);
        let operand_lanes = 16 / elem;
        let result_lanes = if q { 16 / elem } else { 8 / elem };
        let offset = if part == 2 { operand_lanes / 2 } else { 0 };
        for i in 0..result_lanes / 2 {
            let lane = offset + i;
            let off = lane * elem;
            out[2 * i * elem..2 * i * elem + elem].copy_from_slice(&a[off..off + elem]);
            out[(2 * i + 1) * elem..(2 * i + 2) * elem].copy_from_slice(&b[off..off + elem]);
        }
        if !q {
            out[8..16].fill(0);
        }
    }
}

#[no_mangle]
/// SHRN/RSHRN: arithmetic shift right and narrow each lane to half width.
/// `flags` is dest_bytes | q << 8 | shift << 16 | round << 24.
pub extern "C" fn phoenix_shrn(dst: *mut u8, src: *const u8, flags: u64) {
    let dest = (flags & 0xFF) as usize;
    let q = (flags >> 8) & 1 != 0;
    let shift = ((flags >> 16) & 0xFF) as u32;
    let round = (flags >> 24) & 1 != 0;
    unsafe {
        let sv = core::slice::from_raw_parts(src, 16);
        let out = core::slice::from_raw_parts_mut(dst, 16);
        let src_bytes = dest * 2;
        // A narrowing shift always reads 8 bytes of source lanes. Q selects
        // which half of the destination is written (SHRN2 writes the high
        // half and preserves the low half); it does not double the lane count.
        let n = 8 / dest;
        let half = if q { 8 } else { 0 };
        let mask: u128 = if dest == 1 { 0xFF } else if dest == 2 { 0xFFFF } else { 0xFFFF_FFFF };
        for i in 0..n {
            let raw = &sv[i * src_bytes..i * src_bytes + src_bytes];
            let v: i128 = if src_bytes == 2 {
                i16::from_le_bytes(raw.try_into().unwrap()) as i128
            } else if src_bytes == 4 {
                i32::from_le_bytes(raw.try_into().unwrap()) as i128
            } else {
                i64::from_le_bytes(raw.try_into().unwrap()) as i128
            };
            let r = if round { (v + (1i128 << (shift - 1))) >> shift } else { v >> shift };
            let r = (r as u128) & mask;
            let off = half + i * dest;
            out[off..off + dest].copy_from_slice(&r.to_le_bytes()[..dest]);
        }
        if !q {
            out[8..16].fill(0);
        }
    }
}

#[no_mangle]
/// FCVTZS/FCVTZU vector fixed-point. `flags` is
/// elem_bytes | q << 8 | unsigned << 16 | fbits << 32.
pub extern "C" fn phoenix_fcvtz_fixed_vec(dst: *mut u8, src: *const u8, flags: u64) {
    let elem = (flags & 0xFF) as usize;
    let q = (flags >> 8) & 1 != 0;
    let unsigned = (flags >> 16) & 1 != 0;
    let scalar = (flags >> 24) & 1 != 0;
    let fbits = (flags >> 32) as i32;
    unsafe {
        let sv = core::slice::from_raw_parts(src, 16);
        let out = core::slice::from_raw_parts_mut(dst, 16);
        let scale = 2f64.powi(fbits);
        if elem == 8 {
            let n = if scalar { 1 } else if q { 2 } else { 1 };
            for i in 0..n {
                let x = f64::from_le_bytes(sv[i*8..i*8+8].try_into().unwrap());
                let y = x * scale;
                let r: u64 = if unsigned { y.trunc() as u64 } else { (y.trunc() as i64) as u64 };
                out[i*8..i*8+8].copy_from_slice(&r.to_le_bytes());
            }
            if n == 1 { out[8..16].fill(0); }
        } else {
            let n = if scalar { 1 } else if q { 4 } else { 2 };
            for i in 0..n {
                let x = f32::from_le_bytes(sv[i*4..i*4+4].try_into().unwrap());
                let y = (x as f64) * scale;
                let r: u32 = if unsigned { y.trunc() as u32 } else { (y.trunc() as i64) as u32 };
                out[i*4..i*4+4].copy_from_slice(&r.to_le_bytes());
            }
            if n < 4 { out[n*4..16].fill(0); }
        }
    }
}

#[no_mangle]
/// SCVTF/UCVTF vector fixed-point. Same flag layout as the integer conversion.
pub extern "C" fn phoenix_scvtf_fixed_vec(dst: *mut u8, src: *const u8, flags: u64) {
    let elem = (flags & 0xFF) as usize;
    let q = (flags >> 8) & 1 != 0;
    let unsigned = (flags >> 16) & 1 != 0;
    let fbits = (flags >> 32) as i32;
    unsafe {
        let sv = core::slice::from_raw_parts(src, 16);
        let out = core::slice::from_raw_parts_mut(dst, 16);
        let scale = 2f64.powi(-fbits);
        if elem == 8 {
            let n = if q { 2 } else { 1 };
            for i in 0..n {
                let bits = u64::from_le_bytes(sv[i*8..i*8+8].try_into().unwrap());
                let r = if unsigned { (bits as f64) * scale } else { (bits as i64) as f64 * scale };
                out[i*8..i*8+8].copy_from_slice(&r.to_le_bytes());
            }
            if n == 1 { out[8..16].fill(0); }
        } else {
            let n = if q { 4 } else { 2 };
            for i in 0..n {
                let bits = u32::from_le_bytes(sv[i*4..i*4+4].try_into().unwrap());
                let r = if unsigned { (bits as f32) * (scale as f32) } else { (bits as i32) as f32 * (scale as f32) };
                out[i*4..i*4+4].copy_from_slice(&r.to_le_bytes());
            }
            if n == 2 { out[8..16].fill(0); }
        }
    }
}

#[no_mangle]
/// SCVTF/UCVTF: convert integer vector lanes to same-width FP lanes.
/// `flags` is elem_bytes | q << 8 | unsigned << 16.
pub extern "C" fn phoenix_int_to_fp(dst: *mut u8, src: *const u8, flags: u64) {
    let elem = flags & 0xFF;
    let q = (flags >> 8) & 1;
    let unsigned = (flags >> 16) & 1;
    unsafe {
        let sv = core::slice::from_raw_parts(src, 16);
        let out = core::slice::from_raw_parts_mut(dst, 16);
        if elem == 8 {
            let n = if q != 0 { 2 } else { 1 };
            for i in 0..n {
                let bits = u64::from_le_bytes(sv[i*8..i*8+8].try_into().unwrap());
                let r = if unsigned != 0 { bits as f64 } else { (bits as i64) as f64 };
                out[i*8..i*8+8].copy_from_slice(&r.to_le_bytes());
            }
            if n == 1 { out[8..16].fill(0); }
        } else {
            let n = if q != 0 { 4 } else { 2 };
            for i in 0..n {
                let bits = u32::from_le_bytes(sv[i*4..i*4+4].try_into().unwrap());
                let r = if unsigned != 0 { bits as f32 } else { (bits as i32) as f32 };
                out[i*4..i*4+4].copy_from_slice(&r.to_le_bytes());
            }
            if n == 2 { out[8..16].fill(0); }
        }
    }
}

#[no_mangle]
/// FRECPS/FRSQRTS: compute 2 - a*b, or (3 - a*b)/2, per lane. Writes a zero
/// upper half for Q=0 like a 64-bit vector write.
pub extern "C" fn phoenix_recip_step(
    dst: *mut u8, a: *const u8, b: *const u8, flags: u64,
) {
    let elem = flags & 0xFF;
    let q = (flags >> 8) & 1;
    let rsqrts = (flags >> 16) & 1;
    unsafe {
        let av = core::slice::from_raw_parts(a, 16);
        let bv = core::slice::from_raw_parts(b, 16);
        let out = core::slice::from_raw_parts_mut(dst, 16);
        if elem == 8 {
            let n = if q != 0 { 2 } else { 1 };
            for i in 0..n {
                let x = f64::from_le_bytes(av[i*8..i*8+8].try_into().unwrap());
                let y = f64::from_le_bytes(bv[i*8..i*8+8].try_into().unwrap());
                let prod = (-x).mul_add(y, if rsqrts != 0 { 3.0 } else { 2.0 });
                let r = if rsqrts != 0 { prod * 0.5 } else { prod };
                out[i*8..i*8+8].copy_from_slice(&r.to_le_bytes());
            }
            if n == 1 { out[8..16].fill(0); }
        } else {
            let n = if q != 0 { 4 } else { 2 };
            for i in 0..n {
                let x = f32::from_le_bytes(av[i*4..i*4+4].try_into().unwrap());
                let y = f32::from_le_bytes(bv[i*4..i*4+4].try_into().unwrap());
                let prod = (-x).mul_add(y, if rsqrts != 0 { 3.0 } else { 2.0 });
                let r = if rsqrts != 0 { prod * 0.5 } else { prod };
                out[i*4..i*4+4].copy_from_slice(&r.to_le_bytes());
            }
            if n == 2 { out[8..16].fill(0); }
        }
    }
}

#[no_mangle]
/// TBL/TBX. `table` points at `count` consecutive 16-byte vector registers,
/// `index` at the byte indices. TBX keeps destination bytes with an index past
/// the table; TBL zeroes them.
#[no_mangle]
pub extern "C" fn phoenix_tbl(
    dst: *mut u8, table: *const u8, index: *const u8, flags: u64,
) {
    let count = flags & 0xFF;
    let bytes = (flags >> 8) & 0xFF;
    let extend = (flags >> 16) & 1;
    unsafe {
        let out = core::slice::from_raw_parts_mut(dst, 16);
        let tab = core::slice::from_raw_parts(table, count as usize * 16);
        let idx = core::slice::from_raw_parts(index, bytes as usize);
        for i in 0..bytes as usize {
            let j = idx[i] as usize;
            if j < tab.len() {
                out[i] = tab[j];
            } else if extend == 0 {
                out[i] = 0;
            }
        }
        for b in out.iter_mut().skip(bytes as usize) {
            *b = 0;
        }
    }
}

/// FCCMP/FCCMPE. `cond` is 1 when the condition currently holds; when it does
/// not, the encoded `nzcv` fallback is installed verbatim.
#[no_mangle]
pub extern "C" fn phoenix_fccmp(a: u64, b: u64, flags: u64) -> u64 {
    let size = flags & 0xFF;
    let cond = (flags >> 8) & 0xFF;
    let nzcv = (flags >> 16) & 0xF;
    if cond == 0 {
        return nzcv & 0xF;
    }
    let (lt, eq, un) = if size == 8 {
        let x = f64::from_bits(a);
        let y = f64::from_bits(b);
        (x < y, x == y, x.is_nan() || y.is_nan())
    } else {
        let x = f32::from_bits(a as u32);
        let y = f32::from_bits(b as u32);
        (x < y, x == y, x.is_nan() || y.is_nan())
    };
    let mut r = 0u64;
    if lt { r |= 8; }        // N
    if eq { r |= 4; }        // Z
    if !lt { r |= 2; }       // C
    if un { r |= 1; }        // V
    r
}

pub extern "C" fn phoenix_vfrint(dst: *mut u8, src: *const u8, elem: u64) {
    unsafe {
        let b=core::slice::from_raw_parts(src,16); let out=core::slice::from_raw_parts_mut(dst,16);
        match elem {
            8 => for i in 0..2 { let v=f64::from_le_bytes(b[i*8..i*8+8].try_into().unwrap()).floor(); out[i*8..i*8+8].copy_from_slice(&v.to_le_bytes()); },
            4 => for i in 0..4 { let v=f32::from_le_bytes(b[i*4..i*4+4].try_into().unwrap()).floor(); out[i*4..i*4+4].copy_from_slice(&v.to_le_bytes()); },
            _ => {}
        }
    }
}

#[no_mangle]
pub extern "C" fn phoenix_movi16(dst: *mut u8, v: u64, q: u64) {
    unsafe {
        let out=core::slice::from_raw_parts_mut(dst,16);
        let b=(v as u16).to_le_bytes();
        let n=if q!=0 {8} else {4};
        for i in 0..n { out[i*2..i*2+2].copy_from_slice(&b); }
        for i in n..8 { out[i*2..i*2+2].copy_from_slice(&[0,0]); }
    }
}

#[no_mangle]
pub extern "C" fn phoenix_vshl(dst: *mut u8, src: *const u8, elem: u64, amount: u64) {
    unsafe {
        let b=core::slice::from_raw_parts(src,16); let out=core::slice::from_raw_parts_mut(dst,16);
        match elem {
            1 => for i in 0..16 { out[i]=b[i].wrapping_shl(amount.min(7) as u32); },
            2 => for i in 0..8 { let v=u16::from_le_bytes([b[i*2],b[i*2+1]]).wrapping_shl(amount.min(15) as u32); out[i*2..i*2+2].copy_from_slice(&v.to_le_bytes()); },
            4 => for i in 0..4 { let v=u32::from_le_bytes(b[i*4..i*4+4].try_into().unwrap()).wrapping_shl(amount.min(31) as u32); out[i*4..i*4+4].copy_from_slice(&v.to_le_bytes()); },
            8 => for i in 0..2 { let v=u64::from_le_bytes(b[i*8..i*8+8].try_into().unwrap()).wrapping_shl(amount.min(63) as u32); out[i*8..i*8+8].copy_from_slice(&v.to_le_bytes()); },
            _ => {}
        }
    }
}

#[no_mangle]
pub extern "C" fn phoenix_fminmax_f64(a: f64, b: f64, min: u64, propagate_nan: u64) -> f64 {
    if propagate_nan != 0 && (a.is_nan() || b.is_nan()) {
        return f64::NAN;
    }
    if min != 0 { a.min(b) } else { a.max(b) }
}

#[no_mangle]
pub extern "C" fn phoenix_fminmax_f32(a: f32, b: f32, min: u64, propagate_nan: u64) -> f32 {
    if propagate_nan != 0 && (a.is_nan() || b.is_nan()) {
        return f32::NAN;
    }
    if min != 0 { a.min(b) } else { a.max(b) }
}

#[no_mangle]
pub extern "C" fn phoenix_fcvtzu(x: f64, single: u64) -> u64 {
    if single != 0 { (x as f32) as u32 as u64 } else { x as u64 }
}

/// Scalar FP -> GPR conversion shared by FCVTZS/FCVTZU and their rounding
/// variants. `bits` are the raw low 64 bits of the SIMD register, so the
/// source width must be explicit; `flags` carries bit0 signed, bit1 source64,
/// bit2 destination64 and the rounding mode in bits 8..11.
#[no_mangle]
pub extern "C" fn phoenix_fcvt_int(bits: u64, flags: u64) -> u64 {
    let signed = flags & 1 != 0;
    let src64 = flags & 2 != 0;
    let dst64 = flags & 4 != 0;
    let mode = (flags >> 8) & 0xf;
    let v = if src64 { f64::from_bits(bits) } else { f32::from_bits(bits as u32) as f64 };
    let r = match mode {
        1 => v.round_ties_even(),
        2 => v.ceil(),
        3 => v.floor(),
        4 => v.round(),
        _ => v.trunc(),
    };
    if signed {
        if dst64 { r as i64 as u64 } else { r as i32 as u32 as u64 }
    } else if dst64 {
        r as u64
    } else {
        r as u32 as u64
    }
}

/// Fixed-point FCVTZS/FCVTZU: scale by `2^fbits`, round toward zero and
/// saturate into the destination GPR width.
#[no_mangle]
pub extern "C" fn phoenix_fcvtz_fixed(bits: u64, flags: u64, fbits: u64) -> u64 {
    let src64 = flags & 1 != 0;
    let dst64 = flags & 2 != 0;
    let unsigned = flags & 4 != 0;
    let v = if src64 { f64::from_bits(bits) } else { f32::from_bits(bits as u32) as f64 };
    let scaled = v * 2f64.powi(fbits as i32);
    let r = scaled.trunc();
    if unsigned {
        if dst64 { r as u64 } else { r as u32 as u64 }
    } else if dst64 {
        r as i64 as u64
    } else {
        r as i32 as u32 as u64
    }
}

/// Fixed-point SCVTF/UCVTF: divide by `2^fbits`, produce raw FP bits.
#[no_mangle]
pub extern "C" fn phoenix_scvtf_fixed(x: u64, flags: u64, fbits: u64) -> u64 {
    let src64 = flags & 1 != 0;
    let dst64 = flags & 2 != 0;
    let unsigned = flags & 4 != 0;
    let v = if unsigned {
        if src64 { x as f64 } else { x as u32 as f64 }
    } else if src64 {
        x as i64 as f64
    } else {
        x as u32 as i32 as f64
    };
    let scaled = v / 2f64.powi(fbits as i32);
    if dst64 { scaled.to_bits() } else { (scaled as f32).to_bits() as u64 }
}

#[no_mangle]
pub extern "C" fn phoenix_ucvtf(x: u64, single: u64) -> f64 {
    if single != 0 { (x as u32) as f32 as f64 } else { x as f64 }
}

#[no_mangle]
pub extern "C" fn phoenix_ccmp_reg(
    x: u64, y: u64, fallback: u32, flags: u32,
) -> u32 {
    let taken = flags & 1;
    let wide = (flags & 2) != 0;
    let add = (flags & 4) != 0;
    if taken == 0 { return fallback; }
    // NZCV from `x - y`. The 32-bit form must test bit 31, not bit 63, and
    // signed consumers (`GT`, `LT`, ...) need the overflow bit. Omitting V
    // made `ccmp w19, w1, #0, eq` followed by `cset w25, gt` report an
    // unsigned-short parse overflow for every non-zero digit.
    let (n, z, c, v) = if wide {
        let res = if add { x.wrapping_add(y) } else { x.wrapping_sub(y) };
        let carry = if add { res < x } else { x >= y };
        let overflow = if add {
            ((x ^ res) & (y ^ res)) >> 63
        } else {
            ((x ^ y) & (x ^ res)) >> 63
        };
        (
            ((res >> 63) & 1) as u32,
            (res == 0) as u32,
            carry as u32,
            (overflow as u32) & 1,
        )
    } else {
        let a = x as u32;
        let b = y as u32;
        let res = if add { a.wrapping_add(b) } else { a.wrapping_sub(b) };
        let carry = if add { res < a } else { a >= b };
        let overflow = if add {
            ((a ^ res) & (b ^ res)) >> 31
        } else {
            ((a ^ b) & (a ^ res)) >> 31
        };
        (
            (res >> 31) & 1,
            (res == 0) as u32,
            carry as u32,
            overflow & 1,
        )
    };
    (n << 3) | (z << 2) | (c << 1) | v
}

#[no_mangle]
pub extern "C" fn phoenix_fcvtzs(x: f64, single: u64, mode: u64) -> i64 {
    let v = if single != 0 { (x as f32) as f64 } else { x };
    match mode {
        1 => v.round() as i64,
        2 => v.ceil() as i64,
        3 => v.floor() as i64,
        _ => v.trunc() as i64,
    }
}

#[no_mangle]
pub extern "C" fn phoenix_vushl(dst: *mut u8, src: *const u8, shift: *const u8, flags: u64) {
    fn one(v: u64, sh: i8, bits: u32, signed: bool) -> u64 {
        if sh >= 0 {
            let n = sh as u32;
            if n >= bits { 0 } else { v << n }
        } else {
            let n = (-sh) as u32;
            if n >= bits {
                if signed && (v as i64) < 0 { u64::MAX >> (64 - bits) } else { 0 }
            } else if signed {
                ((v as i64) >> n) as u64
            } else {
                v >> n
            }
        }
    }
    let elem = (flags & 0xFF) as usize;
    let signed = (flags >> 8) & 1 != 0;
    unsafe {
        let a = core::slice::from_raw_parts(src, 16);
        let b = core::slice::from_raw_parts(shift, 16);
        let out = core::slice::from_raw_parts_mut(dst, 16);
        match elem {
            8 => for i in 0..2 {
                let v = u64::from_le_bytes(a[i*8..i*8+8].try_into().unwrap());
                let sh = b[i*8] as i8;
                let r = one(v, sh, 64, signed);
                out[i*8..i*8+8].copy_from_slice(&r.to_le_bytes());
            },
            4 => for i in 0..4 {
                let raw = u32::from_le_bytes(a[i*4..i*4+4].try_into().unwrap());
                let v = if signed { raw as i32 as i64 as u64 } else { raw as u64 };
                let sh = b[i*4] as i8;
                let r = one(v, sh, 32, signed) as u32;
                out[i*4..i*4+4].copy_from_slice(&r.to_le_bytes());
            },
            2 => for i in 0..8 {
                let raw = u16::from_le_bytes(a[i*2..i*2+2].try_into().unwrap());
                let v = if signed { raw as i16 as i64 as u64 } else { raw as u64 };
                let sh = b[i*2] as i8;
                let r = one(v, sh, 16, signed) as u16;
                out[i*2..i*2+2].copy_from_slice(&r.to_le_bytes());
            },
            _ => for i in 0..16 {
                let raw = a[i];
                let v = if signed { raw as i8 as i64 as u64 } else { raw as u64 };
                let sh = b[i] as i8;
                let r = one(v, sh, 8, signed) as u8;
                out[i] = r;
            },
        }
    }
}

#[no_mangle]
pub extern "C" fn phoenix_mops_copy(dst: u64, src: u64, count: u64) -> u64 {
    unsafe {
        core::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, count as usize);
    }
    dst.wrapping_add(count)
}


#[no_mangle]
/// IC IVAU helper: publish the guest code range to the block registry.
pub extern "C" fn phoenix_ic_ivau(address: u64) {
    crate::note_code_flush(address.saturating_sub(256), address.saturating_add(64));
}

pub extern "C" fn phoenix_mops_set(dst: u64, value: u64, count: u64) -> u64 {
    unsafe {
        core::ptr::write_bytes(dst as *mut u8, value as u8, count as usize);
    }
    dst.wrapping_add(count)
}
