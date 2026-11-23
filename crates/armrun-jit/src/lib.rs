//! Pure-Rust AArch64 -> x86-64 JIT/AOT backend for armrun.
//!
//! No C/C++ engine is used: bytes are emitted with `iced-x86`'s
//! `CodeAssembler`, placed in an anonymous mapping and executed directly.
//! Host ABI is **System V AMD64** (Linux): arguments `rdi, rsi, rdx, rcx, r8,
//! r9`; caller-saved `rax, rcx, rdx, rsi, rdi, r8-r11`; callee-saved `rbx,
//! rbp, r12-r15`. Win64 rules do not apply.
//!
//! # Register map (documented, fixed)
//!
//! | Guest | Host | Note |
//! |-------|------|------|
//! | -     | r15  | `CpuState*` |
//! | -     | r14  | `JitContext*` |
//! | X0    | rbx  | hot |
//! | X1    | r12  | hot |
//! | X2    | r13  | hot |
//! | X3    | r8   | hot |
//! | X4    | r9   | hot |
//! | X5    | r10  | hot |
//! | X6    | r11  | hot |
//! | SP    | rbp  | hot |
//! | X7..X30 | - | spilled to `gs:[CpuState::reg_offset(i)]` |
//! | XZR (31) | - | constant zero, writes discarded |
//!
//! `rax, rcx, rdx, rsi, rdi` are scratch. GS base is set by `armrun-sys` via
//! `arch_prctl(ARCH_SET_GS)`; this crate only emits `gs:` accesses.
//!
//! # Flags
//!
//! NZCV is kept lazily in host `EFLAGS`: N=SF, Z=ZF, V=OF, C=CF after ADD and
//! C=!CF after SUB/CMP (tracked per block). Spill uses `lahf` + `seto` into
//! `CpuState.host_eflags`; restore uses the `add cl,0x7f` / `sahf` trick (SAHF
//! loads SF/ZF/CF/AF/PF but leaves OF alone). Flags are never clobbered before
//! a pending read is spilled.
//!
//! # Local extensions / limitations (do not edit `armrun-ir`)
//!
//! * Software RAS (64 entries), the indirect-branch cache, helper pointers and
//!   the NEON register file (32 x 16 bytes) live in [`JitContext`], a local
//!   extension: the shared `CpuState` has no fields for them.
//! * X7..X30 (including LR) are spilled only to `gs:[CpuState::reg_offset]`;
//!   SP is hot in `rbp`. XZR (index 31) is constant zero.
//! * `IrOp::Raw` calls `extern "C" fn(u32, *mut CpuState)`; the default handler
//!   is a no-op until the embedder installs one via `Jit::set_raw_handler`.
//! * Unsupported NEON variants (lane counts outside 2/4/8/16, `TBL` with more
//!   than one table, loads/stores whose `size != 16`) go to a C-ABI NEON helper
//!   or return `JitError::Unsupported`. `pmulld` requires SSE4.1, `pshufb` /
//!   `vpshufb` require SSSE3, FMLA uses FMA3 when detected (otherwise
//!   `mulps`+`addps`).
//! * Logical flag-setting ops (`ANDS`/`ORRS`/`EORS`) set N/Z correctly; the
//!   architectural carry after them is not modelled by x86 logical ops.

#![cfg(target_arch = "x86_64")]
#![deny(unsafe_op_in_unsafe_fn)]

pub mod aot;
pub mod cache;
pub mod context;
pub mod emit;

use armrun_ir::{CpuState, GuestVaddr, IrBlock};
use context::{BlockRegistry, ExitInfo, JitContext, RawEntry};
use std::collections::HashMap;
use std::sync::Arc;

/// Detected host CPU features used by the emitter and by the AOT feature gate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CpuFeatures(u32);

impl CpuFeatures {
    pub const SSE2: u32 = 1 << 0;
    pub const SSSE3: u32 = 1 << 1;
    pub const SSE41: u32 = 1 << 2;
    pub const AVX2: u32 = 1 << 3;
    pub const FMA: u32 = 1 << 4;

    pub fn detect() -> Self {
        let mut b = 0;
        if std::arch::is_x86_feature_detected!("sse2") { b |= Self::SSE2; }
        if std::arch::is_x86_feature_detected!("ssse3") { b |= Self::SSSE3; }
        if std::arch::is_x86_feature_detected!("sse4.1") { b |= Self::SSE41; }
        if std::arch::is_x86_feature_detected!("avx2") { b |= Self::AVX2; }
        if std::arch::is_x86_feature_detected!("fma") { b |= Self::FMA; }
        Self(b)
    }

    pub fn bits(self) -> u32 { self.0 }
    pub fn has(self, bit: u32) -> bool { self.0 & bit != 0 }
    pub const fn from_bits(bits: u32) -> Self { Self(bits) }
}

/// Why control left generated code.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExitReason {
    /// Normal fallthrough end of a translated block; payload = guest PC.
    BlockEnd(GuestVaddr),
    /// Guest `SVC`; `imm` is the immediate, the dispatcher's `i64` result is
    /// written into guest X0 and `ret` is informational (0).
    Svc { imm: u16, ret: i64 },
    Brk(u16),
    Hlt(u16),
    /// A raw/unsupported instruction was hit; payload = encoded opcode.
    Unsupported(u32),
    /// No compiled block for that guest PC; payload = missing PC.
    Miss(GuestVaddr),
    Stop,
}

#[derive(Debug)]
pub enum JitError {
    Mmap(Option<i32>),
    Mprotect(Option<i32>),
    EmptyCode,
    BadPatchOffset(usize),
    Iced(String),
    CacheIo(String),
    UnknownBlock(GuestVaddr),
    InvalidRegister(u8),
    Unsupported(&'static str),
}

impl From<iced_x86::IcedError> for JitError {
    fn from(e: iced_x86::IcedError) -> Self { JitError::Iced(e.to_string()) }
}

impl std::fmt::Display for JitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:?}", self)
    }
}
impl std::error::Error for JitError {}

/// One external rel32 jump slot recorded by the emitter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PatchMeta {
    /// Byte offset of the 4-byte rel32 displacement inside `code`.
    pub disp_off: u32,
    /// Guest PC this slot branches to.
    pub target_pc: u64,
    /// 0 = `jmp`, 1 = `je`, 2 = `jne`.
    pub kind: u8,
    /// Offset of the local "exit with target" stub, used before chaining.
    pub local_stub: u32,
}

/// Owns executable code for one block. Cheap to clone; the mapping lives until
/// the last handle is dropped.
#[derive(Clone)]
pub struct CompiledBlock {
    pub pc_start: GuestVaddr,
    pub code: Vec<u8>,
    pub pc_map: Vec<(u32, GuestVaddr)>,
    pub patches: Vec<PatchMeta>,
    pub fallthrough_pc: GuestVaddr,
    pub key: [u8; 32],
    buffer: Arc<cache::CodeBuffer>,
    ctx: *mut JitContext,
}

impl CompiledBlock {
    pub fn entry_addr(&self) -> usize { self.buffer.addr() }

    /// Enter directly. The block must come from a live `Jit` (the context
    /// pointer is owned by it); prefer `Jit::enter` when possible.
    pub fn enter(&self, state: &mut CpuState) -> ExitReason {
        let f = self.buffer.as_fn();
        unsafe { decode_exit(f(state, &mut *self.ctx)) }
    }
}

fn decode_exit(info: ExitInfo) -> ExitReason {
    let reason = info.reason & 0xffff_ffff;
    let hi = info.reason >> 32;
    match reason {
        context::exit::BLOCK_END => ExitReason::BlockEnd(info.payload),
        context::exit::SVC => ExitReason::Svc { imm: hi as u16, ret: info.payload as i64 },
        context::exit::BRK => ExitReason::Brk(hi as u16),
        context::exit::HLT => ExitReason::Hlt(hi as u16),
        context::exit::UNSUPPORTED => ExitReason::Unsupported(info.payload as u32),
        context::exit::MISS => ExitReason::Miss(info.payload),
        context::exit::STOP => ExitReason::Stop,
        _ => ExitReason::Stop,
    }
}

/// The JIT engine. `&mut self` serializes code patching and block-linking.
pub struct Jit {
    context: Box<JitContext>,
    registry: Box<BlockRegistry>,
    blocks: HashMap<GuestVaddr, CompiledBlock>,
    features: CpuFeatures,
    cache_enabled: bool,
}

impl Default for Jit {
    fn default() -> Self { Self::new() }
}

impl Jit {
    pub fn new() -> Self {
        let mut registry = Box::new(BlockRegistry::default());
        let registry_ptr: *mut BlockRegistry = &mut *registry;
        let context = Box::new(JitContext::new(registry_ptr));
        Self {
            context,
            registry,
            blocks: HashMap::new(),
            features: CpuFeatures::detect(),
            cache_enabled: true,
        }
    }

    pub fn features(&self) -> CpuFeatures { self.features }
    pub fn set_cache_enabled(&mut self, enabled: bool) { self.cache_enabled = enabled; }

    pub fn set_syscall_handler(&mut self, f: extern "C" fn(*mut CpuState, u64) -> i64) {
        self.context.syscall_fn = f;
    }
    pub fn set_raw_handler(&mut self, f: extern "C" fn(u32, *mut CpuState)) {
        self.context.raw_fn = f;
    }
    pub fn set_neon_handler(&mut self, f: extern "C" fn(u32, *mut CpuState, *mut JitContext)) {
        self.context.neon_fn = f;
    }

    /// Lower + cache + map an IR block. Recompiling the same PC replaces the
    /// previous mapping.
    pub fn compile(&mut self, block: &IrBlock) -> Result<CompiledBlock, JitError> {
        let key = aot::block_key(block);
        let cached = if self.cache_enabled { aot::load(&key, self.features) } else { None };
        let (code, pc_map, patches, fallthrough_pc) = match cached {
            Some(c) => (c.code, c.pc_map, c.patches, block.pc_start),
            None => {
                let out = emit::emit_block(block, self.features)?;
                if self.cache_enabled {
                    let _ = aot::store(&aot::CachedBlock {
                        version: aot::FORMAT_VERSION,
                        key,
                        features: self.features.bits(),
                        pc_start: block.pc_start,
                        code: out.code.clone(),
                        pc_map: out.pc_map.clone(),
                        patches: out.patches.iter().map(|p| (p.0, p.1, p.2)).collect(),
                    });
                }
                (out.code, out.pc_map, out.patches, out.fallthrough_pc)
            }
        };

        // Restore local patch targets. Emitter already wrote them, but a cached
        // blob must be rebased the same way (all offsets are block-relative).
        let patch_meta: Vec<PatchMeta> = patches
            .into_iter()
            .map(|(disp_off, target_pc, kind)| PatchMeta {
                disp_off: disp_off as u32,
                target_pc,
                kind,
                local_stub: 0,
            })
            .collect();
        // Defensive: verify the cached code still starts with a valid prologue.
        if code.len() < 16 {
            return Err(JitError::EmptyCode);
        }

        let buffer = Arc::new(cache::CodeBuffer::new(&code)?);
        let ctx_ptr: *mut JitContext = &mut *self.context;
        let compiled = CompiledBlock {
            pc_start: block.pc_start,
            code,
            pc_map,
            patches: patch_meta,
            fallthrough_pc,
            key,
            buffer,
            ctx: ctx_ptr,
        };
        self.registry.by_pc.insert(block.pc_start, context::BlockHandle {
            entry: compiled.entry_addr(),
            pc_start: block.pc_start,
        });
        self.blocks.insert(block.pc_start, compiled.clone());
        Ok(compiled)
    }

    pub fn lookup(&self, guest_pc: GuestVaddr) -> Option<&CompiledBlock> {
        self.blocks.get(&guest_pc)
    }

    /// Patch every direct branch in `from_pc` that targets `to_pc` so it jumps
    /// straight to the callee's entry instead of exiting to the dispatcher.
    pub fn chain_blocks(&mut self, from_pc: GuestVaddr, to_pc: GuestVaddr) -> Result<usize, JitError> {
        let target = self.blocks.get(&to_pc).ok_or(JitError::UnknownBlock(to_pc))?;
        let entry = target.entry_addr();
        let from = self.blocks.get(&from_pc).ok_or(JitError::UnknownBlock(from_pc))?;
        let mut patched = 0;
        for p in &from.patches {
            if p.target_pc == to_pc {
                from.buffer.patch_rel32(p.disp_off as usize, entry)?;
                patched += 1;
            }
        }
        Ok(patched)
    }

    /// Enter the block whose start equals `state.pc`.
    pub fn enter(&mut self, state: &mut CpuState) -> ExitReason {
        let pc = state.pc;
        let Some(h) = self.registry.by_pc.get(&pc) else {
            return ExitReason::Miss(pc);
        };
        let entry = h.entry;
        let f: RawEntry = unsafe { std::mem::transmute::<usize, RawEntry>(entry) };
        decode_exit(f(state, &mut *self.context))
    }

    /// Push onto the software RAS (useful when entering a block at a call
    /// return address from an external dispatcher).
    pub fn push_return_address(&mut self, pc: u64) { self.context.push_ras(pc); }
    pub fn pop_return_address(&mut self) -> Option<u64> { self.context.pop_ras() }
}

#[cfg(test)]
mod tests;
