//! Vendored-translator bridge: Phoenix state <-> `phoenix_emu_translator`.
//!
//! `phoenix-emu-translator` emits native code with the ABI
//! `BlockExit function(GuestState *state)`. This module owns the state
//! conversion, the NEON register file bridge, the W^X page and the exit
//! mapping. `Jit::compile` keeps our original emitter as the primary path and
//! uses this bridge only for blocks our decoder cannot lower.
//!
//! `BlockProfile::ORDINARY` is the right profile for a user-mode emulator:
//! guest memory addresses are plain host pointers (our guest mapping is a set
//! of anonymous host mappings), memory accesses need no checked-memory helper,
//! and every control transfer returns to the dispatcher as a `BlockExit`.

use crate::cache::CodeBuffer;
use std::sync::Arc;
use crate::context::JitContext;
use crate::{ExitReason, JitError};
use ir::CpuState;
use phoenix_emu_translator::{
    block::{BlockExit, BlockProfile, CompiledBlock, ExitKind, Features},
    GuestAddress, GuestState, Options, TargetCpu,
};

/// Translate one guest block with the direct-RAM profile.
pub fn compile(source: &[u8], pc: u64) -> Result<CompiledBlock, phoenix_emu_translator::CompileError> {
    compile_budgeted(source, pc).map(|(block, _)| block)
}

/// Compile one block and report whether its ABI carries the resident-loop
/// budget (the code then reads the budget pointer from RSI).
pub fn compile_budgeted(
    source: &[u8],
    pc: u64,
) -> Result<(CompiledBlock, bool), phoenix_emu_translator::CompileError> {
    // Keep the proven SSE2 lowering: guest signal/clone frames do not save
    // YMM state, so a host-detected AVX2 target would emit code that loses
    // registers across guest context switches.
    let target = TargetCpu::Baseline;
    let options = Options::new(BlockProfile::ORDINARY, target);
    let budgeted = std::env::var_os("PHOENIX_NO_RESIDENT").is_none();
    let plan = phoenix_emu_translator::block::CompilationPlan::new(
        source,
        GuestAddress(pc),
        &options,
    );
    let plan = if budgeted { plan.map(|p| p.with_resident_loops()) } else { plan };
    if let Ok(block) = plan.and_then(|p| p.compile()) {
        return Ok((block, budgeted));
    }
    // Stela exposes the whole 0xd5 class behind service features. Our
    // user-mode runtime can supply those services (apply_system_exit), but
    // the restricted profile loses the inline semantics of barriers and FPCR
    // reads, which deadlocked the Qt launcher. Keep it opt-in until those
    // services are complete.
    if std::env::var_os("PHOENIX_SYSTEM_EXITS").is_none() {
        return Err(phoenix_emu_translator::CompileError::from(
            phoenix_emu_translator::UnsupportedReason::RuntimeGeneratedCode,
        ));
    }
    let system = Options::new(
        BlockProfile::new(Features::SYSTEM.union(Features::SYSTEM_REGISTERS)),
        target,
    );
    // The restricted profile admits no memory, FP or NEON operations. Only
    // hand it a block made entirely of System-class words; mixing ordinary
    // work into it changes barrier and register semantics and deadlocks GUI
    // startup. Larger blocks keep using our own emitter.
    if !source.chunks_exact(4).all(|c| {
        let word = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
        word & 0xff00_0000 == 0xd500_0000
    }) {
        return Err(phoenix_emu_translator::CompileError::from(
            phoenix_emu_translator::UnsupportedReason::RuntimeGeneratedCode,
        ));
    }
    let plan = phoenix_emu_translator::block::CompilationPlan::new(
        source,
        GuestAddress(pc),
        &system,
    )?;
    let block = plan.compile()?;
    Ok((block, false))
}

/// Apply a System-class instruction the translator left to its runtime exit.
///
/// Stela decodes the whole `MRS`/`MSR`/`SYS` family but exposes it as a
/// service boundary: the guest runtime owns the register values and the cache
/// maintenance. Phoenix keeps `TPIDR_EL0` and `CNTVCT_EL0` in `CpuState` and
/// maps guest virtual addresses directly, so the service is local. Returns
/// the architectural next PC when the word was consumed.
pub fn apply_system_exit(
    guest: &mut GuestState,
    state: &mut CpuState,
    pc: u64,
    word: u32,
) -> Option<u64> {
    let next = pc.checked_add(4)?;
    let rt = (word & 31) as usize;
    let put = |guest: &mut GuestState, value: u64| {
        if rt < 31 {
            guest.x[rt] = value;
        }
    };
    if word & 0xfff0_0000 == 0xd530_0000 {
        // MRS <Xt>, <systemreg> (A64 DDI 0596, "MRS").
        let access = phoenix_emu_translator::aarch64::system::registers::decode(word)?;
        let e = access.encoding();
        let value = match (e.op0(), e.op1(), e.crn(), e.crm(), e.op2()) {
            (3, 3, 13, 0, 2) | (3, 3, 13, 0, 3) => state.tpidr_el0,
            (3, 3, 14, 0, 2) => state.cntvct_el0,
            (3, 3, 14, 0, 1) => state.cntvct_el0, // CNTPCT_EL0
            (3, 3, 14, 0, 0) => 1_000_000_000, // CNTFRQ_EL0
            (3, 3, 0, 0, 1) => 0x8003_8003, // CTR_EL0, matching qemu-aarch64
            (3, 3, 0, 0, 7) => 4, // DCZID_EL0: 64-byte zero blocks (Qt needs ZVA)
            (2, 0, 6, 2, 1) => ir::GUEST_HWCAP2 as u64,
            _ => 0,
        };
        put(guest, value);
        return Some(next);
    }
    if word & 0xfff0_0000 == 0xd510_0000 {
        // MSR <systemreg>, <Xt>: EL0 writes are ignored except TPIDR_EL0.
        let access = phoenix_emu_translator::aarch64::system::registers::decode(word)?;
        let e = access.encoding();
        if (e.op0(), e.op1(), e.crn(), e.crm(), e.op2()) == (3, 3, 13, 0, 2) && rt < 31 {
            state.tpidr_el0 = guest.x[rt];
        }
        return Some(next);
    }
    if word & 0xfff8_0000 == 0xd508_0000 || word & 0xfff8_0000 == 0xd528_0000 {
        // SYS/SYSL: AT, DC, IC and TLBI. All are cache/TLB hints in a
        // user-mode guest except DC ZVA, which zeroes a 64-byte block.
        let access = phoenix_emu_translator::aarch64::system::registers::decode_sys(word)?;
        let e = access.encoding();
        if (e.op0(), e.op1(), e.crn(), e.crm(), e.op2()) == (1, 3, 7, 4, 1) && rt < 31 {
            let address = guest.x[rt] as *mut u8;
            if !address.is_null() {
                unsafe { core::ptr::write_bytes(address, 0, 64) };
            }
        }
        if (e.op0(), e.op1(), e.crn(), e.crm(), e.op2()) == (1, 3, 7, 5, 1) {
            // IC IVAU: the guest published code and wants instruction fetch
            // to observe it. Our translated blocks cache the old bytes, so
            // the address range must be dropped from the block registry.
            let address = if rt < 31 { guest.x[rt] } else { 0 };
            crate::note_code_flush(address, address.saturating_add(64));
        }
        if word & 0xfff8_0000 == 0xd528_0000 {
            put(guest, 0);
        }
        return Some(next);
    }
    // Hints, barriers and CLREX share the 0xd5 class. With one guest PE and
    // host memory ordering they retire as NOPs; consuming them here keeps the
    // dispatcher from recompiling the same word forever.
    if word & 0xff00_0000 == 0xd500_0000 {
        return Some(next);
    }
    None
}

/// Copy the architectural guest state into the frame the translator expects.
///
/// `CpuState` keeps X0..X30 at offset 0 and SP at 248, matching `GuestState`
/// for those fields, but the layouts diverge immediately after SP
/// (`CpuState.pc` vs `GuestState.nzcv`), so this is an explicit copy.
pub fn to_translator_state(src: &CpuState) -> GuestState {
    let mut dst = GuestState::default();
    dst.x = src.x;
    dst.sp = src.sp;
    dst.nzcv = (src.nzcv & 0xf) << 28;
    dst.fpcr = src.fpcr;
    dst.fpsr = src.fpsr;
    dst.exclusive_address = src.excl_addr;
    dst.exclusive_value = src.excl_val;
    // The vendored engine's one-sided range check reads this field from the
    // frame. A default of zero fails every guest access; ORDINARY blocks use
    // direct RAM, so let everything pass.
    dst.lower_limit = phoenix_emu_translator::Limit(u64::MAX);
    dst
}

/// Apply the register frame the translator left back to our `CpuState`.
pub fn apply_state(dst: &mut CpuState, src: &GuestState) {
    dst.x = src.x;
    dst.sp = src.sp;
    dst.nzcv = (src.nzcv >> 28) & 0xf;
    dst.fpcr = src.fpcr;
    dst.fpsr = src.fpsr;
    dst.excl_addr = src.exclusive_address;
    dst.excl_val = src.exclusive_value;
}

/// Our NEON register file is a byte array of 32 x 16 bytes; the translator's
/// is 32 pairs of 64-bit halves. Both are little-endian, so copy explicitly
/// instead of casting (alignment and layout are otherwise different).
pub fn load_vregs(from: &[u8; 512], to: &mut GuestState) {
    for (i, lane) in to.v.iter_mut().enumerate() {
        let off = i * 16;
        lane[0] = u64::from_le_bytes(from[off..off + 8].try_into().unwrap());
        lane[1] = u64::from_le_bytes(from[off + 8..off + 16].try_into().unwrap());
    }
}

pub fn store_vregs(from: &GuestState, to: &mut [u8; 512]) {
    for (i, lane) in from.v.iter().enumerate() {
        let off = i * 16;
        to[off..off + 8].copy_from_slice(&lane[0].to_le_bytes());
        to[off + 8..off + 16].copy_from_slice(&lane[1].to_le_bytes());
    }
}

/// Copy the live translator frame into the embedder's `CpuState` and the
/// NEON file. Called from a signal handler, so it only reads the frame and
/// performs plain stores; the pointer is published for the duration of the
/// block that is currently executing on this host thread.
pub unsafe fn sync_live(dst: &mut CpuState, live: u64, vregs: &mut [u8; 512]) {
    if live == 0 {
        return;
    }
    let guest = unsafe { &*(live as *const GuestState) };
    apply_state(dst, guest);
    store_vregs(guest, vregs);
}

/// A compiled translator block sealed into an RX page, ready to call.
#[derive(Clone)]
pub struct NativeBlock {
    code: Arc<CodeBuffer>,
    pub native: CompiledBlock,
    /// Guest PC -> encoded instruction, used to classify System/Trap exits.
    words: Vec<(u64, u32)>,
    /// First guest instruction word, used to detect guest code rewritten
    /// after this block was compiled (Bun's JIT patches code in place).
    first_pc: u64,
    first_word: u32,
    /// The block keeps eligible internal loop edges resident and expects a
    /// `LoopBudget` in RSI (the RESIDENT_LOOPS ABI).
    budgeted: bool,
}

impl NativeBlock {
    pub fn new(native: CompiledBlock, source: &[u8], budgeted: bool) -> Result<Self, JitError> {
        let pc = native
            .native
            .source_map
            .first()
            .map(|p| p.0.0)
            .unwrap_or(0);
        Self::new_at(native, source, budgeted, pc)
    }

    /// Seal a block compiled from a prefix of `source`. Freshness must watch
    /// the first word at the block's guest PC, not whichever instruction the
    /// compiler happened to put first in its source map.
    pub fn new_at(
        native: CompiledBlock,
        source: &[u8],
        budgeted: bool,
        pc: u64,
    ) -> Result<Self, JitError> {
        // Instructions live in guest order in `source`; `source_map` stores
        // x86 code offsets, not guest byte offsets. Using it here pointed
        // `word_at` at the wrong instructions (or past the buffer), so
        // System and Trap exits could not be classified and IC IVAU never
        // invalidated translated blocks.
        let words = source
            .chunks_exact(4)
            .enumerate()
            .filter_map(|(index, chunk)| {
                let word = u32::from_le_bytes(chunk.try_into().ok()?);
                Some((pc + (index as u64) * 4, word))
            })
            .collect();
        let first = source
            .get(..4)
            .and_then(|b| b.try_into().ok())
            .map(|b| (pc, u32::from_le_bytes(b)))
            .unwrap_or((pc, 0));
        let code = Arc::new(CodeBuffer::new(&native.native.x86_64_code)?);
        if std::env::var_os("PHOENIX_DUMP_BLOCKS").is_some() {
            eprintln!("[block] pc={:#x} budgeted={budgeted} bytes={}", first.0, native.native.x86_64_code.len());
            let dir = std::env::var_os("PHOENIX_DUMP_DIR")
                .map(std::path::PathBuf::from)
                .unwrap_or_else(std::env::temp_dir);
            let _ = std::fs::create_dir_all(&dir);
            let _ = std::fs::write(std::path::Path::new(&dir).join(format!("blk_{:x}.bin", first.0)), &native.native.x86_64_code);
            let _ = std::fs::write(std::path::Path::new(&dir).join(format!("src_{:x}.bin", first.0)), source);
            let map: String = native
                .native
                .source_map
                .iter()
                .map(|(pc, off)| format!("{:x} {off}\n", pc.0))
                .collect();
            let _ = std::fs::write(std::path::Path::new(&dir).join(format!("smap_{:x}.txt", first.0)), map);
        }
        Ok(Self { code, native, words, first_pc: first.0, first_word: first.1, budgeted })
    }

    /// `(guest pc, x86 code offset)` for every instruction in the block, in
    /// emission order. The failure handler uses it to name the instruction a
    /// native fault happened in, which HotSpot matches against the faulting
    /// load in implicit null checks.
    pub fn instruction_map(&self) -> Vec<(u64, u32)> {
        self.native
            .native
            .source_map
            .iter()
            .map(|(pc, off)| (pc.0, *off as u32))
            .collect()
    }

    /// Whether the guest bytes this block was compiled from are still current.
    pub fn is_fresh(&self) -> bool {
        if self.first_pc == 0 {
            return true;
        }
        // Guest VAs are host VAs in the flat backend, and any mmap/munmap
        // invalidates this block before the next enter. A direct load avoids
        // one process_vm_readv syscall per block enter.
        let word = unsafe { std::ptr::read_unaligned(self.first_pc as *const u32) };
        u32::from_le(word) == self.first_word
    }

    pub fn entry_addr(&self) -> usize {
        self.code.addr()
    }

    /// Guest byte range this translation was compiled from, `[lo, hi)`.
    /// Used to drop a block when any instruction inside it changed, not only
    /// the block's first word. Code-cache patching rewrites `movz`/`movk`
    /// immediates in place and leaves the first instruction untouched.
    pub fn guest_span(&self) -> (u64, u64) {
        match (self.words.first(), self.words.last()) {
            (Some((first, _)), Some((last, _))) => (*first, last.saturating_add(4)),
            _ => (self.first_pc, self.first_pc),
        }
    }

    pub fn code_len(&self) -> usize {
        self.native.native.x86_64_code.len()
    }

    pub fn word_at(&self, pc: u64) -> Option<u32> {
        self.words
            .iter()
            .find(|(at, _)| *at == pc)
            .map(|(_, word)| *word)
    }

    /// Classify a translator exit, decoding SVC/BRK from the source word when
    /// the translator reported it as a System or Trap boundary.
    pub fn reason(&self, exit: BlockExit, state: &mut CpuState) -> ExitReason {
        match ExitKind::try_from(exit.kind) {
            Ok(ExitKind::Call) => {
                // The vendored emitter stops at BL without executing it:
                // publish the architectural LR before entering the callee.
                // Without this the callee's RET sees the stale X30 from the
                // caller and the loader's _start loops back into itself.
                let call_pc = self
                    .native
                    .native
                    .source_map
                    .last()
                    .map(|pc| pc.0.0)
                    .unwrap_or(exit.next_pc);
                state.x[30] = call_pc.wrapping_add(4);
                ExitReason::BlockEnd(exit.next_pc)
            }
            Ok(ExitKind::Fallthrough | ExitKind::Direct | ExitKind::Indirect | ExitKind::Return) => {
                ExitReason::BlockEnd(exit.next_pc)
            }
            Ok(ExitKind::Clock) => ExitReason::BlockEnd(exit.next_pc),
            Ok(ExitKind::System) => {
                let pc = exit.next_pc;
                if let Some(word) = self.word_at(pc) {
                    let mut guest = to_translator_state(state);
                    if let Some(next) = apply_system_exit(&mut guest, state, pc, word) {
                        apply_state(state, &guest);
                        return ExitReason::BlockEnd(next);
                    }
                }
                ExitReason::Miss(exit.next_pc)
            }
            Ok(ExitKind::Trap) => {
                let word = self.word_at(exit.next_pc)
                    .or_else(|| exit.next_pc.checked_sub(4).and_then(|pc| self.word_at(pc)));
                if let Some(word) = word {
                    let immediate = ((word >> 5) & 0xffff) as u16;
                    if word & 0xffe0_001f == 0xd400_0001 {
                        // Architectural return is the instruction after SVC.
                        state.pc = exit.next_pc + 4;
                        return ExitReason::Svc { imm: immediate, ret: state.x[0] as i64 };
                    }
                    if word & 0xffe0_001f == 0xd420_0000 {
                        return ExitReason::Brk(immediate);
                    }
                }
                if std::env::var_os("PHOENIX_TRANSLATOR_DEBUG").is_some() {
                    eprintln!(
                        "phoenix-emu-translator: system exit at {:#x} kind={} word={:?}",
                        exit.next_pc, exit.kind, word
                    );
                }
                ExitReason::Miss(exit.next_pc)
            }
            Ok(_) => ExitReason::Unsupported(exit.next_pc as u32),
            Err(_) => ExitReason::Stop,
        }
    }

    /// The architectural LR value after a `bl`: the block stops on the call.
    pub fn return_after_call(&self) -> u64 {
        self.native
            .native
            .source_map
            .last()
            .map(|pc| pc.0.0.wrapping_add(4))
            .unwrap_or(0)
    }

    /// Run the native block against an already converted `GuestState`.
    ///
    /// Used by the chaining dispatcher: consecutive blocks share one state
    /// frame and are copied back to `CpuState` only when the chain ends.
    ///
    /// # Safety
    /// As for [`Self::enter`].
    pub unsafe fn enter_guest(&self, guest: &mut GuestState) -> BlockExit {
        let raw = if self.budgeted {
            let mut budget =
                phoenix_emu_translator::block::loop_budget::LoopBudget::new(10_000);
            unsafe {
                phoenix_emu_translator::x86_64::block_entry::enter(
                    self.code.addr() as *const u8,
                    guest,
                    &mut budget as *mut _ as u64,
                    0,
                )
            }
        } else {
            unsafe {
                phoenix_emu_translator::x86_64::block_entry::enter(
                    self.code.addr() as *const u8,
                    guest,
                    0,
                    0,
                )
            }
        };
        unsafe { core::mem::transmute(raw) }
    }

    /// Enter the block with converted guest state, including NEON registers.
    ///
    /// # Safety
    /// The compiled code must be trusted: a wrong profile could make it write
    /// outside the guest address space. This bridge pins the direct-RAM
    /// profile, whose memory accesses are plain guest pointers.
    pub unsafe fn enter(
        &self,
        state: &mut CpuState,
        ctx: &mut JitContext,
    ) -> (ExitReason, BlockExit) {
        let mut guest = to_translator_state(state);
        load_vregs(&ctx.vregs, &mut guest);
        let exit = unsafe { self.enter_guest(&mut guest) };
        apply_state(state, &guest);
        store_vregs(&guest, &mut ctx.vregs);
        let reason = self.reason(exit, state);
        (reason, exit)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn translator_state_has_a_permissive_lower_limit() {
        let src = CpuState::new(0x1000, 0x8000, 0);
        let guest = to_translator_state(&src);
        assert_eq!(guest.lower_limit.0, u64::MAX,
                   "default zero would fail every vendored range check");
    }

    #[test]
    fn state_bridge_roundtrips_x19() {
        let mut src = CpuState::new(0x1000, 0x8000, 0);
        src.x[19] = 0x5f09_2e01_0000;
        let mut guest = to_translator_state(&src);
        assert_eq!(guest.x[19], src.x[19], "X19 must survive CpuState -> GuestState");
        apply_state(&mut src, &guest);
        assert_eq!(src.x[19], 0x5f09_2e01_0000, "X19 must survive GuestState -> CpuState");
    }

    #[test]
    fn state_bridge_roundtrips_stack_pointer() {
        let mut src = CpuState::new(0x1000, 0x7fff_f000_1688, 0);
        src.x[23] = 0x43e0_d700_0000;
        let mut guest = to_translator_state(&src);
        assert_eq!(guest.sp, src.sp, "SP must survive CpuState -> GuestState");
        apply_state(&mut src, &guest);
        assert_eq!(src.sp, 0x7fff_f000_1688, "SP must survive GuestState -> CpuState");
        assert_eq!(src.x[23], 0x43e0_d700_0000);
    }

    #[test]
    fn libuv_load_block_reads_x23_through_rdi_state_pointer() {
        // ldr x0, [x23]; ldur w1, [x29, #-16] at guest PC 0x182c074.
        // The translator emits `mov 0xb8(%rdi), %rax` for x23, so RDI must
        // remain a valid GuestState pointer for the whole block.
        let words = [0xf940_02e0u32, 0xb85f_03a1];
        let source: Vec<u8> = words.into_iter().flat_map(u32::to_le_bytes).collect();
        let block = compile(&source, 0x182c_074).expect("translator must compile the libuv load");
        let code = unsafe { core::slice::from_raw_parts(block.native.x86_64_code.as_ptr(), 7) };
        assert_eq!(code, &[0x48, 0x8b, 0x87, 0xb8, 0x00, 0x00, 0x00],
                   "translator must read GuestState.x[23] through RDI");
    }

    #[test]
    fn ordinary_profile_compiles_bitfield_and_control_flow() {
        // bfxil x0, x12, #56, #8 and ret x30: both were missing from our
        // original decoder at various points in Bun startup.
        let words = [0xb378_fd80u32, 0xd65f_03c0];
        let source: Vec<u8> = words.into_iter().flat_map(u32::to_le_bytes).collect();
        let block = compile(&source, 0x19a_96dc).expect("translator must compile BFXIL and RET");
        assert!(block.source_bytes >= 4);
        assert!(!block.native.x86_64_code.is_empty());
    }

    #[test]
    fn native_block_reports_fallthrough_with_a_valid_guest_state() {
        // add x0, x0, #1; the ordinary profile exits with next_pc = pc + 4.
        let source = 0x9100_0400u32.to_le_bytes();
        let block = compile(&source, 0x4000).expect("translator must compile ADD imm");
        let native = NativeBlock::new(block, &source, false).expect("RX mapping");
        let mut state = CpuState::new(0x4000, 0x8000, 0);
        let mut ctx = JitContext::new(std::ptr::null_mut());
        state.x[0] = 41;
        let (reason, exit) = unsafe { native.enter(&mut state, &mut ctx) };
        assert_eq!(state.x[0], 42);
        assert_eq!(exit.next_pc, 0x4004);
        assert!(matches!(reason, ExitReason::BlockEnd(0x4004)));
    }

    #[test]
    fn neon_registers_survive_a_translated_block() {
        let source = 0x9100_0400u32.to_le_bytes();
        let block = compile(&source, 0x4000).expect("translator must compile ADD imm");
        let native = NativeBlock::new(block, &source, false).expect("RX mapping");
        let mut state = CpuState::new(0x4000, 0x8000, 0);
        let mut ctx = JitContext::new(std::ptr::null_mut());
        for i in 0..16 {
            ctx.vregs[i * 16 + 7] = 0x5a;
        }
        let _ = unsafe { native.enter(&mut state, &mut ctx) };
        for i in 0..16 {
            assert_eq!(ctx.vregs[i * 16 + 7], 0x5a);
        }
    }
}

#[cfg(test)]
mod profile_tests {
    use super::*;
    use phoenix_emu_translator::aarch64::scalable::{ScalableMode, VectorLength};
    use phoenix_emu_translator::scalable_context::ScalableProfile;

    #[test]
    fn ordinary_profile_rejects_scalable_sve_state() {
        // qemu advertises SVE/MOPS, but the user-mode bridge compiles ORDINARY
        // blocks: `validate()` requires Features::CONTEXT for any scalable
        // profile, which guest user memory cannot supply. Trying to "fix"
        // cpyfp/whilelo by adding with_scalable() here is therefore invalid.
        let ordinary = Options::new(BlockProfile::ORDINARY, TargetCpu::Baseline);
        assert_eq!(ordinary.validate(), Ok(()));
        let scalable = ScalableProfile::new(
            VectorLength::from_bytes(32).unwrap(),
            ScalableMode::new(true, false),
        );
        assert!(ordinary.with_scalable(scalable).validate().is_err());
    }
}
