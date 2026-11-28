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
    block::{BlockExit, BlockProfile, CompiledBlock, ExitKind},
    GuestAddress, GuestState, Options, TargetCpu,
};

// Ordinary (direct-RAM) blocks return with `ret` after reloading RSP from
// `GuestState::exit_rsp`. Calling the emitted code directly from Rust would
// therefore fault with RSP=0: the return address must sit at rsp-8 when the
// block is entered. This is the translator's own reference entry stub.
std::arch::global_asm!(
    r#"
.global phoenix_emu_translator_enter
phoenix_emu_translator_enter:
    push rbp
    push rbx
    push r12
    push r13
    push r14
    push r15
    push rdi
    mov rax, rsi
    lea r11, [rsp - 8]
    mov [rdi + {exit_rsp}], r11
    call rax
    pop rdi
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret
"#,
    exit_rsp = const core::mem::offset_of!(GuestState, exit_rsp),
);

unsafe extern "sysv64" {
    fn phoenix_emu_translator_enter(state: *mut GuestState, code: usize) -> BlockExit;
}

/// Translate one guest block with the direct-RAM profile.
pub fn compile(source: &[u8], pc: u64) -> Result<CompiledBlock, phoenix_emu_translator::CompileError> {
    // Baseline rejects perfectly valid host instructions (CMPXCHG16B, AES,
    // ...) that modern guest libc/Bun code uses. Let the translator pick the
    // best recipe this machine actually supports instead of falling back for
    // every such block.
    let options = Options::new(BlockProfile::ORDINARY, TargetCpu::detect());
    phoenix_emu_translator::compile(source, GuestAddress(pc), &options)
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
fn load_vregs(from: &[u8; 512], to: &mut GuestState) {
    for (i, lane) in to.v.iter_mut().enumerate() {
        let off = i * 16;
        lane[0] = u64::from_le_bytes(from[off..off + 8].try_into().unwrap());
        lane[1] = u64::from_le_bytes(from[off + 8..off + 16].try_into().unwrap());
    }
}

fn store_vregs(from: &GuestState, to: &mut [u8; 512]) {
    for (i, lane) in from.v.iter().enumerate() {
        let off = i * 16;
        to[off..off + 8].copy_from_slice(&lane[0].to_le_bytes());
        to[off + 8..off + 16].copy_from_slice(&lane[1].to_le_bytes());
    }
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
}

impl NativeBlock {
    pub fn new(native: CompiledBlock, source: &[u8]) -> Result<Self, JitError> {
        let words = native
            .native
            .source_map
            .iter()
            .filter_map(|(pc, off)| {
                let off = *off;
                source.get(off..off.checked_add(4)?)?
                    .try_into()
                    .ok()
                    .map(|word| (pc.0, u32::from_le_bytes(word)))
            })
            .collect();
        let first = native.native.source_map.first().and_then(|(pc, off)| {
            source.get(*off..off.checked_add(4)?).and_then(|b| b.try_into().ok())
                .map(|b| (pc.0, u32::from_le_bytes(b)))
        }).unwrap_or((native.native.source_map.first().map(|p| p.0.0).unwrap_or(0), 0));
        let code = Arc::new(CodeBuffer::new(&native.native.x86_64_code)?);
        Ok(Self { code, native, words, first_pc: first.0, first_word: first.1 })
    }

    /// Whether the guest bytes this block was compiled from are still current.
    pub fn is_fresh(&self) -> bool {
        if self.first_pc == 0 {
            return true;
        }
        let mut bytes = [0u8; 4];
        // Read through the guest-memory interface: a direct load would fault
        // if the guest has changed this mapping since the block was compiled.
        if unsafe { sys::memory::read_guest(self.first_pc, bytes.as_mut_ptr(), 4) } != 0 {
            return false;
        }
        u32::from_le_bytes(bytes) == self.first_word
    }

    pub fn entry_addr(&self) -> usize {
        self.code.addr()
    }

    pub fn code_len(&self) -> usize {
        self.native.native.x86_64_code.len()
    }

    fn word_at(&self, pc: u64) -> Option<u32> {
        self.words
            .iter()
            .find(|(at, _)| *at == pc)
            .map(|(_, word)| *word)
    }

    /// Classify a translator exit, decoding SVC/BRK from the source word when
    /// the translator reported it as a System or Trap boundary.
    fn reason(&self, exit: BlockExit, state: &mut CpuState) -> ExitReason {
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
            Ok(ExitKind::Trap | ExitKind::System) => {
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
        let exit = unsafe { phoenix_emu_translator_enter(&mut guest, self.code.addr()) };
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
        let native = NativeBlock::new(block, &source).expect("RX mapping");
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
        let native = NativeBlock::new(block, &source).expect("RX mapping");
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
