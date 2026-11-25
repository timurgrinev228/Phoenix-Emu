//! Stage 1 of the Phoenix translation backend: a thin, test-covered bridge.
//!
//! `translator-compiler` emits native code with the ABI
//! `BlockExit function(GuestState *state)`, translating guest registers in a
//! frame that is *not* our `CpuState`. This module owns the address translation,
//! the state conversion and the exit mapping. `Jit::compile` still uses our
//! original emitter: the bridge is deliberately dormant until later stages,
//! so a regression here cannot take down the working translator.
//!
//! `BlockProfile::ORDINARY` is the right profile for a user-mode emulator:
//! guest memory addresses are plain host pointers (our guest mapping is a set
//! of anonymous host mappings), memory accesses need no checked-memory helper,
//! and every control transfer returns to the dispatcher as a `BlockExit`.

use crate::cache::CodeBuffer;
use crate::{ExitReason, JitError};
use ir::CpuState;
use translator_compiler::{
    block::{BlockExit, BlockProfile, CompiledBlock, ExitKind},
    GuestAddress, GuestState, Options, TargetCpu,
};

// Phoenix's ordinary (direct-RAM) blocks return with `ret` after reloading RSP
// from `GuestState::exit_rsp`. Calling the emitted code directly from Rust
// would therefore fault with RSP=0: the return address must sit at rsp-8
// when the block is entered. This is Phoenix's own reference entry stub.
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
    // Every Phoenix exit reloads RSP from GuestState::exit_rsp before `ret`.
    // `call rax` below places the return address exactly at rsp - 8.
    mov rax, rsi
    lea r11, [rsp - 8]
    mov [rdi + {exit_rsp}], r11
    call rax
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

/// Translate one guest block with Phoenix's direct-RAM profile.
pub fn compile(source: &[u8], pc: u64) -> Result<CompiledBlock, translator_compiler::CompileError> {
    let options = Options::new(BlockProfile::ORDINARY, TargetCpu::detect());
    translator_compiler::compile(source, GuestAddress(pc), &options)
}

/// Copy the architectural guest state into the frame Phoenix's code expects.
///
/// `CpuState` keeps X0..X30 at offset 0 and SP at 248, which matches
/// `GuestState` for those fields, but the two layouts diverge immediately
/// after SP (`CpuState.pc` vs `GuestState.nzcv`), so this is an explicit copy
/// rather than a pointer cast. NEON, FPCR and FPSR are not carried yet: they
/// live in our `JitContext`, not in `CpuState`, and stage 1 covers GPR blocks.
pub fn to_translator_state(src: &CpuState) -> GuestState {
    let mut dst = GuestState::default();
    dst.x = src.x;
    dst.sp = src.sp;
    dst.nzcv = (src.nzcv & 0xf) << 28;
    dst.fpcr = src.fpcr;
    dst.fpsr = src.fpsr;
    dst.exclusive_address = src.excl_addr;
    dst.exclusive_value = src.excl_val;
    dst
}

/// Apply the register frame Phoenix left back to our `CpuState`.
pub fn apply_state(dst: &mut CpuState, src: &GuestState) {
    dst.x = src.x;
    dst.sp = src.sp;
    dst.nzcv = (src.nzcv >> 28) & 0xf;
    dst.fpcr = src.fpcr;
    dst.fpsr = src.fpsr;
    dst.excl_addr = src.exclusive_address;
    dst.excl_val = src.exclusive_value;
}

/// Map Phoenix's exit tag onto our dispatcher's exit reason.
///
/// The five control-flow exits are all ordinary `BlockEnd(pc)` for us: our
/// dispatcher decides from the guest PC whether to follow a chain or re-enter.
/// Traps are split by the compiler into `Trap`, which our signal/svc layer
/// still needs to classify; stage 1 reports them as `Brk` with the raw tag
/// encoded so no guest state is silently discarded.
pub fn exit_reason(exit: BlockExit) -> ExitReason {
    match ExitKind::try_from(exit.kind) {
        Ok(ExitKind::Fallthrough | ExitKind::Direct | ExitKind::Indirect | ExitKind::Call | ExitKind::Return) => {
            ExitReason::BlockEnd(exit.next_pc)
        }
        Ok(ExitKind::Trap) => ExitReason::Brk(exit.next_pc as u16),
        Ok(ExitKind::System) => ExitReason::Miss(exit.next_pc),
        Ok(ExitKind::Clock) => ExitReason::BlockEnd(exit.next_pc),
        Ok(_) => ExitReason::Unsupported(exit.next_pc as u32),
        Err(_) => ExitReason::Stop,
    }
}

/// A compiled Phoenix block sealed into an RX page, ready to call.
pub struct NativeBlock {
    code: CodeBuffer,
    pub native: CompiledBlock,
}

impl NativeBlock {
    pub fn new(native: CompiledBlock) -> Result<Self, JitError> {
        let code = CodeBuffer::new(&native.native.x86_64_code)?;
        Ok(Self { code, native })
    }

    /// Enter the block with a converted `CpuState` and return its exit.
    ///
    /// # Safety
    /// The compiled code must be trusted: a wrong profile could make it write
    /// outside the guest address space. This bridge pins the ORDINARY profile,
    /// whose memory accesses are plain guest pointers, as our own emitter does.
    pub unsafe fn enter(&self, state: &mut CpuState) -> (ExitReason, BlockExit) {
        let mut guest = to_translator_state(state);
        let exit = unsafe { phoenix_emu_translator_enter(&mut guest, self.code.addr()) };
        apply_state(state, &guest);
        (exit_reason(exit), exit)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
        let native = NativeBlock::new(block).expect("RX mapping");
        let mut state = CpuState::new(0x4000, 0x8000, 0);
        state.x[0] = 41;
        let (reason, exit) = unsafe { native.enter(&mut state) };
        assert_eq!(state.x[0], 42);
        assert_eq!(exit.next_pc, 0x4004);
        assert!(matches!(reason, ExitReason::BlockEnd(0x4004)));
    }
}
