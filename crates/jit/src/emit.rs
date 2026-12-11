//! Lowering of the whole `IrOp` enum to x86-64 bytes.
//!
//! Every IR instruction (and every helper stub) is assembled with a fresh
//! `CodeAssembler` at base IP 0 and appended to one byte vector. Branch slots
//! use a deliberately far target (`FAR`) so iced always emits a 5/6-byte
//! rel32 form; `assemble_options(RETURN_NEW_INSTRUCTION_OFFSETS)` gives us the
//! exact displacement byte offset to patch later.

use crate::cache::patch_rel32_local;
use crate::context::exit;
use crate::context::*;
use crate::{CpuFeatures, JitError};
use ir::{BarrierKind, Cond, FlagInfo, IrBlock, IrOp, RegIndex, SysReg, CpuState};
use iced_x86::code_asm::*;
use iced_x86::BlockEncoderOptions;

/// Far enough that iced cannot shrink a rel32 branch into a rel8.
const FAR: u64 = 0x4000_0000;

/// Number of high address bits that are tag/PAC bits, not guest VA bits.
///
/// This guest runs 32-bit code addresses (ELF load bias 0x400000 etc.). AArch64
/// puts the TBI tag and the PAC signature above the VA; for this guest those
/// non-address bits occupy bits[63:32]. Clearing only the top byte (the old
/// shl8/shr8 policy) leaves bogus PCs such as 0x0000_2fff_f000_1f80. Untag by
/// clearing everything above bit 31 before any registry lookup.
const GUEST_TAG_BITS: u32 = 8;

const OFF_PC: usize = core::mem::offset_of!(CpuState, pc);
const OFF_SP: usize = core::mem::offset_of!(CpuState, sp);
const OFF_NZCV: usize = core::mem::offset_of!(CpuState, nzcv);
const OFF_EFLAGS: usize = core::mem::offset_of!(CpuState, host_eflags);
const OFF_EXCL_ADDR: usize = core::mem::offset_of!(CpuState, excl_addr);
const OFF_EXCL_VAL: usize = core::mem::offset_of!(CpuState, excl_val);
const OFF_PENDING_SIGNAL: usize = core::mem::offset_of!(CpuState, pending_signal);
const OFF_TPIDR: usize = core::mem::offset_of!(CpuState, tpidr_el0);
const OFF_CNTVCT: usize = core::mem::offset_of!(CpuState, cntvct_el0);
const OFF_FPSR: usize = core::mem::offset_of!(CpuState, fpsr);
const OFF_FPCR: usize = core::mem::offset_of!(CpuState, fpcr);

pub(crate) struct EmitOutput {
    pub code: Vec<u8>,
    pub pc_map: Vec<(u32, u64)>,
    pub patches: Vec<(u32, u64, u8)>,
    pub fallthrough_pc: u64,
}

/// (instruction index, guest target, kind 0=jmp/1=je/2=jne, opcode prefix len)
type PatchSpec = (usize, u64, u8, usize);

fn gs(off: usize) -> AsmMemoryOperand { qword_ptr(off as i64).gs() }
fn gs32(off: usize) -> AsmMemoryOperand { dword_ptr(off as i64).gs() }
fn ctx(off: usize) -> AsmMemoryOperand { qword_ptr(r14 + off as i32) }
fn helper_addr(off: usize) -> AsmMemoryOperand { qword_ptr(rax + off as i32) }
fn slot(v: u8) -> AsmMemoryOperand {
    xmmword_ptr(r14 + (CTX_VREGS + (v as usize & 31) * 16) as i32)
}

/// Documented hot register map. `None` = spilled / zero register.
fn hot_reg(i: RegIndex) -> Option<AsmRegister64> {
    match i {
        0 => Some(rbx),
        1 => Some(r12),
        2 => Some(r13),
        3 => Some(r8),
        4 => Some(r9),
        5 => Some(r10),
        6 => Some(r11),
        _ => None,
    }
}


/// Report every distinct guest word that reached an emitter fallback, once.
/// A JVM guest has a huge lazily-executed instruction set; logging only the
/// first fatal word turns each blocker into a separate multi-hour run.
fn log_fallback_once(kind: &str, word: u32, pc: u64) {
    use std::sync::Mutex;
    static SEEN: Mutex<Option<std::collections::HashSet<(u8, u32)>>> = Mutex::new(None);
    if std::env::var_os("PHOENIX_RAW_LOG").is_none() {
        return;
    }
    let kind_id = if kind == "raw" { 0u8 } else { 1u8 };
    let mut guard = match SEEN.lock() {
        Ok(guard) => guard,
        Err(e) => e.into_inner(),
    };
    let seen = guard.get_or_insert_with(std::collections::HashSet::new);
    if seen.len() < 8192 && seen.insert((kind_id, word)) {
        eprintln!("[raw] kind={kind} word={word:#010x} pc={pc:#x}");
    }
}

struct Emitter {
    code: Vec<u8>,
    patches: Vec<(usize, u64, u8)>,
    stubs: Vec<(usize, u64)>, // (stub byte offset, guest target)
    pc_map: Vec<(u32, u64)>,
    features: CpuFeatures,
    flags_live: bool,
    carry_inverted: bool,
    cur_pc: u64,
    cur_op: IrOpName,
}

/// Only used for diagnostics in unsupported-fallback payloads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum IrOpName { Other, Raw, Neon }

impl Emitter {
    fn new(block: &IrBlock, features: CpuFeatures) -> Self {
        Self {
            code: Vec::new(),
            patches: Vec::new(),
            stubs: Vec::new(),
            pc_map: Vec::new(),
            features,
            flags_live: false,
            carry_inverted: false,
            cur_pc: block.pc_start,
            cur_op: IrOpName::Other,
        }
    }

    // ---- byte assembly -------------------------------------------------

    fn commit(&mut self, a: &mut CodeAssembler, specs: &[PatchSpec]) -> Result<usize, JitError> {
        let r = a.assemble_options(0, BlockEncoderOptions::RETURN_NEW_INSTRUCTION_OFFSETS)?;
        let base = self.code.len();
        self.code.extend_from_slice(&r.inner.code_buffer);
        for &(idx, target, kind, prefix) in specs {
            let insn_off = r
                .inner
                .new_instruction_offsets
                .get(idx)
                .copied()
                .ok_or(JitError::BadPatchOffset(idx))? as usize;
            let disp_off = base + insn_off + prefix;
            debug_assert!(
                if kind == 0 {
                    self.code[base + insn_off] == 0xE9
                } else {
                    self.code[base + insn_off] == 0x0F
                }
            );
            self.patches.push((disp_off, target, kind));
        }
        Ok(base)
    }

    /// A chained block is entered with the SysV ABI (`rdi`=state, `rsi`=ctx),
    /// so every external rel32 slot must restore those two arguments first.
    fn prep_tail_jump(&self, a: &mut CodeAssembler) -> Result<(), JitError> {
        a.mov(rdi, r15)?;
        a.mov(rsi, r14)?;
        Ok(())
    }

    fn push_far_branch(
        &self,
        a: &mut CodeAssembler,
        specs: &mut Vec<PatchSpec>,
        kind: u8,
        target: u64,
    ) -> Result<(), JitError> {
        let idx = a.instructions().len();
        let prefix = match kind {
            0 => { a.jmp(FAR)?; 1 }
            1 => { a.je(FAR)?; 2 }
            2 => { a.jne(FAR)?; 2 }
            _ => return Err(JitError::Unsupported("branch kind")),
        };
        specs.push((idx, target, kind, prefix));
        Ok(())
    }

    // ---- register helpers ----------------------------------------------

    fn load_reg(
        &self,
        a: &mut CodeAssembler,
        r: RegIndex,
        scratch: AsmRegister64,
    ) -> Result<AsmRegister64, JitError> {
        if r == 32 {
            // ADD/SUB and address operands use encoding 31 for SP, which the
            // decoder maps to this sentinel. SP is hot in rbp.
            a.mov(scratch, gs(OFF_SP))?;
            return Ok(scratch);
        }
        if r == 31 {
            // `mov reg, 0` zeroes without touching EFLAGS; `xor` would destroy
            // the lazy host flags when XZR is read by a flag-dead instruction.
            a.mov(scratch, 0u64)?;
            return Ok(scratch);
        }
        if r > 30 {
            return Err(JitError::InvalidRegister(r));
        }
        if let Some(h) = hot_reg(r) {
            if h != scratch {
                a.mov(scratch, h)?;
            }
        } else {
            a.mov(scratch, gs(CpuState::reg_offset(r)))?;
        }
        Ok(scratch)
    }

    fn store_reg(
        &self,
        a: &mut CodeAssembler,
        r: RegIndex,
        value: AsmRegister64,
    ) -> Result<(), JitError> {
        if r == 32 {
            // `add sp, ...` / `sub sp, ...` write the stack pointer, not XZR.
            a.mov(rbp, value)?;
            a.mov(gs(OFF_SP), value)?;
            return Ok(());
        }
        if r == 31 {
            return Ok(()); // writes to XZR are discarded
        }
        if r > 30 {
            return Err(JitError::InvalidRegister(r));
        }
        if let Some(h) = hot_reg(r) {
            if h != value {
                a.mov(h, value)?;
            }
        } else {
            a.mov(gs(CpuState::reg_offset(r)), value)?;
        }
        Ok(())
    }

    // ---- flags ---------------------------------------------------------

    fn spill_flags(&self, a: &mut CodeAssembler) -> Result<(), JitError> {
        // AL = OF (seto does not touch flags), AH = SF/ZF/AF/PF/CF (lahf).
        a.seto(al)?;
        a.lahf()?;
        a.and(eax, 0xffffu32)?; // mask garbage; flags die here
        a.mov(gs(OFF_EFLAGS), rax)?;
        // Keep PSTATE.NZCV in sync with every spill. Consumers such as CSET
        // leave `flags_live == false`, and the block epilogue or a later
        // `b.cond` then reads NZCV; without this update it saw the value from
        // block entry. flags_to_nzcv restores host EFLAGS from the image it
        // just wrote, so the caller still sees the guest flags live.
        self.flags_to_nzcv(a, self.carry_inverted)?;
        Ok(())
    }

    fn restore_flags(&self, a: &mut CodeAssembler) -> Result<(), JitError> {
        // `add cl,0x7f` sets OF iff original OF bit was 1 (0x7f+1 overflows
        // signed 8-bit). SAHF then restores SF/ZF/AF/PF/CF without touching OF.
        a.mov(rax, gs(OFF_EFLAGS))?;
        a.movzx(ecx, al)?;
        a.add(cl, 0x7fi32)?;
        a.sahf()?;
        Ok(())
    }

    fn begin_clobber(&mut self, a: &mut CodeAssembler) -> Result<bool, JitError> {
        if self.flags_live {
            self.spill_flags(a)?;
            self.flags_live = false;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    /// Make the guest NZCV visible to `set_cond`/`brcond_jcc`.
    ///
    /// A flag consumer (`CSET`, `CCMP`, ...) spills the live image and leaves
    /// `flags_live == false`; a later non-flag op may then clobber host EFLAGS.
    /// Reading NZCV back from `CpuState` is the only correct source at that
    /// point. Skipping it made the `b.eq` after `cset` in liblzma test stale
    /// flags, which corrupted the LZMA decoder state ("lzma error 9").
    fn restore_guest_flags(&mut self, a: &mut CodeAssembler) -> Result<(), JitError> {
        if self.flags_live {
            self.spill_flags(a)?;
            self.flags_live = false;
            self.restore_flags(a)?;
        } else {
            self.flags_from_nzcv(a, self.carry_inverted)?;
        }
        Ok(())
    }

    /// Spill live flags before an instruction that *becomes* the new NZCV.
    fn discard_flags(&mut self, a: &mut CodeAssembler) -> Result<(), JitError> {
        if self.flags_live {
            self.spill_flags(a)?;
            self.flags_live = false;
        }
        Ok(())
    }

    fn end_clobber(&mut self, a: &mut CodeAssembler, saved: bool) -> Result<(), JitError> {
        if saved {
            self.restore_flags(a)?;
            self.flags_live = true;
        }
        Ok(())
    }

    fn flags_from_nzcv(&self, a: &mut CodeAssembler, invert_c: bool) -> Result<(), JitError> {
        // Convert PSTATE.NZCV into an AH/AL flags image, then restore it.
        a.mov(eax, gs32(OFF_NZCV))?;
        a.mov(ecx, eax)?;
        a.and(ecx, 8u32)?;
        a.shl(ecx, 12u32)?; // N -> SF (AX bit15)
        a.mov(edx, eax)?;
        a.and(edx, 4u32)?;
        a.shl(edx, 12u32)?; // Z -> ZF (AX bit14)
        a.or(ecx, edx)?;
        a.mov(edx, eax)?;
        a.and(edx, 2u32)?;
        if invert_c { a.xor(edx, 2i32)?; } // ARM C == !x86 CF after SUB/CMP
        a.shl(edx, 7u32)?; // C -> CF (AX bit8)
        a.or(ecx, edx)?;
        a.and(eax, 1u32)?; // V stays in AL
        a.or(ecx, eax)?;
        a.mov(gs(OFF_EFLAGS), rcx)?;
        self.restore_flags(a)
    }

    fn flags_to_nzcv(&self, a: &mut CodeAssembler, invert_c: bool) -> Result<(), JitError> {
        a.mov(rax, gs(OFF_EFLAGS))?;
        a.mov(ecx, eax)?;
        a.and(ecx, 0x8000u32)?;
        a.shr(ecx, 12u32)?; // SF -> N
        a.mov(edx, eax)?;
        a.and(edx, 0x4000u32)?;
        a.shr(edx, 12u32)?; // ZF -> Z
        a.or(ecx, edx)?;
        a.mov(edx, eax)?;
        a.and(edx, 0x0100u32)?;
        a.shr(edx, 7u32)?; // CF -> C
        a.or(ecx, edx)?;
        a.and(eax, 1u32)?; // OF -> V
        a.or(ecx, eax)?;
        if invert_c { a.xor(ecx, 2i32)?; } // x86 CF -> ARM C inversion
        a.mov(gs32(OFF_NZCV), ecx)?;
        Ok(())
    }

    // ---- prologue / epilogue -------------------------------------------

    fn prologue(&mut self) -> Result<(), JitError> {
        let mut a = CodeAssembler::new(64)?;
        // The emitter uses callee-saved registers as guest state. Preserve them
        // across generated blocks so the Rust caller keeps its own values.
        for reg in [rbx, rbp, r12, r13, r14, r15] {
            a.push(reg)?;
        }
        a.mov(r15, rdi)?; // state
        a.mov(r14, rsi)?; // context
        self.flags_from_nzcv(&mut a, false)?;
        for i in 0..7u8 {
            a.mov(hot_reg(i).unwrap(), gs(CpuState::reg_offset(i)))?;
        }
        a.mov(rbp, gs(OFF_SP))?;
        self.flags_live = true;
        self.carry_inverted = false;
        self.commit(&mut a, &[])?;
        Ok(())
    }

    fn spill_all(&mut self, a: &mut CodeAssembler) -> Result<(), JitError> {
        for i in 0..7u8 {
            a.mov(gs(CpuState::reg_offset(i)), hot_reg(i).unwrap())?;
        }
        a.mov(gs(OFF_SP), rbp)?;
        if self.flags_live {
            self.spill_flags(a)?;
            self.flags_to_nzcv(a, self.carry_inverted)?;
        }
        self.flags_live = false;
        Ok(())
    }

    fn reload_all(&mut self, a: &mut CodeAssembler) -> Result<(), JitError> {
        // Carry polarity survives the round trip through CpuState.nzcv.
        self.flags_from_nzcv(a, self.carry_inverted)?;
        for i in 0..7u8 {
            a.mov(hot_reg(i).unwrap(), gs(CpuState::reg_offset(i)))?;
        }
        a.mov(rbp, gs(OFF_SP))?;
        self.flags_live = true;
        Ok(())
    }

    fn return_to_host(&self, a: &mut CodeAssembler) -> Result<(), JitError> {
        for reg in [r15, r14, r13, r12, rbp, rbx] {
            a.pop(reg)?;
        }
        a.ret()?;
        Ok(())
    }

    fn epilogue(&mut self, fallthrough: u64) -> Result<(), JitError> {
        let mut a = CodeAssembler::new(64)?;
        self.spill_all(&mut a)?;
        a.mov(rax, exit::BLOCK_END)?;
        a.mov(rdx, fallthrough)?;
        self.return_to_host(&mut a)?;
        self.commit(&mut a, &[])?;
        Ok(())
    }

    /// Emit one "exit with target pc" stub per recorded branch slot.
    fn emit_stubs(&mut self) -> Result<(), JitError> {
        let targets: Vec<u64> = self.patches.iter().map(|p| p.1).collect();
        for target in targets {
            let mut a = CodeAssembler::new(64)?;
            // A taken conditional branch reaches this stub *instead of* the
            // block epilogue. Without a spill here every hot guest register
            // and SP change made before the branch was lost on return to the
            // dispatcher, corrupting return values and LR for the next block.
            // spill_all already spills the flags and packs NZCV. Doing it
            // again here re-reads host EFLAGS after `and eax,0xffff` cleared
            // ZF/CF, so branch targets saw a stale flag image.
            self.spill_all(&mut a)?;
            a.mov(rdx, target)?;
            a.mov(rax, exit::BLOCK_END)?;
            self.return_to_host(&mut a)?;
            let off = self.commit(&mut a, &[])?;
            self.stubs.push((off, target));
        }
        // Local rel32 slots are position independent; patch them now so the
        // resulting bytes can be cached verbatim.
        let patches = self.patches.clone();
        for (disp_off, target, _) in patches {
            let stub_off = self.stubs.iter().find(|(_, t)| *t == target).map(|s| s.0)
                .ok_or(JitError::BadPatchOffset(disp_off))?;
            patch_rel32_local(&mut self.code, disp_off, stub_off)?;
        }
        Ok(())
    }

    // ---- helpers for common instruction shapes -------------------------

    fn exit_with(&self, a: &mut CodeAssembler, reason: u64, payload: u64) -> Result<(), JitError> {
        a.mov(rax, reason)?;
        a.mov(rdx, payload)?;
        self.return_to_host(a)?;
        Ok(())
    }

    /// Load a host helper address from the per-process table in `JitContext`.
    /// Cached native bytes then contain no PIE-relative absolute addresses.
    fn load_helper(&self, a: &mut CodeAssembler, helper_off: usize) -> Result<(), JitError> {
        a.mov(rax, ctx(CTX_HELPERS))?;
        a.mov(rax, helper_addr(helper_off))?;
        Ok(())
    }

    fn call_helper(&self, a: &mut CodeAssembler, ctx_off: usize) -> Result<(), JitError> {
        // SysV requires 16-byte alignment at the call site; on block entry
        // rsp%16==8 (the caller's CALL pushed a return address). RDI is
        // caller-saved and translator blocks keep GuestState there, so every
        // helper call must restore it before the next guest instruction.
        a.sub(rsp, 16i32)?;
        a.push(rdi)?;
        a.mov(rax, ctx(ctx_off))?;
        self.call_safe(a)?;
        a.pop(rdi)?;
        a.add(rsp, 16i32)?;
        Ok(())
    }

    fn set_cond(&self, a: &mut CodeAssembler, cond: Cond, inverted: bool) -> Result<(), JitError> {
        // Result in AL; never modifies flags.
        match cond {
            Cond::Eq => { a.sete(al)?; }
            Cond::Ne => { a.setne(al)?; }
            Cond::Cs => { if inverted { a.setnc(al)?; } else { a.setc(al)?; } }
            Cond::Cc => { if inverted { a.setc(al)?; } else { a.setnc(al)?; } }
            Cond::Mi => { a.sets(al)?; }
            Cond::Pl => { a.setns(al)?; }
            Cond::Vs => { a.seto(al)?; }
            Cond::Vc => { a.setno(al)?; }
            Cond::Ge => { a.setge(al)?; }
            Cond::Lt => { a.setl(al)?; }
            Cond::Gt => { a.setg(al)?; }
            Cond::Le => { a.setle(al)?; }
            Cond::Hi | Cond::Ls => {
                // CF=1 && ZF=0 has no single setcc. Compute with two setcc and
                // a local label; all used instructions leave flags untouched.
                let mut done = a.create_label();
                a.mov(al, if cond == Cond::Hi { 0i32 } else { 1i32 })?;
                if inverted {
                    // ARM C == !CF: Hi = CF=0 && ZF=0, Ls = CF=1 || ZF=1.
                    a.jc(done)?;
                    a.jz(done)?;
                } else {
                    // Hi = CF=1 && ZF=0: skip when CF=0 or ZF=1.  `jnz`
                    // here skipped exactly the ZF=0 case and made CSet.hi
                    // false whenever the carry was set (libzstd's
                    // ZSTD_isError inverted its error check).
                    a.jnc(done)?;
                    a.jz(done)?;
                }
                a.mov(al, if cond == Cond::Hi { 1i32 } else { 0i32 })?;
                a.set_label(&mut done)?;
                a.nop()?;
            }
            Cond::Al | Cond::Nv => { a.mov(al, 1i32)?; } // AArch64 NV == AL here
        }
        Ok(())
    }

    fn brcond_jcc(
        &mut self,
        a: &mut CodeAssembler,
        cond: Cond,
        inverted: bool,
        specs: &mut Vec<PatchSpec>,
        target: u64,
    ) -> Result<(), JitError> {
        // Emit a Jcc over the patch slot; false path starts after the slot.
        let mut skip = a.create_label();
        match cond {
            Cond::Eq => { a.jne(skip)?; }
            Cond::Ne => { a.je(skip)?; }
            Cond::Cs => { if inverted { a.jc(skip)?; } else { a.jnc(skip)?; } }
            Cond::Cc => { if inverted { a.jnc(skip)?; } else { a.jc(skip)?; } }
            Cond::Mi => { a.jns(skip)?; }
            Cond::Pl => { a.js(skip)?; }
            Cond::Vs => { a.jno(skip)?; }
            Cond::Vc => { a.jo(skip)?; }
            Cond::Ge => { a.jl(skip)?; }
            Cond::Lt => { a.jge(skip)?; }
            Cond::Gt => { a.jle(skip)?; }
            Cond::Le => { a.jg(skip)?; }
            Cond::Al | Cond::Nv => {}
            Cond::Hi | Cond::Ls => {
                if inverted {
                    // Hi: CF=0 && ZF=0.  Ls: CF=1 || ZF=1.
                    if cond == Cond::Hi {
                        a.jc(skip)?;
                        a.jz(skip)?;
                    } else {
                        let mut take = a.create_label();
                        a.jc(take)?;
                        a.jz(take)?;
                        a.jmp(skip)?;
                        a.set_label(&mut take)?;
                    }
                } else {
                    if cond == Cond::Hi {
                        // Hi: CF=1 && ZF=0 -> skip when CF=0 or ZF=1.
                        a.jnc(skip)?;
                        a.jz(skip)?;
                    } else {
                        let mut take = a.create_label();
                        a.jnc(take)?;
                        a.jz(take)?;
                        a.jmp(skip)?;
                        a.set_label(&mut take)?;
                    }
                }
            }
        }
        // Taken path: spill guest state (including NZCV) before leaving this
        // block. The false path keeps host flags untouched for later ops.
        let live_before = self.flags_live;
        let inverted_before = self.carry_inverted;
        self.spill_all(a)?;
        self.prep_tail_jump(a)?;
        self.push_far_branch(a, specs, 0, target)?;
        a.set_label(&mut skip)?;
        // iced cannot resolve a label that sits at the very end of an
        // assembler with no following instruction.
        a.nop()?;
        // The fallthrough path never clobbered host flags.
        self.flags_live = live_before;
        self.carry_inverted = inverted_before;
        Ok(())
    }

    // ---- indirect branch machinery -------------------------------------

    fn indirect_target(&self, a: &mut CodeAssembler, pc: u64, is_ret: bool, reg: RegIndex) -> Result<(), JitError> {
        // Result in rsi (second argument of the dispatch helper).
        if is_ret {
            // The software RAS is only a prediction. X30 is the architectural
            // return address; a signal frame, host thunk or longjmp can leave
            // a stale prediction on the stack. Using it unconditionally sent
            // the guest into arbitrary early-heap pointers.
            let mut use_reg = a.create_label();
            let mut have = a.create_label();
            // The RAS probe uses cmp/sub, which clobber the guest's live
            // EFLAGS. A `cmp` immediately before `ret` must still control a
            // `b.ne` in the caller after the block boundary, so save/restore
            // the flags around the prediction.
            a.pushfq()?;
            a.cmp(ctx(CTX_SRAS_SP), 0i32)?;
            a.je(use_reg)?;
            a.mov(rax, ctx(CTX_SRAS_SP))?;
            a.sub(rax, 1i32)?;
            a.mov(rdx, rax)?;
            a.shl(rax, 3u32)?;
            a.mov(rcx, qword_ptr(r14 + rax + CTX_SRAS as i32))?;
            a.cmp(rcx, gs(CpuState::reg_offset(30)))?;
            a.jne(use_reg)?;
            a.mov(ctx(CTX_SRAS_SP), rdx)?;
            a.mov(rsi, rcx)?;
            a.jmp(have)?;
            a.set_label(&mut use_reg)?;
            self.load_reg(a, reg, rsi)?;
            a.set_label(&mut have)?;
            a.popfq()?;
        } else {
            self.load_reg(a, reg, rsi)?;
        }
        // Pass the full 64-bit target to the Rust dispatcher: it tries the
        // exact address first and only then a top-byte-ignored form. Never
        // truncate to u32 here — 48-bit guest addresses must survive intact.
        let _ = pc;
        let _ = GUEST_TAG_BITS;
        Ok(())
    }

    fn indirect_dispatch(&self, mut a: &mut CodeAssembler) -> Result<(), JitError> {
        // Hot registers were spilled before this point, so rbx is free and
        // callee-saved: it survives the Rust dispatcher call and carries the
        // guest target on the miss path.
        a.mov(rbx, rsi)?;
        // Inline 1-of-2 target cache.
        let mut slow = a.create_label();
        let mut cached = a.create_label();
        a.cmp(rsi, qword_ptr(r14 + CTX_ICACHE_PC as i32))?;
        a.je(cached)?;
        a.cmp(rsi, qword_ptr(r14 + (CTX_ICACHE_PC + 8) as i32))?;
        a.jne(slow)?;
        a.set_label(&mut cached)?;
        let mut slot1 = a.create_label();
        a.cmp(rsi, qword_ptr(r14 + CTX_ICACHE_PC as i32))?;
        a.je(slot1)?;
        a.mov(rax, qword_ptr(r14 + (CTX_ICACHE_ADDR + 8) as i32))?;
        let mut jump = a.create_label();
        a.jmp(jump)?;
        a.set_label(&mut slot1)?;
        a.mov(rax, qword_ptr(r14 + CTX_ICACHE_ADDR as i32))?;
        a.set_label(&mut jump)?;
        // Never tail-call a null/stale icache entry.
        a.test(rax, rax)?;
        a.jz(slow)?;
        // Stash the state pointers in caller-saved registers before unwinding:
        // the pops restore this block's prologue values of r15/r14.
        a.mov(rdi, r15)?;
        a.mov(rsi, r14)?;
        self.unwind_frame(&mut a)?;
        a.jmp(rax)?;
        // Slow path: Rust dispatcher, then tail-call the resolved block.
        a.set_label(&mut slow)?;
        a.mov(rdi, r14)?; // ctx (rsi is the guest target)
        a.mov(rax, ctx(CTX_DISPATCH_FN))?;
        self.call_helper_at(a)?;
        let mut miss = a.create_label();
        a.test(rax, rax)?;
        a.jz(miss)?;
        a.mov(rdi, r15)?;
        a.mov(rsi, r14)?;
        self.unwind_frame(&mut a)?;
        a.jmp(rax)?;
        a.set_label(&mut miss)?;
        a.mov(rdx, rbx)?; // miss payload = guest target PC
        a.mov(rax, exit::MISS)?;
        self.return_to_host(a)?;
        Ok(())
    }

    /// Undo the six callee-saved pushes from `prologue` before a tail jump.
    /// A direct block chain uses `chain_trampoline` for this; an indirect
    /// jump resolves its target at runtime, so the unwind has to be inline.
    fn unwind_frame(&self, a: &mut CodeAssembler) -> Result<(), JitError> {
        for reg in [r15, r14, r13, r12, rbp, rbx] {
            a.pop(reg)?;
        }
        Ok(())
    }

    fn call_helper_at(&self, a: &mut CodeAssembler) -> Result<(), JitError> {
        self.call_safe(a)?;
        Ok(())
    }

    /// Call a host helper without losing guest X3-X6.
    ///
    /// Those registers live in the SysV caller-saved r8-r11, so any helper we
    /// call is free to destroy them. Saving them around the call keeps the
    /// guest register file intact; the 32-byte push keeps stack alignment.
    fn call_safe(&self, a: &mut CodeAssembler) -> Result<(), JitError> {
        // Block entry has rsp%16 == 8 (the host call pushed its return
        // address) and the prologue's six pushes keep it there. SysV wants
        // rsp%16 == 0 at the call, so the 8-byte pad belongs here. Helpers
        // using `movapd` to the stack faulted without it.
        a.sub(rsp, 8i32)?;
        a.push(r8)?;
        a.push(r9)?;
        a.push(r10)?;
        a.push(r11)?;
        a.call(rax)?;
        a.pop(r11)?;
        a.pop(r10)?;
        a.pop(r9)?;
        a.pop(r8)?;
        a.add(rsp, 8i32)?;
        Ok(())
    }

    // ---- one IR instruction --------------------------------------------

    fn emit_op(&mut self, op: &IrOp) -> Result<(), JitError> {
        let mut a = CodeAssembler::new(64)?;
        let mut specs: Vec<PatchSpec> = Vec::new();
        match op {
            IrOp::AddImm { rd, rn, imm, flags, wide } => {
                // Old flags are spilled but not restored when this op writes
                // them; the new CF/OF/SF/ZF become the live NZCV image.
                if flags.flags_written { self.discard_flags(&mut a)?; }
                self.load_reg(&mut a, *rn, rax)?;
                self.add_imm(&mut a, rax, *imm, flags, true, *wide)?;
                if !*wide { a.mov(eax, eax)?; }
                self.store_reg(&mut a, *rd, rax)?;
            }
            IrOp::SubImm { rd, rn, imm, flags, wide } => {
                if flags.flags_written { self.discard_flags(&mut a)?; }
                self.load_reg(&mut a, *rn, rax)?;
                // `imm` is the positive subtrahend; add_imm handles the sign.
                // Passing wrapping_neg() here double-negated the flags path.
                self.add_imm(&mut a, rax, *imm, flags, false, *wide)?;
                if !*wide { a.mov(eax, eax)?; }
                self.store_reg(&mut a, *rd, rax)?;
            }
            IrOp::AddReg { rd, rn, rm, flags, wide } => {
                if flags.flags_written { self.discard_flags(&mut a)?; }
                self.load_reg(&mut a, *rn, rax)?;
                self.load_reg(&mut a, *rm, rdx)?;
                if *wide {
                    if flags.flags_written {
                        a.add(rax, rdx)?;
                        self.flags_live = true;
                        self.carry_inverted = false;
                    } else {
                        a.lea(rax, rax + rdx)?;
                    }
                } else {
                    if flags.flags_written {
                        a.mov(eax, eax)?;
                        a.mov(edx, edx)?;
                        a.add(eax, edx)?;
                        self.flags_live = true;
                        self.carry_inverted = false;
                    } else {
                        a.mov(eax, eax)?;
                        a.lea(rax, rax + rdx)?;
                        a.mov(eax, eax)?;
                    }
                }
                self.store_reg(&mut a, *rd, rax)?;
            }
            IrOp::Madd { rd, rn, rm, ra, sf, sub } => {
                let saved = self.begin_clobber(&mut a)?;
                let x = self.load_reg(&mut a, *rn, rax)?;
                let y = self.load_reg(&mut a, *rm, rdx)?;
                let acc = self.load_reg(&mut a, *ra, rcx)?;
                a.mov(rax, x)?;
                a.mov(rdx, y)?;
                a.mov(rcx, acc)?;
                if *sf {
                    a.imul_2(rax, rdx)?;
                    if *sub {
                        // MSUB is ra - rn*rm, not rn*rm - ra. GNU-hash
                        // lookup relies on the remainder being positive.
                        a.sub(rcx, rax)?;
                        a.mov(rax, rcx)?;
                    } else {
                        a.add(rax, rcx)?;
                    }
                } else {
                    a.mov(eax, eax)?;
                    a.mov(edx, edx)?;
                    a.imul_2(eax, edx)?;
                    a.mov(eax, eax)?;
                    if *sub {
                        a.mov(ecx, ecx)?;
                        a.sub(ecx, eax)?;
                        a.mov(eax, ecx)?;
                    } else {
                        a.add(eax, ecx)?;
                    }
                    a.mov(eax, eax)?;
                }
                self.store_reg(&mut a, *rd, rax)?;
                self.end_clobber(&mut a, saved)?;
            }
            IrOp::AdcSbc { rd, rn, rm, sbc, wide } => {
                let saved = self.begin_clobber(&mut a)?;
                // x86 ADC wants CF == ARM C; x86 SBB wants CF == !ARM C
                // because CF is the borrow. This must be derived from the
                // incoming architectural C, not from whichever representation
                // the previous instruction happened to leave live: at a block
                // boundary the previous writer is unknown.
                self.flags_from_nzcv(&mut a, *sbc)?;
                let x = self.load_reg(&mut a, *rn, rax)?;
                let y = self.load_reg(&mut a, *rm, rdx)?;
                a.mov(rax, x)?;
                a.mov(rdx, y)?;
                if *wide {
                    if *sbc { a.sbb(rax, rdx)?; } else { a.adc(rax, rdx)?; }
                } else {
                    a.mov(eax, eax)?;
                    a.mov(edx, edx)?;
                    if *sbc { a.sbb(eax, edx)?; } else { a.adc(eax, edx)?; }
                    a.mov(eax, eax)?;
                }
                self.store_reg(&mut a, *rd, rax)?;
                self.flags_live = true;
                // ADC leaves ARM C equal to x86 CF; SBC leaves ARM C equal to
                // !CF because x86 CF is the borrow.
                self.carry_inverted = *sbc;
                let _ = saved;
            }
            IrOp::AddsRegShift { rd, rn, rm, amount, asr, sub, wide, shift_kind } => {
                let _ = asr;
                self.spill_all(&mut a)?;
                let x = self.load_reg(&mut a, *rn, rax)?;
                let y = self.load_reg(&mut a, *rm, rdx)?;
                a.mov(rax, x)?;
                a.mov(rdx, y)?;
                if !*wide { a.mov(eax, eax)?; a.mov(edx, edx)?; }
                match *shift_kind {
                    1 => a.shr(rdx, *amount)?,
                    2 => a.sar(rdx, *amount)?,
                    3 => a.ror(rdx, *amount)?,
                    _ => if *amount != 0 { a.shl(rdx, *amount)?; },
                }
                if *sub { a.sub(rax, rdx)?; } else { a.add(rax, rdx)?; }
                if !*wide { a.mov(eax, eax)?; }
                self.carry_inverted = *sub;
                self.flags_live = true;
                self.store_reg(&mut a, *rd, rax)?;
            }
            IrOp::AddRegShift { rd, rn, rm, amount, asr, sub, wide, shift_kind } => {
                // Spill the lazy flags before loading operands: `spill_flags`
                // clobbers rax/eax, which would destroy the left operand.
                // x86 shifts also write EFLAGS, so a flag-dead
                // `add xN, xM, lsl #k` must preserve the guest's flags just
                // like the SUB form does. Losing them here made ld.so's
                // following CSEL pick XZR instead of the GOT base.
                let saved = if *sub || *amount != 0 { self.begin_clobber(&mut a)? } else { false };
                let x = self.load_reg(&mut a, *rn, rax)?;
                let y = self.load_reg(&mut a, *rm, rdx)?;
                a.mov(rax, x)?;
                a.mov(rdx, y)?;
                if !*wide { a.mov(eax, eax)?; a.mov(edx, edx)?; }
                if *amount != 0 {
                    match *shift_kind {
                        1 => a.shr(rdx, *amount)?,
                        2 => a.sar(rdx, *amount)?,
                        3 => a.ror(rdx, *amount)?,
                        _ if *asr => a.sar(rdx, *amount)?,
                        _ => a.shl(rdx, *amount)?,
                    }
                }
                if *sub {
                    a.sub(rax, rdx)?;
                } else {
                    a.lea(rax, rax + rdx)?;
                }
                // AArch64 32-bit ops zero the upper half of the destination X
                // register; keeping stale high bits broke ld.so's DT_* index
                // normalization (`sub w0, w0, w4, asr #1`).
                if !*wide {
                    a.mov(eax, eax)?;
                }
                self.store_reg(&mut a, *rd, rax)?;
                if *sub || *amount != 0 {
                    self.end_clobber(&mut a, saved)?;
                }
            }
            IrOp::AddExtNarrow { rd, rn, rm, signed, width, amount, sub } => {
                let saved = if *sub || *amount != 0 { self.begin_clobber(&mut a)? } else { false };
                let x = self.load_reg(&mut a, *rn, rax)?;
                let y = self.load_reg(&mut a, *rm, rdx)?;
                a.mov(rax, x)?;
                a.mov(rdx, y)?;
                match *width {
                    8 => {
                        if *signed { a.movsx(rdx, dl)?; } else { a.movzx(rdx, dl)?; }
                    }
                    16 => {
                        if *signed { a.movsx(rdx, dx)?; } else { a.movzx(rdx, dx)?; }
                    }
                    _ => return Err(JitError::Unsupported("add extend narrow width")),
                }
                if *amount != 0 { a.shl(rdx, *amount)?; }
                if *sub { a.sub(rax, rdx)?; } else { a.lea(rax, rax + rdx)?; }
                self.store_reg(&mut a, *rd, rax)?;
                if *sub || *amount != 0 { self.end_clobber(&mut a, saved)?; }
            }
            IrOp::AddextFlags { rd, rn, rm, signed, narrow, amount, sub, wide } => {
                let saved = self.begin_clobber(&mut a)?;
                let x = self.load_reg(&mut a, *rn, rax)?;
                let y = self.load_reg(&mut a, *rm, rdx)?;
                a.mov(rax, x)?;
                a.mov(rdx, y)?;
                if *narrow { if *signed { a.movsxd(rdx, edx)?; } else { a.mov(edx, edx)?; } }
                if *amount != 0 { a.shl(rdx, *amount)?; }
                if !*wide { a.mov(eax, eax)?; a.mov(edx, edx)?; }
                if *sub { a.sub(rax, rdx)?; } else { a.add(rax, rdx)?; }
                if !*wide { a.mov(eax, eax)?; }
                self.store_reg(&mut a, *rd, rax)?;
                self.end_clobber(&mut a, saved)?;
            }
            IrOp::AddExt { rd, rn, rm, signed, narrow, amount, sub } => {
                let saved = if *sub || *amount != 0 { self.begin_clobber(&mut a)? } else { false };
                let x = self.load_reg(&mut a, *rn, rax)?;
                let y = self.load_reg(&mut a, *rm, rdx)?;
                a.mov(rax, x)?;
                a.mov(rdx, y)?;
                if *narrow {
                    if *signed {
                        a.movsxd(rdx, edx)?;
                    } else {
                        // UXTW: zero-extend the 32-bit W operand. Using the
                        // full 64-bit register here made glibc's negative
                        // DT_* indices wrap into bogus GOT addresses.
                        a.mov(edx, edx)?;
                    }
                }
                if *amount != 0 {
                    a.shl(rdx, *amount as u32)?;
                }
                if *sub {
                    a.sub(rax, rdx)?;
                } else {
                    a.lea(rax, rax + rdx)?;
                }
                self.store_reg(&mut a, *rd, rax)?;
                if *sub || *amount != 0 {
                    self.end_clobber(&mut a, saved)?;
                }
            }
            IrOp::SubReg { rd, rn, rm, flags, wide } => {
                let saved = self.begin_clobber(&mut a)?;
                self.load_reg(&mut a, *rn, rax)?;
                self.load_reg(&mut a, *rm, rdx)?;
                if *wide { a.sub(rax, rdx)?; }
                else { a.mov(eax, eax)?; a.mov(edx, edx)?; a.sub(eax, edx)?; }
                self.store_reg(&mut a, *rd, rax)?;
                if flags.flags_written {
                    self.flags_live = true;
                    self.carry_inverted = true;
                } else {
                    self.end_clobber(&mut a, saved)?;
                }
            }
            IrOp::And { rd, rn, rm, flags, wide, invert_rm } => {
                let saved = self.begin_clobber(&mut a)?;
                self.load_reg(&mut a, *rn, rax)?;
                self.load_reg(&mut a, *rm, rdx)?;
                if *invert_rm { a.not(rdx)?; }
                if *wide { a.and(rax, rdx)?; }
                else { a.mov(eax, eax)?; a.mov(edx, edx)?; a.and(eax, edx)?; }
                self.store_reg(&mut a, *rd, rax)?;
                if flags.flags_written { self.flags_live = true; self.carry_inverted = false; }
                else { self.end_clobber(&mut a, saved)?; }
            }
            IrOp::LogicalShift { op, rd, rn, rm, shift_kind, amount, flags, wide, invert_rm } => {
                let saved = self.begin_clobber(&mut a)?;
                self.load_reg(&mut a, *rn, rax)?;
                self.load_reg(&mut a, *rm, rdx)?;
                if !*wide { a.mov(eax, eax)?; a.mov(edx, edx)?; }
                if *amount != 0 {
                    match *shift_kind {
                        1 => a.shr(rdx, *amount)?,
                        2 => a.sar(rdx, *amount)?,
                        3 => a.ror(rdx, *amount)?,
                        _ => a.shl(rdx, *amount)?,
                    }
                }
                if *invert_rm { a.not(rdx)?; }
                if *wide {
                    match *op {
                        0 => a.and(rax, rdx)?,
                        1 => a.or(rax, rdx)?,
                        _ => a.xor(rax, rdx)?,
                    }
                } else {
                    a.mov(eax, eax)?;
                    a.mov(edx, edx)?;
                    match *op {
                        0 => a.and(eax, edx)?,
                        1 => a.or(eax, edx)?,
                        _ => a.xor(eax, edx)?,
                    }
                }
                self.store_reg(&mut a, *rd, rax)?;
                if flags.flags_written { self.flags_live = true; self.carry_inverted = false; }
                else { self.end_clobber(&mut a, saved)?; }
            }
            IrOp::TestImm { rn, imm, wide } => {
                // ANDS with Rd == XZR: the x86 AND sets SF/ZF and clears CF/OF,
                // which matches AArch64 ANDS-immediate for both widths.
                let _ = self.begin_clobber(&mut a)?;
                self.load_reg(&mut a, *rn, rax)?;
                if *wide {
                    // Full 64-bit logical immediate (e.g. tst x8,#0xfffe000000000003).
                    // Truncating to i32 silently dropped the high half and made
                    // `b.eq` take the wrong branch in Bun's string-tag check.
                    if let Ok(v) = i32::try_from(*imm as i64) {
                        a.and(rax, v)?;
                    } else {
                        a.mov(rcx, *imm as i64)?;
                        a.and(rax, rcx)?;
                    }
                } else {
                    a.and(eax, *imm as i32)?;
                }
                self.flags_live = true;
                self.carry_inverted = false;
            }
            IrOp::AndImm32 { rd, rn, imm, flags } => {
                let saved = self.begin_clobber(&mut a)?;
                self.load_reg(&mut a, *rn, rax)?;
                a.mov(eax, eax)?;
                a.and(eax, *imm as i32)?;
                self.store_reg(&mut a, *rd, rax)?;
                if flags.flags_written { self.flags_live = true; self.carry_inverted = false; }
                else { self.end_clobber(&mut a, saved)?; }
            }
            IrOp::AndImm { rd, rn, imm, flags } => {
                let saved = self.begin_clobber(&mut a)?;
                self.load_reg(&mut a, *rn, rax)?;
                // AArch64 logical immediates are zero-extended to 64 bits.
                // Passing the same value as i32 sign-extends 0xf0000000 to
                // 0xfffffffff0000000, which silently keeps stale high bits
                // in the ELF-hash loop and corrupts version hashes later.
                a.mov(rcx, *imm)?;
                a.and(rax, rcx)?;
                if *rd == 31 {
                    // Logical instructions encode SP as register 31.
                    a.mov(rbp, rax)?;
                    a.mov(gs(OFF_SP), rax)?;
                } else {
                    self.store_reg(&mut a, *rd, rax)?;
                }
                if flags.flags_written { self.flags_live = true; self.carry_inverted = false; }
                else { self.end_clobber(&mut a, saved)?; }
            }
            IrOp::Orr { rd, rn, rm, flags, wide, invert_rm } => {
                let saved = self.begin_clobber(&mut a)?;
                self.load_reg(&mut a, *rn, rax)?;
                self.load_reg(&mut a, *rm, rdx)?;
                if *invert_rm { a.not(rdx)?; }
                if *wide { a.or(rax, rdx)?; }
                else { a.mov(eax, eax)?; a.mov(edx, edx)?; a.or(eax, edx)?; }
                self.store_reg(&mut a, *rd, rax)?;
                if flags.flags_written { self.flags_live = true; self.carry_inverted = false; }
                else { self.end_clobber(&mut a, saved)?; }
            }
            IrOp::OrrImm { rd, rn, imm, sf, eor } => {
                let saved = self.begin_clobber(&mut a)?;
                self.load_reg(&mut a, *rn, rax)?;
                if *sf {
                    a.mov(rcx, *imm)?;
                    if *eor { a.xor(rax, rcx)?; } else { a.or(rax, rcx)?; }
                } else {
                    if *eor { a.xor(eax, *imm as i32)?; } else { a.or(eax, *imm as i32)?; }
                    a.mov(eax, eax)?;
                }
                self.store_reg(&mut a, *rd, rax)?;
                self.end_clobber(&mut a, saved)?;
            }
            IrOp::Eor { rd, rn, rm, flags, wide, invert_rm } => {
                let saved = self.begin_clobber(&mut a)?;
                self.load_reg(&mut a, *rn, rax)?;
                self.load_reg(&mut a, *rm, rdx)?;
                if *invert_rm { a.not(rdx)?; }
                if *wide { a.xor(rax, rdx)?; }
                else { a.mov(eax, eax)?; a.mov(edx, edx)?; a.xor(eax, edx)?; }
                self.store_reg(&mut a, *rd, rax)?;
                if flags.flags_written { self.flags_live = true; self.carry_inverted = false; }
                else { self.end_clobber(&mut a, saved)?; }
            }
            IrOp::Movn { rd, imm, wide } => {
                a.mov(rax, *imm)?;
                if !*wide { a.mov(eax, eax)?; }
                self.store_reg(&mut a, *rd, rax)?;
            }
            IrOp::Movz { rd, imm, shift, wide } => {
                a.mov(rax, (*imm as u64) << (*shift & 63))?;
                if !*wide { a.mov(eax, eax)?; }
                self.store_reg(&mut a, *rd, rax)?;
            }
            IrOp::Movk { rd, imm, shift, wide } => {
                // SHL/AND/OR below write host EFLAGS. Without preserving them
                // a CMP immediately before a CCMP loses its condition (the
                // second OSABI constant is built with MOVK between the two).
                let saved = self.begin_clobber(&mut a)?;
                let sh = (*shift & 63) as u32;
                self.load_reg(&mut a, *rd, rax)?;
                a.mov(rcx, (*imm as u64) << sh)?;
                a.mov(edx, 0xffffu32)?;
                a.shl(rdx, sh as u32)?;
                a.not(rdx)?;
                a.and(rax, rdx)?;
                a.or(rax, rcx)?;
                if !*wide { a.mov(eax, eax)?; }
                self.store_reg(&mut a, *rd, rax)?;
                self.end_clobber(&mut a, saved)?;
                // load_reg returns a *register*, not a value: for spilled regs
                // it already loaded into rax; for hot regs we must copy first.
                // Handled by `load_reg` callers above via `mov rax, src`.
            }
            IrOp::Bfxil { rd, rn, lsb, width, wide } => {
                // BFXIL takes `width` bits starting at *lsb of Rn and writes
                // them into the LOW `width` bits of Rd. The destination field
                // is therefore always [width-1:0], never [lsb+width-1:lsb].
                // Bun's `bfxil x0, x12, #56, #8` rebuilds a tagged value and
                // must keep the tag bits that live above bit 7.
                let d = self.load_reg(&mut a, *rd, rax)?;
                let sreg = self.load_reg(&mut a, *rn, rdx)?;
                a.mov(rax, d)?; a.mov(rdx, sreg)?;
                let field_mask = if *width >= 64 { u64::MAX } else { (1u64 << *width) - 1 };
                if field_mask != u64::MAX {
                    // Never use r15 here: it holds the guest state pointer
                    // across chained blocks. rcx/rsi are free scratch.
                    a.mov(rcx, !(field_mask as i64))?;
                    a.and(rax, rcx)?;              // keep Rd outside [width-1:0]
                }
                if *lsb != 0 {
                    a.shr(rdx, *lsb & 63)?;
                }
                if field_mask != u64::MAX {
                    a.mov(rsi, field_mask as i64)?;
                    a.and(rdx, rsi)?;
                }
                a.or(rax, rdx)?;
                if !*wide { a.mov(eax, eax)?; }
                self.store_reg(&mut a, *rd, rax)?;
            }
            IrOp::Ubfm { rd, rn, immr, imms, wide } => {
                let saved = self.begin_clobber(&mut a)?;
                self.load_reg(&mut a, *rn, rax)?;
                if !*wide {
                    a.mov(eax, eax)?;
                }
                let bits = if *imms < *immr {
                    *imms + 1
                } else {
                    *imms - *immr + 1
                };
                let mask = if bits >= 64 { u64::MAX } else { (1u64 << bits) - 1 };
                if *imms < *immr {
                    // Wrap-around form: mask the low bits *before* the left
                    // shift. Masking first in the extract form below would
                    // discard source bits that belong in the result.
                    a.mov(rcx, mask)?;
                    a.and(rax, rcx)?;
                    let width = if *wide { 64u32 } else { 32u32 };
                    a.shl(rax, width - *immr)?;
                } else {
                    if *immr != 0 {
                        a.shr(rax, *immr)?;
                    }
                    a.mov(rcx, mask)?;
                    a.and(rax, rcx)?;
                }
                if !*wide {
                    a.mov(eax, eax)?;
                }
                self.store_reg(&mut a, *rd, rax)?;
                self.end_clobber(&mut a, saved)?;
            }
            IrOp::Bfi { rd, rn, lsb, width, sf } => {
                let saved = self.begin_clobber(&mut a)?;
                // Read-modify-write the destination. Source bits are masked to
                // the field width and shifted into place; for the 32-bit form
                // truncating to 32 bits also zero-extends into the host reg.
                let dest = self.load_reg(&mut a, *rd, rax)?;
                let src = self.load_reg(&mut a, *rn, rdx)?;
                a.mov(rax, dest)?;
                a.mov(rdx, src)?;
                let field_mask = if *width == 64 {
                    u64::MAX
                } else {
                    (1u64 << *width) - 1
                };
                a.mov(rcx, field_mask)?;
                a.and(rdx, rcx)?;
                if *lsb != 0 {
                    a.shl(rdx, *lsb)?;
                }
                let keep = if *sf {
                    !(field_mask << *lsb)
                } else {
                    (!(field_mask << *lsb)) & 0xffff_ffff
                };
                a.mov(rcx, keep)?;
                a.and(rax, rcx)?;
                a.or(rax, rdx)?;
                if !*sf {
                    a.mov(eax, eax)?;
                }
                self.store_reg(&mut a, *rd, rax)?;
                self.end_clobber(&mut a, saved)?;
            }
            IrOp::ShiftReg { rd, rn, rm, kind, wide } => {
                // x86 variable shifts mask the count to 5/6 bits, exactly like
                // AArch64 W/X register shifts. They clobber EFLAGS, so spill.
                let saved = self.begin_clobber(&mut a)?;
                let x = self.load_reg(&mut a, *rn, rax)?;
                let y = self.load_reg(&mut a, *rm, rcx)?;
                a.mov(rax, x)?;
                a.mov(rcx, y)?;
                if *wide {
                    match *kind {
                        0 => a.shl(rax, cl)?,
                        1 => a.shr(rax, cl)?,
                        2 => a.sar(rax, cl)?,
                        _ => a.ror(rax, cl)?,
                    }
                } else {
                    a.mov(eax, eax)?;
                    a.mov(ecx, ecx)?;
                    match *kind {
                        0 => a.shl(eax, cl)?,
                        1 => a.shr(eax, cl)?,
                        2 => a.sar(eax, cl)?,
                        _ => a.ror(eax, cl)?,
                    }
                }
                self.store_reg(&mut a, *rd, rax)?;
                self.end_clobber(&mut a, saved)?;
            }
            IrOp::MulWide { rd, rn, rm, signed } => {
                let saved = self.begin_clobber(&mut a)?;
                self.load_reg(&mut a, *rn, rax)?;
                self.load_reg(&mut a, *rm, rcx)?;
                if *signed {
                    a.movsxd(rax, eax)?;
                    a.movsxd(rcx, ecx)?;
                } else {
                    a.mov(eax, eax)?;
                    a.mov(ecx, ecx)?;
                }
                a.imul_2(rax, rcx)?;
                self.store_reg(&mut a, *rd, rax)?;
                self.end_clobber(&mut a, saved)?;
            }
            IrOp::MulHigh { rd, rn, rm, signed, wide } => {
                let saved = self.begin_clobber(&mut a)?;
                let x = self.load_reg(&mut a, *rn, rax)?;
                let y = self.load_reg(&mut a, *rm, rcx)?;
                a.mov(rax, x)?;
                a.mov(rcx, y)?;
                if *wide {
                    // One-operand imul/mul produce the 128-bit product in
                    // RDX:RAX. The two-operand imul only returns the low half,
                    // so high-half extraction returned zero for signed values.
                    if *signed { a.imul(rcx)?; } else { a.mul(rcx)?; }
                    a.mov(rax, rdx)?;
                } else {
                    a.mov(eax, eax)?;
                    a.mov(ecx, ecx)?;
                    if *signed { a.imul(ecx)?; } else { a.mul(ecx)?; }
                    a.mov(eax, edx)?;
                }
                if !*wide { a.mov(eax, eax)?; }
                self.store_reg(&mut a, *rd, rax)?;
                self.end_clobber(&mut a, saved)?;
            }
            IrOp::DivReg { rd, rn, rm, signed, wide } => {
                // AArch64 UDIV/SDIV return 0 for divide-by-zero; x86 traps.
                let saved = self.begin_clobber(&mut a)?;
                let x = self.load_reg(&mut a, *rn, rax)?;
                let y = self.load_reg(&mut a, *rm, rcx)?;
                a.mov(rax, x)?;
                a.mov(rcx, y)?;
                if !*wide {
                    a.mov(eax, eax)?;
                    a.mov(ecx, ecx)?;
                }
                if *signed {
                    if *wide { a.cqo()?; } else { a.cdq()?; }
                } else if *wide {
                    a.xor(rdx, rdx)?;
                } else {
                    a.xor(edx, edx)?;
                }
                let mut zero = a.create_label();
                let mut done = a.create_label();
                if *wide { a.test(rcx, rcx)?; } else { a.test(ecx, ecx)?; }
                a.jz(zero)?;
                if *signed {
                    // SDIV of MIN / -1 wraps to MIN on AArch64, but x86 IDIV
                    // raises #DE. Leave RAX (already the dividend) as the
                    // result for that one case.
                    let mut normal = a.create_label();
                    let min = if *wide { i64::MIN as u64 } else { i32::MIN as u64 };
                    if *wide {
                        a.cmp(rcx, -1i32)?;
                        a.jne(normal)?;
                        a.mov(rdx, min)?;
                        a.cmp(rax, rdx)?;
                    } else {
                        a.cmp(ecx, -1i32)?;
                        a.jne(normal)?;
                        a.mov(edx, min as i32)?;
                        a.cmp(eax, edx)?;
                    }
                    a.jne(normal)?;
                    a.jmp(done)?;
                    a.set_label(&mut normal)?;
                    if *wide { a.idiv(rcx)?; } else { a.idiv(ecx)?; }
                } else if *wide {
                    a.div(rcx)?;
                } else {
                    a.div(ecx)?;
                }
                a.jmp(done)?;
                a.set_label(&mut zero)?;
                a.xor(rax, rax)?;
                a.set_label(&mut done)?;
                if !*wide { a.mov(eax, eax)?; }
                self.store_reg(&mut a, *rd, rax)?;
                self.end_clobber(&mut a, saved)?;
            }
            IrOp::Extr { rd, rn, rm, lsb, wide } => {
                // x86 SHRD is exactly EXTR: (Rm:Rn) >> lsb, with Rn feeding
                // the high half. `shrd rdx, rax, cl` leaves the result in RDX.
                let a_reg = self.load_reg(&mut a, *rn, rax)?;
                let b_reg = self.load_reg(&mut a, *rm, rdx)?;
                a.mov(rax, a_reg)?;
                a.mov(rdx, b_reg)?;
                a.mov(ecx, *lsb as i32)?;
                if *wide { a.shrd(rdx, rax, cl)?; } else { a.shrd(edx, eax, cl)?; }
                self.store_reg(&mut a, *rd, rdx)?;
            }
            IrOp::RorImm { rd, rn, amount, wide } => {
                let saved = self.begin_clobber(&mut a)?;
                let x = self.load_reg(&mut a, *rn, rax)?;
                a.mov(rax, x)?;
                if *wide {
                    a.ror(rax, (*amount % 64) as u32)?;
                } else {
                    a.mov(eax, eax)?;
                    a.ror(eax, (*amount % 32) as u32)?;
                    a.mov(eax, eax)?;
                }
                self.store_reg(&mut a, *rd, rax)?;
                self.end_clobber(&mut a, saved)?;
            }
            IrOp::Sbfm { rd, rn, immr, imms, wide } => {
                let saved = self.begin_clobber(&mut a)?;
                let x = self.load_reg(&mut a, *rn, rax)?;
                a.mov(rax, x)?;
                let bits = if *wide { 64u32 } else { 32u32 };
                let field = (*imms + 1).min(bits);
                if *immr != 0 { a.ror(rax, (*immr % bits) as u32)?; }
                if !*wide { a.mov(eax, eax)?; }
                let mask = if field >= bits { u64::MAX } else { (1u64 << field) - 1 };
                a.mov(rcx, mask)?;
                a.and(rax, rcx)?;
                let shift = bits - field;
                if shift != 0 {
                    if *wide { a.shl(rax, shift as u32)?; a.sar(rax, shift as u32)?; }
                    else { a.shl(eax, shift as u32)?; a.sar(eax, shift as u32)?; }
                }
                if !*wide { a.mov(eax, eax)?; }
                self.store_reg(&mut a, *rd, rax)?;
                self.end_clobber(&mut a, saved)?;
            }
            IrOp::Rbit { rd, rn, wide } => {
                let saved = self.begin_clobber(&mut a)?;
                let x = self.load_reg(&mut a, *rn, rax)?;
                a.mov(rax, x)?;
                let (m1, m2, m4) = if *wide {
                    (0x5555_5555_5555_5555u64, 0x3333_3333_3333_3333u64, 0x0f0f_0f0f_0f0f_0f0fu64)
                } else {
                    (0x5555_5555u64, 0x3333_3333u64, 0x0f0f_0f0fu64)
                };
                for (shift, mask) in [(1u32, m1), (2, m2), (4, m4)] {
                    a.mov(rdx, rax)?;
                    if *wide {
                        a.mov(rcx, mask)?;
                        a.shr(rax, shift)?;
                        a.and(rax, rcx)?;
                        a.and(rdx, rcx)?;
                        a.shl(rdx, shift)?;
                        a.or(rax, rdx)?;
                    } else {
                        a.mov(ecx, mask as u32)?;
                        a.shr(eax, shift)?;
                        a.and(eax, ecx)?;
                        a.and(edx, ecx)?;
                        a.shl(edx, shift)?;
                        a.or(eax, edx)?;
                    }
                }
                if *wide { a.bswap(rax)?; } else { a.bswap(eax)?; a.mov(eax, eax)?; }
                self.store_reg(&mut a, *rd, rax)?;
                self.end_clobber(&mut a, saved)?;
            }
            IrOp::Rev { rd, rn, kind, wide } => {
                let saved = self.begin_clobber(&mut a)?;
                let x = self.load_reg(&mut a, *rn, rax)?;
                a.mov(rax, x)?;
                match *kind {
                    0 => {
                        if *wide { a.bswap(rax)?; } else { a.bswap(eax)?; }
                    }
                    1 => {
                        let (mask_lo, mask_hi) = if *wide {
                            (0x00ff00ff00ff00ffu64, 0xff00ff00ff00ff00u64)
                        } else {
                            (0x00ff00ffu64, 0xff00ff00u64)
                        };
                        a.mov(rdx, rax)?;
                        a.mov(rcx, mask_lo)?;
                        a.and(rax, rcx)?;
                        a.shl(rax, 8u32)?;
                        a.mov(rcx, mask_hi)?;
                        a.and(rdx, rcx)?;
                        a.shr(rdx, 8u32)?;
                        a.or(rax, rdx)?;
                    }
                    _ => {
                        if *wide { a.bswap(rax)?; a.ror(rax, 32u32)?; }
                        else { a.bswap(eax)?; }
                    }
                }
                if !*wide { a.mov(eax, eax)?; }
                self.store_reg(&mut a, *rd, rax)?;
                self.end_clobber(&mut a, saved)?;
            }
            IrOp::Clz { rd, rn, wide } => {
                let saved = self.begin_clobber(&mut a)?;
                let x = self.load_reg(&mut a, *rn, rax)?;
                a.mov(rax, x)?;
                let mut nonzero = a.create_label();
                let mut done = a.create_label();
                if *wide {
                    a.mov(rcx, 63u64)?;
                    a.bsr(rdx, rax)?;
                } else {
                    a.mov(ecx, 31i32)?;
                    a.bsr(edx, eax)?;
                }
                a.jnz(nonzero)?;
                if *wide { a.mov(rcx, 64u64)?; } else { a.mov(ecx, 32i32)?; }
                a.jmp(done)?;
                a.set_label(&mut nonzero)?;
                if *wide { a.sub(rcx, rdx)?; } else { a.sub(ecx, edx)?; }
                a.set_label(&mut done)?;
                a.mov(rax, rcx)?;
                self.store_reg(&mut a, *rd, rax)?;
                self.end_clobber(&mut a, saved)?;
            }
            IrOp::LslImm { rd, rn, amount, wide } => {
                // x86 shifts always write EFLAGS; preserve lazy guest flags.
                let saved = self.begin_clobber(&mut a)?;
                self.load_reg(&mut a, *rn, rax)?;
                if *wide {
                    a.shl(rax, (*amount & 63) as u32)?;
                } else {
                    // AArch64 W-form shifts operate on the low 32 bits only.
                    a.mov(eax, eax)?;
                    a.shl(eax, (*amount & 31) as u32)?;
                    a.mov(eax, eax)?;
                }
                self.store_reg(&mut a, *rd, rax)?;
                self.end_clobber(&mut a, saved)?;
            }
            IrOp::LsrImm { rd, rn, amount, wide } => {
                let saved = self.begin_clobber(&mut a)?;
                self.load_reg(&mut a, *rn, rax)?;
                if *wide {
                    a.shr(rax, (*amount & 63) as u32)?;
                } else {
                    a.mov(eax, eax)?;
                    a.shr(eax, (*amount & 31) as u32)?;
                    a.mov(eax, eax)?;
                }
                self.store_reg(&mut a, *rd, rax)?;
                self.end_clobber(&mut a, saved)?;
            }
            IrOp::AsrImm { rd, rn, amount, wide } => {
                let saved = self.begin_clobber(&mut a)?;
                self.load_reg(&mut a, *rn, rax)?;
                if *wide {
                    a.sar(rax, (*amount & 63) as u32)?;
                } else {
                    a.mov(eax, eax)?;
                    a.sar(eax, (*amount & 31) as u32)?;
                    a.mov(eax, eax)?;
                }
                self.store_reg(&mut a, *rd, rax)?;
                self.end_clobber(&mut a, saved)?;
            }
            IrOp::Uxt { rd, rn, width } => {
                self.load_reg(&mut a, *rn, rax)?;
                match *width {
                    8 => { a.movzx(eax, al)?; }
                    16 => { a.movzx(eax, ax)?; }
                    32 => { a.mov(eax, eax)?; }
                    _ => return Err(JitError::Unsupported("Uxt width")),
                }
                self.store_reg(&mut a, *rd, rax)?;
            }
            IrOp::Sext { rd, rn, width } => {
                self.load_reg(&mut a, *rn, rax)?;
                match *width {
                    8 => { a.movsx(rax, al)?; }
                    16 => { a.movsx(rax, ax)?; }
                    32 => { a.movsxd(rax, eax)?; }
                    _ => return Err(JitError::Unsupported("Sext width")),
                }
                self.store_reg(&mut a, *rd, rax)?;
            }
            IrOp::Nop => {
                a.nop()?;
            }
            IrOp::IcIvau { rn } => {
                // The helper records the range; the dispatcher drops the
                // translated blocks before it runs guest code again.
                self.load_reg(&mut a, *rn, rdi)?;
                self.load_helper(&mut a, core::mem::offset_of!(HostHelpers, phoenix_ic_ivau))?;
                self.call_safe(&mut a)?;
            }
            IrOp::DcZva { rn } => {
                // DCZID_EL0.BS = 4, i.e. a 64-byte block. Align down and
                // write four zeroed vectors; DC ZVA never faults on alignment.
                let addr = self.load_reg(&mut a, *rn, rax)?;
                a.mov(rax, addr)?;
                a.and(rax, -64i32)?;
                a.pxor(xmm0, xmm0)?;
                for off in 0..4i32 {
                    a.movdqu(xmmword_ptr(rax + off * 16), xmm0)?;
                }
            }
            IrOp::CcmpImm { rn, imm, nzcv, cond, wide, negate } => {
                // Constant-building MOVK/SHL/AND/OR sequences clobber host
                // EFLAGS. Restore the guest flags before evaluating the
                // condition, exactly like CSEL does, or `ccmp x0, x1, #4,
                // ne` tests a stale ZF and rejects valid ELF headers.
                self.restore_guest_flags(&mut a)?;
                self.set_cond(&mut a, *cond, self.carry_inverted)?;
                a.movzx(ecx, al)?;
                let mut compare = a.create_label();
                let mut done = a.create_label();
                a.test(ecx, ecx)?;
                a.jnz(compare)?;
                a.mov(eax, *nzcv as u32)?;
                a.mov(gs32(OFF_NZCV), eax)?;
                self.flags_from_nzcv(&mut a, true)?;
                a.jmp(done)?;
                a.set_label(&mut compare)?;
                let v = self.load_reg(&mut a, *rn, rax)?;
                a.mov(rax, v)?;
                if *negate {
                    // CCMN is an addition: x86 ADD gives exactly ARM's
                    // carry/overflow for a non-subtracting operation.
                    if *wide {
                        a.add(rax, *imm as i32)?;
                    } else {
                        a.mov(eax, eax)?;
                        a.add(eax, *imm as i32)?;
                    }
                    self.carry_inverted = false;
                } else {
                    if *wide {
                        a.cmp(rax, *imm as i32)?;
                    } else {
                        a.cmp(eax, *imm as i32)?;
                    }
                    self.carry_inverted = true;
                }
                a.set_label(&mut done)?;
                a.nop()?;
                self.flags_live = true;
            }
            IrOp::CcmpReg { rn, rm, nzcv, cond, wide, negate } => {
                // Evaluate the condition from the live host flags (CMP/CCMP
                // leave an inverted carry), then compute the new guest NZCV in
                // a helper. Keep the helper's arguments in caller-saved regs
                // that are not hot guest-register caches: R8/R9 hold X3/X4.
                self.restore_guest_flags(&mut a)?;
                self.set_cond(&mut a, *cond, self.carry_inverted)?;
                a.movzx(ecx, al)?;
                if *wide { a.or(ecx, 2i32)?; }
                if *negate { a.or(ecx, 4i32)?; }
                let x = self.load_reg(&mut a, *rn, rax)?;
                let y = self.load_reg(&mut a, *rm, rdx)?;
                a.mov(rax, x)?;
                a.mov(rdx, y)?;
                if *negate { a.neg(rdx)?; }
                a.mov(rdi, rax)?;
                a.mov(rsi, rdx)?;
                a.mov(edx, *nzcv as i32)?;
                a.sub(rsp, 8i32)?;
                self.load_helper(&mut a, core::mem::offset_of!(HostHelpers, phoenix_ccmp_reg))?;
                self.call_safe(&mut a)?;
                a.add(rsp, 8i32)?;
                a.mov(gs32(OFF_NZCV), eax)?;
                self.flags_from_nzcv(&mut a, true)?;
                self.flags_live = true;
                self.carry_inverted = !*negate;
            }
            IrOp::Cmp { rn, rm, wide, shift_kind, amount, negate } => {
                self.discard_flags(&mut a)?;
                self.load_reg(&mut a, *rn, rax)?;
                let y = self.load_reg(&mut a, *rm, rdx)?;
                a.mov(rdx, y)?;
                if *amount != 0 {
                    match *shift_kind {
                        1 => a.shr(rdx, *amount)?,
                        2 => a.sar(rdx, *amount)?,
                        3 => a.ror(rdx, *amount)?,
                        _ => a.shl(rdx, *amount)?,
                    }
                }
                if !*wide { a.mov(eax, eax)?; a.mov(edx, edx)?; }
                if *negate {
                    // CMN: ADD yields ARM's carry (not borrow) and V.
                    if *wide { a.add(rax, rdx)?; } else { a.add(eax, edx)?; }
                    self.carry_inverted = false;
                } else {
                    if *wide { a.cmp(rax, rdx)?; } else { a.cmp(eax, edx)?; }
                    self.carry_inverted = true;
                }
                self.flags_live = true;
            }
            IrOp::CmpExt { rn, rm, signed, width, amount, wide, negate } => {
                self.discard_flags(&mut a)?;
                self.load_reg(&mut a, *rn, rax)?;
                self.load_reg(&mut a, *rm, rdx)?;
                match *width {
                    8 => {
                        if *signed { a.movsx(rdx, dl)?; } else { a.movzx(rdx, dl)?; }
                    }
                    16 => {
                        if *signed { a.movsx(rdx, dx)?; } else { a.movzx(rdx, dx)?; }
                    }
                    32 => {
                        if *signed { a.movsxd(rdx, edx)?; } else { a.mov(edx, edx)?; }
                    }
                    64 => {}
                    _ => return Err(JitError::Unsupported("cmp extend width")),
                }
                if *amount != 0 { a.shl(rdx, *amount)?; }
                if !*wide { a.mov(eax, eax)?; a.mov(edx, edx)?; }
                if *negate {
                    if *wide { a.add(rax, rdx)?; } else { a.add(eax, edx)?; }
                    self.carry_inverted = false;
                } else {
                    if *wide { a.cmp(rax, rdx)?; } else { a.cmp(eax, edx)?; }
                    self.carry_inverted = true;
                }
                self.flags_live = true;
            }
            IrOp::Csel { rd, rn, rm, cond } => {
                // begin_clobber spills live flags, and its `and eax,0xffff`
                // destroys the host ZF. set_cond must read the *guest* flags,
                // so restore them from the saved image before evaluating the
                // condition. Do this before loading operands: restore_flags
                // clobbers rax/rdx via eax/edx.
                let saved = self.flags_live;
                self.restore_guest_flags(&mut a)?;
                self.set_cond(&mut a, *cond, self.carry_inverted)?;
                // set_cond writes AL. Latch the condition into ECX *before*
                // loading Xn into RAX, otherwise the low byte of Xn is
                // overwritten (bias 0x7fff...3000 became ...3001).
                a.movzx(ecx, al)?;
                let x = self.load_reg(&mut a, *rn, rax)?;
                let y = self.load_reg(&mut a, *rm, rdx)?;
                a.mov(rax, x)?;
                a.mov(rdx, y)?;
                a.test(ecx, ecx)?;
                // ECX = 1 when the condition is TRUE, so keep Xn on true and
                // select Xm only on false.
                a.cmove(rax, rdx)?;
                self.store_reg(&mut a, *rd, rax)?;
                self.end_clobber(&mut a, saved)?;
            }
            IrOp::CsInc { rd, rn, rm, cond, kind } => {
                // Same as Csel: restore the guest flags before set_cond reads
                // them, otherwise the spilled `and eax,0xffff` makes every
                // condition look true. Restore before operand loads (eax/edx).
                let saved = self.flags_live;
                self.restore_guest_flags(&mut a)?;
                // Evaluate the condition before loading Xn: set_cond writes
                // AL and would corrupt the low byte of the operand in RAX.
                self.set_cond(&mut a, *cond, self.carry_inverted)?;
                a.movzx(ecx, al)?;
                let x = self.load_reg(&mut a, *rn, rax)?;
                let y = self.load_reg(&mut a, *rm, rdx)?;
                a.mov(rax, x)?;
                a.mov(rdx, y)?;
                match *kind {
                    0 => { a.add(rdx, 1i32)?; }
                    1 => { a.not(rdx)?; }
                    _ => { a.neg(rdx)?; }
                }
                a.test(rcx, rcx)?;
                // rcx = condition (NE when true): keep Xn on true, transformed
                // Xm on false.
                a.cmove(rax, rdx)?;
                self.store_reg(&mut a, *rd, rax)?;
                self.end_clobber(&mut a, saved)?;
            }
            IrOp::Cset { rd, cond } => {
                self.restore_guest_flags(&mut a)?;
                self.set_cond(&mut a, *cond, self.carry_inverted)?;
                a.movzx(rax, al)?;
                self.store_reg(&mut a, *rd, rax)?;
            }
            IrOp::Csetm { rd, cond, wide } => {
                self.restore_guest_flags(&mut a)?;
                self.set_cond(&mut a, *cond, self.carry_inverted)?;
                a.movzx(rax, al)?; // 1 when the condition holds
                a.neg(rax)?;      // CSETM: all ones, zero-extended for W
                if !wide { a.mov(eax, eax)?; }
                self.store_reg(&mut a, *rd, rax)?;
            }
            IrOp::Load { rt, base, disp, size, signed } => {
                let b = self.load_reg(&mut a, *base, rdx)?;
                a.mov(rdx, b)?;
                load_mem(&mut a, rax, rdx, *disp, *size, *signed)?;
                self.store_reg(&mut a, *rt, rax)?;
            }
            IrOp::LoadLiteral { rt, target, size, signed } => {
                a.mov(rax, *target)?;
                load_mem(&mut a, rax, rax, 0, *size, *signed)?;
                self.store_reg(&mut a, *rt, rax)?;
            }
            IrOp::LoadS32 { rt, base, disp, size } => {
                let b = self.load_reg(&mut a, *base, rdx)?;
                a.mov(rdx, b)?;
                match size {
                    1 => a.movsx(eax, byte_ptr(rdx + *disp))?,
                    2 => a.movsx(eax, word_ptr(rdx + *disp))?,
                    _ => return Err(JitError::Unsupported("load signed 32 width")),
                }
                self.store_reg(&mut a, *rt, rax)?;
            }
            IrOp::LoadS32RegOff { rt, base, index, size, extend, amount } => {
                let b = self.load_reg(&mut a, *base, rdx)?;
                let i = self.load_reg(&mut a, *index, rcx)?;
                a.mov(rdx, b)?;
                a.mov(rcx, i)?;
                extend_index(&mut a, *extend, *amount)?;
                a.lea(rdx, rdx + rcx)?;
                match *size {
                    1 => a.movsx(eax, byte_ptr(rdx))?,
                    2 => a.movsx(eax, word_ptr(rdx))?,
                    _ => return Err(JitError::Unsupported("load signed 32 reg-off width")),
                }
                self.store_reg(&mut a, *rt, rax)?;
            }
            IrOp::LoadPost { rt, base, disp, size, signed } => {
                // The post-index `add` writes EFLAGS; keep lazy flags intact.
                let saved = self.begin_clobber(&mut a)?;
                let b = self.load_reg(&mut a, *base, rdx)?;
                a.mov(rdx, b)?;
                load_mem(&mut a, rax, rdx, 0, *size, *signed)?;
                self.store_reg(&mut a, *rt, rax)?;
                // Post-index: advance the base after the access.
                if *base == 31 {
                    a.mov(rbp, gs(OFF_SP))?;
                    a.add(rbp, *disp as i32)?;
                    a.mov(gs(OFF_SP), rbp)?;
                } else {
                    self.load_reg(&mut a, *base, rcx)?;
                    a.add(rcx, *disp as i32)?;
                    self.store_reg(&mut a, *base, rcx)?;
                }
                self.end_clobber(&mut a, saved)?;
            }
            IrOp::LoadPre { rt, base, disp, size, signed } => {
                let b = self.load_reg(&mut a, *base, rdx)?;
                a.mov(rdx, b)?;
                a.lea(rdx, qword_ptr(rdx + *disp as i32))?;
                self.store_reg(&mut a, *base, rdx)?;
                load_mem(&mut a, rax, rdx, 0, *size, *signed)?;
                self.store_reg(&mut a, *rt, rax)?;
            }
            IrOp::StorePre { rt, base, disp, size } => {
                let v = self.load_reg(&mut a, *rt, rax)?;
                let b = self.load_reg(&mut a, *base, rdx)?;
                a.mov(rax, v)?;
                a.mov(rdx, b)?;
                a.lea(rdx, qword_ptr(rdx + *disp as i32))?;
                self.store_reg(&mut a, *base, rdx)?;
                store_mem(&mut a, rdx, 0, rax, *size)?;
            }
            IrOp::StorePost { rt, base, disp, size } => {
                let v = self.load_reg(&mut a, *rt, rax)?;
                let b = self.load_reg(&mut a, *base, rdx)?;
                a.mov(rax, v)?;
                a.mov(rdx, b)?;
                store_mem(&mut a, rdx, 0, rax, *size)?;
                a.lea(rsi, qword_ptr(rdx + *disp as i32))?;
                self.store_reg(&mut a, *base, rsi)?;
            }
            IrOp::LoadRegOff { rt, base, index, size, signed, extend, amount } => {
                let b = self.load_reg(&mut a, *base, rdx)?;
                let i = self.load_reg(&mut a, *index, rcx)?;
                a.mov(rdx, b)?;
                a.mov(rcx, i)?;
                // Scaling the index uses SHL, which clobbers EFLAGS. AArch64
                // `ldr [Xn, Xm, lsl #k]` does not, and a following BCond reads
                // the flags set by an earlier CMP in the same block.
                let preserve = self.flags_live;
                if preserve { a.pushfq()?; }
                extend_index(&mut a, *extend, *amount)?;
                a.lea(rdx, rdx + rcx)?;
                if preserve { a.popfq()?; }
                load_mem(&mut a, rax, rdx, 0, *size, *signed)?;
                self.store_reg(&mut a, *rt, rax)?;
            }
            IrOp::StoreRegOff { rt, base, index, size, extend, amount } => {
                let b = self.load_reg(&mut a, *base, rdx)?;
                let i = self.load_reg(&mut a, *index, rcx)?;
                let v = self.load_reg(&mut a, *rt, rax)?;
                a.mov(rdx, b)?;
                a.mov(rcx, i)?;
                a.mov(rax, v)?;
                let preserve = self.flags_live;
                if preserve { a.pushfq()?; }
                extend_index(&mut a, *extend, *amount)?;
                a.lea(rdx, rdx + rcx)?;
                if preserve { a.popfq()?; }
                store_mem(&mut a, rdx, 0, rax, *size)?;
            }
            IrOp::Store { rt, base, disp, size } => {
                let b = self.load_reg(&mut a, *base, rdx)?;
                let v = self.load_reg(&mut a, *rt, rax)?;
                a.mov(rdx, b)?;
                a.mov(rax, v)?;
                store_mem(&mut a, rdx, *disp, rax, *size)?;
            }
            IrOp::LoadPairSw { rt, rt2, base, disp } => {
                let b = self.load_reg(&mut a, *base, rdx)?;
                a.mov(rdx, b)?;
                a.movsxd(rax, dword_ptr(rdx + *disp))?;
                self.store_reg(&mut a, *rt, rax)?;
                a.movsxd(rax, dword_ptr(rdx + *disp + 4i64))?;
                self.store_reg(&mut a, *rt2, rax)?;
            }
            IrOp::LoadPair { rt, rt2, base, disp, size } => {
                let b = self.load_reg(&mut a, *base, rdx)?;
                a.mov(rdx, b)?;
                if *size == 4 {
                    a.mov(eax, dword_ptr(rdx + *disp))?;
                    a.mov(ecx, dword_ptr(rdx + *disp + 4i64))?;
                } else {
                    a.mov(rax, qword_ptr(rdx + *disp))?;
                    a.mov(rcx, qword_ptr(rdx + *disp + 8i64))?;
                }
                self.store_reg(&mut a, *rt, rax)?;
                self.store_reg(&mut a, *rt2, rcx)?;
            }
            IrOp::StorePair { rt, rt2, base, disp, size } => {
                let b = self.load_reg(&mut a, *base, rdx)?;
                let v = self.load_reg(&mut a, *rt, rax)?;
                let v2 = self.load_reg(&mut a, *rt2, rcx)?;
                a.mov(rdx, b)?;
                a.mov(rax, v)?;
                a.mov(rcx, v2)?;
                if *size == 4 {
                    a.mov(dword_ptr(rdx + *disp), eax)?;
                    a.mov(dword_ptr(rdx + *disp + 4i64), ecx)?;
                } else {
                    a.mov(qword_ptr(rdx + *disp), rax)?;
                    a.mov(qword_ptr(rdx + *disp + 8i64), rcx)?;
                }
            }
            IrOp::StorePairPre { rt, rt2, base, disp, size } => {
                // Snapshot the stored values before the base writeback, in
                // case the base is also one of the stored registers.
                let v = self.load_reg(&mut a, *rt, rax)?;
                let v2 = self.load_reg(&mut a, *rt2, rcx)?;
                let b = self.load_reg(&mut a, *base, rdx)?;
                a.mov(rax, v)?;
                a.mov(rcx, v2)?;
                a.mov(rdx, b)?;
                a.lea(rdx, qword_ptr(rdx + *disp as i32))?;
                self.store_reg(&mut a, *base, rdx)?;
                if *size == 4 {
                    a.mov(dword_ptr(rdx), eax)?;
                    a.mov(dword_ptr(rdx + 4i64), ecx)?;
                } else {
                    a.mov(qword_ptr(rdx), rax)?;
                    a.mov(qword_ptr(rdx + 8i64), rcx)?;
                }
            }
            IrOp::LoadPairPre { rt, rt2, base, disp, size } => {
                let b = self.load_reg(&mut a, *base, rdx)?;
                a.mov(rdx, b)?;
                a.lea(rdx, qword_ptr(rdx + *disp as i32))?;
                self.store_reg(&mut a, *base, rdx)?;
                if *size == 4 {
                    a.mov(eax, dword_ptr(rdx))?;
                    a.mov(ecx, dword_ptr(rdx + 4i64))?;
                } else {
                    a.mov(rax, qword_ptr(rdx))?;
                    a.mov(rcx, qword_ptr(rdx + 8i64))?;
                }
                self.store_reg(&mut a, *rt, rax)?;
                self.store_reg(&mut a, *rt2, rcx)?;
            }
            IrOp::StorePairPost { rt, rt2, base, disp, size } => {
                let v = self.load_reg(&mut a, *rt, rax)?;
                let v2 = self.load_reg(&mut a, *rt2, rcx)?;
                let b = self.load_reg(&mut a, *base, rdx)?;
                a.mov(rax, v)?;
                a.mov(rcx, v2)?;
                a.mov(rdx, b)?;
                if *size == 4 {
                    a.mov(dword_ptr(rdx), eax)?;
                    a.mov(dword_ptr(rdx + 4i64), ecx)?;
                } else {
                    a.mov(qword_ptr(rdx), rax)?;
                    a.mov(qword_ptr(rdx + 8i64), rcx)?;
                }
                a.lea(rsi, qword_ptr(rdx + *disp as i32))?;
                self.store_reg(&mut a, *base, rsi)?;
            }
            IrOp::LoadPairPost { rt, rt2, base, disp, size } => {
                let b = self.load_reg(&mut a, *base, rdx)?;
                a.mov(rdx, b)?;
                if *size == 4 {
                    a.mov(eax, dword_ptr(rdx))?;
                    a.mov(ecx, dword_ptr(rdx + 4i64))?;
                } else {
                    a.mov(rax, qword_ptr(rdx))?;
                    a.mov(rcx, qword_ptr(rdx + 8i64))?;
                }
                self.store_reg(&mut a, *rt, rax)?;
                self.store_reg(&mut a, *rt2, rcx)?;
                a.lea(rsi, qword_ptr(rdx + *disp as i32))?;
                self.store_reg(&mut a, *base, rsi)?;
            }
            IrOp::Adr { rd, target } => {
                a.mov(rax, *target)?;
                self.store_reg(&mut a, *rd, rax)?;
            }
            IrOp::Br { target } => {
                self.spill_all(&mut a)?;
                self.prep_tail_jump(&mut a)?;
                self.push_far_branch(&mut a, &mut specs, 0, *target)?;
            }
            IrOp::Bl { target } => {
                // Guest LR (X30) and the software RAS both receive PC+4.
                let ret_pc = self.cur_pc + 4;
                self.spill_all(&mut a)?;
                self.push_ras(&mut a, ret_pc)?;
                a.mov(rax, ret_pc)?;
                a.mov(gs(CpuState::reg_offset(30)), rax)?;
                self.prep_tail_jump(&mut a)?;
                self.push_far_branch(&mut a, &mut specs, 0, *target)?;
            }
            IrOp::BR { rn } => {
                // `br Xn` is a tail call (or a return through a register), never
                // a call that comes back. Any RAS entries pushed by this frame
                // belong to calls that will now never return — longjmp is the
                // classic case. Leaving them makes the next guest `ret` pop a
                // stale PC instead of the real X30 and sends execution into a
                // half-executed function.
                self.clear_ras(&mut a)?;
                self.spill_all(&mut a)?;
                self.indirect_target(&mut a, self.cur_pc + 4, false, *rn)?;
                self.indirect_dispatch(&mut a)?;
            }
            IrOp::Blr { rn } => {
                self.spill_all(&mut a)?;
                let ret_pc = self.cur_pc + 4;
                self.push_ras(&mut a, ret_pc)?;
                a.mov(rax, ret_pc)?;
                a.mov(gs(CpuState::reg_offset(30)), rax)?;
                self.indirect_target(&mut a, ret_pc, false, *rn)?;
                self.indirect_dispatch(&mut a)?;
            }
            IrOp::Ret { rn } => {
                self.spill_all(&mut a)?;
                self.indirect_target(&mut a, self.cur_pc + 4, true, *rn)?;
                self.indirect_dispatch(&mut a)?;
            }
            IrOp::CBz { rn, target, nonzero } => {
                let saved = self.begin_clobber(&mut a)?;
                if saved { self.flags_to_nzcv(&mut a, self.carry_inverted)?; }
                self.load_reg(&mut a, *rn, rax)?;
                a.test(rax, rax)?;
                let mut skip = a.create_label();
                if *nonzero { a.jz(skip)?; } else { a.jnz(skip)?; }
                self.spill_all(&mut a)?;
                self.prep_tail_jump(&mut a)?;
                self.push_far_branch(&mut a, &mut specs, 0, *target)?;
                a.set_label(&mut skip)?;
                a.nop()?; // label must have a following instruction in iced
                self.end_clobber(&mut a, saved)?;
            }
            IrOp::TBz { rn, bit, target, nonzero } => {
                let saved = self.begin_clobber(&mut a)?;
                if saved { self.flags_to_nzcv(&mut a, self.carry_inverted)?; }
                self.load_reg(&mut a, *rn, rax)?;
                a.bt(rax, (*bit & 63) as u32)?;
                // CF = selected bit; BT leaves other flags undefined, so the
                // old NZCV must be synced before it is destroyed.
                let mut skip = a.create_label();
                if *nonzero { a.jnc(skip)?; } else { a.jc(skip)?; }
                self.spill_all(&mut a)?;
                self.prep_tail_jump(&mut a)?;
                self.push_far_branch(&mut a, &mut specs, 0, *target)?;
                a.set_label(&mut skip)?;
                a.nop()?; // label must have a following instruction in iced
                self.end_clobber(&mut a, saved)?;
            }
            IrOp::BCond { cond, target } => {
                self.restore_guest_flags(&mut a)?;
                self.brcond_jcc(&mut a, *cond, self.carry_inverted, &mut specs, *target)?;
            }
            IrOp::Svc { imm } => {
                self.spill_all(&mut a)?;
                // Publish the instruction after the SVC *before* the helper
                // call. A guest signal raised from inside a syscall builds its
                // frame from CpuState.pc; publishing afterwards resumed at the
                // SVC itself and re-executed abort forever.
                a.mov(rax, self.cur_pc.wrapping_add(4))?;
                a.mov(gs(OFF_PC), rax)?;
                a.mov(rdi, r15)?;
                // AArch64 Linux takes the syscall number from X8, not from the
                // SVC immediate (which is zero for the normal syscall path).
                a.mov(rsi, gs(CpuState::reg_offset(8)))?;
                self.call_helper(&mut a, CTX_SYSCALL_FN)?;
                a.mov(gs(CpuState::reg_offset(0)), rax)?; // X0 = return value
                self.reload_all(&mut a)?; // rbx is reloaded with guest X0
                let reason = exit::SVC | ((*imm as u64) << 32);
                // ExitInfo.rdx must carry the syscall result as well: the
                // constant 0 here used to make ExitReason::Svc.ret always 0.
                a.mov(rdx, rbx)?;
                a.mov(rax, reason)?;
                self.return_to_host(&mut a)?;
            }
            IrOp::Mrs { rt, sysreg } => {
                match sysreg {
                    SysReg::TpidrEl0 => { a.mov(rax, gs(OFF_TPIDR))?; }
                    SysReg::TpidrroEl0 => { a.mov(rax, 0u64)?; }
                    SysReg::CntvctEl0 => { a.mov(rax, gs(OFF_CNTVCT))?; }
                    SysReg::CntfrqEl0 => { a.mov(rax, 19_200_000u64)?; }
                    // qemu-aarch64's CTR_EL0: 64-byte DminLine, 4-byte IminLine.
                    SysReg::CtrEl0 => { a.mov(rax, 0x8003_8003u64)?; }
                    SysReg::Nzcv => {
                        if self.flags_live { self.spill_flags(&mut a)?; self.flags_live = false; }
                        self.flags_to_nzcv(&mut a, self.carry_inverted)?;
                        a.mov(rax, gs32(OFF_NZCV))?;
                    }
                    SysReg::Fpcr => { a.mov(rax, gs32(OFF_FPCR))?; }
                    SysReg::Fpsr => { a.mov(rax, gs32(OFF_FPSR))?; }
                    // qemu-aarch64 reports BS=7 (no advertised DC ZVA).
                    // The service still executes DC ZVA if a guest issues it.
                    SysReg::DczidEl0 => { a.mov(rax, 4u64)?; }
                    SysReg::Other(_) => { a.mov(rax, 0u64)?; }
                }
                self.store_reg(&mut a, *rt, rax)?;
            }
            IrOp::Msr { sysreg, rn } => {
                let v = self.load_reg(&mut a, *rn, rax)?;
                a.mov(rax, v)?;
                match sysreg {
                    SysReg::TpidrEl0 => { a.mov(gs(OFF_TPIDR), rax)?; }
                    SysReg::CntvctEl0 => { a.mov(gs(OFF_CNTVCT), rax)?; }
                    SysReg::Nzcv => {
                        a.mov(gs32(OFF_NZCV), eax)?;
                        self.flags_from_nzcv(&mut a, false)?;
                        self.flags_live = true;
                        self.carry_inverted = false;
                    }
                    SysReg::Fpcr => { a.mov(gs32(OFF_FPCR), eax)?; }
                    SysReg::Fpsr => { a.mov(gs32(OFF_FPSR), eax)?; }
                    SysReg::TpidrroEl0 | SysReg::CntfrqEl0 | SysReg::CtrEl0 | SysReg::DczidEl0 | SysReg::Other(_) => {}
                }
            }
            IrOp::Barrier { kind } => {
                let saved = self.begin_clobber(&mut a)?;
                match kind {
                    BarrierKind::DmbIshLd | BarrierKind::DmbIshSt | BarrierKind::Isb => {
                        // x86 TSO already orders loads / stores; ISB is a
                        // compiler barrier in generated code.
                    }
                    BarrierKind::DmbIsh | BarrierKind::DmbSy | BarrierKind::DsbSy => {
                        a.lock().or(qword_ptr(rsp), 0i32)?; // StoreLoad fence
                    }
                }
                self.end_clobber(&mut a, saved)?;
            }
            IrOp::Brk { imm } => {
                self.spill_all(&mut a)?;
                self.exit_with(&mut a, exit::BRK | ((*imm as u64) << 32), *imm as u64)?;
            }
            IrOp::Hlt { imm } => {
                self.spill_all(&mut a)?;
                self.exit_with(&mut a, exit::HLT | ((*imm as u64) << 32), *imm as u64)?;
            }
            IrOp::Signal { signo } => {
                // Exit at the trapping instruction with the signal pending:
                // the dispatcher synthesizes the guest frame from CpuState and
                // runs the guest handler, which owns the resume PC.
                self.spill_all(&mut a)?;
                a.mov(eax, *signo as u32)?;
                a.mov(gs32(OFF_PENDING_SIGNAL), eax)?;
                self.exit_with(&mut a, exit::BLOCK_END, self.cur_pc)?;
            }
            IrOp::Ldxr { rt, base, acquire, size } => {
                self.spill_all(&mut a)?;
                self.load_reg(&mut a, *base, rdx)?;
                load_mem(&mut a, rax, rdx, 0, *size, false)?;
                a.mov(gs(OFF_EXCL_ADDR), rdx)?;
                // excl_val doubles as a scratch slot across the reload, so a
                // hot destination register is not overwritten by reload_all.
                a.mov(gs(OFF_EXCL_VAL), rax)?;
                if *acquire {
                    a.lock().or(qword_ptr(rsp), 0i32)?;
                }
                self.reload_all(&mut a)?;
                a.mov(rax, gs(OFF_EXCL_VAL))?;
                self.store_reg(&mut a, *rt, rax)?;
            }
            IrOp::Ldar { rt, base, size } => {
                self.spill_all(&mut a)?;
                self.load_reg(&mut a, *base, rdx)?;
                load_mem(&mut a, rax, rdx, 0, *size, false)?;
                // reload_all rebuilds host flags in RAX; keep the loaded value
                // in a scratch slot across it (same trick as Ldxr).
                a.mov(gs(OFF_EXCL_VAL), rax)?;
                self.reload_all(&mut a)?;
                a.mov(rax, gs(OFF_EXCL_VAL))?;
                self.store_reg(&mut a, *rt, rax)?;
            }
            IrOp::Stlr { rt, base, size } => {
                self.spill_all(&mut a)?;
                self.load_reg(&mut a, *base, rdx)?;
                self.load_reg(&mut a, *rt, rcx)?;
                // x86 stores are already release-ordered; no fence needed.
                store_mem(&mut a, rdx, 0, rcx, *size)?;
                self.reload_all(&mut a)?;
            }
            IrOp::Stxr { rs, rt, base, release, size } => {
                self.spill_all(&mut a)?;
                self.load_reg(&mut a, *base, rdx)?;
                self.load_reg(&mut a, *rt, rcx)?;
                a.mov(rax, gs(OFF_EXCL_VAL))?;
                let mut fail = a.create_label();
                let mut done = a.create_label();
                a.cmp(gs(OFF_EXCL_ADDR), rdx)?;
                a.jne(fail)?;
                if *release { a.lock().or(qword_ptr(rsp), 0i32)?; }
                match *size {
                    8 => { a.lock().cmpxchg(qword_ptr(rdx), rcx)?; }
                    4 => { a.lock().cmpxchg(dword_ptr(rdx), ecx)?; }
                    2 => { a.lock().cmpxchg(word_ptr(rdx), cx)?; }
                    1 => { a.lock().cmpxchg(byte_ptr(rdx), cl)?; }
                    _ => return Err(JitError::Unsupported("stxr size")),
                }
                // ZF=1 after a successful cmpxchg; setne yields 0/1 status.
                a.setne(al)?;
                a.movzx(rax, al)?;
                a.jmp(done)?;
                a.set_label(&mut fail)?;
                a.mov(rax, 1u64)?;
                a.set_label(&mut done)?;
                a.mov(gs(OFF_EXCL_VAL), rax)?;
                a.mov(rax, 0xffff_ffff_ffff_ffffu64)?;
                a.mov(gs(OFF_EXCL_ADDR), rax)?;
                self.reload_all(&mut a)?;
                a.mov(rax, gs(OFF_EXCL_VAL))?;
                self.store_reg(&mut a, *rs, rax)?;
            }
            IrOp::Cas { rs, rt, base, size } => {
                self.spill_all(&mut a)?;
                self.load_reg(&mut a, *base, rdx)?;
                self.load_reg(&mut a, *rs, rax)?;
                self.load_reg(&mut a, *rt, rcx)?;
                match *size {
                    1 => {
                        a.lock().cmpxchg(byte_ptr(rdx), cl)?;
                        a.movzx(eax, al)?;
                    }
                    2 => {
                        a.lock().cmpxchg(word_ptr(rdx), cx)?;
                        a.movzx(eax, ax)?;
                    }
                    4 => {
                        a.lock().cmpxchg(dword_ptr(rdx), ecx)?;
                        a.mov(eax, eax)?;
                    }
                    8 => {
                        a.lock().cmpxchg(qword_ptr(rdx), rcx)?;
                    }
                    _ => return Err(JitError::Unsupported("CAS size")),
                }
                // cmpxchg returns the old value in rax (ARM CAS writes it to Rs).
                a.mov(gs(OFF_EXCL_VAL), rax)?;
                self.reload_all(&mut a)?;
                a.mov(rax, gs(OFF_EXCL_VAL))?;
                self.store_reg(&mut a, *rs, rax)?;
            }
            IrOp::AtomicRmw { operation, source, destination, base, size } => {
                // LOCK XCHG/XADD cover SWP and LDADD directly. The remaining
                // LSE operations use a LOCK CMPXCHG retry loop; RAX holds the
                // old value returned to the guest throughout.
                if !matches!(*size, 1 | 2 | 4 | 8) || *operation > 8 {
                    return Err(JitError::Unsupported("LSE RMW opcode"));
                }
                self.spill_all(&mut a)?;
                self.load_reg(&mut a, *base, rdx)?;
                if matches!(*operation, 0 | 8) {
                    self.load_reg(&mut a, *source, rax)?;
                    match (*operation, *size) {
                        (8, 1) => { a.xchg(byte_ptr(rdx), al)?; a.movzx(eax, al)?; }
                        (8, 2) => { a.xchg(word_ptr(rdx), ax)?; a.movzx(eax, ax)?; }
                        (8, 4) => { a.xchg(dword_ptr(rdx), eax)?; }
                        (8, 8) => { a.xchg(qword_ptr(rdx), rax)?; }
                        (0, 1) => { a.lock().xadd(byte_ptr(rdx), al)?; a.movzx(eax, al)?; }
                        (0, 2) => { a.lock().xadd(word_ptr(rdx), ax)?; a.movzx(eax, ax)?; }
                        (0, 4) => { a.lock().xadd(dword_ptr(rdx), eax)?; }
                        (0, 8) => { a.lock().xadd(qword_ptr(rdx), rax)?; }
                        _ => unreachable!("validated above"),
                    }
                } else {
                    self.load_reg(&mut a, *source, rcx)?;
                    match *size {
                        1 => a.movzx(eax, byte_ptr(rdx))?,
                        2 => a.movzx(eax, word_ptr(rdx))?,
                        4 => a.mov(eax, dword_ptr(rdx))?,
                        8 => a.mov(rax, qword_ptr(rdx))?,
                        _ => unreachable!(),
                    }
                    let mut retry = a.create_label();
                    a.set_label(&mut retry)?;
                    a.mov(r8, rax)?;
                    match *operation {
                        1 => { a.mov(r8, rcx)?; a.not(r8)?; a.and(r8, rax)?; }
                        2 => { a.mov(r8, rax)?; a.xor(r8, rcx)?; }
                        3 => { a.mov(r8, rax)?; a.or(r8, rcx)?; }
                        4 | 5 | 6 | 7 => {
                            a.cmp(r8, rcx)?;
                            match *operation {
                                4 => a.cmovl(r8, rcx)?,
                                5 => a.cmovg(r8, rcx)?,
                                6 => a.cmovb(r8, rcx)?,
                                7 => a.cmova(r8, rcx)?,
                                _ => unreachable!(),
                            }
                        }
                        _ => unreachable!(),
                    }
                    match *size {
                        1 => { a.lock().cmpxchg(byte_ptr(rdx), r8b)?; }
                        2 => { a.lock().cmpxchg(word_ptr(rdx), r8w)?; }
                        4 => { a.lock().cmpxchg(dword_ptr(rdx), r8d)?; }
                        8 => { a.lock().cmpxchg(qword_ptr(rdx), r8)?; }
                        _ => unreachable!(),
                    }
                    a.jne(retry)?;
                }
                // The old memory value is in RAX; stash it across reloads.
                a.mov(gs(OFF_EXCL_VAL), rax)?;
                self.reload_all(&mut a)?;
                a.mov(rax, gs(OFF_EXCL_VAL))?;
                self.store_reg(&mut a, *destination, rax)?;
            }
            IrOp::NeonAdd { vd, vn, vm, lanes, elem_bytes, fp } => {
                self.neon_int(&mut a, *vd, *vn, *vm, *lanes, *elem_bytes, *fp, NeonInt::Add)?;
            }
            IrOp::NeonAddScalar64 { vd, vn, vm, sub } => {
                a.movq(xmm0, slot(*vn))?;
                a.movq(xmm1, slot(*vm))?;
                a.movq(rax, xmm0)?;
                a.movq(rdx, xmm1)?;
                if *sub { a.sub(rax, rdx)?; } else { a.add(rax, rdx)?; }
                a.movq(xmm0, rax)?;
                a.movq(slot(*vd), xmm0)?;
                // A scalar SIMD write clears the upper 64 bits of Vd.
                a.mov(qword_ptr(r14 + (CTX_VREGS + (*vd as usize & 31) * 16 + 8) as i32), 0i32)?;
            }
            IrOp::NeonSub { vd, vn, vm, lanes, elem_bytes, fp } => {
                self.neon_int(&mut a, *vd, *vn, *vm, *lanes, *elem_bytes, *fp, NeonInt::Sub)?;
            }
            IrOp::NeonMul { vd, vn, vm, lanes, elem_bytes, fp } => {
                self.neon_int(&mut a, *vd, *vn, *vm, *lanes, *elem_bytes, *fp, NeonInt::Mul)?;
            }
            IrOp::NeonFmla { vd, vn, vm, lanes, elem_bytes } => {
                self.neon_fmla(&mut a, *vd, *vn, *vm, *lanes, *elem_bytes)?;
            }
            IrOp::NeonUmaxp { vd, vn, vm, lanes } => {
                if *lanes == 16 {
                    a.movdqu(xmm0, slot(*vn))?;
                    a.movdqa(xmm2, xmm0)?;
                    a.psrlw(xmm2, 8)?;
                    a.pmaxub(xmm0, xmm2)?;
                    a.movdqu(xmm1, slot(*vm))?;
                    a.movdqa(xmm3, xmm1)?;
                    a.psrlw(xmm3, 8)?;
                    a.pmaxub(xmm1, xmm3)?;
                    a.pcmpeqw(xmm2, xmm2)?;
                    a.psrlw(xmm2, 8)?;
                    a.pand(xmm0, xmm2)?;
                    a.pand(xmm1, xmm2)?;
                    a.packuswb(xmm0, xmm1)?;
                    a.movdqu(slot(*vd), xmm0)?;
                } else if *lanes == 4 && self.features.has(CpuFeatures::SSE41) {
                    // UMAXP V.4S: pairwise max of 8 dwords across Vn and Vm.
                    a.movdqu(xmm0, slot(*vn))?;
                    a.pshufd(xmm2, xmm0, 0b1011_0001)?; // swap adjacent dwords
                    a.pmaxud(xmm0, xmm2)?;
                    a.movdqu(xmm1, slot(*vm))?;
                    a.pshufd(xmm3, xmm1, 0b1011_0001)?;
                    a.pmaxud(xmm1, xmm3)?;
                    a.shufps(xmm0, xmm1, 0b10_00_10_00)?; // take lanes 0 and 2
                    a.movdqu(slot(*vd), xmm0)?;
                } else {
                    return Err(JitError::Unsupported("NeonUmaxp lanes"));
                }
            }
            IrOp::NeonUminp { vd, vn, vm, lanes } => {
                if *lanes == 16 {
                    a.movdqu(xmm0, slot(*vn))?;
                    a.movdqa(xmm2, xmm0)?;
                    a.psrlw(xmm2, 8)?;
                    a.pminub(xmm0, xmm2)?;
                    a.movdqu(xmm1, slot(*vm))?;
                    a.movdqa(xmm3, xmm1)?;
                    a.psrlw(xmm3, 8)?;
                    a.pminub(xmm1, xmm3)?;
                    a.pcmpeqw(xmm2, xmm2)?;
                    a.psrlw(xmm2, 8)?;
                    a.pand(xmm0, xmm2)?;
                    a.pand(xmm1, xmm2)?;
                    a.packuswb(xmm0, xmm1)?;
                    a.movdqu(slot(*vd), xmm0)?;
                } else if *lanes == 8 && self.features.has(CpuFeatures::SSE41) {
                    a.movdqu(xmm0, slot(*vn))?;
                    a.movdqa(xmm2, xmm0)?;
                    a.psrld(xmm2, 16)?;
                    a.pminuw(xmm0, xmm2)?;
                    a.movdqu(xmm1, slot(*vm))?;
                    a.movdqa(xmm3, xmm1)?;
                    a.psrld(xmm3, 16)?;
                    a.pminuw(xmm1, xmm3)?;
                    a.pcmpeqd(xmm2, xmm2)?;
                    a.psrld(xmm2, 16)?;
                    a.pand(xmm0, xmm2)?;
                    a.pand(xmm1, xmm2)?;
                    a.packusdw(xmm0, xmm1)?;
                    a.movdqu(slot(*vd), xmm0)?;
                } else if *lanes == 4 && self.features.has(CpuFeatures::SSE41) {
                    a.movdqu(xmm0, slot(*vn))?;
                    a.pshufd(xmm2, xmm0, 0b1011_0001)?;
                    a.pminud(xmm0, xmm2)?;
                    a.movdqu(xmm1, slot(*vm))?;
                    a.pshufd(xmm3, xmm1, 0b1011_0001)?;
                    a.pminud(xmm1, xmm3)?;
                    a.shufps(xmm0, xmm1, 0b10_00_10_00)?;
                    a.movdqu(slot(*vd), xmm0)?;
                } else {
                    return Err(JitError::Unsupported("NeonUminp lanes"));
                }
            }
            IrOp::NeonNot { vd, vn, elem_bytes } => {
                let off = (CTX_VREGS + (*vd as usize & 31) * 16) as i32;
                a.mov(rax, u64::MAX)?;
                if *elem_bytes == 16 {
                    a.movq(xmm0, rax)?;
                    a.punpcklqdq(xmm0, xmm0)?;
                    a.movdqu(xmm1, slot(*vn))?;
                    a.pxor(xmm1, xmm0)?;
                    a.movdqu(slot(*vd), xmm1)?;
                } else {
                    a.movq(xmm0, qword_ptr(r14 + (CTX_VREGS + (*vn as usize & 31) * 16) as i32))?;
                    a.movq(xmm1, rax)?;
                    a.pxor(xmm0, xmm1)?;
                    a.movq(qword_ptr(r14 + off), xmm0)?;
                    let hi = (CTX_VREGS + (*vn as usize & 31) * 16 + 8) as i32;
                    a.movq(xmm0, qword_ptr(r14 + hi))?;
                    a.pxor(xmm0, xmm1)?;
                    a.movq(qword_ptr(r14 + off + 8), xmm0)?;
                }
            }
            IrOp::NeonFneg { vd, vn, elem_bytes } => {
                let mask = if *elem_bytes == 8 { 0x8000_0000_0000_0000u64 } else { 0x8000_0000_8000_0000u64 };
                a.mov(rax, mask)?;
                a.movq(xmm1, rax)?;
                if *elem_bytes == 4 { a.punpcklqdq(xmm1, xmm1)?; }
                a.movdqu(xmm0, slot(*vn))?;
                a.pxor(xmm0, xmm1)?;
                a.movdqu(slot(*vd), xmm0)?;
            }            IrOp::NeonFcvtzs { vd, vn, elem_bytes } => {
                if *elem_bytes == 8 {
                    let off = (CTX_VREGS + (*vn as usize & 31) * 16) as i32;
                    a.movq(xmm0, qword_ptr(r14 + off))?;
                    a.cvttsd2si(rax, xmm0)?;
                    a.mov(qword_ptr(r14 + (CTX_VREGS + (*vd as usize & 31) * 16) as i32), rax)?;
                    a.movq(xmm0, qword_ptr(r14 + off + 8))?;
                    a.cvttsd2si(rax, xmm0)?;
                    a.mov(qword_ptr(r14 + (CTX_VREGS + (*vd as usize & 31) * 16) as i32 + 8), rax)?;
                } else {
                    a.movdqu(xmm0, slot(*vn))?;
                    a.cvttps2dq(xmm0, xmm0)?;
                    a.movdqu(slot(*vd), xmm0)?;
                }
            }
            IrOp::NeonUzp { vd, vn, vm, elem_bytes, q, part } => {
                a.mov(rdi, r14)?;
                a.add(rdi, (CTX_VREGS + (*vd as usize & 31) * 16) as i32)?;
                a.mov(rsi, r14)?;
                a.add(rsi, (CTX_VREGS + (*vn as usize & 31) * 16) as i32)?;
                a.mov(rdx, r14)?;
                a.add(rdx, (CTX_VREGS + (*vm as usize & 31) * 16) as i32)?;
                let flags = *elem_bytes as u64 | ((*q as u64) << 8) | ((*part as u64) << 16);
                a.mov(rcx, flags as i64)?;
                self.load_helper(&mut a, core::mem::offset_of!(HostHelpers, phoenix_uzp))?;
                self.call_safe(&mut a)?;
            }
            IrOp::NeonZip { vd, vn, vm, elem_bytes, q, part } => {
                a.mov(rdi, r14)?;
                a.add(rdi, (CTX_VREGS + (*vd as usize & 31) * 16) as i32)?;
                a.mov(rsi, r14)?;
                a.add(rsi, (CTX_VREGS + (*vn as usize & 31) * 16) as i32)?;
                a.mov(rdx, r14)?;
                a.add(rdx, (CTX_VREGS + (*vm as usize & 31) * 16) as i32)?;
                let flags = *elem_bytes as u64 | ((*q as u64) << 8) | ((*part as u64) << 16);
                a.mov(rcx, flags as i64)?;
                self.load_helper(&mut a, core::mem::offset_of!(HostHelpers, phoenix_zip))?;
                self.call_safe(&mut a)?;
            }
            IrOp::NeonSmax { vd, vn, vm, elem_bytes } => {
                a.movdqu(xmm0, slot(*vn))?;
                a.movdqu(xmm1, slot(*vm))?;
                match *elem_bytes {
                    1 => a.pmaxsb(xmm0, xmm1)?,
                    2 => a.pmaxsw(xmm0, xmm1)?,
                    4 => a.pmaxsd(xmm0, xmm1)?,
                    8 => {
                        // pmaxsq is AVX512 only; compare with signed subtract.
                        a.movdqa(xmm2, xmm0)?;
                        a.psubq(xmm2, xmm1)?;
                        a.pcmpgtq(xmm2, xmm2)?;
                    }
                    _ => return Err(JitError::Unsupported("NeonSmax elem_bytes")),
                }
                a.movdqu(slot(*vd), xmm0)?;
            }
            IrOp::NeonUmax { vd, vn, vm, elem_bytes } => {
                a.movdqu(xmm0, slot(*vn))?;
                a.movdqu(xmm1, slot(*vm))?;
                match *elem_bytes {
                    1 => a.pmaxub(xmm0, xmm1)?,
                    2 => a.pmaxuw(xmm0, xmm1)?,
                    4 => a.pmaxud(xmm0, xmm1)?,
                    _ => return Err(JitError::Unsupported("NeonUmax elem_bytes")),
                }
                a.movdqu(slot(*vd), xmm0)?;
            }
            IrOp::NeonUmin { vd, vn, vm, elem_bytes } => {
                a.movdqu(xmm0, slot(*vn))?;
                a.movdqu(xmm1, slot(*vm))?;
                match *elem_bytes {
                    1 => a.pminub(xmm0, xmm1)?,
                    2 => a.pminuw(xmm0, xmm1)?,
                    4 => a.pminud(xmm0, xmm1)?,
                    _ => return Err(JitError::Unsupported("NeonUmin elem_bytes")),
                }
                a.movdqu(slot(*vd), xmm0)?;
            }
            IrOp::NeonSmin { vd, vn, vm, elem_bytes } => {
                a.movdqu(xmm0, slot(*vn))?;
                a.movdqu(xmm1, slot(*vm))?;
                match *elem_bytes {
                    1 => a.pminsb(xmm0, xmm1)?,
                    2 => a.pminsw(xmm0, xmm1)?,
                    4 => a.pminsd(xmm0, xmm1)?,
                    _ => return Err(JitError::Unsupported("NeonSmin elem_bytes")),
                }
                a.movdqu(slot(*vd), xmm0)?;
            }
            IrOp::NeonCmp { vd, vn, vm, lanes, kind, signed } => {
                // SSE only has signed `pcmpgt*`. For unsigned compares flip
                // each element's sign bit first. LT/LE are GT/GE with the
                // operands swapped.
                let (mut src, mut op) = (*vn, *vm);
                if *kind == 4 || *kind == 5 {
                    std::mem::swap(&mut src, &mut op);
                }
                let gt = *kind == 2 || *kind == 4;
                let ge = *kind == 3 || *kind == 5;
                a.movdqu(xmm0, slot(src))?;
                a.movdqu(xmm1, slot(op))?;
                if !*signed && (gt || ge) {
                    let mask = match *lanes {
                        16 => 0x8080_8080_8080_8080u64,
                        8 => 0x8000_8000_8000_8000u64,
                        4 => 0x8000_0000_8000_0000u64,
                        _ => 0,
                    };
                    if mask != 0 {
                        a.mov(rax, mask)?;
                        a.movq(xmm2, rax)?;
                        if *lanes == 16 { a.punpcklqdq(xmm2, xmm2)?; }
                        a.pxor(xmm0, xmm2)?;
                        a.pxor(xmm1, xmm2)?;
                    }
                }
                if ge || !gt {
                    // Keep an equality mask before pcmpgt clobbers xmm0.
                    a.movdqa(xmm2, xmm0)?;
                    match *lanes {
                        16 => a.pcmpeqb(xmm2, xmm1)?,
                        8 => a.pcmpeqw(xmm2, xmm1)?,
                        4 => a.pcmpeqd(xmm2, xmm1)?,
                        2 => a.pcmpeqq(xmm2, xmm1)?,
                        _ => return Err(JitError::Unsupported("NeonCmp lanes")),
                    }
                }
                match *lanes {
                    16 => a.pcmpgtb(xmm0, xmm1)?,
                    8 => a.pcmpgtw(xmm0, xmm1)?,
                    4 => a.pcmpgtd(xmm0, xmm1)?,
                    2 => a.pcmpgtq(xmm0, xmm1)?,
                    _ => return Err(JitError::Unsupported("NeonCmp lanes")),
                }
                if ge {
                    a.por(xmm0, xmm2)?;
                } else if !gt {
                    a.pcmpeqb(xmm1, xmm1)?;
                    a.pxor(xmm0, xmm1)?;
                }
                a.movdqu(slot(*vd), xmm0)?;
            }
            IrOp::NeonMovImm16 { vd, imm16, q } => {
                a.mov(rdi, r14)?; a.add(rdi, (CTX_VREGS + (*vd as usize & 31) * 16) as i32)?;
                a.mov(rsi, *imm16 as i64)?;
                a.mov(rdx, *q as i64)?;
                self.load_helper(&mut a, core::mem::offset_of!(HostHelpers, phoenix_movi16))?;
                self.call_safe(&mut a)?;
            }
            IrOp::NeonMovImm32 { vd, imm32, q } => {
                a.mov(eax, *imm32 as i32)?;
                a.movd(xmm0, eax)?;
                if *q { a.pshufd(xmm0, xmm0, 0b00_00_00_00)?; }
                else {
                    a.mov(rax, 0x8000_0000_0000_0000u64)?;
                    a.movq(xmm1, rax)?;
                    a.por(xmm0, xmm1)?;
                }
                a.movdqu(slot(*vd), xmm0)?;
            }
            IrOp::NeonMovImmWord { vd, value, q } => {
                a.mov(eax, *value as i32)?;
                a.movd(xmm0, eax)?;
                if *q { a.pshufd(xmm0, xmm0, 0b01_00_01_00)?; }
                else {
                    a.mov(rax, 0x8000_0000_0000_0000u64)?;
                    a.movq(xmm1, rax)?;
                    a.por(xmm0, xmm1)?;
                }
                a.movdqu(slot(*vd), xmm0)?;
            }
            IrOp::NeonFmovFpImm { vd, bits, size } => {
                let off = (CTX_VREGS + (*vd as usize & 31) * 16) as i32;
                a.mov(rax, *bits as i64)?;
                if *size == 8 {
                    a.mov(qword_ptr(r14 + off), rax)?;
                    a.mov(qword_ptr(r14 + off + 8), rax)?;
                } else {
                    let v = *bits as u32;
                    a.mov(eax, v as i32)?;
                    a.mov(dword_ptr(r14 + off), eax)?;
                    a.mov(dword_ptr(r14 + off + 4), eax)?;
                    a.mov(qword_ptr(r14 + off + 8), 0i32)?;
                }
            }
            IrOp::Umov { rd, vn, lane, size } => {
                let off = (CTX_VREGS + (*vn as usize & 31) * 16 + *lane as usize * *size as usize) as i32;
                match *size {
                    1 => a.movzx(eax, byte_ptr(r14 + off))?,
                    2 => a.movzx(eax, word_ptr(r14 + off))?,
                    4 => a.mov(eax, dword_ptr(r14 + off))?,
                    8 => a.mov(rax, qword_ptr(r14 + off))?,
                    _ => return Err(JitError::Unsupported("UMOV element size")),
                }
                self.store_reg(&mut a, *rd, rax)?;
            }
            IrOp::FmovFromLane { vd, vn, lane, size } => {
                let src = (CTX_VREGS + (*vn as usize & 31) * 16 + *lane as usize * *size as usize) as i32;
                let off = (CTX_VREGS + (*vd as usize & 31) * 16) as i32;
                if *size == 8 {
                    a.mov(rax, qword_ptr(r14 + src))?;
                    a.mov(qword_ptr(r14 + off), rax)?;
                } else {
                    a.mov(eax, dword_ptr(r14 + src))?;
                    a.mov(dword_ptr(r14 + off), eax)?;
                }
            }
            IrOp::NeonFrint { vd, vn, size } => {
                a.mov(rdi, r14)?; a.add(rdi, (CTX_VREGS + (*vd as usize & 31) * 16) as i32)?;
                a.mov(rsi, r14)?; a.add(rsi, (CTX_VREGS + (*vn as usize & 31) * 16) as i32)?;
                a.mov(rdx, if *size == 8 { 8i64 } else { 4 })?;
                self.load_helper(&mut a, core::mem::offset_of!(HostHelpers, phoenix_vfrint))?;
                self.call_safe(&mut a)?;
            }
            IrOp::NeonFdiv { vd, vn, vm, size, q } => {
                a.mov(rdi, r14)?; a.add(rdi, (CTX_VREGS + (*vd as usize & 31) * 16) as i32)?;
                a.mov(rsi, r14)?; a.add(rsi, (CTX_VREGS + (*vn as usize & 31) * 16) as i32)?;
                a.mov(rdx, r14)?; a.add(rdx, (CTX_VREGS + (*vm as usize & 31) * 16) as i32)?;
                a.mov(rcx, if *size == 8 { 8i64 } else { 4 })?;
                a.mov(r8, if *q { 16 / *size } else { 8 / *size } as i64)?;
                self.load_helper(&mut a, core::mem::offset_of!(HostHelpers, phoenix_vfdiv))?;
                self.call_safe(&mut a)?;
            }
            IrOp::FcvtScalar { vd, vn, from_bytes, to_bytes } => {
                let src = (CTX_VREGS + (*vn as usize & 31) * 16) as i32;
                let off = (CTX_VREGS + (*vd as usize & 31) * 16) as i32;
                match (*from_bytes, *to_bytes) {
                    (4, 8) => {
                        a.cvtss2sd(xmm0, dword_ptr(r14 + src))?;
                        a.movq(qword_ptr(r14 + off), xmm0)?;
                    }
                    (8, 4) => {
                        a.cvtsd2ss(xmm0, qword_ptr(r14 + src))?;
                        a.movd(dword_ptr(r14 + off), xmm0)?;
                        a.mov(qword_ptr(r14 + off + 8), 0i32)?;
                    }
                    _ => return Err(JitError::Unsupported("fcvt scalar width")),
                }
            }
            IrOp::Fcvtzu { rd, vn, size, wide } => {
                let src = (CTX_VREGS + (*vn as usize & 31) * 16) as i32;
                a.mov(rdi, qword_ptr(r14 + src))?;
                let mut flags = 0u64;
                if *size == 8 { flags |= 2; }
                if *wide { flags |= 4; }
                a.mov(rsi, flags)?;
                self.load_helper(&mut a, core::mem::offset_of!(HostHelpers, phoenix_fcvt_int))?;
                self.call_safe(&mut a)?;
                self.store_reg(&mut a, *rd, rax)?;
            }
            IrOp::Fcvtus { rd, vn, size, wide, mode } => {
                let src = (CTX_VREGS + (*vn as usize & 31) * 16) as i32;
                a.mov(rdi, qword_ptr(r14 + src))?;
                let mut flags = 0u64;
                if *size == 8 { flags |= 2; }
                if *wide { flags |= 4; }
                flags |= (*mode as u64) << 8;
                a.mov(rsi, flags)?;
                self.load_helper(&mut a, core::mem::offset_of!(HostHelpers, phoenix_fcvt_int))?;
                self.call_safe(&mut a)?;
                self.store_reg(&mut a, *rd, rax)?;
            }
            IrOp::Fcvtzs { rd, vn, size, wide, mode } => {
                let src = (CTX_VREGS + (*vn as usize & 31) * 16) as i32;
                a.mov(rdi, qword_ptr(r14 + src))?;
                let mut flags = 1u64;
                if *size == 8 { flags |= 2; }
                if *wide { flags |= 4; }
                flags |= (*mode as u64) << 8;
                a.mov(rsi, flags)?;
                self.load_helper(&mut a, core::mem::offset_of!(HostHelpers, phoenix_fcvt_int))?;
                self.call_safe(&mut a)?;
                self.store_reg(&mut a, *rd, rax)?;
            }
            IrOp::FcvtzFixed { rd, vn, src64, wide, unsigned, fbits } => {
                a.mov(rdi, qword_ptr(r14 + (CTX_VREGS + (*vn as usize & 31) * 16) as i32))?;
                let mut flags = 0u64;
                if *src64 { flags |= 1; }
                if *wide { flags |= 2; }
                if *unsigned { flags |= 4; }
                a.mov(rsi, flags)?;
                a.mov(rdx, *fbits as u64)?;
                self.load_helper(&mut a, core::mem::offset_of!(HostHelpers, phoenix_fcvtz_fixed))?;
                self.call_safe(&mut a)?;
                self.store_reg(&mut a, *rd, rax)?;
            }
            IrOp::ScvtfFixed { vd, rn, src64, dst64, unsigned, fbits } => {
                self.load_reg(&mut a, *rn, rdi)?;
                let mut flags = 0u64;
                if *src64 { flags |= 1; }
                if *dst64 { flags |= 2; }
                if *unsigned { flags |= 4; }
                a.mov(rsi, flags)?;
                a.mov(rdx, *fbits as u64)?;
                self.load_helper(&mut a, core::mem::offset_of!(HostHelpers, phoenix_scvtf_fixed))?;
                self.call_safe(&mut a)?;
                let off = (CTX_VREGS + (*vd as usize & 31) * 16) as i32;
                if *dst64 {
                    a.mov(qword_ptr(r14 + off), rax)?;
                } else {
                    a.mov(dword_ptr(r14 + off), eax)?;
                    a.mov(qword_ptr(r14 + off + 8), 0i32)?;
                }
            }
            IrOp::Fsqrt { vd, vn, size } => {
                let src = (CTX_VREGS + (*vn as usize & 31) * 16) as i32;
                let off = (CTX_VREGS + (*vd as usize & 31) * 16) as i32;
                if *size == 8 {
                    a.sqrtsd(xmm0, qword_ptr(r14 + src))?;
                    a.movq(qword_ptr(r14 + off), xmm0)?;
                } else {
                    a.sqrtss(xmm0, dword_ptr(r14 + src))?;
                    a.movd(dword_ptr(r14 + off), xmm0)?;
                    a.mov(qword_ptr(r14 + off + 8), 0i32)?;
                }
            }
            IrOp::Fabs { vd, vn, size } => {
                let src = (CTX_VREGS + (*vn as usize & 31) * 16) as i32;
                let off = (CTX_VREGS + (*vd as usize & 31) * 16) as i32;
                a.movq(xmm0, qword_ptr(r14 + src))?;
                if *size == 8 {
                    a.mov(rax, 0x7fff_ffff_ffff_ffffu64)?;
                    a.movq(xmm1, rax)?;
                    a.pand(xmm0, xmm1)?;
                    a.movq(qword_ptr(r14 + off), xmm0)?;
                } else {
                    a.mov(eax, 0x7fff_ffffu32)?;
                    a.movd(xmm1, eax)?;
                    a.pand(xmm0, xmm1)?;
                    a.movd(dword_ptr(r14 + off), xmm0)?;
                    a.mov(qword_ptr(r14 + off + 8), 0i32)?;
                }
            }
            IrOp::Frint { vd, vn, size, mode } => {
                let src = (CTX_VREGS + (*vn as usize & 31) * 16) as i32;
                let off = (CTX_VREGS + (*vd as usize & 31) * 16) as i32;
                a.movq(xmm0, qword_ptr(r14 + src))?;
                a.mov(rdi, *mode as i64)?;
                self.load_helper(&mut a, core::mem::offset_of!(HostHelpers, phoenix_frint))?;
                self.call_safe(&mut a)?;
                if *size == 8 { a.movq(qword_ptr(r14 + off), xmm0)?; }
                else { a.movd(dword_ptr(r14 + off), xmm0)?; a.mov(qword_ptr(r14 + off + 8), 0i32)?; }
            }
            IrOp::FmovScalarImm { vd, bits } => {
                a.mov(rax, *bits as i64)?;
                a.mov(qword_ptr(r14 + (CTX_VREGS + (*vd as usize & 31) * 16) as i32), rax)?;
            }
            IrOp::FpUcvtf { vd, vn, size } => {
                let src = (CTX_VREGS + (*vn as usize & 31) * 16) as i32;
                let off = (CTX_VREGS + (*vd as usize & 31) * 16) as i32;
                a.mov(rdi, qword_ptr(r14 + src))?;
                a.mov(rsi, if *size == 4 { 1i64 } else { 0 })?;
                self.load_helper(&mut a, core::mem::offset_of!(HostHelpers, phoenix_ucvtf))?;
                self.call_safe(&mut a)?;
                if *size == 8 { a.movq(qword_ptr(r14 + off), xmm0)?; }
                else { a.movd(dword_ptr(r14 + off), xmm0)?; a.mov(qword_ptr(r14 + off + 8), 0i32)?; }
            }
            IrOp::NeonOrr { vd, vn, vm, elem_bytes } => {
                a.movq(xmm0, qword_ptr(r14 + (CTX_VREGS + (*vn as usize & 31) * 16) as i32))?;
                a.movq(xmm1, qword_ptr(r14 + (CTX_VREGS + (*vm as usize & 31) * 16) as i32))?;
                a.por(xmm0, xmm1)?;
                let off = (CTX_VREGS + (*vd as usize & 31) * 16) as i32;
                a.movq(qword_ptr(r14 + off), xmm0)?;
                if *elem_bytes == 16 {
                    a.movq(xmm0, qword_ptr(r14 + (CTX_VREGS + (*vn as usize & 31) * 16) as i32 + 8))?;
                    a.movq(xmm1, qword_ptr(r14 + (CTX_VREGS + (*vm as usize & 31) * 16) as i32 + 8))?;
                    a.por(xmm0, xmm1)?;
                    a.movq(qword_ptr(r14 + off + 8), xmm0)?;
                }
            }
            IrOp::NeonUshl { vd, vn, vm, elem_bytes, signed } => {
                a.mov(rdi, r14)?; a.add(rdi, (CTX_VREGS + (*vd as usize & 31) * 16) as i32)?;
                a.mov(rsi, r14)?; a.add(rsi, (CTX_VREGS + (*vn as usize & 31) * 16) as i32)?;
                a.mov(rdx, r14)?; a.add(rdx, (CTX_VREGS + (*vm as usize & 31) * 16) as i32)?;
                a.mov(rcx, (*elem_bytes as u64) | ((*signed as u64) << 8))?;
                self.load_helper(&mut a, core::mem::offset_of!(HostHelpers, phoenix_vushl))?;
                self.call_safe(&mut a)?;
            }
            IrOp::NeonMvn16 { vd, vn } => {
                a.movdqu(xmm0, slot(*vn))?;
                a.pcmpeqb(xmm1, xmm1)?;
                a.pxor(xmm0, xmm1)?;
                a.movdqu(slot(*vd), xmm0)?;
                a.pxor(xmm1, xmm1)?;
            }
            IrOp::NeonMvn8 { vd, vn } => {
                a.movq(xmm0, qword_ptr(r14 + (CTX_VREGS + (*vn as usize & 31) * 16) as i32))?;
                a.pcmpeqb(xmm1, xmm1)?;
                a.pxor(xmm0, xmm1)?;
                a.pxor(xmm1, xmm1)?;
                a.punpcklqdq(xmm0, xmm1)?;
                a.movdqu(slot(*vd), xmm0)?;
            }
            IrOp::FpScvtf { vd, vn, size } => {
                let src = (CTX_VREGS + (*vn as usize & 31) * 16) as i32;
                let off = (CTX_VREGS + (*vd as usize & 31) * 16) as i32;
                if *size == 8 {
                    a.mov(rax, qword_ptr(r14 + src))?;
                    a.cvtsi2sd(xmm0, rax)?;
                    a.movq(qword_ptr(r14 + off), xmm0)?;
                } else {
                    a.mov(eax, dword_ptr(r14 + src))?;
                    a.movsxd(rax, eax)?;
                    a.cvtsi2sd(xmm0, rax)?;
                    a.movd(dword_ptr(r14 + off), xmm0)?;
                    a.mov(qword_ptr(r14 + off + 8), 0i32)?;
                }
            }
            IrOp::NeonFmulElem { vd, vn, vm, lane, elem_bytes } => {
                // X3-X6 live in r8-r11; r8 is also the fifth helper argument.
                self.spill_all(&mut a)?;
                a.mov(rdi, r14)?; a.add(rdi, (CTX_VREGS + (*vd as usize & 31) * 16) as i32)?;
                a.mov(rsi, r14)?; a.add(rsi, (CTX_VREGS + (*vn as usize & 31) * 16) as i32)?;
                a.mov(rdx, r14)?; a.add(rdx, (CTX_VREGS + (*vm as usize & 31) * 16) as i32)?;
                a.mov(rcx, *elem_bytes as i64)?;
                a.mov(r8, *lane as i64)?;
                self.load_helper(&mut a, core::mem::offset_of!(HostHelpers, phoenix_fmul_elem))?;
                self.call_safe(&mut a)?;
                self.reload_all(&mut a)?;
            }
            IrOp::NeonFmlaElem { vd, vn, vm, lane, elem_bytes, sub } => {
                a.mov(rdi, r14)?; a.add(rdi, (CTX_VREGS + (*vd as usize & 31) * 16) as i32)?;
                a.mov(rsi, r14)?; a.add(rsi, (CTX_VREGS + (*vn as usize & 31) * 16) as i32)?;
                a.mov(rdx, r14)?; a.add(rdx, (CTX_VREGS + (*vm as usize & 31) * 16) as i32)?;
                let flags = (*elem_bytes as u64)
                    | ((*sub as u64) << 8)
                    | ((*lane as u64) << 16);
                a.mov(rcx, flags)?;
                self.load_helper(&mut a, core::mem::offset_of!(HostHelpers, phoenix_fmla_elem))?;
                self.call_safe(&mut a)?;
            }
            IrOp::NeonLd1Lane { vt, base, index, elem_bytes, post } => {
                let b = self.load_reg(&mut a, *base, rdx)?;
                a.mov(rdx, b)?;
                if *post {
                    a.lea(rcx, qword_ptr(rdx + *elem_bytes as i32))?;
                    self.store_reg(&mut a, *base, rcx)?;
                }
                load_mem(&mut a, rax, rdx, 0, *elem_bytes as u32, false)?;
                let off = CTX_VREGS
                    + ((*vt as usize & 31) * 16)
                    + (*index as usize) * (*elem_bytes as usize);
                match *elem_bytes {
                    8 => a.mov(qword_ptr(r14 + off as i32), rax)?,
                    4 => a.mov(dword_ptr(r14 + off as i32), eax)?,
                    2 => a.mov(word_ptr(r14 + off as i32), ax)?,
                    _ => a.mov(byte_ptr(r14 + off as i32), al)?,
                }
            }
            IrOp::NeonLd1R { vt, base, disp, elem_bytes, post } => {
                let b = self.load_reg(&mut a, *base, rdx)?;
                a.mov(rdx, b)?;
                if *post {
                    a.lea(rcx, qword_ptr(rdx + *elem_bytes as i32))?;
                    self.store_reg(&mut a, *base, rcx)?;
                }
                a.mov(rdi, r14)?; a.add(rdi, (CTX_VREGS + (*vt as usize & 31) * 16) as i32)?;
                a.mov(rsi, rdx)?;
                a.add(rsi, *disp as i32)?;
                a.mov(rdx, *elem_bytes as i64)?;
                self.load_helper(&mut a, core::mem::offset_of!(HostHelpers, phoenix_ld1r))?;
                self.call_safe(&mut a)?;
            }
            IrOp::NeonXtn { vd, vn, elem_bytes, high } => {
                a.mov(rdi, r14)?; a.add(rdi, (CTX_VREGS + (*vd as usize & 31) * 16) as i32)?;
                a.mov(rsi, r14)?; a.add(rsi, (CTX_VREGS + (*vn as usize & 31) * 16) as i32)?;
                a.mov(rdx, *elem_bytes as i64)?;
                a.mov(rcx, *high as i64)?;
                self.load_helper(&mut a, core::mem::offset_of!(HostHelpers, phoenix_xtn))?;
                self.call_safe(&mut a)?;
            }
            IrOp::ScalarShlImm { vd, vn, amount } => {
                let src = (CTX_VREGS + (*vn as usize & 31) * 16) as i32;
                let dst = (CTX_VREGS + (*vd as usize & 31) * 16) as i32;
                a.mov(rax, qword_ptr(r14 + src))?;
                a.mov(ecx, *amount as i32)?;
                a.shl(rax, cl)?;
                a.mov(qword_ptr(r14 + dst), rax)?;
                a.mov(qword_ptr(r14 + dst + 8), 0i32)?;
            }
            IrOp::NeonShlImm { vd, vn, elem_bytes, amount } => {
                a.mov(rdi, r14)?; a.add(rdi, (CTX_VREGS + (*vd as usize & 31) * 16) as i32)?;
                a.mov(rsi, r14)?; a.add(rsi, (CTX_VREGS + (*vn as usize & 31) * 16) as i32)?;
                a.mov(rdx, *elem_bytes as i64)?;
                a.mov(rcx, *amount as i64)?;
                self.load_helper(&mut a, core::mem::offset_of!(HostHelpers, phoenix_vshl))?;
                self.call_safe(&mut a)?;
            }
            IrOp::NeonVshrImm { vd, vn, elem_bytes, amount } => {
                a.mov(rdi, r14)?; a.add(rdi, (CTX_VREGS + (*vd as usize & 31) * 16) as i32)?;
                a.mov(rsi, r14)?; a.add(rsi, (CTX_VREGS + (*vn as usize & 31) * 16) as i32)?;
                a.mov(rdx, *elem_bytes as i64)?;
                a.mov(rcx, *amount as i64)?;
                self.load_helper(&mut a, core::mem::offset_of!(HostHelpers, phoenix_vshr))?;
                self.call_safe(&mut a)?;
            }
            IrOp::NeonUmlal { vd, vn, vm, elem_bytes, high, sub, acc } => {
                // X3-X6 live in r8-r11; r8 is also the fifth helper argument.
                self.spill_all(&mut a)?;
                if !*acc {
                    a.mov(rax, 0i64)?;
                    a.mov(qword_ptr(r14 + (CTX_VREGS + (*vd as usize & 31) * 16) as i32), rax)?;
                    a.mov(qword_ptr(r14 + (CTX_VREGS + (*vd as usize & 31) * 16 + 8) as i32), rax)?;
                }
                a.mov(rdi, r14)?; a.add(rdi, (CTX_VREGS + (*vd as usize & 31) * 16) as i32)?;
                a.mov(rsi, r14)?; a.add(rsi, (CTX_VREGS + (*vn as usize & 31) * 16) as i32)?;
                a.mov(rdx, r14)?; a.add(rdx, (CTX_VREGS + (*vm as usize & 31) * 16) as i32)?;
                a.mov(rcx, *elem_bytes as i64)?;
                a.mov(r8, ((*high as u64) | ((*sub as u64) << 1)) as i64)?;
                self.load_helper(&mut a, core::mem::offset_of!(HostHelpers, phoenix_umlal))?;
                self.call_safe(&mut a)?;
                self.reload_all(&mut a)?;
            }
            IrOp::NeonMovLane { vd, vn, dst, src, elem_bytes } => {
                let from = (CTX_VREGS + (*vn as usize & 31) * 16 + *src as usize * *elem_bytes as usize) as i32;
                let to = (CTX_VREGS + (*vd as usize & 31) * 16 + *dst as usize * *elem_bytes as usize) as i32;
                match *elem_bytes {
                    8 => { a.mov(rax, qword_ptr(r14 + from))?; a.mov(qword_ptr(r14 + to), rax)?; }
                    4 => { a.mov(eax, dword_ptr(r14 + from))?; a.mov(dword_ptr(r14 + to), eax)?; }
                    2 => { a.mov(ax, word_ptr(r14 + from))?; a.mov(word_ptr(r14 + to), ax)?; }
                    1 => { a.mov(al, byte_ptr(r14 + from))?; a.mov(byte_ptr(r14 + to), al)?; }
                    _ => return Err(JitError::Unsupported("MovLane elem_bytes")),
                }
            }
            IrOp::NeonCmtst { vd, vn, vm, elem_bytes } => {
                a.movdqu(xmm0, slot(*vn))?;
                a.movdqu(xmm1, slot(*vm))?;
                a.pand(xmm0, xmm1)?;
                a.pxor(xmm1, xmm1)?;
                match *elem_bytes {
                    1 => a.pcmpeqb(xmm0, xmm1)?,
                    2 => a.pcmpeqw(xmm0, xmm1)?,
                    4 => a.pcmpeqd(xmm0, xmm1)?,
                    8 => a.pcmpeqq(xmm0, xmm1)?,
                    _ => return Err(JitError::Unsupported("Cmtst elem_bytes")),
                }
                a.pcmpeqb(xmm1, xmm1)?;
                a.pxor(xmm0, xmm1)?;
                a.movdqu(slot(*vd), xmm0)?;
            }
            IrOp::NeonUmaxv { vd, vn, elem_bytes } => {
                a.mov(rdi, r14)?;
                a.add(rdi, (CTX_VREGS + (*vn as usize & 31) * 16) as i32)?;
                a.mov(rsi, *elem_bytes as i64)?;
                self.load_helper(&mut a, core::mem::offset_of!(HostHelpers, phoenix_umaxv))?;
                self.call_safe(&mut a)?;
                a.mov(qword_ptr(r14 + (CTX_VREGS + (*vd as usize & 31) * 16) as i32), rax)?;
            }
            IrOp::Fabd { vd, vn, vm, size } => {
                a.movq(xmm0, qword_ptr(r14 + (CTX_VREGS + (*vn as usize & 31) * 16) as i32))?;
                a.movq(xmm1, qword_ptr(r14 + (CTX_VREGS + (*vm as usize & 31) * 16) as i32))?;
                let off = (CTX_VREGS + (*vd as usize & 31) * 16) as i32;
                if *size == 8 {
                    a.subsd(xmm0, xmm1)?;
                    a.mov(rax, 0x7fff_ffff_ffff_ffffu64)?;
                    a.movq(xmm1, rax)?;
                    a.pand(xmm0, xmm1)?;
                    a.movq(qword_ptr(r14 + off), xmm0)?;
                } else {
                    a.subss(xmm0, xmm1)?;
                    a.mov(rax, 0x7fff_ffffu64)?;
                    a.movd(xmm1, eax)?;
                    a.pand(xmm0, xmm1)?;
                    a.movd(dword_ptr(r14 + off), xmm0)?;
                    a.mov(qword_ptr(r14 + off + 8), 0i32)?;
                }
            }
            IrOp::Frintz { vd, vn, size } => {
                let off = (CTX_VREGS + (*vd as usize & 31) * 16) as i32;
                let src = (CTX_VREGS + (*vn as usize & 31) * 16) as i32;
                a.movq(xmm0, qword_ptr(r14 + src))?;
                if self.features.has(CpuFeatures::SSE41) {
                    a.roundsd(xmm0, xmm0, 3i32)?;
                    a.movq(qword_ptr(r14 + off), xmm0)?;
                } else {
                    self.load_helper(&mut a, core::mem::offset_of!(HostHelpers, phoenix_trunc_f64))?;
                    self.call_safe(&mut a)?;
                    a.movq(qword_ptr(r14 + off), xmm0)?;
                }
                let _ = size;
            }
            IrOp::Fdiv { vd, vn, vm, size } => {
                a.movq(xmm0, qword_ptr(r14 + (CTX_VREGS + (*vn as usize & 31) * 16) as i32))?;
                a.movq(xmm1, qword_ptr(r14 + (CTX_VREGS + (*vm as usize & 31) * 16) as i32))?;
                let off = (CTX_VREGS + (*vd as usize & 31) * 16) as i32;
                if *size == 8 {
                    a.divsd(xmm0, xmm1)?;
                    a.movq(qword_ptr(r14 + off), xmm0)?;
                } else {
                    a.divss(xmm0, xmm1)?;
                    a.movd(dword_ptr(r14 + off), xmm0)?;
                    a.mov(qword_ptr(r14 + off + 8), 0i32)?;
                }
            }
            IrOp::FcmpZero { vn, size } => {
                self.discard_flags(&mut a)?;
                a.pxor(xmm1, xmm1)?;
                if *size == 8 {
                    a.movq(xmm0, qword_ptr(r14 + (CTX_VREGS + (*vn as usize & 31) * 16) as i32))?;
                    a.ucomisd(xmm0, xmm1)?;
                } else {
                    a.movd(xmm0, dword_ptr(r14 + (CTX_VREGS + (*vn as usize & 31) * 16) as i32))?;
                    a.ucomiss(xmm0, xmm1)?;
                }
                a.mov(ecx, 0u32)?;
                a.setp(cl)?;
                a.lahf()?;
                a.mov(edx, eax)?; a.shr(edx, 8)?; a.mov(eax, edx)?;
                a.and(eax, 0x40u32)?; a.shr(eax, 6)?;
                // r8-r11 hold guest X3-X6; use rsi/rdi as scratch instead.
                a.mov(esi, eax)?; a.or(esi, ecx)?; a.shl(esi, 1)?; a.or(esi, ecx)?;
                a.mov(edi, ecx)?; a.not(edi)?;
                a.mov(ecx, edx)?; a.and(ecx, 1u32)?; a.and(ecx, edi)?;
                a.mov(edi, eax)?; a.not(edi)?; a.and(ecx, edi)?;
                a.shl(ecx, 3)?; a.or(ecx, esi)?;
                // Z = ZF & !PF. It was never emitted, so equal operands
                // looked "greater" to b.gt/b.eq and find looped forever.
                a.mov(esi, eax)?;
                a.mov(edi, ecx)?;
                a.and(edi, 1u32)?;
                a.not(edi)?;
                a.and(esi, edi)?;
                a.shl(esi, 2u32)?;
                a.or(ecx, esi)?;
                a.mov(gs(OFF_NZCV), ecx)?;
                self.flags_from_nzcv(&mut a, false)?;
                self.carry_inverted = false;
            }
            IrOp::Fcmp { vn, vm, size } => {
                self.discard_flags(&mut a)?;
                if *size == 8 {
                    a.movq(xmm0, qword_ptr(r14 + (CTX_VREGS + (*vn as usize & 31) * 16) as i32))?;
                    a.movq(xmm1, qword_ptr(r14 + (CTX_VREGS + (*vm as usize & 31) * 16) as i32))?;
                    a.ucomisd(xmm0, xmm1)?;
                } else {
                    a.movd(xmm0, dword_ptr(r14 + (CTX_VREGS + (*vn as usize & 31) * 16) as i32))?;
                    a.movd(xmm1, dword_ptr(r14 + (CTX_VREGS + (*vm as usize & 31) * 16) as i32))?;
                    a.ucomiss(xmm0, xmm1)?;
                }
                // x86: PF=unordered, ZF=equal, CF=less/unordered.
                a.mov(ecx, 0u32)?;
                a.setp(cl)?;
                a.lahf()?;
                a.mov(edx, eax)?;
                a.shr(edx, 8)?;
                a.mov(eax, edx)?;
                a.and(eax, 0x40u32)?;
                a.shr(eax, 6)?;              // eax = ZF
                // r8-r11 hold guest X3-X6; use rsi/rdi as scratch instead.
                a.mov(esi, eax)?;
                a.or(esi, ecx)?;             // C = ZF | PF
                a.shl(esi, 1)?;
                a.or(esi, ecx)?;             // V = PF
                a.mov(edi, ecx)?;
                a.not(edi)?;                 // ~PF
                a.mov(ecx, edx)?;
                a.and(ecx, 1u32)?;           // CF
                a.and(ecx, edi)?;
                a.mov(edi, eax)?;
                a.not(edi)?;
                a.and(ecx, edi)?;            // N = CF & !PF & !ZF
                a.shl(ecx, 3)?;
                a.or(ecx, esi)?;
                // Z = ZF & !PF (unordered must clear Z too).
                a.mov(esi, eax)?;
                a.mov(edi, ecx)?;
                a.and(edi, 1u32)?;
                a.not(edi)?;
                a.and(esi, edi)?;
                a.shl(esi, 2u32)?;
                a.or(ecx, esi)?;
                a.mov(gs(OFF_NZCV), ecx)?;
                self.flags_from_nzcv(&mut a, false)?;
                self.carry_inverted = false;
            }
            IrOp::Fccmp { vn, vm, cond, size, nzcv } => {
                self.restore_guest_flags(&mut a)?;
                self.set_cond(&mut a, *cond, self.carry_inverted)?;
                a.movzx(ecx, al)?;
                if *size == 8 {
                    a.mov(rdi, qword_ptr(r14 + (CTX_VREGS + (*vn as usize & 31) * 16) as i32))?;
                    a.mov(rsi, qword_ptr(r14 + (CTX_VREGS + (*vm as usize & 31) * 16) as i32))?;
                } else {
                    a.mov(edi, dword_ptr(r14 + (CTX_VREGS + (*vn as usize & 31) * 16) as i32))?;
                    a.mov(esi, dword_ptr(r14 + (CTX_VREGS + (*vm as usize & 31) * 16) as i32))?;
                }
                // Flags = size | cond_true << 8 | nzcv << 16. ECX already holds
                // the JIT-evaluated condition; never put helper arguments in
                // R8-R11, they cache guest X3-X6.
                a.mov(edx, ecx)?;
                a.shl(edx, 8)?;
                a.or(edx, *size as i32)?;
                a.or(edx, (*nzcv as i32) << 16)?;
                self.load_helper(&mut a, core::mem::offset_of!(HostHelpers, phoenix_fccmp))?;
                self.call_safe(&mut a)?;
                a.mov(gs32(OFF_NZCV), eax)?;
                self.flags_from_nzcv(&mut a, false)?;
                self.flags_live = false;
                self.carry_inverted = false;
            }
            IrOp::Fcsel { vd, vn, vm, cond, size } => {
                let saved = self.flags_live;
                self.restore_guest_flags(&mut a)?;
                self.set_cond(&mut a, *cond, self.carry_inverted)?;
                a.movzx(ecx, al)?;
                let x = (CTX_VREGS + (*vn as usize & 31) * 16) as i32;
                let y = (CTX_VREGS + (*vm as usize & 31) * 16) as i32;
                let off = (CTX_VREGS + (*vd as usize & 31) * 16) as i32;
                a.mov(rax, qword_ptr(r14 + x))?;
                a.mov(rdx, qword_ptr(r14 + y))?;
                a.test(ecx, ecx)?;
                a.cmove(rax, rdx)?;
                if *size == 8 {
                    a.mov(qword_ptr(r14 + off), rax)?;
                } else {
                    a.mov(dword_ptr(r14 + off), eax)?;
                    a.mov(qword_ptr(r14 + off + 8), 0i32)?;
                }
                self.end_clobber(&mut a, saved)?;
            }
            IrOp::Fneg { vd, vn, size } => {
                let src = (CTX_VREGS + (*vn as usize & 31) * 16) as i32;
                let off = (CTX_VREGS + (*vd as usize & 31) * 16) as i32;
                if *size == 8 {
                    a.mov(rax, 0x8000_0000_0000_0000u64)?;
                    a.movq(xmm1, rax)?;
                    a.movq(xmm0, qword_ptr(r14 + src))?;
                    a.pxor(xmm0, xmm1)?;
                    a.movq(qword_ptr(r14 + off), xmm0)?;
                } else {
                    a.mov(rax, 0x8000_0000u64)?;
                    a.movd(xmm1, eax)?;
                    a.movd(xmm0, dword_ptr(r14 + src))?;
                    a.pxor(xmm0, xmm1)?;
                    a.movd(dword_ptr(r14 + off), xmm0)?;
                }
            }
            IrOp::Fsub { vd, vn, vm, size } => {
                a.movq(xmm0, qword_ptr(r14 + (CTX_VREGS + (*vn as usize & 31) * 16) as i32))?;
                a.movq(xmm1, qword_ptr(r14 + (CTX_VREGS + (*vm as usize & 31) * 16) as i32))?;
                let off = (CTX_VREGS + (*vd as usize & 31) * 16) as i32;
                if *size == 8 {
                    a.subsd(xmm0, xmm1)?;
                    a.movq(qword_ptr(r14 + off), xmm0)?;
                } else {
                    a.subss(xmm0, xmm1)?;
                    a.movd(dword_ptr(r14 + off), xmm0)?;
                    a.mov(qword_ptr(r14 + off + 8), 0i32)?;
                }
            }
            IrOp::Fadd { vd, vn, vm, size } => {
                a.movq(xmm0, qword_ptr(r14 + (CTX_VREGS + (*vn as usize & 31) * 16) as i32))?;
                a.movq(xmm1, qword_ptr(r14 + (CTX_VREGS + (*vm as usize & 31) * 16) as i32))?;
                let off = (CTX_VREGS + (*vd as usize & 31) * 16) as i32;
                if *size == 8 {
                    a.addsd(xmm0, xmm1)?;
                    a.movq(qword_ptr(r14 + off), xmm0)?;
                } else {
                    a.addss(xmm0, xmm1)?;
                    a.movd(dword_ptr(r14 + off), xmm0)?;
                    a.mov(qword_ptr(r14 + off + 8), 0i32)?;
                }
            }
            IrOp::Fmul { vd, vn, vm, size } => {
                a.movq(xmm0, qword_ptr(r14 + (CTX_VREGS + (*vn as usize & 31) * 16) as i32))?;
                a.movq(xmm1, qword_ptr(r14 + (CTX_VREGS + (*vm as usize & 31) * 16) as i32))?;
                let off = (CTX_VREGS + (*vd as usize & 31) * 16) as i32;
                if *size == 8 {
                    a.mulsd(xmm0, xmm1)?;
                    a.movq(qword_ptr(r14 + off), xmm0)?;
                } else {
                    a.mulss(xmm0, xmm1)?;
                    a.movd(dword_ptr(r14 + off), xmm0)?;
                    a.mov(qword_ptr(r14 + off + 8), 0i32)?;
                }
            }
            IrOp::FminMax { vd, vn, vm, size, min, propagate_nan } => {
                let off = (CTX_VREGS + (*vd as usize & 31) * 16) as i32;
                let x = (CTX_VREGS + (*vn as usize & 31) * 16) as i32;
                let y = (CTX_VREGS + (*vm as usize & 31) * 16) as i32;
                if *size == 8 {
                    a.movq(xmm0, qword_ptr(r14 + x))?;
                    a.movq(xmm1, qword_ptr(r14 + y))?;
                    a.mov(edx, *min as i32)?;
                    a.mov(ecx, *propagate_nan as i32)?;
                    a.sub(rsp, 8i32)?;
                    self.load_helper(&mut a, core::mem::offset_of!(HostHelpers, phoenix_fminmax_f64))?;
                    self.call_safe(&mut a)?;
                    a.add(rsp, 8i32)?;
                    a.movq(qword_ptr(r14 + off), xmm0)?;
                } else {
                    a.mov(eax, dword_ptr(r14 + x))?;
                    a.movd(xmm0, eax)?;
                    a.mov(eax, dword_ptr(r14 + y))?;
                    a.movd(xmm1, eax)?;
                    a.mov(edx, *min as i32)?;
                    a.mov(ecx, *propagate_nan as i32)?;
                    a.sub(rsp, 8i32)?;
                    self.load_helper(&mut a, core::mem::offset_of!(HostHelpers, phoenix_fminmax_f32))?;
                    self.call_safe(&mut a)?;
                    a.add(rsp, 8i32)?;
                    a.movd(dword_ptr(r14 + off), xmm0)?;
                    a.mov(qword_ptr(r14 + off + 8), 0i32)?;
                }
            }
            IrOp::Fnmul { vd, vn, vm, size } => {
                a.movq(xmm0, qword_ptr(r14 + (CTX_VREGS + (*vn as usize & 31) * 16) as i32))?;
                a.movq(xmm1, qword_ptr(r14 + (CTX_VREGS + (*vm as usize & 31) * 16) as i32))?;
                let off = (CTX_VREGS + (*vd as usize & 31) * 16) as i32;
                if *size == 8 {
                    a.mulsd(xmm0, xmm1)?;
                    a.mov(rax, 0x8000_0000_0000_0000u64)?;
                    a.movq(xmm1, rax)?;
                    a.pxor(xmm0, xmm1)?;
                    a.movq(qword_ptr(r14 + off), xmm0)?;
                } else {
                    a.movd(xmm0, dword_ptr(r14 + (CTX_VREGS + (*vn as usize & 31) * 16) as i32))?;
                    a.movd(xmm1, dword_ptr(r14 + (CTX_VREGS + (*vm as usize & 31) * 16) as i32))?;
                    a.mulss(xmm0, xmm1)?;
                    a.mov(eax, 0x8000_0000u32)?;
                    a.movd(xmm1, eax)?;
                    a.pxor(xmm0, xmm1)?;
                    a.movd(dword_ptr(r14 + off), xmm0)?;
                    a.mov(qword_ptr(r14 + off + 8), 0i32)?;
                }
            }
            IrOp::Fmadd { vd, vn, vm, va, size, sub, neg } => {
                let off = (CTX_VREGS + (*vd as usize & 31) * 16) as i32;
                a.movq(xmm0, qword_ptr(r14 + (CTX_VREGS + (*vn as usize & 31) * 16) as i32))?;
                a.movq(xmm1, qword_ptr(r14 + (CTX_VREGS + (*vm as usize & 31) * 16) as i32))?;
                a.movq(xmm2, qword_ptr(r14 + (CTX_VREGS + (*va as usize & 31) * 16) as i32))?;
                if *size == 8 {
                    if *sub {
                        a.mulsd(xmm0, xmm1)?;
                        a.subsd(xmm2, xmm0)?;
                        a.movq(xmm0, xmm2)?;
                    } else if self.features.has(CpuFeatures::FMA) {
                        a.vfmadd132sd(xmm0, xmm2, xmm1)?;
                    } else {
                        a.mulsd(xmm0, xmm1)?;
                        a.addsd(xmm0, xmm2)?;
                    }
                    if *neg {
                        a.mov(rax, 0x8000_0000_0000_0000u64)?;
                        a.movq(xmm1, rax)?;
                        a.pxor(xmm0, xmm1)?;
                    }
                    a.movq(qword_ptr(r14 + off), xmm0)?;
                } else {
                    if *sub {
                        a.mulss(xmm0, xmm1)?;
                        a.subss(xmm2, xmm0)?;
                        a.movaps(xmm0, xmm2)?;
                    } else if self.features.has(CpuFeatures::FMA) {
                        a.vfmadd132ss(xmm0, xmm2, xmm1)?;
                    } else {
                        a.mulss(xmm0, xmm1)?;
                        a.addss(xmm0, xmm2)?;
                    }
                    if *neg {
                        a.mov(rax, 0x8000_0000u64)?;
                        a.movd(xmm1, eax)?;
                        a.pxor(xmm0, xmm1)?;
                    }
                    a.movd(dword_ptr(r14 + off), xmm0)?;
                    a.mov(qword_ptr(r14 + off + 8), 0i32)?;
                }
            }
            IrOp::Scvtf { vd, rn, wide, dbl } => {
                let v = self.load_reg(&mut a, *rn, rax)?;
                a.mov(rax, v)?;
                if !*wide { a.movsxd(rax, eax)?; }
                let off = (CTX_VREGS + (*vd as usize & 31) * 16) as i32;
                if *dbl {
                    a.cvtsi2sd(xmm0, rax)?;
                    a.movq(qword_ptr(r14 + off), xmm0)?;
                } else {
                    a.cvtsi2ss(xmm0, rax)?;
                    a.movd(dword_ptr(r14 + off), xmm0)?;
                    a.mov(qword_ptr(r14 + off + 8), 0i32)?;
                }
            }
            IrOp::NeonMov { vd, vn, size } => {
                let src = (CTX_VREGS + (*vn as usize & 31) * 16) as i32;
                let dst = (CTX_VREGS + (*vd as usize & 31) * 16) as i32;
                if *size == 8 {
                    a.mov(rax, qword_ptr(r14 + src))?;
                    a.mov(qword_ptr(r14 + dst), rax)?;
                } else {
                    a.mov(eax, dword_ptr(r14 + src))?;
                    a.mov(dword_ptr(r14 + dst), eax)?;
                    a.mov(qword_ptr(r14 + dst + 8), 0i32)?;
                }
            }
            IrOp::Ucvtf { vd, rn, wide, dbl } => {
                let v = self.load_reg(&mut a, *rn, rax)?;
                a.mov(rax, v)?;
                let off = (CTX_VREGS + (*vd as usize & 31) * 16) as i32;
                if *dbl {
                    if *wide {
                        // Unsigned 64-bit: split into two positive halves and
                        // recombine. cvtsi2sd would treat bit 63 as a sign.
                        a.mov(rdx, rax)?;
                        a.shr(rax, 32)?;
                        a.and(edx, 0xffff_ffffu32)?;
                        a.cvtsi2sd(xmm1, rax)?;
                        a.cvtsi2sd(xmm0, rdx)?;
                        a.mov(rax, 0x41f0_0000_0000_0000u64)?; // 2^32 as double
                        a.movq(xmm2, rax)?;
                        a.mulsd(xmm1, xmm2)?;
                        a.addsd(xmm0, xmm1)?;
                    } else {
                        a.mov(eax, eax)?;
                        a.cvtsi2sd(xmm0, rax)?;
                    }
                    a.movq(qword_ptr(r14 + off), xmm0)?;
                } else {
                    if *wide {
                        // `ucvtf Sn, Xn` converts the full unsigned 64-bit
                        // value. Convert through a split double, then narrow.
                        a.mov(rdx, rax)?;
                        a.shr(rax, 32)?;
                        a.and(edx, 0xffff_ffffu32)?;
                        a.cvtsi2sd(xmm1, rax)?;
                        a.cvtsi2sd(xmm0, rdx)?;
                        a.mov(rax, 0x41f0_0000_0000_0000u64)?;
                        a.movq(xmm2, rax)?;
                        a.mulsd(xmm1, xmm2)?;
                        a.addsd(xmm0, xmm1)?;
                        a.cvtsd2ss(xmm0, xmm0)?;
                    } else {
                        a.mov(eax, eax)?;
                        a.cvtsi2ss(xmm0, rax)?;
                    }
                    a.movd(dword_ptr(r14 + off), xmm0)?;
                    a.mov(qword_ptr(r14 + off + 8), 0i32)?;
                }
            }
            IrOp::NeonFcvtzFixed { vd, vn, elem_bytes, q, unsigned, fbits } => {
                self.emit_vec_fixed_convert(&mut a, *vd, *vn, *elem_bytes, *q, *unsigned, *fbits, false, false)?;
            }
            IrOp::NeonFcvtzInt { vd, vn, elem_bytes, q, scalar, unsigned } => {
                self.emit_vec_fixed_convert(&mut a, *vd, *vn, *elem_bytes, *q, *unsigned, 0, false, *scalar)?;
            }
            IrOp::NeonScvtfFixed { vd, vn, elem_bytes, q, unsigned, fbits } => {
                self.emit_vec_fixed_convert(&mut a, *vd, *vn, *elem_bytes, *q, *unsigned, *fbits, true, false)?;
            }
            IrOp::NeonIntToFp { vd, vn, elem_bytes, q, unsigned } => {
                a.mov(rdi, r14)?;
                a.add(rdi, (CTX_VREGS + (*vd as usize & 31) * 16) as i32)?;
                a.mov(rsi, r14)?;
                a.add(rsi, (CTX_VREGS + (*vn as usize & 31) * 16) as i32)?;
                let flags = *elem_bytes as u64 | ((*q as u64) << 8) | ((*unsigned as u64) << 16);
                a.mov(rdx, flags as i64)?;
                self.load_helper(&mut a, core::mem::offset_of!(HostHelpers, phoenix_int_to_fp))?;
                self.call_safe(&mut a)?;
            }
            IrOp::NeonRecipEstimate { vd, vn, elem_bytes, q, rsqrt } => {
                a.mov(rdi, r14)?;
                a.add(rdi, (CTX_VREGS + (*vd as usize & 31) * 16) as i32)?;
                a.mov(rsi, r14)?;
                a.add(rsi, (CTX_VREGS + (*vn as usize & 31) * 16) as i32)?;
                let flags = *elem_bytes as u64 | ((*q as u64) << 8) | ((*rsqrt as u64) << 16);
                a.mov(rdx, flags as i64)?;
                self.load_helper(&mut a, core::mem::offset_of!(HostHelpers, phoenix_recip_estimate))?;
                self.call_safe(&mut a)?;
            }
            IrOp::NeonRecipStep { vd, vn, vm, elem_bytes, q, rsqrts } => {
                a.mov(rdi, r14)?;
                a.add(rdi, (CTX_VREGS + (*vd as usize & 31) * 16) as i32)?;
                a.mov(rsi, r14)?;
                a.add(rsi, (CTX_VREGS + (*vn as usize & 31) * 16) as i32)?;
                a.mov(rdx, r14)?;
                a.add(rdx, (CTX_VREGS + (*vm as usize & 31) * 16) as i32)?;
                let flags = *elem_bytes as u64 | ((*q as u64) << 8) | ((*rsqrts as u64) << 16);
                a.mov(rcx, flags as i64)?;
                self.load_helper(&mut a, core::mem::offset_of!(HostHelpers, phoenix_recip_step))?;
                self.call_safe(&mut a)?;
            }
            IrOp::NeonUxtl { vd, vn, elem_bytes, high } => {
                // UXTL zero-extends; PUNPCKL/H duplicates the bytes instead.
                // libzstd's frame-header path widens a nonzero dword, so the
                // duplicated low byte corrupted the sequence bit reader.
                a.movdqu(xmm0, slot(*vn))?;
                if *high { a.psrldq(xmm0, 8)?; }
                match *elem_bytes {
                    1 => a.pmovzxbw(xmm0, xmm0)?,
                    2 => a.pmovzxwd(xmm0, xmm0)?,
                    4 => a.pmovzxdq(xmm0, xmm0)?,
                    _ => return Err(JitError::Unsupported("NeonUxtl elem_bytes")),
                }
                a.movdqu(slot(*vd), xmm0)?;
            }
            IrOp::NeonSxtl { vd, vn, elem_bytes, high } => {
                a.movdqu(xmm0, slot(*vn))?;
                if *high { a.psrldq(xmm0, 8)?; }
                match *elem_bytes {
                    1 => a.pmovsxbw(xmm0, xmm0)?,
                    2 => a.pmovsxwd(xmm0, xmm0)?,
                    4 => a.pmovsxdq(xmm0, xmm0)?,
                    _ => return Err(JitError::Unsupported("NeonSxtl elem_bytes")),
                }
                a.movdqu(slot(*vd), xmm0)?;
            }
            IrOp::NeonCmeq { vd, vn, vm, lanes } => {
                a.movdqu(xmm0, slot(*vn))?;
                a.movdqu(xmm1, slot(*vm))?;
                match *lanes {
                    16 => a.pcmpeqb(xmm0, xmm1)?,
                    8 => a.pcmpeqw(xmm0, xmm1)?,
                    4 => a.pcmpeqd(xmm0, xmm1)?,
                    2 => a.pcmpeqq(xmm0, xmm1)?,
                    _ => return Err(JitError::Unsupported("NeonCmeq lanes")),
                }
                a.movdqu(slot(*vd), xmm0)?;
            }
            IrOp::NeonCmeqZero { vd, vn, lanes } => {
                a.movdqu(xmm0, slot(*vn))?;
                a.pxor(xmm1, xmm1)?;
                match *lanes {
                    16 => a.pcmpeqb(xmm0, xmm1)?,
                    8 => a.pcmpeqw(xmm0, xmm1)?,
                    4 => a.pcmpeqd(xmm0, xmm1)?,
                    2 => a.pcmpeqq(xmm0, xmm1)?,
                    _ => return Err(JitError::Unsupported("NeonCmeqZero lanes")),
                }
                a.movdqu(slot(*vd), xmm0)?;
            }
            IrOp::NeonAddhn { vd, vn, vm, immh, sub } => {
                a.movdqu(xmm0, slot(*vn))?;
                a.movdqu(xmm1, slot(*vm))?;
                match *immh {
                    4 => {
                        // ADDHN 8H->8B: (a + b) >> 8, then narrow. Clear the
                        // high byte of each word before packuswb, otherwise
                        // 0x01FE saturates to 0xFF instead of narrowing to 0x01.
                        if *sub { a.psubw(xmm0, xmm1)?; } else { a.paddw(xmm0, xmm1)?; }
                        a.psrlw(xmm0, 8u32)?;
                        a.mov(rax, 0x00ff00ff00ff00ffu64)?;
                        a.movq(xmm2, rax)?;
                        a.punpcklqdq(xmm2, xmm2)?; // replicate mask into both halves
                        a.pand(xmm0, xmm2)?;
                        a.pxor(xmm1, xmm1)?;
                        a.packuswb(xmm0, xmm1)?;
                    }
                    8 => {
                        if *sub { a.psubd(xmm0, xmm1)?; } else { a.paddd(xmm0, xmm1)?; }
                        a.psrld(xmm0, 16u32)?;
                        a.mov(rax, 0x0000ffff0000ffffu64)?;
                        a.movq(xmm2, rax)?;
                        a.punpcklqdq(xmm2, xmm2)?; // replicate mask into both halves
                        a.pand(xmm0, xmm2)?;
                        a.pxor(xmm1, xmm1)?;
                        a.packusdw(xmm0, xmm1)?;
                    }
                    _ => {
                        if *sub { a.psubq(xmm0, xmm1)?; } else { a.paddq(xmm0, xmm1)?; }
                        a.psrlq(xmm0, 32u32)?;
                        a.mov(rax, 0x00000000ffffffffu64)?;
                        a.movq(xmm2, rax)?;
                        a.punpcklqdq(xmm2, xmm2)?; // replicate mask into both halves
                        a.pand(xmm0, xmm2)?;
                        a.shufps(xmm0, xmm0, 0x58u32)?;
                    }
                }
                // Narrowing clears Vd[127:64]; write all 16 bytes with the
                // upper half zeroed.
                a.movq(xmm0, xmm0)?;
                a.movdqu(xmmword_ptr(r14 + (CTX_VREGS + (*vd as usize & 31) * 16) as i32), xmm0)?;
            }
            IrOp::NeonShrn { vd, vn, elem_bytes, q, shift, round } => {
                a.mov(rdi, r14)?;
                a.add(rdi, (CTX_VREGS + (*vd as usize & 31) * 16) as i32)?;
                a.mov(rsi, r14)?;
                a.add(rsi, (CTX_VREGS + (*vn as usize & 31) * 16) as i32)?;
                let flags = *elem_bytes as u64 | ((*q as u64) << 8)
                    | ((*shift as u64) << 16) | ((*round as u64) << 24);
                a.mov(rdx, flags as i64)?;
                self.load_helper(&mut a, core::mem::offset_of!(HostHelpers, phoenix_shrn))?;
                self.call_safe(&mut a)?;
            }            IrOp::NeonBitwise { vd, vn, vm, op } => {
                a.movdqu(xmm0, slot(*vn))?;
                a.movdqu(xmm1, slot(*vm))?;
                match *op {
                    0 => a.pand(xmm0, xmm1)?,   // AND
                    1 => a.por(xmm0, xmm1)?,    // ORR
                    2 => a.pxor(xmm0, xmm1)?,   // EOR
                    6 => {
                        // BIC (3-source): Vd = Vn & ~Vm.
                        a.movdqa(xmm2, xmm1)?;
                        a.pandn(xmm2, xmm0)?;
                        a.movdqu(xmm0, xmm2)?;
                    }
                    3 => {
                        // BSL: Vd = (Vn & Vd) | (Vm & ~Vd)
                        a.movdqu(xmm2, slot(*vd))?;
                        a.pand(xmm0, xmm2)?;
                        a.pandn(xmm2, xmm1)?;
                        a.por(xmm0, xmm2)?;
                    }
                    4 => {
                        // BIT: Vd = (Vn & Vm) | (Vd & ~Vm).
                        // iced's pandn(dest, src) computes ~dest & src.
                        a.movdqu(xmm2, slot(*vd))?;
                        a.movdqu(xmm3, xmm1)?;
                        a.pand(xmm0, xmm1)?;        // Vn & Vm
                        a.pandn(xmm3, xmm2)?;       // Vd & ~Vm
                        a.por(xmm0, xmm3)?;
                    }
                    5 => {
                        // BIF: Vd = (Vd & Vm) | (Vn & ~Vm).
                        a.movdqu(xmm2, slot(*vd))?;
                        a.movdqu(xmm3, xmm1)?;
                        a.pand(xmm2, xmm3)?;        // Vd & Vm
                        a.pandn(xmm3, xmm0)?;       // Vn & ~Vm
                        a.por(xmm2, xmm3)?;
                        a.movdqu(xmm0, xmm2)?;
                    }
                    _ => a.pandn(xmm0, xmm1)?,  // BIC: vn & ~vm
                }
                a.movdqu(slot(*vd), xmm0)?;
            }
            IrOp::Mvn { rd, rn, wide } => {
                let saved = self.begin_clobber(&mut a)?;
                self.load_reg(&mut a, *rn, rax)?;
                if *wide {
                    a.not(rax)?;
                } else {
                    a.not(eax)?;
                }
                self.store_reg(&mut a, *rd, rax)?;
                self.end_clobber(&mut a, saved)?;
            }
            IrOp::NeonInsD { vd, vn, dst, src } => {
                let src_off = (CTX_VREGS + (*vn as usize & 31) * 16 + (*src as usize & 1) * 8) as i32;
                let dst_off = (CTX_VREGS + (*vd as usize & 31) * 16 + (*dst as usize & 1) * 8) as i32;
                a.mov(rax, qword_ptr(r14 + src_off))?;
                a.mov(qword_ptr(r14 + dst_off), rax)?;
            }
            IrOp::NeonAddpScalar64 { vd, vn } => {
                a.movdqu(xmm0, slot(*vn))?;
                a.movdqa(xmm1, xmm0)?;
                a.punpckhqdq(xmm1, xmm1)?; // high 64-bit lane into the low half
                a.paddq(xmm0, xmm1)?;
                a.movq(rdx, xmm0)?;
                a.mov(qword_ptr(r14 + (CTX_VREGS + (*vd as usize & 31) * 16) as i32), rdx)?;
            }
            IrOp::NeonAddpB { vd, vn, vm, lanes } => {
                if *lanes == 2 {
                    a.movdqu(xmm0, slot(*vn))?;
                    a.pshufd(xmm2, xmm0, 0x01u32)?;
                    a.paddd(xmm0, xmm2)?;
                    a.movdqu(xmm1, slot(*vm))?;
                    a.pshufd(xmm3, xmm1, 0x01u32)?;
                    a.paddd(xmm1, xmm3)?;
                    a.shufps(xmm0, xmm1, 0b10_00_10_00)?;
                    a.movq(qword_ptr(r14 + (CTX_VREGS + (*vd as usize & 31) * 16) as i32), xmm0)?;
                    a.mov(qword_ptr(r14 + (CTX_VREGS + (*vd as usize & 31) * 16 + 8) as i32), 0i32)?;
                    return Ok(());
                }
                if *lanes == 4 {
                    a.movdqu(xmm0, slot(*vn))?;
                    a.pshufd(xmm2, xmm0, 0b1011_0001)?;
                    a.paddd(xmm0, xmm2)?;
                    a.movdqu(xmm1, slot(*vm))?;
                    a.pshufd(xmm3, xmm1, 0b1011_0001)?;
                    a.paddd(xmm1, xmm3)?;
                    a.shufps(xmm0, xmm1, 0b10_00_10_00)?;
                    a.movdqu(slot(*vd), xmm0)?;
                    return Ok(());
                }
                if *lanes != 16 {
                    return Err(JitError::Unsupported("NeonAddpB lanes"));
                }
                // Pairwise byte adds across Vn and Vm. Shift each vector by
                // one byte, add, then keep the even result bytes.
                a.movdqu(xmm0, slot(*vn))?;
                a.movdqa(xmm2, xmm0)?;
                a.mov(rdx, 0x0807_0605_0403_0201u64)?;
                a.movq(xmm4, rdx)?;
                a.mov(rdx, 0x800f_0e0d_0c0b_0a09u64)?;
                a.movq(xmm5, rdx)?;
                a.punpcklqdq(xmm4, xmm5)?;
                a.pshufb(xmm2, xmm4)?;
                a.paddb(xmm0, xmm2)?;
                a.movdqu(xmm1, slot(*vm))?;
                a.movdqa(xmm3, xmm1)?;
                a.pshufb(xmm3, xmm4)?;
                a.paddb(xmm1, xmm3)?;
                a.mov(rdx, 0x0e0c_0a08_0604_0200u64)?;
                a.movq(xmm4, rdx)?;
                a.punpcklqdq(xmm4, xmm4)?;
                a.pshufb(xmm0, xmm4)?;
                a.pshufb(xmm1, xmm4)?;
                a.punpcklqdq(xmm0, xmm1)?;
                a.movdqu(slot(*vd), xmm0)?;
            }
            IrOp::NeonLoadPost { vt, base, disp, size } => {
                self.load_reg(&mut a, *base, rdx)?;
                match *size {
                    16 => a.movdqu(xmm0, xmmword_ptr(rdx))?,
                    8 => a.movq(xmm0, qword_ptr(rdx))?,
                    4 => a.movd(xmm0, dword_ptr(rdx))?,
                    _ => return Err(JitError::Unsupported("neon load post size")),
                }
                a.movdqu(slot(*vt), xmm0)?;
                a.lea(rcx, qword_ptr(rdx + *disp as i32))?;
                self.store_reg(&mut a, *base, rcx)?;
            }
            IrOp::NeonLogImm { vd, imm8, cmode, q, bic } => {
                a.mov(rdi, r14)?;
                a.add(rdi, (CTX_VREGS + (*vd as usize & 31) * 16) as i32)?;
                let flags = *imm8 as u64 | ((*cmode as u64) << 8)
                    | ((*q as u64) << 16) | ((*bic as u64) << 24);
                a.mov(rsi, flags as i64)?;
                self.load_helper(&mut a, core::mem::offset_of!(HostHelpers, phoenix_vec_log_imm))?;
                self.call_safe(&mut a)?;
            }
            IrOp::NeonAddvB { vd, vn, elem_bytes } => {
                let src = (CTX_VREGS + (*vn as usize & 31) * 16) as i32;
                let dst = (CTX_VREGS + (*vd as usize & 31) * 16) as i32;
                a.mov(rax, qword_ptr(r14 + src))?;
                // Sum pairs of bytes, then 16-bit and 32-bit halves. The
                // architectural result is a single byte; mask at the end.
                a.mov(rdx, rax)?;
                a.shr(rdx, 8u32)?;
                a.mov(rcx, 0x00ff_00ff_00ff_00ffu64)?;
                a.and(rax, rcx)?;
                a.and(rdx, rcx)?;
                a.add(rax, rdx)?;
                a.mov(rdx, rax)?;
                a.shr(rdx, 16u32)?;
                a.mov(rcx, 0x0000_ffff_0000_ffffu64)?;
                a.and(rax, rcx)?;
                a.and(rdx, rcx)?;
                a.add(rax, rdx)?;
                a.mov(rdx, rax)?;
                a.shr(rdx, 32u32)?;
                a.add(eax, edx)?;
                a.movzx(rax, al)?;
                a.movq(xmm0, rax)?;
                let _ = elem_bytes; // 8B and 16B differ only in source width
                a.movdqu(xmmword_ptr(r14 + dst), xmm0)?;
            }
            IrOp::NeonRev { vd, vn, kind, size, q } => {
                let (lo, hi) = match (*kind, *size) {
                    (0, 0) => (0x0001_0203_0405_0607u64, 0x0809_0a0b_0c0d_0e0fu64),
                    (0, 1) => (0x0100_0302_0504_0706, 0x0908_0b0a_0d0c_0f0e),
                    (0, 2) => (0x0302_0100_0706_0504, 0x0b0a_0908_0f0e_0d0c),
                    (1, 0) => (0x0405_0607_0001_0203, 0x0c0d_0e0f_0809_0a0b),
                    (1, 1) => (0x0504_0706_0100_0302, 0x0d0c_0f0e_0908_0b0a),
                    (2, _) => (0x0607_0405_0203_0001, 0x0e0f_0c0d_0a0b_0809),
                    _ => return Err(JitError::Unsupported("NeonRev kind/size")),
                };
                a.mov(rdx, lo)?;
                a.movq(xmm1, rdx)?;
                a.mov(rdx, hi)?;
                a.movq(xmm2, rdx)?;
                a.punpcklqdq(xmm1, xmm2)?;
                a.movdqu(xmm0, slot(*vn))?;
                a.pshufb(xmm0, xmm1)?;
                if !*q {
                    a.mov(qword_ptr(r14 + (CTX_VREGS + (*vd as usize & 31) * 16 + 8) as i32), 0i32)?;
                }
                a.movdqu(slot(*vd), xmm0)?;
            }
            IrOp::NeonCnt { vd, vn, elem_bytes } => {                a.movdqu(xmm0, slot(*vn))?;
                a.lea(rdx, qword_ptr(r14 + CTX_CNT_LUT as i32))?;
                a.movdqu(xmm1, xmmword_ptr(rdx))?;
                a.pshufb(xmm0, xmm1)?;
                if *elem_bytes == 8 {
                    // CNT V.8B clears the upper 64 bits of the register.
                    a.mov(qword_ptr(r14 + (CTX_VREGS + (*vd as usize & 31) * 16 + 8) as i32), 0i32)?;
                }
                a.movdqu(slot(*vd), xmm0)?;
            }
            IrOp::FmovFromGpr { vd, rn, wide } => {
                let slot_off = (CTX_VREGS + (*vd as usize & 31) * 16) as i32;
                self.load_reg(&mut a, *rn, rax)?;
                if *wide {
                    a.mov(qword_ptr(r14 + slot_off), rax)?;
                } else {
                    // `fmov Sd, Wn` writes only Wn and zeroes the upper 96
                    // bits. Copying the whole 64-bit register left garbage in
                    // element 1 and corrupted glibc's computed timespec.
                    a.mov(dword_ptr(r14 + slot_off), eax)?;
                    a.mov(qword_ptr(r14 + slot_off + 4), 0i32)?;
                    a.mov(dword_ptr(r14 + slot_off + 12), 0i32)?;
                }
            }
            IrOp::FmovToGpr { rd, vn, wide } => {
                let slot_off = (CTX_VREGS + (*vn as usize & 31) * 16) as i32;
                if *wide {
                    a.mov(rax, qword_ptr(r14 + slot_off))?;
                } else {
                    a.mov(eax, dword_ptr(r14 + slot_off))?;
                }
                self.store_reg(&mut a, *rd, rax)?;
            }
            IrOp::NeonExt { vd, vn, vm, lsb } => {
                let imm4 = (*lsb & 0xF) as u32;
                a.movdqu(xmm0, slot(*vm))?;
                a.movdqu(xmm1, slot(*vn))?;
                a.palignr(xmm0, xmm1, imm4)?;
                a.movdqu(slot(*vd), xmm0)?;
            }
            IrOp::NeonExtImm { vd, vn, vm, imm4 } => {
                // EXT Vd,Vn,Vm,#imm4 == PALIGNR(Vm, Vn, imm4): concatenated
                // bytes (Vm:Vn) shifted right by imm4*8.
                a.movdqu(xmm0, slot(*vm))?;
                a.movdqu(xmm1, slot(*vn))?;
                a.palignr(xmm0, xmm1, *imm4 as u32)?;
                a.movdqu(slot(*vd), xmm0)?;
            }
            IrOp::NeonTbl { vd, vn, vm, tables, elem_bytes, extend } => {
                a.mov(rdi, r14)?; a.add(rdi, (CTX_VREGS + (*vd as usize & 31) * 16) as i32)?;
                a.mov(rsi, r14)?; a.add(rsi, (CTX_VREGS + (*vn as usize & 31) * 16) as i32)?;
                a.mov(rdx, r14)?; a.add(rdx, (CTX_VREGS + (*vm as usize & 31) * 16) as i32)?;
                let flags = (*tables as u64)
                    | ((*elem_bytes as u64) << 8)
                    | ((*extend as u64) << 16);
                a.mov(rcx, flags)?;
                self.load_helper(&mut a, core::mem::offset_of!(HostHelpers, phoenix_tbl))?;
                self.call_safe(&mut a)?;
            }
            IrOp::NeonStorePair { vt, vt2, base, disp, mode, elem_bytes } => {
                let b = self.load_reg(&mut a, *base, rdx)?;
                a.mov(rdx, b)?;
                if *mode == 1 {
                    // Pre-indexed: base writeback before the stores.
                    a.lea(rdx, qword_ptr(rdx + *disp as i32))?;
                    self.store_reg(&mut a, *base, rdx)?;
                } else if *mode == 0 {
                    // Signed-offset form: disp is part of the address, but the
                    // base register is not updated. Ignoring it made every
                    // `stp q, q, [sp, #imm]` clobber [SP] / [SP+16].
                    a.lea(rdx, qword_ptr(rdx + *disp as i32))?;
                }
                let step = *elem_bytes as i64;
                match *elem_bytes {
                    4 => {
                        a.movd(xmm0, slot(*vt))?;
                        a.movd(dword_ptr(rdx), xmm0)?;
                        a.movd(xmm1, slot(*vt2))?;
                        a.movd(dword_ptr(rdx + step), xmm1)?;
                    }
                    8 => {
                        a.movq(xmm0, slot(*vt))?;
                        a.movq(qword_ptr(rdx), xmm0)?;
                        a.movq(xmm1, slot(*vt2))?;
                        a.movq(qword_ptr(rdx + step), xmm1)?;
                    }
                    _ => {
                        a.movdqu(xmm0, slot(*vt))?;
                        a.movdqu(xmmword_ptr(rdx), xmm0)?;
                        a.movdqu(xmm1, slot(*vt2))?;
                        a.movdqu(xmmword_ptr(rdx + step), xmm1)?;
                    }
                }
                if *mode == 2 {
                    a.lea(rsi, qword_ptr(rdx + *disp as i32))?;
                    self.store_reg(&mut a, *base, rsi)?;
                }
            }
            IrOp::NeonLoadPair { vt, vt2, base, disp, mode, elem_bytes } => {
                let b = self.load_reg(&mut a, *base, rdx)?;
                a.mov(rdx, b)?;
                if *mode == 1 {
                    a.lea(rdx, qword_ptr(rdx + *disp as i32))?;
                    self.store_reg(&mut a, *base, rdx)?;
                } else if *mode == 0 {
                    // Signed-offset form: include disp in the load address.
                    a.lea(rdx, qword_ptr(rdx + *disp as i32))?;
                }
                let step = *elem_bytes as i64;
                match *elem_bytes {
                    4 => {
                        a.movd(xmm0, dword_ptr(rdx))?;
                        a.movd(xmm1, dword_ptr(rdx + step))?;
                        a.movd(slot(*vt), xmm0)?;
                        a.movd(slot(*vt2), xmm1)?;
                    }
                    8 => {
                        a.movq(xmm0, qword_ptr(rdx))?;
                        a.movq(xmm1, qword_ptr(rdx + step))?;
                        a.movq(slot(*vt), xmm0)?;
                        a.movq(slot(*vt2), xmm1)?;
                    }
                    _ => {
                        a.movdqu(xmm0, xmmword_ptr(rdx))?;
                        a.movdqu(xmm1, xmmword_ptr(rdx + step))?;
                        a.movdqu(slot(*vt), xmm0)?;
                        a.movdqu(slot(*vt2), xmm1)?;
                    }
                }
                if *mode == 2 {
                    a.lea(rsi, qword_ptr(rdx + *disp as i32))?;
                    self.store_reg(&mut a, *base, rsi)?;
                }
            }
            IrOp::NeonDup8 { vd, rn } => {
                let v = self.load_reg(&mut a, *rn, rax)?;
                a.mov(rax, v)?;
                a.movzx(eax, al)?;
                a.movd(xmm0, eax)?;
                a.punpcklbw(xmm0, xmm0)?;
                a.punpcklwd(xmm0, xmm0)?;
                a.punpckldq(xmm0, xmm0)?;
                a.movq(rax, xmm0)?;
                let off = (CTX_VREGS + (*vd as usize & 31) * 16) as i32;
                a.mov(qword_ptr(r14 + off), rax)?;
                a.mov(qword_ptr(r14 + off + 8), 0i32)?;
            }
            IrOp::NeonDup { vd, rn, elem_bytes } => {
                let v = self.load_reg(&mut a, *rn, rax)?;
                a.mov(rax, v)?;
                match *elem_bytes {
                    1 => {
                        a.movzx(eax, al)?;
                        a.movd(xmm0, eax)?;
                        a.punpcklbw(xmm0, xmm0)?;
                        a.punpcklwd(xmm0, xmm0)?;
                        a.punpckldq(xmm0, xmm0)?;
                        a.punpcklqdq(xmm0, xmm0)?;
                    }
                    2 => {
                        a.movzx(eax, ax)?;
                        a.movd(xmm0, eax)?;
                        a.punpcklwd(xmm0, xmm0)?;
                        a.punpckldq(xmm0, xmm0)?;
                        a.punpcklqdq(xmm0, xmm0)?;
                    }
                    4 => {
                        a.movd(xmm0, eax)?;
                        a.punpckldq(xmm0, xmm0)?;
                        a.punpcklqdq(xmm0, xmm0)?;
                    }
                    8 => {
                        a.movq(xmm0, rax)?;
                        a.punpcklqdq(xmm0, xmm0)?;
                    }
                    _ => return Err(JitError::Unsupported("NeonDup elem_bytes")),
                }
                a.movdqu(slot(*vd), xmm0)?;
            }
            IrOp::CntB { rd } => {
                a.mov(rax, 16u64)?;
                self.store_reg(&mut a, *rd, rax)?;
            }
            IrOp::NeonCmeq8 { vd, vn, vm } => {
                // 64-bit (Q=0) SIMD compares zero the upper half of Vd.
                // Preserving it made memchr-style loops see stale 0xff lanes.
                let off = (CTX_VREGS + (*vd as usize & 31) * 16) as i32;
                a.movq(xmm0, qword_ptr(r14 + (CTX_VREGS + (*vn as usize & 31) * 16) as i32))?;
                a.movq(xmm1, qword_ptr(r14 + (CTX_VREGS + (*vm as usize & 31) * 16) as i32))?;
                a.pcmpeqb(xmm0, xmm1)?;
                a.pxor(xmm2, xmm2)?;
                a.punpcklqdq(xmm0, xmm2)?;
                a.movdqu(xmmword_ptr(r14 + off), xmm0)?;
            }
            IrOp::NeonCmltZero { vd, vn, elem_bytes } => {
                a.movdqu(xmm0, slot(*vn))?;
                a.pxor(xmm1, xmm1)?;
                match *elem_bytes {
                    1 => a.pcmpgtb(xmm1, xmm0)?,
                    2 => a.pcmpgtw(xmm1, xmm0)?,
                    4 => a.pcmpgtd(xmm1, xmm0)?,
                    8 => a.pcmpgtq(xmm1, xmm0)?,
                    _ => return Err(JitError::Unsupported("CMLT elem size")),
                }
                a.movdqu(slot(*vd), xmm1)?;
            }
            IrOp::NeonCmpZeroScalar { vd, vn, kind } => {
                a.movdqu(xmm0, slot(*vn))?;
                a.pxor(xmm2, xmm2)?;
                match *kind {
                    0 => {
                        // GT: vn > 0.
                        a.movdqu(xmm1, xmm0)?;
                        a.pcmpgtq(xmm1, xmm2)?;
                    }
                    3 => {
                        // LT: 0 > vn.
                        a.movdqu(xmm1, xmm2)?;
                        a.pcmpgtq(xmm1, xmm0)?;
                    }
                    1 => {
                        // GE: !(0 > vn).
                        a.movdqu(xmm1, xmm2)?;
                        a.pcmpgtq(xmm1, xmm0)?;
                        a.pcmpeqd(xmm3, xmm3)?;
                        a.pxor(xmm1, xmm3)?;
                    }
                    2 => {
                        // LE: !(vn > 0).
                        a.movdqu(xmm1, xmm0)?;
                        a.pcmpgtq(xmm1, xmm2)?;
                        a.pcmpeqd(xmm3, xmm3)?;
                        a.pxor(xmm1, xmm3)?;
                    }
                    _ => return Err(JitError::Unsupported("NeonCmpZeroScalar kind")),
                }
                let off = (CTX_VREGS + (*vd as usize & 31) * 16) as i32;
                a.movq(qword_ptr(r14 + off), xmm1)?;
                a.mov(qword_ptr(r14 + off + 8), 0i32)?;
            }
            IrOp::FmovFloatImm { vd, bits, size } => {
                let off = (CTX_VREGS + (*vd as usize & 31) * 16) as i32;
                a.mov(rax, *bits as i64)?;
                a.mov(qword_ptr(r14 + off), rax)?;
                if *size == 4 {
                    a.mov(qword_ptr(r14 + off + 8), 0i32)?;
                }
            }
            IrOp::NeonDupElem { vd, vn, index, elem_bytes } => {
                let off = (CTX_VREGS + (*vn as usize & 31) * 16
                    + (*index as usize) * (*elem_bytes as usize)) as i32;
                match *elem_bytes {
                    8 => a.mov(rax, qword_ptr(r14 + off))?,
                    4 => a.mov(eax, dword_ptr(r14 + off))?,
                    2 => a.movzx(eax, word_ptr(r14 + off))?,
                    1 => a.movzx(eax, byte_ptr(r14 + off))?,
                    _ => return Err(JitError::Unsupported("NeonDupElem elem_bytes")),
                }
                match *elem_bytes {
                    1 => {
                        a.movd(xmm0, eax)?;
                        a.punpcklbw(xmm0, xmm0)?;
                        a.punpcklwd(xmm0, xmm0)?;
                        a.punpckldq(xmm0, xmm0)?;
                        a.punpcklqdq(xmm0, xmm0)?;
                    }
                    2 => {
                        a.movd(xmm0, eax)?;
                        a.punpcklwd(xmm0, xmm0)?;
                        a.punpckldq(xmm0, xmm0)?;
                        a.punpcklqdq(xmm0, xmm0)?;
                    }
                    4 => {
                        a.movd(xmm0, eax)?;
                        a.punpckldq(xmm0, xmm0)?;
                        a.punpcklqdq(xmm0, xmm0)?;
                    }
                    8 => { a.movq(xmm0, rax)?; a.punpcklqdq(xmm0, xmm0)?; }
                    _ => unreachable!(),
                }
                a.movdqu(slot(*vd), xmm0)?;
            }
            IrOp::NeonInsGpr { vd, rn, dst, elem_bytes } => {
                let v = self.load_reg(&mut a, *rn, rax)?;
                a.mov(rax, v)?;
                // `ins Vd.<T>[lane], Xn` writes element `lane`, i.e. byte
                // offset `lane * elem_bytes` inside the 16-byte vector. The
                // old `(dst & 1) * 8 + (8 - elem_bytes)` formula used the
                // wrong lane for every element width except 8-byte lane 1.
                let off = (CTX_VREGS + (*vd as usize & 31) * 16
                    + (*dst as usize) * (*elem_bytes as usize)) as i32;
                match *elem_bytes {
                    8 => a.mov(qword_ptr(r14 + off), rax)?,
                    4 => a.mov(dword_ptr(r14 + off), eax)?,
                    2 => a.mov(word_ptr(r14 + off), ax)?,
                    1 => a.mov(byte_ptr(r14 + off), al)?,
                    _ => return Err(JitError::Unsupported("NeonInsGpr elem_bytes")),
                }
            }
            IrOp::NeonMovFrom { rt, vn } => {
                a.movdqu(xmm0, slot(*vn))?;
                a.movq(rax, xmm0)?;
                self.store_reg(&mut a, *rt, rax)?;
            }
            IrOp::NeonMovImm { vd, imm8, elem_bytes, q } => {
                let b = *imm8 as u64;
                let wide = match *elem_bytes {
                    1 => b * 0x0101_0101_0101_0101u64,
                    2 => b * 0x0001_0001_0001_0001u64,
                    4 => b | (b << 32),
                    8 => {
                        let mut v = 0u64;
                        for i in 0..8 {
                            if (b >> i) & 1 != 0 { v |= 0xffu64 << (i * 8); }
                        }
                        v
                    }
                    _ => return Err(JitError::Unsupported("NeonMovImm elem_bytes")),
                };
                a.mov(rax, wide)?;
                a.movq(xmm0, rax)?;
                if *q {
                    a.punpcklqdq(xmm0, xmm0)?;
                } else {
                    // 64-bit form leaves the high half of the vector intact.
                    let hi = (CTX_VREGS + (*vd as usize & 31) * 16 + 8) as i32;
                    a.movq(xmm1, qword_ptr(r14 + hi))?;
                    a.punpcklqdq(xmm0, xmm1)?;
                }
                a.movdqu(slot(*vd), xmm0)?;
            }
            IrOp::NeonMvni { vd, imm8, elem_bytes, q } => {
                let b = *imm8 as u64;
                let mut wide = match *elem_bytes {
                    1 => b * 0x0101_0101_0101_0101u64,
                    2 => b * 0x0001_0001_0001_0001u64,
                    4 => b | (b << 32),
                    8 => {
                        let mut v = 0u64;
                        for i in 0..8 {
                            if (b >> i) & 1 != 0 { v |= 0xffu64 << (i * 8); }
                        }
                        v
                    }
                    _ => return Err(JitError::Unsupported("NeonMvni elem_bytes")),
                };
                wide = !wide;
                a.mov(rax, wide)?;
                a.movq(xmm0, rax)?;
                if *q {
                    a.punpcklqdq(xmm0, xmm0)?;
                } else {
                    let hi = (CTX_VREGS + (*vd as usize & 31) * 16 + 8) as i32;
                    a.movq(xmm1, qword_ptr(r14 + hi))?;
                    a.punpcklqdq(xmm0, xmm1)?;
                }
                a.movdqu(slot(*vd), xmm0)?;
            }
            IrOp::NeonZero { vd } => {
                a.pxor(xmm0, xmm0)?;
                a.movdqu(slot(*vd), xmm0)?;
            }
            IrOp::NeonLd1Multi { vt, count, base, elem_bytes, post } => {
                let b = self.load_reg(&mut a, *base, rdx)?;
                a.mov(rdx, b)?;
                for i in 0..(*count as usize) {
                    let dst = slot(((*vt as usize + i) & 31) as u8);
                    match *elem_bytes {
                        16 => a.movdqu(xmm0, xmmword_ptr(rdx + (i * 16) as i32))?,
                        8 => a.movq(xmm0, qword_ptr(rdx + (i * 8) as i32))?,
                        _ => return Err(JitError::Unsupported("NeonLd1Multi elem_bytes")),
                    }
                    a.movdqu(dst, xmm0)?;
                }
                if *post {
                    a.lea(rcx, qword_ptr(rdx + (*count as i32) * (*elem_bytes as i32)))?;
                    self.store_reg(&mut a, *base, rcx)?;
                }
            }
            IrOp::NeonSt1Multi { vt, count, base, elem_bytes, post } => {
                let b = self.load_reg(&mut a, *base, rdx)?;
                a.mov(rdx, b)?;
                for i in 0..(*count as usize) {
                    let src = ((*vt as usize + i) & 31) as u8;
                    match *elem_bytes {
                        16 => {
                            a.movdqu(xmm0, slot(src))?;
                            a.movdqu(xmmword_ptr(rdx + (i * 16) as i32), xmm0)?;
                        }
                        8 => {
                            let off = (CTX_VREGS + (src as usize) * 16) as i32;
                            a.movq(xmm0, qword_ptr(r14 + off))?;
                            a.movq(qword_ptr(rdx + (i * 8) as i32), xmm0)?;
                        }
                        _ => return Err(JitError::Unsupported("NeonSt1Multi elem_bytes")),
                    }
                }
                if *post {
                    a.lea(rcx, qword_ptr(rdx + (*count as i32) * (*elem_bytes as i32)))?;
                    self.store_reg(&mut a, *base, rcx)?;
                }
            }
            IrOp::NeonLoad { vt, base, disp, size, mode } => {
                let b = self.load_reg(&mut a, *base, rdx)?;
                a.mov(rdx, b)?;
                if *mode == 1 {
                    a.lea(rdx, qword_ptr(rdx + *disp as i32))?;
                    self.store_reg(&mut a, *base, rdx)?;
                } else if *mode == 0 {
                    a.lea(rdx, qword_ptr(rdx + *disp as i32))?;
                }
                match *size {
                    16 => {
                        a.movdqu(xmm0, xmmword_ptr(rdx))?;
                        a.movdqu(slot(*vt), xmm0)?;
                    }
                    8 => {
                        // movq from memory zero-extends bits [127:64] in xmm0.
                        a.movq(xmm0, qword_ptr(rdx))?;
                        a.movdqu(slot(*vt), xmm0)?;
                    }
                    4 => {
                        a.movd(xmm0, dword_ptr(rdx))?;
                        a.movdqu(slot(*vt), xmm0)?;
                    }
                    2 => {
                        a.movzx(eax, word_ptr(rdx))?;
                        a.movd(xmm0, eax)?;
                        a.movdqu(slot(*vt), xmm0)?;
                    }
                    1 => {
                        a.movzx(eax, byte_ptr(rdx))?;
                        a.movd(xmm0, eax)?;
                        a.movdqu(slot(*vt), xmm0)?;
                    }
                    _ => return Err(JitError::Unsupported("NeonLoad size")),
                }
                if *mode == 2 {
                    a.lea(rsi, qword_ptr(rdx + *disp as i32))?;
                    self.store_reg(&mut a, *base, rsi)?;
                }
            }
            IrOp::NeonLoadLiteral { vt, target, size } => {
                a.mov(rax, *target)?;
                match *size {
                    16 => {
                        a.movdqu(xmm0, xmmword_ptr(rax))?;
                        a.movdqu(slot(*vt), xmm0)?;
                    }
                    8 => {
                        a.movq(xmm0, qword_ptr(rax))?;
                        a.movdqu(slot(*vt), xmm0)?;
                    }
                    4 => {
                        a.movd(xmm0, dword_ptr(rax))?;
                        a.movdqu(slot(*vt), xmm0)?;
                    }
                    _ => return Err(JitError::Unsupported("NeonLoadLiteral size")),
                }
            }
            IrOp::NeonStore { vt, base, disp, size, mode } => {
                let b = self.load_reg(&mut a, *base, rdx)?;
                a.mov(rdx, b)?;
                if *mode == 1 {
                    a.lea(rdx, qword_ptr(rdx + *disp as i32))?;
                    self.store_reg(&mut a, *base, rdx)?;
                } else if *mode == 0 {
                    a.lea(rdx, qword_ptr(rdx + *disp as i32))?;
                }
                match *size {
                    16 => {
                        a.movdqu(xmm0, slot(*vt))?;
                        a.movdqu(xmmword_ptr(rdx), xmm0)?;
                    }
                    8 | 4 | 2 | 1 => {
                        let slot_off = (CTX_VREGS + (*vt as usize & 31) * 16) as i32;
                        match *size {
                            8 => {
                                a.movq(xmm0, qword_ptr(r14 + slot_off))?;
                                a.movq(qword_ptr(rdx), xmm0)?;
                            }
                            4 => {
                                a.movd(xmm0, dword_ptr(r14 + slot_off))?;
                                a.movd(dword_ptr(rdx), xmm0)?;
                            }
                            2 => {
                                a.movzx(eax, word_ptr(r14 + slot_off))?;
                                a.mov(word_ptr(rdx), ax)?;
                            }
                            _ => {
                                a.mov(al, byte_ptr(r14 + slot_off))?;
                                a.mov(byte_ptr(rdx), al)?;
                            }
                        }
                    }
                    _ => return Err(JitError::Unsupported("NeonStore size")),
                }
                if *mode == 2 {
                    a.lea(rsi, qword_ptr(rdx + *disp as i32))?;
                    self.store_reg(&mut a, *base, rsi)?;
                }
            }
            IrOp::NeonStoreReg { vt, base, index, lsl, store, size } => {
                let saved = self.begin_clobber(&mut a)?;
                let b = self.load_reg(&mut a, *base, rax)?;
                let i = self.load_reg(&mut a, *index, rdx)?;
                a.mov(rax, b)?;
                a.mov(rdx, i)?;
                // The decoder stores scale = log2(elem_bytes) - 2, so the
                // actual ARM `lsl #N` is scale + 2. Shifting by `scale` alone
                // made `ldr d31,[x2,x3,lsl#3]` index by *2 instead of *8,
                // loading the wrong table entry in libm's pow.
                if *lsl != 0 {
                    a.shl(rdx, *lsl + 2)?;
                }
                a.add(rax, rdx)?;
                if *store {
                    match *size {
                        4 => { a.movd(xmm0, slot(*vt))?; a.movd(dword_ptr(rax), xmm0)?; }
                        8 => { a.movq(xmm0, slot(*vt))?; a.movq(qword_ptr(rax), xmm0)?; }
                        _ => { a.movdqu(xmm0, slot(*vt))?; a.movdqu(xmmword_ptr(rax), xmm0)?; }
                    }
                } else {
                    match *size {
                        4 => { a.movd(xmm0, dword_ptr(rax))?; a.movd(slot(*vt), xmm0)?; }
                        8 => { a.movq(xmm0, qword_ptr(rax))?; a.movq(slot(*vt), xmm0)?; }
                        _ => { a.movdqu(xmm0, xmmword_ptr(rax))?; a.movdqu(slot(*vt), xmm0)?; }
                    }
                }
                self.end_clobber(&mut a, saved)?;
            }
            IrOp::Cpyfp { dst, src, count } => {
                self.spill_all(&mut a)?;
                let c = self.load_reg(&mut a, *count, rcx)?;
                a.mov(rdx, c)?;
                a.push(rdx)?;
                let v = self.load_reg(&mut a, *src, rsi)?;
                a.push(rsi)?;
                a.push(rdi)?;
                let d = self.load_reg(&mut a, *dst, rdi)?;
                a.mov(rdi, d)?;
                a.mov(rsi, v)?;
                self.load_helper(&mut a, core::mem::offset_of!(HostHelpers, phoenix_mops_copy))?;
                self.call_safe(&mut a)?;
                a.pop(rdi)?;
                a.pop(rsi)?;
                a.pop(rdx)?;
                a.mov(gs(CpuState::reg_offset(*dst)), rax)?;
                self.store_reg(&mut a, *dst, rax)?;
                a.mov(rax, rsi)?;
                a.add(rax, rdx)?;
                a.mov(gs(CpuState::reg_offset(*src)), rax)?;
                self.store_reg(&mut a, *src, rax)?;
                // MOPS advances the count register too.  The prologue form
                // already copied the whole range here, and `cpyfm`/`cpyfe`
                // are no-ops, so leave Xm at zero like the real instruction.
                a.mov(rax, 0u64)?;
                self.store_reg(&mut a, *count, rax)?;
            }
            IrOp::Setm { dst, value, count } => {
                self.spill_all(&mut a)?;
                let c = self.load_reg(&mut a, *count, rcx)?;
                a.mov(rdx, c)?;
                a.push(rdx)?;
                let v = self.load_reg(&mut a, *value, rsi)?;
                a.push(rsi)?;
                a.push(rdi)?;
                let d = self.load_reg(&mut a, *dst, rdi)?;
                a.mov(rdi, d)?;
                a.mov(rsi, v)?;
                self.load_helper(&mut a, core::mem::offset_of!(HostHelpers, phoenix_mops_set))?;
                self.call_safe(&mut a)?;
                a.pop(rdi)?;
                a.pop(rsi)?;
                a.pop(rdx)?;
                a.mov(gs(CpuState::reg_offset(*dst)), rax)?;
                self.store_reg(&mut a, *dst, rax)?;
                // Same as Cpyfp: setp consumed the whole count, so xN must
                // reach zero before the (now no-op) setm/sete continuations.
                a.mov(rax, 0u64)?;
                self.store_reg(&mut a, *count, rax)?;
            }
            IrOp::Whilelo { .. } => {
                // Predicate shadow state is not consulted by the scalar paths
                // the emulator currently executes; keep the instruction a
                // no-op instead of exiting with UNSUPPORTED.
                a.nop()?;
            }
            IrOp::Raw(insn) => {
                log_fallback_once("raw", *insn, self.cur_pc);
                self.cur_op = IrOpName::Raw;
                self.spill_all(&mut a)?;
                a.mov(edi, *insn as i32)?;
                a.mov(rsi, r15)?;
                self.call_helper(&mut a, CTX_RAW_FN)?;
                self.reload_all(&mut a)?;
                self.exit_with(&mut a, exit::UNSUPPORTED, *insn as u64)?;
            }
        }
        self.commit(&mut a, &specs)?;
        Ok(())
    }

    // ---- small helpers used by emit_op ---------------------------------

    fn add_imm(
        &mut self,
        a: &mut CodeAssembler,
        dst: AsmRegister64,
        imm: u64,
        flags: &FlagInfo,
        add: bool,
        wide: bool,
    ) -> Result<(), JitError> {
        if flags.flags_written {
            // AArch64 W-register ADDS/SUBS operate on 32 bits. Silently using
            // the 64-bit form let a nonzero upper half leak into NZCV.
            if let Ok(v) = i32::try_from(imm as i64) {
                if wide {
                    if add { a.add(dst, v)?; } else { a.sub(dst, v)?; }
                } else if add { a.add(eax, v)?; } else { a.sub(eax, v)?; }
            } else {
                a.mov(rcx, imm)?;
                if wide {
                    if add { a.add(dst, rcx)?; } else { a.sub(dst, rcx)?; }
                } else if add { a.add(eax, ecx)?; } else { a.sub(eax, ecx)?; }
            }
            // ADDS/CMN: x86 CF == ARM C. SUBS/CMP: inverted.
            self.carry_inverted = !add;
            self.flags_live = true;
        } else {
            // LEA disp32 is sign-extended; only use it when the full 64-bit
            // delta fits. Otherwise materialise the immediate (flags are dead
            // on this path, so clobbering EFLAGS is harmless).
            if !wide { a.mov(eax, eax)?; }
            let delta = if add { imm as i64 } else { (imm as i64).wrapping_neg() };
            if let Ok(v) = i32::try_from(delta) {
                a.lea(dst, qword_ptr(dst + v))?;
            } else {
                a.mov(rcx, imm)?;
                if add { a.add(dst, rcx)?; } else { a.sub(dst, rcx)?; }
            }
        }
        Ok(())
    }

    fn clear_ras(&self, a: &mut CodeAssembler) -> Result<(), JitError> {
        a.mov(ctx(CTX_SRAS_SP), 0i32)?;
        Ok(())
    }

    fn push_ras(&self, a: &mut CodeAssembler, return_pc: u64) -> Result<(), JitError> {
        let mut have_slot = a.create_label();
        a.mov(rax, ctx(CTX_SRAS_SP))?;
        a.cmp(rax, 64i32)?;
        a.jb(have_slot)?;
        // Circular overflow: shift sras[1..64] down into sras[0..63].
        a.mov(rcx, 1u64)?;
        let mut loop_label = a.create_label();
        a.set_label(&mut loop_label)?;
        a.mov(rdx, qword_ptr(r14 + rcx * 8 + CTX_SRAS as i32))?;
        a.mov(qword_ptr(r14 + rcx * 8 - 8 + CTX_SRAS as i32), rdx)?;
        a.add(rcx, 1i32)?;
        a.cmp(rcx, 64i32)?;
        a.jb(loop_label)?;
        a.mov(rax, 63u64)?;
        a.set_label(&mut have_slot)?;
        a.mov(rdx, return_pc)?;
        a.mov(qword_ptr(r14 + rax * 8 + CTX_SRAS as i32), rdx)?;
        a.add(rax, 1i32)?;
        a.mov(ctx(CTX_SRAS_SP), rax)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_vec_fixed_convert(
        &mut self,
        a: &mut CodeAssembler,
        vd: u8,
        vn: u8,
        elem_bytes: u8,
        q: bool,
        unsigned: bool,
        fbits: u8,
        to_fp: bool,
        scalar: bool,
    ) -> Result<(), JitError> {
        a.mov(rdi, r14)?;
        a.add(rdi, (CTX_VREGS + (vd as usize & 31) * 16) as i32)?;
        a.mov(rsi, r14)?;
        a.add(rsi, (CTX_VREGS + (vn as usize & 31) * 16) as i32)?;
        let flags = elem_bytes as u64 | ((q as u64) << 8) | ((unsigned as u64) << 16)
            | ((scalar as u64) << 24) | ((fbits as u64) << 32);
        a.mov(rdx, flags as i64)?;
        if to_fp {
            self.load_helper(a, core::mem::offset_of!(HostHelpers, phoenix_scvtf_fixed_vec))?;
        } else {
            self.load_helper(a, core::mem::offset_of!(HostHelpers, phoenix_fcvtz_fixed_vec))?;
        }
        self.call_safe(a)?;
        Ok(())
    }

    fn neon_int(
        &mut self,
        a: &mut CodeAssembler,
        vd: u8,
        vn: u8,
        vm: u8,
        lanes: u8,
        elem_bytes: u8,
        fp: bool,
        op: NeonInt,
    ) -> Result<(), JitError> {
        if lanes != 4 && lanes != 2 && lanes != 8 && lanes != 16 {
            self.cur_op = IrOpName::Neon;
            return self.neon_fallback(a, 0x10);
        }
        a.movdqu(xmm0, slot(vn))?;
        a.movdqu(xmm1, slot(vm))?;
        if fp {
            match (op, elem_bytes) {
                (NeonInt::Add, 4) => { a.addps(xmm0, xmm1)?; }
                (NeonInt::Add, 8) => { a.addpd(xmm0, xmm1)?; }
                (NeonInt::Sub, 4) => { a.subps(xmm0, xmm1)?; }
                (NeonInt::Sub, 8) => { a.subpd(xmm0, xmm1)?; }
                (NeonInt::Mul, 4) => { a.mulps(xmm0, xmm1)?; }
                (NeonInt::Mul, 8) => { a.mulpd(xmm0, xmm1)?; }
                _ => {
                    self.cur_op = IrOpName::Neon;
                    return self.neon_fallback(a, 0x13);
                }
            }
            a.movdqu(slot(vd), xmm0)?;
            return Ok(());
        }
        match op {
            // 64-bit integer lanes have no SSE/SSE2 packed add; split the
            // register into two GPR halves. Only ADD/SUB exist for 2D.
            NeonInt::Add if elem_bytes == 8 => {
                a.movq(rax, xmm0)?;
                a.movq(rdx, xmm1)?;
                a.add(rax, rdx)?;
                a.movq(xmm2, rax)?;
                a.psrldq(xmm0, 8)?;
                a.psrldq(xmm1, 8)?;
                a.movq(rax, xmm0)?;
                a.movq(rdx, xmm1)?;
                a.add(rax, rdx)?;
                a.movq(xmm0, rax)?;
                a.pslldq(xmm0, 8)?;
                a.por(xmm0, xmm2)?;
            }
            NeonInt::Sub if elem_bytes == 8 => {
                a.movq(rax, xmm0)?;
                a.movq(rdx, xmm1)?;
                a.sub(rax, rdx)?;
                a.movq(xmm2, rax)?;
                a.psrldq(xmm0, 8)?;
                a.psrldq(xmm1, 8)?;
                a.movq(rax, xmm0)?;
                a.movq(rdx, xmm1)?;
                a.sub(rax, rdx)?;
                a.movq(xmm0, rax)?;
                a.pslldq(xmm0, 8)?;
                a.por(xmm0, xmm2)?;
            }
            NeonInt::Add => match lanes {
                16 => { a.paddb(xmm0, xmm1)?; }
                8 => { a.paddw(xmm0, xmm1)?; }
                _ => { a.paddd(xmm0, xmm1)?; }
            },
            NeonInt::Sub => match lanes {
                16 => { a.psubb(xmm0, xmm1)?; }
                8 => { a.psubw(xmm0, xmm1)?; }
                _ => { a.psubd(xmm0, xmm1)?; }
            },
            NeonInt::Mul => {
                if !self.features.has(CpuFeatures::SSE41) {
                    self.cur_op = IrOpName::Neon;
                    return self.neon_fallback(a, 0x11);
                }
                match lanes {
                    16 => { a.pmullw(xmm0, xmm1)?; }
                    _ => { a.pmulld(xmm0, xmm1)?; }
                }
            }
        }
        a.movdqu(slot(vd), xmm0)?;
        Ok(())
    }

    fn neon_fmla(&mut self, a: &mut CodeAssembler, vd: u8, vn: u8, vm: u8, lanes: u8, elem_bytes: u8) -> Result<(), JitError> {
        if lanes != 4 && lanes != 2 {
            self.cur_op = IrOpName::Neon;
            return self.neon_fallback(a, 0x12);
        }
        a.movdqu(xmm0, slot(vd))?; // accumulator
        a.movdqu(xmm1, slot(vn))?;
        a.movdqu(xmm2, slot(vm))?;
        if self.features.has(CpuFeatures::FMA) {
            // vfmadd231ps/pd: dest = dest*src3 + src2 ; pick operands so the
            // result is acc = vn*vm + acc.
            if elem_bytes == 8 { a.vfmadd231pd(xmm0, xmm1, xmm2)?; }
            else { a.vfmadd231ps(xmm0, xmm1, xmm2)?; }
        } else {
            if elem_bytes == 8 { a.mulpd(xmm1, xmm2)?; a.addpd(xmm0, xmm1)?; }
            else { a.mulps(xmm1, xmm2)?; a.addps(xmm0, xmm1)?; }
        }
        a.movdqu(slot(vd), xmm0)?;
        Ok(())
    }

    fn neon_fallback(&mut self, a: &mut CodeAssembler, code: u32) -> Result<(), JitError> {
        log_fallback_once("neon", code, self.cur_pc);
        self.spill_all_const(a)?;
        a.mov(edi, code)?;
        a.mov(rsi, r15)?;
        a.mov(rdx, r14)?;
        self.call_helper(a, CTX_NEON_FN)?;
        self.reload_all_const(a)?;
        // The default NEON helper is a no-op. Leaving the block here would
        // silently continue with stale vector state, so make it an explicit
        // unsupported exit rather than a wrong result.
        self.exit_with(a, exit::UNSUPPORTED, 0x8000_0000 | code as u64)?;
        Ok(())
    }

    fn spill_all_const(&mut self, a: &mut CodeAssembler) -> Result<(), JitError> {
        for i in 0..7u8 {
            a.mov(gs(CpuState::reg_offset(i)), hot_reg(i).unwrap())?;
        }
        a.mov(gs(OFF_SP), rbp)?;
        if self.flags_live { self.spill_flags(a)?; }
        self.flags_live = false;
        self.flags_to_nzcv(a, self.carry_inverted)?;
        Ok(())
    }

    fn reload_all_const(&mut self, a: &mut CodeAssembler) -> Result<(), JitError> {
        self.flags_from_nzcv(a, self.carry_inverted)?;
        for i in 0..7u8 {
            a.mov(hot_reg(i).unwrap(), gs(CpuState::reg_offset(i)))?;
        }
        a.mov(rbp, gs(OFF_SP))?;
        self.flags_live = true;
        Ok(())
    }
}

#[derive(Clone, Copy)]
enum NeonInt { Add, Sub, Mul }

/// Apply the AArch64 register-offset extend/shift to an index in `rcx`.
fn extend_index(a: &mut CodeAssembler, extend: u8, amount: u32) -> Result<(), JitError> {
    match extend {
        0 => {} // LSL: handled by the caller's shift amount
        1 => { a.mov(ecx, ecx)?; } // UXTW
        2 => { a.movsxd(rcx, ecx)?; } // SXTW
        3 => {} // SXTX: 64-bit value, no extension
        _ => return Err(JitError::Unsupported("index extend")),
    }
    if amount != 0 {
        a.shl(rcx, amount)?;
    }
    Ok(())
}

fn load_mem(
    a: &mut CodeAssembler,
    dst: AsmRegister64,
    base: AsmRegister64,
    disp: i64,
    size: u32,
    signed: bool,
) -> Result<(), JitError> {
    match (size, signed) {
        (1, false) => { a.movzx(dst, byte_ptr(base + disp))?; }
        (1, true) => { a.movsx(dst, byte_ptr(base + disp))?; }
        (2, false) => { a.movzx(dst, word_ptr(base + disp))?; }
        (2, true) => { a.movsx(dst, word_ptr(base + disp))?; }
        (4, false) => { a.mov(eax, dword_ptr(base + disp))?; } // zero-extends into rax
        (4, true) => { a.movsxd(dst, dword_ptr(base + disp))?; }
        (8, _) => { a.mov(dst, qword_ptr(base + disp))?; }
        _ => return Err(JitError::Unsupported("load size")),
    }
    Ok(())
}

fn store_mem(
    a: &mut CodeAssembler,
    base: AsmRegister64,
    disp: i64,
    value: AsmRegister64,
    size: u32,
) -> Result<(), JitError> {
    // iced's `mov(mem, r64)` always encodes MOV r/m64, r64 — even when the
    // memory operand is a dword_ptr. Passing a 64-bit register here wrote
    // eight bytes for `str wN, [sp, #248]`, zeroing the adjacent saved e_type
    // slot and making ld.so reject libc.so.6 as "cannot dynamically load
    // executable". Narrow the source register to the access width.
    match size {
        1 => {
            let v = if value == rax { al } else if value == rcx { cl }
                else if value == rdx { dl } else if value == rbx { bl }
                else if value == rsp { spl } else if value == rbp { bpl }
                else if value == rsi { sil } else if value == rdi { dil }
                else if value == r8 { r8b } else if value == r9 { r9b }
                else if value == r10 { r10b } else if value == r11 { r11b }
                else if value == r12 { r12b } else if value == r13 { r13b }
                else if value == r14 { r14b } else if value == r15 { r15b }
                else { return Err(JitError::Unsupported("store reg width 8")); };
            a.mov(byte_ptr(base + disp), v)?;
        }
        2 => {
            let v = if value == rax { ax } else if value == rcx { cx }
                else if value == rdx { dx } else if value == rbx { bx }
                else if value == rsp { sp } else if value == rbp { bp }
                else if value == rsi { si } else if value == rdi { di }
                else if value == r8 { r8w } else if value == r9 { r9w }
                else if value == r10 { r10w } else if value == r11 { r11w }
                else if value == r12 { r12w } else if value == r13 { r13w }
                else if value == r14 { r14w } else if value == r15 { r15w }
                else { return Err(JitError::Unsupported("store reg width 16")); };
            a.mov(word_ptr(base + disp), v)?;
        }
        4 => {
            let v = if value == rax { eax } else if value == rcx { ecx }
                else if value == rdx { edx } else if value == rbx { ebx }
                else if value == rsp { esp } else if value == rbp { ebp }
                else if value == rsi { esi } else if value == rdi { edi }
                else if value == r8 { r8d } else if value == r9 { r9d }
                else if value == r10 { r10d } else if value == r11 { r11d }
                else if value == r12 { r12d } else if value == r13 { r13d }
                else if value == r14 { r14d } else if value == r15 { r15d }
                else { return Err(JitError::Unsupported("store reg width 32")); };
            a.mov(dword_ptr(base + disp), v)?;
        }
        8 => { a.mov(qword_ptr(base + disp), value)?; }
        _ => return Err(JitError::Unsupported("store size")),
    }
    Ok(())
}

/// Bytes that spill every hot guest register (and SP) into `CpuState`.
///
/// Chain trampolines must do this before popping the host callee-saved frame:
/// those pops restore the *entry* value of rbx/r12/r13/... which can be older
/// than the value computed inside the current block.
pub(crate) fn hot_spill_bytes() -> Result<Vec<u8>, JitError> {
    let mut a = CodeAssembler::new(64)?;
    for i in 0..7u8 {
        a.mov(gs(CpuState::reg_offset(i)), hot_reg(i).unwrap())?;
    }
    a.mov(gs(OFF_SP), rbp)?;
    Ok(a.assemble_options(0, BlockEncoderOptions::NONE)?.inner.code_buffer)
}

/// Public (crate-private) entry point used by `Jit::compile`.
pub(crate) fn emit_block(block: &IrBlock, features: CpuFeatures) -> Result<EmitOutput, JitError> {
    let mut e = Emitter::new(block, features);
    e.prologue()?;
    for (index, op) in block.ops.iter().enumerate() {
        // `eliminate_dead_flags` can drop ops, so advancing by 4 per emitted
        // op makes cur_pc drift from the real guest PC. BL uses cur_pc + 4 as
        // the guest return address, so the drift corrupts returns to callers.
        if let Some(&(_, guest_pc)) = block.pc_map.get(index) {
            e.cur_pc = guest_pc;
        }
        e.pc_map.push((e.code.len() as u32, e.cur_pc));
        e.emit_op(op).map_err(|err| {
            JitError::Iced(format!("op {index} at {:#x} ({op:?}): {err:?}", e.cur_pc))
        })?;
        e.cur_pc += 4;
    }
    let fallthrough = if block.fallthrough != 0 { block.fallthrough } else { e.cur_pc };
    e.epilogue(fallthrough)?;
    e.emit_stubs()?;
    Ok(EmitOutput {
        code: e.code,
        pc_map: e.pc_map,
        patches: e.patches.into_iter().map(|(o, t, k)| (o as u32, t, k)).collect(),
        fallthrough_pc: fallthrough,
    })
}
