use super::*;
use ir::{FlagInfo, IrBlock, IrOp};

fn block(ops: Vec<IrOp>) -> IrBlock {
    let pc_map = (0..ops.len() as u32).map(|i| (i, 0x1000 + i as u64 * 4)).collect();
    IrBlock { pc_start: 0x1000, ops, pc_map, ..Default::default() }
}

fn emit(ops: Vec<IrOp>) -> Vec<u8> {
    emit::emit_block(&block(ops), CpuFeatures::detect()).unwrap().code
}

fn contains(code: &[u8], pat: &[u8]) -> bool {
    code.windows(pat.len()).any(|w| w == pat)
}

#[test]
fn and_imm_64_zero_extends_the_mask() {
    let mut state = CpuState::new(0x1000, 0x8000, 0);
    state.x[0] = 0x1234_f000_1234;
    unsafe { sys::set_gs_base(&state).unwrap() };
    let mut jit = Jit::new();
    jit.compile(&block(vec![IrOp::AndImm { rd: 1, rn: 0, imm: 0xf000_0000 , flags: FlagInfo::default() }])).unwrap();
    jit.enter(&mut state);
    assert_eq!(state.x[1], 0xf000_0000, "64-bit AND immediate must be zero-extended");
}

#[test]
fn taken_branch_exit_spills_hot_registers() {
    // A taken BCond exits through a per-target stub, not the block epilogue.
    // X0 must still be visible to the dispatcher after that exit.
    let mut state = CpuState::new(0x1000, 0x8000, 0);
    state.x[1] = 1;
    unsafe { sys::set_gs_base(&state).unwrap() };
    let ops = vec![
        IrOp::SubImm {
            rd: 31, rn: 1, imm: 1,
            flags: FlagInfo { flags_written: true, flags_read: false, carry_inverted: false },
            wide: false,
        },
        IrOp::Movz { rd: 0, imm: 42, shift: 0, wide: true },
        IrOp::BCond { cond: ir::Cond::Eq, target: 0x2000 },
    ];
    let mut jit = Jit::new();
    jit.compile(&block(ops)).unwrap();
    let reason = jit.enter(&mut state);
    assert_eq!(state.x[0], 42, "taken branch must spill X0 before exiting");
    assert_eq!(reason, crate::ExitReason::BlockEnd(0x2000));
}

#[test]
fn bfxil_keeps_destination_high_bits() {
    // bfxil x0, x12, #56, #8: take the top byte of X12 into the low byte
    // of X0 while preserving X0's tag bits above bit 7.
    let mut state = CpuState::new(0x1000, 0x8000, 0);
    state.x[0] = 0x0000_00ff_0000_00ff;
    state.x[12] = 0x4500_0000_0000_0000;
    unsafe { sys::set_gs_base(&state).unwrap() };
    let mut jit = Jit::new();
    jit.compile(&block(vec![IrOp::Bfxil { rd: 0, rn: 12, lsb: 56, width: 8, wide: true }])).unwrap();
    jit.enter(&mut state);
    assert_eq!(state.x[0], 0x0000_00ff_0000_0045,
               "BFXIL must insert into the low bits and preserve the rest of Rd");
}

#[test]
fn neon_store_pair_offset_includes_displacement() {
    // `stp q31, q31, [sp, #144]` is decoded as mode 0 (signed offset). The
    // emitter must add 0x90 to the base before the two 16-byte stores;
    // otherwise it clobbers [SP] and [SP+16] (saved X19/X20).
    use ir::IrOp;
    let code = emit(vec![IrOp::NeonStorePair {
        vt: 31, vt2: 31, base: 32, disp: 144, mode: 0, elem_bytes: 16,
    }]);
    // lea rdx, [rdx+0x90] -> 48 8d 92 90 00 00 00
    assert!(
        contains(&code, &[0x48, 0x8d, 0x92, 0x90, 0x00, 0x00, 0x00]),
        "NeonStorePair offset form must apply disp"
    );
}

#[test]
fn csel_selects_first_operand_when_condition_true() {
    // AArch64 CSEL keeps Xn when cond is true. We lower that to x86 CMOVE
    // (0F 44 /r): copy Xm into the destination only when the condition is
    // false. CMOVNE here would invert Xn and Xm.
    use ir::Cond;
    let code = emit(vec![IrOp::Csel {
        rd: 0, rn: 1, rm: 2, cond: Cond::Eq,
    }]);
    assert!(contains(&code, &[0x0f, 0x44]), "Csel must emit CMOVE (0F 44)");
}

#[test]
fn add_imm_uses_lea_when_flags_are_dead() {
    // add x0, x1, #8 -> mov rax,r12; lea rax,[rax+8]; mov rbx,rax
    let code = emit(vec![IrOp::AddImm {
        rd: 0,
        rn: 1,
        imm: 8,
        flags: FlagInfo::default(),
        wide: true,
    }]);
    assert!(contains(&code, &[0x48, 0x8D, 0x40, 0x08]), "lea missing: {:02x?}", code);
}

#[test]
fn add_imm_with_flags_uses_add() {
    let code = emit(vec![IrOp::AddImm {
        rd: 0,
        rn: 1,
        imm: 8,
        flags: FlagInfo { flags_written: true, ..Default::default() },
        wide: true,
    }]);
    // iced picks `add rax, imm32` for an i32 operand: 48 05 08 00 00 00
    assert!(contains(&code, &[0x48, 0x05, 0x08, 0x00, 0x00, 0x00]), "add missing: {:02x?}", code);
}

#[test]
fn cmn_w_uses_32bit_flags_and_zero_extends() {
    // cmn w4, #8: add eax, 8 sets CF/SF/ZF from the 32-bit result, then the
    // zero-extension must reach the destination X register before the store.
    let code = emit(vec![IrOp::AddImm {
        rd: 31,
        rn: 4,
        imm: 8,
        flags: FlagInfo { flags_written: true, ..Default::default() },
        wide: false,
    }]);
    assert!(contains(&code, &[0x05, 0x08, 0x00, 0x00, 0x00]), "32-bit add missing: {:02x?}", code);
    assert!(contains(&code, &[0x89, 0xc0]), "eax zero-extension missing: {:02x?}", code);
}

#[test]
fn cmp_w_sub_uses_32bit_flags() {
    let code = emit(vec![IrOp::SubImm {
        rd: 31,
        rn: 4,
        imm: 5,
        flags: FlagInfo { flags_written: true, ..Default::default() },
        wide: false,
    }]);
    assert!(contains(&code, &[0x2d, 0x05, 0x00, 0x00, 0x00]), "32-bit sub missing: {:02x?}", code);
}

#[test]
fn add_reg_shift_w_zero_extends_before_store() {
    let code = emit(vec![IrOp::AddRegShift {
        rd: 0,
        rn: 8,
        rm: 4,
        amount: 1,
        asr: true,
        sub: true,
        wide: false,
        shift_kind: 2,
    }]);
    let zx = code.windows(2).position(|w| w == [0x89, 0xc0]).expect("mov eax,eax");
    let store = code.windows(3).position(|w| w == [0x48, 0x89, 0xc3]).expect("mov rbx,rax");
    assert!(zx < store, "zero-extension must precede store: {:02x?}", code);
}

#[test]
fn add_reg_w_uses_32bit_add_and_zero_extends() {
    let code = emit(vec![IrOp::AddReg {
        rd: 4,
        rn: 0,
        rm: 5,
        flags: FlagInfo::default(),
        wide: false,
    }]);
    assert!(contains(&code, &[0x48, 0x8d, 0x04, 0x10]), "address computation missing: {:02x?}", code);
    assert!(contains(&code, &[0x89, 0xc0]), "zero-extension missing: {:02x?}", code);
}

#[test]
fn cmp_reg_w_uses_32bit_compare() {
    let code = emit(vec![IrOp::Cmp {
        rn: 4,
        rm: 5,
        wide: false,
        shift_kind: 0,
        amount: 0,
        negate: false,
    }]);
    assert!(contains(&code, &[0x39, 0xd0]), "32-bit cmp missing: {:02x?}", code);
}

#[test]
fn and_imm32_zero_extends() {
    let code = emit(vec![IrOp::AndImm32 { rd: 3, rn: 3, imm: 0x8000 , flags: FlagInfo::default() }]);
    // 32-bit AND must zero the upper half; `and rax, imm32` would preserve it
    // and corrupt the hidden-bit/version fields ld.so builds on the stack.
    assert!(contains(&code, &[0x25, 0x00, 0x80, 0x00, 0x00]), "32-bit and missing: {:02x?}", code);
    assert!(contains(&code, &[0x89, 0xc0]), "zero-extension missing: {:02x?}", code);
}

#[test]
fn version_hash_store_pair_keeps_value() {
    let mut mem = vec![0u8; 256];
    let base = mem.as_mut_ptr() as u64;
    let mut state = CpuState::new(0x1000, base, 0);
    let vernaux = base;
    let vers = base + 128;
    unsafe {
        for i in 0..8 { std::ptr::write_unaligned((vernaux + i * 24) as *mut u32, 0x6969197); }
        std::ptr::write_unaligned((vernaux + 6) as *mut u16, 3);
    }
    state.x[1] = vernaux;
    state.x[3] = 0;
    state.x[0] = vers;
    state.x[2] = 0;
    state.x[9] = 24;
    state.x[19] = 1009;
    unsafe { sys::set_gs_base(&state).unwrap() };
    let ops = vec![
        IrOp::Load { rt: 3, base: 1, disp: 6, size: 2, signed: false },
        IrOp::AndImm32 { rd: 2, rn: 3, imm: 32767 , flags: FlagInfo::default() },
        IrOp::Cmp { rn: 19, rm: 2, wide: false, shift_kind: 0, amount: 0, negate: false },
        IrOp::MulWide { rd: 2, rn: 2, rm: 9, signed: false },
        IrOp::AddExt { rd: 1, rn: 1, rm: 2, signed: false, narrow: true, amount: 0, sub: false },
        IrOp::Load { rt: 5, base: 1, disp: 0, size: 4, signed: false },
        IrOp::AndImm32 { rd: 3, rn: 3, imm: 0x8000 , flags: FlagInfo::default() },
        IrOp::AddReg { rd: 4, rn: 0, rm: 2, flags: FlagInfo::default(), wide: true },
        IrOp::StorePair { rt: 5, rt2: 3, base: 4, disp: 8, size: 4 },
    ];
    let mut jit = Jit::new();
    jit.compile(&block(ops)).unwrap();
    jit.enter(&mut state);
    let stored = unsafe { std::ptr::read_unaligned((vers + 72 + 8) as *const u64) };
    assert_eq!(stored as u32, 0x6969197, "version hash corrupted in store pair");
}

#[test]
fn neon_ins_d_lane() {
    let mut state = CpuState::new(0x1000, 0x8000, 0);
    unsafe { sys::set_gs_base(&state).unwrap() };
    let ops = vec![IrOp::NeonInsD { vd: 0, vn: 0, dst: 1, src: 0 }];
    let mut jit = Jit::new();
    jit.compile(&block(ops)).unwrap();
    let off = core::mem::offset_of!(crate::JitContext, vregs);
    unsafe {
        let p = (jit.context.as_ref() as *const crate::JitContext as *mut u8).add(off);
        std::ptr::write_unaligned(p as *mut u64, 0xabcd);
        std::ptr::write_unaligned(p.add(8) as *mut u64, 0);
    }
    jit.enter(&mut state);
    let hi = unsafe {
        std::ptr::read_unaligned(
            (jit.context.as_ref() as *const crate::JitContext as *const u8)
                .add(off + 8) as *const u64,
        )
    };
    assert_eq!(hi, 0xabcd, "INS V0.d[1], V0.d[0]");
}

#[test]
fn neon_rev64_matches_aarch64_byte_reverse() {
    let mut state = CpuState::new(0x1000, 0x8000, 0);
    unsafe { sys::set_gs_base(&state).unwrap() };
    let ops = vec![IrOp::NeonRev { vd: 1, vn: 0, kind: 0, size: 0, q: true }];
    let mut jit = Jit::new();
    jit.compile(&block(ops)).unwrap();
    let off = core::mem::offset_of!(crate::JitContext, vregs);
    unsafe {
        let p = (jit.context.as_ref() as *const crate::JitContext as *mut u8).add(off);
        std::ptr::write_unaligned(p as *mut u64, 0x0706_0504_0302_0100);
        std::ptr::write_unaligned(p.add(8) as *mut u64, 0x0f0e_0d0c_0b0a_0908);
    }
    jit.enter(&mut state);
    let (lo, hi) = unsafe {
        let p = (jit.context.as_ref() as *const crate::JitContext as *const u8).add(off + 16);
        (std::ptr::read_unaligned(p as *const u64),
         std::ptr::read_unaligned(p.add(8) as *const u64))
    };
    assert_eq!(lo, 0x0001_0203_0405_0607, "REV64 V1.16B low lane");
    assert_eq!(hi, 0x0809_0a0b_0c0d_0e0f, "REV64 V1.16B high lane");
}

#[test]
fn neon_addp_scalar_64() {
    let mut state = CpuState::new(0x1000, 0x8000, 0);
    unsafe { sys::set_gs_base(&state).unwrap() };
    let ops = vec![IrOp::NeonAddpScalar64 { vd: 1, vn: 0 }];
    let mut jit = Jit::new();
    jit.compile(&block(ops)).unwrap();
    let off = core::mem::offset_of!(crate::JitContext, vregs);
    unsafe {
        let p = (jit.context.as_ref() as *const crate::JitContext as *mut u8).add(off);
        std::ptr::write_unaligned(p as *mut u64, 0x10);
        std::ptr::write_unaligned(p.add(8) as *mut u64, 0x20);
    }
    jit.enter(&mut state);
    let dst = unsafe {
        std::ptr::read_unaligned(
            (jit.context.as_ref() as *const crate::JitContext as *const u8)
                .add(off + 16) as *const u64,
        )
    };
    assert_eq!(dst, 0x30, "ADDP D1, V0.2D");
}

#[test]
fn add_ext_narrow_sxth() {
    let mut mem = vec![0u8; 64];
    let base = mem.as_mut_ptr() as u64;
    let mut state = CpuState::new(0x1000, base, 0);
    state.x[0] = 0x1000;
    state.x[1] = 0xfffe; // sxth -> -2, <<2 -> -8
    unsafe { sys::set_gs_base(&state).unwrap() };
    let ops = vec![IrOp::AddExtNarrow {
        rd: 2, rn: 0, rm: 1, signed: true, width: 16, amount: 2, sub: false,
    }];
    let mut jit = Jit::new();
    jit.compile(&block(ops)).unwrap();
    jit.enter(&mut state);
    assert_eq!(state.x[2], 0xff8, "add x2,x0,w1,sxth #2");
}

#[test]
fn neon_log_imm8h_q_replicates_both_halves() {
    let mut state = CpuState::new(0x1000, 0x8000, 0);
    unsafe { sys::set_gs_base(&state).unwrap() };
    let ops = vec![IrOp::NeonLogImm {
        vd: 4, imm8: 0xf0, cmode: 9, q: true, bic: true,
    }];
    let mut jit = Jit::new();
    jit.compile(&block(ops)).unwrap();
    let off = core::mem::offset_of!(crate::JitContext, vregs) + 4 * 16;
    unsafe {
        let p = (jit.context.as_ref() as *const crate::JitContext as *mut u8).add(off);
        std::ptr::write_unaligned(p as *mut u64, u64::MAX);
        std::ptr::write_unaligned(p.add(8) as *mut u64, u64::MAX);
    }
    jit.enter(&mut state);
    let ctx = jit.context.as_ref() as *const crate::JitContext;
    let lo = unsafe { std::ptr::read_unaligned((ctx as *const u8).add(off) as *const u64) };
    let hi = unsafe { std::ptr::read_unaligned((ctx as *const u8).add(off + 8) as *const u64) };
    assert_eq!(lo, 0xff0fff0fff0fff0f, "low half mask missing");
    assert_eq!(hi, lo, "high half of 128-bit mask was zeroed");
}

#[test]
fn elf_hash_loop_matches_glibc_2_17() {
    let s = b"GLIBC_2.17\0";
    let mut mem = vec![0u8; 64];
    mem[..s.len()].copy_from_slice(s);
    let base = mem.as_mut_ptr() as u64;
    let mut state = CpuState::new(0x1000, base, 0);
    state.x[2] = base; // x2 points at the first character; post-inc load advances it
    state.x[0] = 0;
    state.x[1] = 0;
    unsafe { sys::set_gs_base(&state).unwrap() };
    let ops = vec![
        IrOp::LoadPost { rt: 1, base: 2, disp: 1, size: 1, signed: false },
        IrOp::AddRegShift { rd: 0, rn: 1, rm: 0, amount: 4, asr: false, sub: false, wide: true, shift_kind: 0 },
        IrOp::AndImm { rd: 1, rn: 0, imm: 0xf0000000 , flags: FlagInfo::default() },
        IrOp::LogicalShift { op: 2, rd: 0, rn: 0, rm: 1, shift_kind: 1, amount: 24, flags: FlagInfo::default(), wide: true, invert_rm: false },
        IrOp::AndImm32 { rd: 0, rn: 0, imm: 0x0fffffff , flags: FlagInfo::default() },
    ];
    let mut jit = Jit::new();
    jit.compile(&block(ops)).unwrap();
    // Run one block per character, then the final truncation block.
    for _ in 0..s.len() - 1 {
        jit.enter(&mut state);
    }
    assert_eq!(state.x[0] as u32, 0x6969197, "ELF hash mismatch: {:#x}", state.x[0]);
}

#[test]
fn logical_shift_ror_matches_ptr_demangle() {
    // glibc's PTR_DEMANGLE is `eor x0, x1, x0, ror #17`. shift_kind 3 is
    // ROR, not arithmetic shift right: the wrong op corrupts the mangled
    // NSS function pointer and the guest jumps to a nonexistent address.
    let mut st = CpuState::new(0x1000, 0x8000, 0);
    unsafe { sys::set_gs_base(&st).unwrap() };
    let guard = 0x87e8_907b_e49c_07c1u64;
    let mangled = 0xdf08_25d0_1b63_0fd1u64;
    st.x[1] = guard;
    st.x[0] = mangled;
    let mut j = Jit::new();
    j.compile(&block(vec![IrOp::LogicalShift {
        op: 2,
        rd: 2,
        rn: 1,
        rm: 0,
        shift_kind: 3,
        amount: 17,
        flags: FlagInfo::default(),
        wide: true,
        invert_rm: false,
    }])).unwrap();
    j.enter(&mut st);
    let want = guard ^ mangled.rotate_right(17);
    assert_eq!(st.x[2], want, "eor with ror #17 must match PTR_DEMANGLE");
}

#[test]
fn add_reg_shift_ror_matches_aarch64() {
    let mut st = CpuState::new(0x1000, 0x8000, 0);
    unsafe { sys::set_gs_base(&st).unwrap() };
    st.x[1] = 0x1000;
    st.x[0] = 3;
    let mut j = Jit::new();
    j.compile(&block(vec![IrOp::AddRegShift {
        rd: 1,
        rn: 1,
        rm: 0,
        amount: 1,
        asr: false,
        sub: false,
        wide: true,
        shift_kind: 3,
    }])).unwrap();
    j.enter(&mut st);
    assert_eq!(st.x[1], 0x1000 + 3u64.rotate_right(1));
}

#[test]
fn literal_loads_read_their_pc_relative_target() {
    #[repr(C, align(16))]
    struct Lit([u64; 2]);
    static LIT: Lit = Lit([0x1122_3344_5566_7788, 0xfedc_ba98_7654_3210]);
    let base = &LIT as *const Lit as u64;

    let mut state = CpuState::new(0x1000, 0x8000, 0);
    unsafe { sys::set_gs_base(&state).unwrap() };
    let mut jit = Jit::new();
    let ops = vec![
        IrOp::LoadLiteral { rt: 0, target: base, size: 8, signed: false },
        IrOp::NeonLoadLiteral { vt: 1, target: base, size: 16 },
        // ldrsw of the upper word of LIT[1] (0xfedc_ba98): sign-extend.
        IrOp::LoadLiteral { rt: 2, target: base + 12, size: 4, signed: true },
    ];
    jit.compile(&block(ops)).unwrap();
    jit.enter(&mut state);
    assert_eq!(state.x[0], 0x1122_3344_5566_7788);
    assert_eq!(state.x[2], 0xffff_ffff_fedc_ba98);
    let lo = u64::from_le_bytes(jit.context.vregs[16..24].try_into().unwrap());
    let hi = u64::from_le_bytes(jit.context.vregs[24..32].try_into().unwrap());
    assert_eq!((lo, hi), (0x1122_3344_5566_7788, 0xfedc_ba98_7654_3210));
}

#[test]
fn ldr_uses_mov() {
    let code = emit(vec![IrOp::Load {
        rt: 0,
        base: 1,
        disp: 0,
        size: 8,
        signed: false,
    }]);
    // mov rax, [rdx] -> 48 8B 02
    assert!(contains(&code, &[0x48, 0x8B, 0x02]), "mov missing: {:02x?}", code);
}

#[test]
fn cbz_is_test_plus_conditional_jump() {
    let code = emit(vec![IrOp::CBz { rn: 1, target: 0x2000, nonzero: false }]);
    // test rax, rax -> 48 85 C0
    assert!(contains(&code, &[0x48, 0x85, 0xC0]), "test missing: {:02x?}", code);
    // the external branch is a rel32 jmp slot (E9)
    assert!(code.contains(&0xE9), "rel32 jmp missing: {:02x?}", code);
}

#[test]
fn aot_roundtrip_and_validation() {
    let c = aot::CachedBlock {
        version: aot::FORMAT_VERSION,
        key: [7u8; 32],
        features: CpuFeatures::detect().bits(),
        pc_start: 0x400000,
        code: vec![0x90, 0xC3, 0x48, 0x8D, 0x40, 0x08],
        pc_map: vec![(0, 0x400000), (3, 0x400004)],
        patches: vec![(12, 0x401000, 0)],
    };
    let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&c).unwrap();
    let back: aot::CachedBlock =
        rkyv::from_bytes::<aot::CachedBlock, rkyv::rancor::Error>(&bytes).unwrap();
    assert_eq!(back, c);
    // bytecheck must reject a truncated archive instead of handing out
    // unchecked references.
    let truncated = &bytes[..bytes.len().saturating_sub(4)];
    assert!(rkyv::from_bytes::<aot::CachedBlock, rkyv::rancor::Error>(truncated).is_err());
}

#[test]
fn block_key_is_stable() {
    let mut b = block(vec![IrOp::Adr { rd: 0, target: 0x1234 }]);
    b.hash = [3u8; 32];
    assert_eq!(aot::block_key(&b), [3u8; 32]);
    b.hash = [0u8; 32];
    assert_eq!(aot::block_key(&b), aot::block_key(&b));
}

#[test]
fn fallthrough_matches_emitter() {
    let mut b = block(vec![
        IrOp::Adr { rd: 0, target: 0x2000 },
        IrOp::Adr { rd: 1, target: 0x3000 },
    ]);
    b.fallthrough = 0x1008;
    let out = emit::emit_block(&b, CpuFeatures::detect()).unwrap();
    assert_eq!(block_fallthrough(&b), 0x1008);
    assert_eq!(block_fallthrough(&b), out.fallthrough_pc);
}

#[test]
fn pc_map_drift_does_not_corrupt_bl_return_address() {
    // Flag DCE may remove the op at 0x1004; BL must still return to 0x100c,
    // not 0x1008 (which would be a one-op drift).
    let mut b = block(vec![IrOp::Adr { rd: 0, target: 0x2000 }, IrOp::Bl { target: 0x3000 }]);
    b.fallthrough = 0x100c;
    b.pc_map = vec![(0, 0x1000), (1, 0x1008)];
    let out = emit::emit_block(&b, CpuFeatures::detect()).unwrap();
    assert_eq!(out.fallthrough_pc, 0x100c);
    let ret = (b.pc_map[1].1 + 4).to_le_bytes();
    assert!(out.code.windows(8).any(|w| w == ret.as_slice()), "BL return PC not emitted");
}

#[test]
fn chain_blocks_reuses_one_trampoline_per_target() {
    let mut jit = Jit::new();
    let first = jit.trampoline_for(0x2000).unwrap();
    let second = jit.trampoline_for(0x2000).unwrap();
    assert_eq!(first.addr(), second.addr(), "same target entry must reuse its trampoline");
    assert_eq!(jit.trampolines.len(), 1);
}

#[test]
fn chain_without_branch_slots_allocates_no_trampoline() {
    // The dispatcher calls chain_blocks on every BlockEnd transition. Blocks
    // that fall through have no branch displacement to divert, so no
    // trampoline may be allocated (that leak filled the RX arena).
    let mut jit = Jit::new();
    let mut target = block(vec![IrOp::Movz { rd: 0, imm: 1, shift: 0, wide: true }]);
    target.pc_start = 0x2000;
    jit.compile(&target).unwrap();
    let source = block(vec![IrOp::Movz { rd: 0, imm: 2, shift: 0, wide: true }]);
    jit.compile(&source).unwrap();
    assert_eq!(jit.chain_blocks(0x1000, 0x2000).unwrap(), 0);
    assert!(jit.trampolines.is_empty(), "a block without branch slots needs no trampoline");
}

#[test]
fn chain_trampoline_spills_hot_regs_before_unwinding() {
    let t = chain_trampoline(0x1234).unwrap();
    // SAFETY: `addr()` points at the live RX mapping owned by `t`.
    let bytes = unsafe { std::slice::from_raw_parts(t.addr() as *const u8, 80) };
    assert_eq!(bytes[0], 0x65, "trampoline must start with a gs: spill");
    // pop r15 (41 5f) must come after the eight gs stores (7 GPRs + SP).
    assert!(bytes[72..74] == [0x41, 0x5f], "unwind before spill: {:02x?}", &bytes[68..78]);
}

#[test]
fn cache_compatibility_gates_pc_and_features() {
    let b = block(vec![IrOp::Adr { rd: 0, target: 0x2000 }]);
    let features = CpuFeatures::detect();
    let mut c = aot::CachedBlock {
        version: aot::FORMAT_VERSION,
        key: aot::block_key(&b),
        features: features.bits(),
        pc_start: b.pc_start,
        code: vec![0x90; 32],
        pc_map: vec![],
        patches: vec![],
    };
    assert!(cache_compatible(&c, &b, features));
    c.pc_start += 4;
    assert!(!cache_compatible(&c, &b, features), "same key, different PC must not reuse code");
    c.pc_start = b.pc_start;
    c.features ^= CpuFeatures::SSE2;
    assert!(!cache_compatible(&c, &b, features), "feature mismatch must force recompile");
    c.features = features.bits();
    c.key[0] ^= 1;
    assert!(!cache_compatible(&c, &b, features), "key mismatch must force recompile");
}

#[test]
fn patch_slot_opcode_validation() {
    let mut code = vec![0x90u8; 32];
    code[9] = 0xE9;
    assert!(patch_slot_is_branch(&code, 10, 0));
    assert!(!patch_slot_is_branch(&code, 10, 1));
    assert!(!patch_slot_is_branch(&code, 10, 2));
    code[8] = 0x0F;
    code[9] = 0x84;
    assert!(patch_slot_is_branch(&code, 10, 1));
    assert!(!patch_slot_is_branch(&code, 10, 2));
    code[9] = 0x85;
    assert!(patch_slot_is_branch(&code, 10, 2));
    assert!(!patch_slot_is_branch(&code, 10, 3));
    assert!(!patch_slot_is_branch(&code, 31, 0));
    assert!(!patch_slot_is_branch(&code, 1, 1));
}

#[test]
fn decode_exit_maps_all_reasons() {
    use context::exit::{BLOCK_END, BRK, HLT, MISS, STOP, SVC, UNSUPPORTED};
    let d = |reason, payload| decode_exit(context::ExitInfo { reason, payload });
    assert_eq!(d(BLOCK_END, 0x2000), ExitReason::BlockEnd(0x2000));
    assert_eq!(d(SVC | (7u64 << 32), 0), ExitReason::Svc { imm: 7, ret: 0 });
    assert_eq!(d(BRK | (0x1234u64 << 32), 0x1234), ExitReason::Brk(0x1234));
    assert_eq!(d(HLT | (0x5678u64 << 32), 0x5678), ExitReason::Hlt(0x5678));
    assert_eq!(d(UNSUPPORTED, 0xDEAD_BEEF), ExitReason::Unsupported(0xDEAD_BEEF));
    assert_eq!(d(MISS, 0x3000), ExitReason::Miss(0x3000));
    assert_eq!(d(STOP, 0), ExitReason::Stop);
    assert_eq!(d(0xFFFF_FFFF_FFFF_FFFF, 0), ExitReason::Stop);
}

#[test]
fn cpu_features_bits_roundtrip() {
    let f = CpuFeatures::from_bits(CpuFeatures::SSE2 | CpuFeatures::FMA);
    assert_eq!(f.bits(), CpuFeatures::SSE2 | CpuFeatures::FMA);
    assert!(f.has(CpuFeatures::SSE2));
    assert!(!f.has(CpuFeatures::AVX2));
    assert!(!CpuFeatures::from_bits(0).has(CpuFeatures::SSE2));
}


#[test]
fn strlen_simd_chain_detects_a_zero_byte() {
    let mut state = CpuState::new(0x1000, 0x8000, 0);
    unsafe { sys::set_gs_base(&state).unwrap() };
    let mut jit = Jit::new();
    // v2: one zero byte followed by nonzero bytes, as in glibc strlen.
    let base = 2 * 16;
    jit.context.vregs[base..base + 16].copy_from_slice(&[
        0, 0x41, 0x42, 0x43, 0x44, 0x45, 0x46, 0x47,
        0x48, 0x49, 0x4a, 0x4b, 0x4c, 0x4d, 0x4e, 0x4f,
    ]);
    let ops = vec![
        IrOp::NeonCmeqZero { vd: 3, vn: 2, lanes: 16 },
        IrOp::NeonUmaxp { vd: 5, vn: 3, vm: 3, lanes: 16 },
        IrOp::FmovToGpr { rd: 0, vn: 5, wide: true },
    ];
    jit.compile(&block(ops)).unwrap();
    jit.enter(&mut state);
    assert_ne!(state.x[0], 0, "zero-byte compare/pairwise-max must be nonzero");
}

#[test]
fn strrchr_bit_chain_detects_terminator() {
    let mut state = CpuState::new(0x1000, 0x8000, 0);
    unsafe { sys::set_gs_base(&state).unwrap() };
    let mut jit = Jit::new();
    // v0: search character 'x' (never present). v1: string with a NUL.
    jit.context.vregs[0..16].fill(b'x' as u8);
    jit.context.vregs[16..32].copy_from_slice(&[
        b'a' as u8, b'b' as u8, 0, b'd' as u8, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0,
    ]);
    // v4 mask from `bic v4.8h, #0xf0`: bytes 0x0f,0xff alternating.
    for i in 0..16 {
        jit.context.vregs[64 + i] = if i % 2 == 0 { 0x0f } else { 0xff };
    }
    let ops = vec![
        IrOp::NeonCmeqZero { vd: 2, vn: 1, lanes: 16 },
        IrOp::NeonCmeq { vd: 3, vn: 1, vm: 0, lanes: 16 },
        IrOp::NeonBitwise { vd: 2, vn: 3, vm: 4, op: 4 },
        IrOp::NeonUmaxp { vd: 5, vn: 2, vm: 2, lanes: 16 },
        IrOp::FmovToGpr { rd: 0, vn: 5, wide: true },
    ];
    jit.compile(&block(ops)).unwrap();
    jit.enter(&mut state);
    assert_ne!(state.x[0], 0, "terminator must be detected by the BIT chain");
}

#[test]
fn strlen_cmeq8_zero_detection_chain() {
    let mut state = CpuState::new(0x1000, 0x8000, 0);
    unsafe { sys::set_gs_base(&state).unwrap() };
    let mut jit = Jit::new();
    // v0 = all zeroes (search char), v1 = 16 zero bytes from memory.
    for i in 0..16 {
        jit.context.vregs[i] = 0;
        jit.context.vregs[16 + i] = 0;
    }
    let ops = vec![
        IrOp::NeonCmeq8 { vd: 3, vn: 1, vm: 0 },
        IrOp::NeonCmp { vd: 2, vn: 3, vm: 1, lanes: 16, kind: 3, signed: false },
        IrOp::NeonUmaxp { vd: 5, vn: 2, vm: 2, lanes: 16 },
        IrOp::FmovToGpr { rd: 1, vn: 5, wide: true },
    ];
    jit.compile(&block(ops)).unwrap();
    jit.enter(&mut state);
    assert_ne!(state.x[1], 0, "CMEQ8 chain must detect a zero byte");
}

#[test]
fn neon_addhn_narrows_with_high_half_cleared() {
    use ir::IrOp;
    let code = emit(vec![IrOp::NeonAddhn {
        vd: 2, vn: 1, vm: 1, immh: 4, sub: false,
    }]);
    let hex = code.iter().map(|b| format!("{b:02x}")).collect::<Vec<_>>().join(" ");
    // psrlw xmm0, 8 -> 66 0f 71 d0 08; the high byte of each word must be
    // masked before packuswb so 0x0100 narrows to 0x01, not saturates to 0xff.
    assert!(hex.contains("66 0f 71 d0 08"), "ADDHN must shift right by 8: {hex}");
    assert!(hex.contains("0f db"), "ADDHN must pack words to bytes: {hex}");
}


#[test]
fn load_post_advances_base_by_byte_displacement() {
    // `ldr x2, [x0], #8` must advance X0 by exactly 8. ld.so uses this to
    // locate argv/envp when parsing the initial stack; a doubled displacement
    // made it skip AT_PHDR and pass a NULL phdr to dl_main.
    use sys::set_gs_base;
    let words = [0x1122_3344_5566_7788u64, 0x99aa_bbcc_ddee_ff00];
    let base = words.as_ptr() as u64;
    let mut state = CpuState::new(0x1000, 0x8000, 0);
    state.x[0] = base;
    unsafe { set_gs_base(&state).unwrap() };
    let mut jit = Jit::new();
    let ops = vec![IrOp::LoadPost { rt: 2, base: 0, disp: 8, size: 8, signed: false }];
    let b = block(ops);
    jit.compile(&b).unwrap();
    let reason = jit.enter(&mut state);
    assert!(matches!(reason, ExitReason::BlockEnd(_)));
    assert_eq!(state.x[2], words[0], "loaded value must come from [base]");
    assert_eq!(state.x[0], base + 8, "post-index must advance by 8 bytes");
}

#[test]
fn store_w_writes_exactly_four_bytes() {
    // `str w0, [sp, #248]` must not clobber the adjacent saved word at #252.
    let mut stack = vec![0u8; 512];
    let sp = stack.as_mut_ptr() as u64;
    let mut state = CpuState::new(0x1000, sp, 0);
    state.x[0] = 0x1122_3344_5566_7788;
    unsafe {
        *((sp + 248) as *mut u32) = 0xdead_beef;
        *((sp + 252) as *mut u32) = 0x0000_0003;
        sys::set_gs_base(&state).unwrap();
    }
    let mut jit = Jit::new();
    jit.compile(&block(vec![IrOp::Store { rt: 0, base: 32, disp: 248, size: 4 }])).unwrap();
    jit.enter(&mut state);
    assert_eq!(unsafe { *((sp + 248) as *const u32) }, 0x5566_7788);
    assert_eq!(unsafe { *((sp + 252) as *const u32) }, 3, "32-bit store must not write eight bytes");
}

#[test]
fn store_with_negative_displacement() {
    // glibc's _dl_catch_exception saves the jmp_buf pointer at [TPIDR - 40].
    let mut slots = [0u64; 8];
    let tls = unsafe { slots.as_mut_ptr().add(5) as u64 };
    let mut state = CpuState::new(0x1000, 0x8000, tls);
    state.x[0] = tls;
    state.x[1] = 0x1234;
    unsafe { sys::set_gs_base(&state).unwrap() };
    let mut jit = Jit::new();
    let b = block(vec![IrOp::Store { rt: 1, base: 0, disp: -40, size: 8 }]);
    jit.compile(&b).unwrap();
    jit.enter(&mut state);
    assert_eq!(slots[0], 0x1234, "negative displacement store missed the slot");
}

#[test]
fn sp_relative_store_and_load_offsets() {
    let mut stack = [0u64; 32];
    let sp = stack.as_mut_ptr() as u64;
    let mut state = CpuState::new(0x1000, sp, 0);
    state.x[1] = 0x1234_5678;
    unsafe { sys::set_gs_base(&state).unwrap() };
    let mut jit = Jit::new();
    let b = block(vec![
        IrOp::Store { rt: 1, base: 32, disp: 96, size: 8 },
        IrOp::Load { rt: 2, base: 32, disp: 92, size: 4, signed: false },
    ]);
    jit.compile(&b).unwrap();
    jit.enter(&mut state);
    let slot96 = unsafe { *(state.sp.wrapping_add(96) as *const u64) };
    let slot92 = unsafe { *(state.sp.wrapping_add(92) as *const u32) };
    assert_eq!(slot96, 0x1234_5678, "store [sp,#96]");
    assert_eq!(state.x[2], slot92 as u64, "load [sp,#92]");
}

#[test]
fn sdiv_int_min_by_minus_one_wraps_instead_of_trapping() {
    let mut state = CpuState::new(0x1000, 0x8000, 0);
    state.x[0] = i64::MIN as u64;
    state.x[1] = u64::MAX; // -1
    unsafe { sys::set_gs_base(&state).unwrap() };
    let mut jit = Jit::new();
    jit.compile(&block(vec![IrOp::DivReg {
        rd: 2, rn: 0, rm: 1, signed: true, wide: true,
    }])).unwrap();
    jit.enter(&mut state);
    assert_eq!(state.x[2], i64::MIN as u64);
}

#[test]
fn udiv_by_zero_returns_zero() {
    let mut state = CpuState::new(0x1000, 0x8000, 0);
    state.x[0] = 42;
    state.x[1] = 0;
    unsafe { sys::set_gs_base(&state).unwrap() };
    let mut jit = Jit::new();
    jit.compile(&block(vec![IrOp::DivReg {
        rd: 2, rn: 0, rm: 1, signed: false, wide: true,
    }])).unwrap();
    jit.enter(&mut state);
    assert_eq!(state.x[2], 0);
}

#[test]
fn ldar_preserves_loaded_value_across_flag_reload() {
    let mut state = CpuState::new(0x1000, 0x8000, 0);
    let mut data = Box::new(0u32);
    let addr = &mut *data as *mut u32 as u64;
    state.x[1] = addr;
    state.x[2] = 0x4100; // must not leak into the loaded register
    unsafe {
        sys::set_gs_base(&state).unwrap();
        *(addr as *mut u32) = 0x1234_5678;
    }
    let ops = vec![
        IrOp::Cmp { rn: 2, rm: 2, wide: true, shift_kind: 0, amount: 0, negate: false },
        IrOp::Ldar { rt: 10, base: 1, size: 4 },
        IrOp::Orr { rd: 0, rn: 31, rm: 10, flags: FlagInfo::default(), wide: true, invert_rm: false },
    ];
    let mut jit = Jit::new();
    jit.compile(&block(ops)).unwrap();
    jit.enter(&mut state);
    assert_eq!(state.x[10], 0x1234_5678, "Ldar must not return the flag image");
    assert_eq!(state.x[0], 0x1234_5678);
}

#[test]
fn csetm_produces_all_ones_with_w_zero_extension() {
    for (wide, expected) in [(true, u64::MAX), (false, 0xffff_ffffu64)] {
        let mut state = CpuState::new(0x1000, 0x8000, 0);
        state.x[0] = 1;
        state.x[1] = 2;
        unsafe { sys::set_gs_base(&state).unwrap() };
        let mut jit = Jit::new();
        jit.compile(&block(vec![
            IrOp::Cmp { rn: 0, rm: 1, wide: true, shift_kind: 0, amount: 0, negate: false },
            IrOp::Csetm { rd: 2, cond: ir::Cond::Ne, wide },
        ]))
        .unwrap();
        jit.enter(&mut state);
        assert_eq!(state.x[2], expected, "CSETM ne wide={wide}");
    }

    let mut state = CpuState::new(0x1000, 0x8000, 0);
    state.x[0] = 7;
    state.x[1] = 7;
    unsafe { sys::set_gs_base(&state).unwrap() };
    let mut jit = Jit::new();
    jit.compile(&block(vec![
        IrOp::Cmp { rn: 0, rm: 1, wide: true, shift_kind: 0, amount: 0, negate: false },
        IrOp::Csetm { rd: 2, cond: ir::Cond::Ne, wide: true },
    ]))
    .unwrap();
    jit.enter(&mut state);
    assert_eq!(state.x[2], 0, "CSETM ne on equal values");
}

#[test]
fn ccmp_equal_with_ne_predicate_clears_zero_flag() {
    let mut state = CpuState::new(0x1000, 0x8000, 0);
    state.x[8] = 0x1234;
    state.x[19] = 0x1234;
    unsafe { sys::set_gs_base(&state).unwrap() };
    let ops = vec![
        IrOp::SubImm {
            rd: 31, rn: 8, imm: 1,
            flags: ir::FlagInfo { flags_written: true, flags_read: true, carry_inverted: true },
            wide: true,
        },
        IrOp::CcmpReg { rn: 8, rm: 19, nzcv: 4, cond: ir::Cond::Ne, wide: true, negate: false },
        IrOp::Cset { rd: 0, cond: ir::Cond::Ne },
    ];
    let mut jit = Jit::new();
    jit.compile(&block(ops)).unwrap();
    jit.enter(&mut state);
    assert_eq!(state.x[0], 0, "ccmp of equal values must leave Z set");
}

#[test]
fn ccmp_register_false_path_installs_fixed_nzcv() {
    // `cmp x0, x1` (equal) followed by `ccmp x0, x2, #4, ne`: the condition
    // is false, so the fixed NZCV (Z=1) must become the live flags. A
    // mis-decoded register form compared against #1 instead and set Z=0.
    let mut state = CpuState::new(0x1000, 0x8000, 0);
    state.x[0] = 5;
    state.x[1] = 5;
    state.x[2] = 9;
    unsafe { sys::set_gs_base(&state).unwrap() };
    let ops = vec![
        IrOp::Cmp { rn: 0, rm: 1, wide: true, shift_kind: 0, amount: 0, negate: false },
        IrOp::CcmpReg {
            rn: 0,
            rm: 2,
            nzcv: 4,
            cond: ir::Cond::Ne,
            wide: true,
            negate: false,
        },
        IrOp::Cset { rd: 3, cond: ir::Cond::Eq },
    ];
    let mut jit = Jit::new();
    jit.compile(&block(ops)).unwrap();
    jit.enter(&mut state);
    assert_eq!(state.x[3], 1, "ccmp false path must leave Z set");
}

#[test]
fn flag_dead_shifted_add_preserves_flags_for_csel() {
    // `add x1, x1, x1, lsl #1` is flag-dead, but x86 SHL writes EFLAGS.
    // If the lazy guest flags are not spilled here, the following CSEL
    // reads the wrong ZF. ld.so relies on this exact sequence to decide
    // whether to add the object's load bias to a hash-table pointer.
    let mut state = CpuState::new(0x1000, 0x8000, 0);
    state.x[0] = 7; // cmp x0, #0 -> NE
    state.x[1] = 3;
    state.x[3] = 0x1234;
    unsafe { sys::set_gs_base(&state).unwrap() };
    let ops = vec![
        IrOp::SubImm {
            rd: 31, rn: 0, imm: 0,
            flags: FlagInfo { flags_written: true, ..Default::default() },
            wide: true,
        },
        IrOp::AddRegShift {
            rd: 1, rn: 1, rm: 1, amount: 1,
            asr: false, sub: false, wide: true, shift_kind: 0,
        },
        IrOp::Csel { rd: 2, rn: 3, rm: 31, cond: ir::Cond::Ne },
    ];
    let mut jit = Jit::new();
    jit.compile(&block(ops)).unwrap();
    jit.enter(&mut state);
    assert_eq!(state.x[1], 9, "add x1,x1,x1,lsl #1 must compute 3 + 6");
    assert_eq!(state.x[2], 0x1234, "NE from cmp must survive shifted add");
}

#[test]
fn memcmpeq_tail_returns_zero_for_equal_buffers() {
    // glibc __memcmpeq tail: cmp/csel/rev/cset/cneg. Equal words yield 0 (memcmp convention).
    let mut state = CpuState::new(0x1000, 0x8000, 0);
    state.x[3] = 0;
    state.x[4] = 0;
    state.x[5] = 0;
    state.x[6] = 0;
    unsafe { sys::set_gs_base(&state).unwrap() };
    let ops = vec![
        IrOp::Cmp { rn: 3, rm: 4, wide: true, shift_kind: 0, amount: 0, negate: false },
        IrOp::Csel { rd: 3, rn: 3, rm: 5, cond: ir::Cond::Ne },
        IrOp::Csel { rd: 4, rn: 4, rm: 6, cond: ir::Cond::Ne },
        IrOp::Rev { rd: 3, rn: 3, kind: 0, wide: true },
        IrOp::Rev { rd: 4, rn: 4, kind: 0, wide: true },
        IrOp::Cmp { rn: 3, rm: 4, wide: true, shift_kind: 0, amount: 0, negate: false },
        IrOp::Cset { rd: 0, cond: ir::Cond::Ne },
        IrOp::CsInc { rd: 0, rn: 0, rm: 0, cond: ir::Cond::Cc, kind: 2 },
    ];
    let mut jit = Jit::new();
    let b = block(ops);
    jit.compile(&b).unwrap();
    jit.enter(&mut state);
    assert_eq!(state.x[0], 0, "__memcmpeq must return 0 when buffers match");
}




#[test]
fn new_fp_ops_match_reference() {
    use ir::{IrOp, Cond};
    let mut state = CpuState::new(0x1000, 0x8000, 0);
    unsafe { sys::set_gs_base(&state).unwrap() };
    let mut jit = Jit::new();
    // u64 -> double
    for v in [0u64, 6, 1000, u64::MAX] {
        state.x[0] = v;
        let mut j = Jit::new();
        j.compile(&block(vec![IrOp::Ucvtf { vd: 1, rn: 0, wide: true, dbl: true }])).unwrap();
        j.enter(&mut state);
        let got = f64::from_bits(u64::from_le_bytes(j.context.vregs[16..24].try_into().unwrap()));
        assert_eq!(got, v as f64, "ucvtf v={v}");
    }
    // i64 -> double
    for v in [-1000i64, 0, 6, 7] {
        state.x[0] = v as u64;
        let mut j = Jit::new();
        j.compile(&block(vec![IrOp::Scvtf { vd: 1, rn: 0, wide: true, dbl: true }])).unwrap();
        j.enter(&mut state);
        let got = f64::from_bits(u64::from_le_bytes(j.context.vregs[16..24].try_into().unwrap()));
        assert_eq!(got, v as f64, "scvtf v={v}");
    }
    // fmul/fadd/fsub/fdiv/fneg
    for (op, a, b, expect) in [
        (0u8, 6.0f64, 3.0f64, 18.0f64), (1, 6.0, 3.0, 9.0), (2, 6.0, 3.0, 3.0), (3, 6.0, 3.0, 2.0),
    ] {
        let mut j = Jit::new();
        j.context.vregs[16..24].copy_from_slice(&a.to_bits().to_le_bytes());
        j.context.vregs[32..40].copy_from_slice(&b.to_bits().to_le_bytes());
        let i = match op { 0 => IrOp::Fmul { vd: 1, vn: 1, vm: 2, size: 8 }, 1 => IrOp::Fadd { vd: 1, vn: 1, vm: 2, size: 8 }, 2 => IrOp::Fsub { vd: 1, vn: 1, vm: 2, size: 8 }, _ => IrOp::Fdiv { vd: 1, vn: 1, vm: 2, size: 8 } };
        j.compile(&block(vec![i])).unwrap(); j.enter(&mut state);
        let got = f64::from_bits(u64::from_le_bytes(j.context.vregs[16..24].try_into().unwrap()));
        assert_eq!(got, expect, "fp op {op}");
    }
}

#[test]
fn madd_mulhigh_ubfm_match_reference() {
    use ir::IrOp;
    for (a,b,c) in [(6u64,10000,0u64),(12345,10000,7),(u32::MAX as u64, 100, 99)] {
        let mut state=CpuState::new(0x1000,0x8000,0);
        unsafe { sys::set_gs_base(&state).unwrap() };
        state.x[0]=a; state.x[1]=b; state.x[2]=c;
        let mut j=Jit::new();
        j.compile(&block(vec![IrOp::Madd { rd:3, rn:0, rm:1, ra:2, sf:false, sub:false }])).unwrap();
        j.enter(&mut state);
        assert_eq!(
            state.x[3],
            (a as u32).wrapping_mul(b as u32).wrapping_add(c as u32) as u64,
            "madd a={a} b={b} c={c}"
        );
        let mut state=CpuState::new(0x1000,0x8000,0);
        unsafe { sys::set_gs_base(&state).unwrap() };
        state.x[0]=a; state.x[1]=b;
        let mut j=Jit::new();
        j.compile(&block(vec![IrOp::MulHigh { rd:3, rn:0, rm:1, signed:false, wide:false }])).unwrap();
        j.enter(&mut state);
        assert_eq!(state.x[3], ((a as u64 * b as u64)>>32) as u32 as u64, "mulhigh a={a} b={b}");
        let mut state=CpuState::new(0x1000,0x8000,0);
        unsafe { sys::set_gs_base(&state).unwrap() };
        state.x[0]=0xabcd_ef01;
        let mut j=Jit::new();
        j.compile(&block(vec![IrOp::Ubfm { rd:3, rn:0, immr:2, imms:15, wide:false }])).unwrap();
        j.enter(&mut state);
        let v=0xabcd_ef01u32;
        let expect=((v>>2)&0x3fff) as u64;
        assert_eq!(state.x[3], expect, "ubfm got={:#x} expect={:#x}", state.x[3], expect);
    }
}



#[test]
fn mulhigh_signed_wide_matches_reference() {
    use ir::IrOp;
    for (a,b) in [(-1i64, 3i64), (5, -7), (i64::MIN, 2), (0x1234_5678_9abc_def0u64 as i64, -3)] {
        let mut state=CpuState::new(0x1000,0x8000,0);
        unsafe { sys::set_gs_base(&state).unwrap() };
        state.x[0]=a as u64; state.x[1]=b as u64;
        let mut jit=Jit::new();
        jit.compile(&block(vec![IrOp::MulHigh { rd:2, rn:0, rm:1, signed:true, wide:true }])).unwrap();
        jit.enter(&mut state);
        let expect=(((a as i128)*(b as i128))>>64) as u64;
        assert_eq!(state.x[2], expect, "a={a:#x} b={b:#x}");
    }
}

#[test]
fn arraylist_capacity_sequence_matches_reference() {
    use ir::{IrOp, Cond, FlagInfo};
    for raw in [2u64, 0x100000002, 0x7fffffff, 0x1000000f] {
        let mut st=CpuState::new(0x1000,0x8000,0);
        unsafe { sys::set_gs_base(&st).unwrap() };
        st.x[0]=raw; st.x[1]=0; st.x[2]=0;
        let mut j=Jit::new();
        j.compile(&block(vec![
            IrOp::Ubfm { rd:8, rn:0, immr:1, imms:30, wide:true },
            IrOp::SubImm { rd:31, rn:8, imm:1, flags:FlagInfo{flags_read:false,flags_written:true,carry_inverted:true}, wide:true },
            IrOp::CsInc { rd:8, rn:8, rm:31, cond:Cond::Hi, kind:0 },
        ])).unwrap();
        j.enter(&mut st);
        let v=raw; let ubfm=(v>>1)&0x3fff_ffff;
        let hi = ubfm>1; // unsigned > after cmp with 1
        let expect = if hi { ubfm } else { 1 };
        assert_eq!(st.x[8], expect, "raw={raw:#x} got={:#x}", st.x[8]);
    }
}

#[test]
fn fmov_from_gpr_80_fmul_and_fcvtzu_match_reference() {
    let mut state = CpuState::new(0x1000, 0x8000, 0);
    unsafe { sys::set_gs_base(&state).unwrap() };
    let mut j = Jit::new();
    j.context.vregs[0..8].copy_from_slice(&1.4f64.to_bits().to_le_bytes());
    j.compile(&block(vec![
        IrOp::Movz { rd: 8, imm: 16468, shift: 48, wide: true },
        IrOp::FmovFromGpr { vd: 8, rn: 8, wide: true },
        IrOp::Fmul { vd: 9, vn: 0, vm: 8, size: 8 },
        IrOp::Fcvtzu { rd: 19, vn: 9, size: 8, wide: true },
    ])).unwrap();
    j.enter(&mut state);
    assert_eq!(state.x[19], 112, "80.0*1.4 -> 112");
}

#[test]
fn cmp_hi_then_csel_matches_reference() {
    let mut st = CpuState::new(0x1000, 0x8000, 0);
    unsafe { sys::set_gs_base(&st).unwrap() };
    st.x[0]=0x50; st.x[1]=0x7de0; st.x[4]=1;
    let mut j=Jit::new();
    j.compile(&block(vec![
        IrOp::Cmp { rn: 0, rm: 1, wide: true, shift_kind: 0, amount: 0, negate: false },
        IrOp::Csel { rd: 3, rn: 4, rm: 0, cond: ir::Cond::Hi },
    ])).unwrap();
    j.enter(&mut st);
    assert_eq!(st.x[3], 0x50);
}

#[test]
fn ccmp_reg_ls_then_b_hi_matches_reference() {
    use ir::Cond;
    for (a, b, c, expect) in [
        (0x50u64, 0x7de0u64, 0x100000186a0u64, 0x50u64),
        (0x100000186a0u64, 0x7de0, 0x50, 1),
        (0x7de0, 0x50, 0x100000186a0, 1),
    ] {
        let mut st = CpuState::new(0x1000, 0x8000, 0);
        unsafe { sys::set_gs_base(&st).unwrap() };
        st.x[0]=a; st.x[1]=b; st.x[2]=c; st.x[4]=1;
        let mut j=Jit::new();
        j.compile(&block(vec![
            IrOp::Cmp { rn: 0, rm: 1, wide: true, shift_kind: 0, amount: 0, negate: false },
            IrOp::CcmpReg { rn: 0, rm: 2, nzcv: 2, cond: Cond::Ls, wide: true, negate: false },
            IrOp::Csel { rd: 3, rn: 4, rm: 0, cond: Cond::Hi },
        ])).unwrap();
        j.enter(&mut st);
        assert_eq!(st.x[3], expect, "a={a:#x} b={b:#x} c={c:#x}");
    }
}

fn vreg64(j: &Jit, i: usize) -> f64 {
    let o = i * 16;
    f64::from_bits(u64::from_le_bytes(j.context.vregs[o..o + 8].try_into().unwrap()))
}

fn set_vreg64(j: &mut Jit, i: usize, v: f64) {
    let o = i * 16;
    j.context.vregs[o..o + 8].copy_from_slice(&v.to_bits().to_le_bytes());
}

#[test]
fn scalar_fma_variants_match_reference() {
    let mut state = CpuState::new(0x1000, 0x8000, 0);
    unsafe { sys::set_gs_base(&state).unwrap() };
    // (vn, vm, va, sub, neg) -> expected vn*vm + va with sign handling
    for (vn, vm, va, sub, neg, expect) in [
        (2.0f64, 3.0f64, 4.0f64, false, false, 10.0f64),
        (2.0, 3.0, 4.0, true, false, -2.0),
        (2.0, 3.0, 4.0, false, true, -10.0),
        (2.0, 3.0, 4.0, true, true, 2.0),
        (1.4, 0.0, 1.0, false, false, 1.0),
    ] {
        let mut j = Jit::new();
        set_vreg64(&mut j, 1, vn); set_vreg64(&mut j, 2, vm); set_vreg64(&mut j, 3, va);
        j.compile(&block(vec![IrOp::Fmadd { vd: 0, vn: 1, vm: 2, va: 3, size: 8, sub, neg }])).unwrap();
        j.enter(&mut state);
        assert_eq!(vreg64(&j, 0), expect, "vn={vn} vm={vm} va={va} sub={sub} neg={neg}");
    }
}

#[test]
fn scalar_frint_modes_match_reference() {
    let mut state = CpuState::new(0x1000, 0x8000, 0);
    unsafe { sys::set_gs_base(&state).unwrap() };
    for (mode, v, expect) in [
        (0u8, 2.7f64, 2.0f64), (0, -2.7, -3.0),
        (1, 2.1, 3.0), (1, -2.1, -2.0),
        (2, 2.7, 2.0), (2, -2.7, -2.0),
        (3, 2.5, 3.0), (3, -2.5, -3.0),
        (4, 2.5, 2.0), (4, 3.5, 4.0), (4, -2.5, -2.0),
    ] {
        let mut j = Jit::new();
        set_vreg64(&mut j, 1, v);
        j.compile(&block(vec![IrOp::Frint { vd: 0, vn: 1, size: 8, mode }])).unwrap();
        j.enter(&mut state);
        assert_eq!(vreg64(&j, 0), expect, "mode={mode} v={v}");
    }
}

#[test]
fn scalar_fcvtas_fcvtzu_match_reference() {
    let mut state = CpuState::new(0x1000, 0x8000, 0);
    unsafe { sys::set_gs_base(&state).unwrap() };
    for (mode, v, expect) in [
        // mode 1 is FCVTNS: round to nearest, ties to even.
        (1u8, 2.7f64, 3i64), (1, -2.7, -3), (1, 2.5, 2), (1, -2.5, -2),
        // mode 4 is FCVTAS: round to nearest, ties away from zero.
        (4, 2.5, 3), (4, -2.5, -3),
        (0, 2.7, 2), (0, -2.7, -2),
        (2, 2.1, 3), (3, 2.9, 2),
    ] {
        let mut j = Jit::new();
        set_vreg64(&mut j, 1, v);
        j.compile(&block(vec![IrOp::Fcvtzs { rd: 5, vn: 1, size: 8, wide: true, mode }])).unwrap();
        j.enter(&mut state);
        assert_eq!(state.x[5], expect as u64, "fcvtzs mode={mode} v={v}");
    }
    let mut j = Jit::new();
    set_vreg64(&mut j, 1, 80.0);
    j.compile(&block(vec![IrOp::Fcvtzu { rd: 5, vn: 1, size: 8, wide: true }])).unwrap();
    j.enter(&mut state);
    assert_eq!(state.x[5], 80);
}

#[test]
fn neon_load_pair_scalar_fp_match_reference() {
    let mut state = CpuState::new(0x1000, 0x8000, 0);
    unsafe { sys::set_gs_base(&state).unwrap() };
    let mut mem = vec![0u8; 32];
    mem[0..8].copy_from_slice(&11.5f64.to_bits().to_le_bytes());
    mem[8..16].copy_from_slice(&22.25f64.to_bits().to_le_bytes());
    state.x[2] = mem.as_ptr() as u64;
    let mut j = Jit::new();
    j.compile(&block(vec![IrOp::NeonLoadPair { vt: 30, vt2: 28, base: 2, disp: 0, mode: 0, elem_bytes: 8 }])).unwrap();
    j.enter(&mut state);
    assert_eq!(vreg64(&j, 30), 11.5);
    assert_eq!(vreg64(&j, 28), 22.25);
}

#[test]
fn movz_movk_ubfm_exponent_extraction_match_reference() {
    let mut state = CpuState::new(0x1000, 0x8000, 0);
    unsafe { sys::set_gs_base(&state).unwrap() };
    let mut j = Jit::new();
    state.x[4] = 0x3ff6_6666_6666_6666u64;
    j.compile(&block(vec![
        IrOp::Movz { rd: 2, imm: 27307, shift: 32, wide: true },
        IrOp::Movk { rd: 2, imm: 49177, shift: 48, wide: true },
        IrOp::AddReg { rd: 2, rn: 4, rm: 2, flags: FlagInfo::default(), wide: true },
        IrOp::AsrImm { rd: 1, rn: 2, amount: 52, wide: true },
        IrOp::Ubfm { rd: 3, rn: 2, immr: 45, imms: 51, wide: true },
    ])).unwrap();
    j.enter(&mut state);
    let x2 = state.x[4].wrapping_add((49177u64 << 48) | (27307u64 << 32));
    assert_eq!(state.x[2], x2, "x2 got={:#x}", state.x[2]);
    assert_eq!(state.x[1], (x2 as i64 >> 52) as u64, "x1");
    let ubfm = ((x2 >> (45 & 63)) & ((1u64 << (51 - 45 + 1)) - 1));
    assert_eq!(state.x[3], ubfm, "ubfm got={:#x} want={:#x}", state.x[3], ubfm);
}

#[test]
fn fmov_scalar_imm_negative_one_matches_reference() {
    let mut state = CpuState::new(0x1000, 0x8000, 0);
    unsafe { sys::set_gs_base(&state).unwrap() };
    let mut j = Jit::new();
    j.compile(&block(vec![IrOp::FmovScalarImm { vd: 31, bits: (-1.0f64).to_bits() }])).unwrap();
    j.enter(&mut state);
    assert_eq!(vreg64(&j, 31), -1.0);
}

#[test]
fn scvtf_w32_signed_match_reference() {
    let mut state = CpuState::new(0x1000, 0x8000, 0);
    unsafe { sys::set_gs_base(&state).unwrap() };
    for v in [0u64, 1, 65, 0x7fffffff, 0xffffffff] {
        let mut j = Jit::new();
        state.x[1] = v;
        j.compile(&block(vec![IrOp::Scvtf { vd: 27, rn: 1, wide: false, dbl: true }])).unwrap();
        j.enter(&mut state);
        let expect = (v as u32 as i32) as f64;
        assert_eq!(vreg64(&j, 27), expect, "v={v:#x}");
    }
}

#[test]
fn cmp_80_79_b_ls_not_taken() {
    let mut st = CpuState::new(0x1000, 0x8000, 0);
    unsafe { sys::set_gs_base(&st).unwrap() };
    st.x[0] = 80;
    let mut j = Jit::new();
    j.compile(&block(vec![
        IrOp::SubImm { rd: 31, rn: 0, imm: 79, flags: FlagInfo { flags_written: true, carry_inverted: true, ..Default::default() }, wide: true },
        IrOp::BCond { cond: ir::Cond::Ls, target: 0x2000 },
        IrOp::Movz { rd: 1, imm: 7, shift: 0, wide: true },
    ])).unwrap();
    j.enter(&mut st);
    assert_eq!(st.x[1], 7, "b.ls must not be taken for 80 > 79");
}

#[test]
fn pow_one_mul_80_fcvtzu_is_80() {
    let mut st = CpuState::new(0x1000, 0x8000, 0);
    unsafe { sys::set_gs_base(&st).unwrap() };
    let mut j = Jit::new();
    set_vreg64(&mut j, 0, 1.0); set_vreg64(&mut j, 8, 80.0);
    j.compile(&block(vec![
        IrOp::Fmul { vd: 9, vn: 0, vm: 8, size: 8 },
        IrOp::Fcvtzu { rd: 19, vn: 9, size: 8, wide: true },
    ])).unwrap();
    j.enter(&mut st);
    assert_eq!(st.x[19], 80, "got {:#x}", st.x[19]);
}

#[test]
fn pow_bit_reconstruction_chain_matches_reference() {
    let mut st = CpuState::new(0x1000, 0x8000, 0);
    unsafe { sys::set_gs_base(&st).unwrap() };
    // x1 = 0x3ff0000000000000 (table base), x0 = 65 (exponent)
    st.x[1] = 0x3ff0_0000_0000_0000u64;
    st.x[0] = 65;
    let mut j = Jit::new();
    j.compile(&block(vec![
        IrOp::AddRegShift { rd: 1, rn: 1, rm: 0, amount: 45, asr: false, sub: false, wide: true, shift_kind: 0 },
        IrOp::FmovFromGpr { vd: 0, rn: 1, wide: true },
    ])).unwrap();
    j.enter(&mut st);
    let want_bits = 0x3ff0_0000_0000_0000u64 + (65u64 << 45);
    assert_eq!(st.x[1], want_bits, "add lsl#45");
    assert_eq!(vreg64(&j, 0).to_bits(), want_bits, "fmov d0,x1 bits");
}

#[test]
fn fcvtzs_round_mode_large_negative_saturates() {
    let mut st = CpuState::new(0x1000, 0x8000, 0);
    unsafe { sys::set_gs_base(&st).unwrap() };
    for (v, expect) in [
        (-1.922102121943194e54f64, i64::MIN as u64),
        (1.922102121943194e54f64, i64::MAX as u64),
        (-2.7f64, (-3i64) as u64),
        (2.5f64, 2u64),
    ] {
        let mut j = Jit::new();
        set_vreg64(&mut j, 30, v);
        j.compile(&block(vec![IrOp::Fcvtzs { rd: 5, vn: 30, size: 8, wide: true, mode: 1 }])).unwrap();
        j.enter(&mut st);
        assert_eq!(st.x[5], expect, "v={v}");
    }
}

#[test]
fn fmov_from_gpr_then_fmadd_self_match_reference() {
    let mut st = CpuState::new(0x1000, 0x8000, 0);
    unsafe { sys::set_gs_base(&st).unwrap() };
    let bits = 0x3ff0_0000_0000_0000u64 + (65u64 << 45);
    st.x[1] = bits;
    let mut j = Jit::new();
    set_vreg64(&mut j, 31, 2.0);
    j.compile(&block(vec![
        IrOp::FmovFromGpr { vd: 0, rn: 1, wide: true },
        IrOp::Fmadd { vd: 0, vn: 31, vm: 0, va: 0, size: 8, sub: false, neg: false },
    ])).unwrap();
    j.enter(&mut st);
    let v = f64::from_bits(bits);
    assert_eq!(vreg64(&j, 0), 2.0 * v + v, "fmadd v0=v31*v0+v0");
}

#[test]
fn neon_register_offset_scaled_load_matches_reference() {
    let mut st = CpuState::new(0x1000, 0x8000, 0);
    unsafe { sys::set_gs_base(&st).unwrap() };
    let mut table = vec![0u8; 16 * 8];
    for i in 0..16 { table[i*8..i*8+8].copy_from_slice(&(100.0 + i as f64).to_bits().to_le_bytes()); }
    st.x[2] = table.as_ptr() as u64;
    st.x[3] = 7;
    let mut j = Jit::new();
    j.compile(&block(vec![IrOp::NeonStoreReg { vt: 31, base: 2, index: 3, lsl: 1, store: false, size: 8 }])).unwrap();
    j.enter(&mut st);
    assert_eq!(vreg64(&j, 31), 107.0, "lsl#3 index must scale by 8");
}

#[test]
fn movz_movk_tls_offsets_and_tpidr_store_match_reference() {
    let mut st = CpuState::new(0x1000, 0x8000, 0);
    let tls = vec![0u8; 0x3000];
    st.tpidr_el0 = tls.as_ptr() as u64;
    unsafe { sys::set_gs_base(&st).unwrap() };
    let mut j = Jit::new();
    j.compile(&block(vec![
        IrOp::Movz { rd: 19, imm: 0, shift: 16, wide: true },
        IrOp::Movk { rd: 19, imm: 9568, shift: 0, wide: true },
        IrOp::Mrs { rt: 20, sysreg: ir::SysReg::TpidrEl0 },
        IrOp::Movz { rd: 21, imm: 0, shift: 16, wide: true },
        IrOp::Movk { rd: 21, imm: 9560, shift: 0, wide: true },
        IrOp::Movz { rd: 10, imm: 0x1234, shift: 0, wide: true },
        IrOp::StoreRegOff { rt: 10, base: 20, index: 19, size: 8, extend: 0, amount: 0 },
        IrOp::StoreRegOff { rt: 10, base: 20, index: 21, size: 8, extend: 0, amount: 0 },
    ])).unwrap();
    j.enter(&mut st);
    assert_eq!(st.x[19], 0x2560, "movz/movk x19");
    assert_eq!(st.x[21], 0x2558, "movz/movk x21");
    assert_eq!(st.x[20], tls.as_ptr() as u64, "mrs tpidr");
    let tp = tls.as_ptr();
    unsafe {
        assert_eq!(std::ptr::read_unaligned(tp.add(0x2560) as *const u64), 0x1234);
        assert_eq!(std::ptr::read_unaligned(tp.add(0x2558) as *const u64), 0x1234);
    }
}

#[test]
fn cneg_ne_negates_only_when_nonzero() {
    let mut state = CpuState::new(0x1000, 0x8000, 0);
    state.x[15] = 0;
    state.x[0] = 0x400000;
    unsafe { sys::set_gs_base(&state).unwrap() };
    // `cneg x0, x0, ne` is encoded as CSNEG with cond=Eq.  With Z=1 the
    // negated operand must NOT be selected; strtoul depends on this.
    let ops = vec![
        IrOp::SubImm {
            rd: 31, rn: 15, imm: 0,
            flags: ir::FlagInfo { flags_read: false, flags_written: true, carry_inverted: true },
            wide: false,
        },
        IrOp::CsInc { rd: 0, rn: 0, rm: 0, cond: ir::Cond::Eq, kind: 2 },
    ];
    let mut jit = Jit::new();
    jit.compile(&block(ops)).unwrap();
    jit.enter(&mut state);
    assert_eq!(state.x[0], 0x400000, "cneg must not negate when Z is set");
}

#[test]
fn bun_jit_hash_chain_matches_qemu() {
    // Reference: qemu-aarch64 executing the equivalent AArch64 sequence with
    // x2=0x0123456789abcdef, x3=0xfedcba9876543210, x8=0x1111111111111111
    // returns x0=1. This is the tail of the Bun JIT block at 0x7f...55c0.
    let mut state = CpuState::new(0x1000, 0x8000, 0);
    state.x[2] = 0x0123_4567_89ab_cdef;
    state.x[3] = 0xfedc_ba98_7654_3210;
    state.x[8] = 0x1111_1111_1111_1111;
    unsafe { sys::set_gs_base(&state).unwrap() };
    let ops = vec![
        IrOp::SubReg { rd: 4, rn: 2, rm: 8, flags: FlagInfo::default(), wide: true },
        IrOp::OrrImm { rd: 6, rn: 31, imm: 0x7f7f_7f7f_7f7f_7f7f, sf: true, eor: false },
        IrOp::And { rd: 4, rn: 4, rm: 6, flags: FlagInfo::default(), wide: true, invert_rm: true },
        IrOp::Eor { rd: 5, rn: 2, rm: 3, flags: FlagInfo::default(), wide: true, invert_rm: false },
        IrOp::Orr { rd: 6, rn: 5, rm: 4, flags: FlagInfo::default(), wide: true, invert_rm: false },
        IrOp::Rev { rd: 6, rn: 6, kind: 0, wide: true },
        IrOp::Rev { rd: 2, rn: 2, kind: 0, wide: true },
        IrOp::Rev { rd: 3, rn: 3, kind: 0, wide: true },
        IrOp::Clz { rd: 9, rn: 6, wide: true },
        IrOp::ShiftReg { rd: 2, rn: 2, rm: 9, kind: 0, wide: true },
        IrOp::ShiftReg { rd: 3, rn: 3, rm: 9, kind: 0, wide: true },
        IrOp::LsrImm { rd: 2, rn: 2, amount: 56, wide: true },
        IrOp::AddRegShift {
            rd: 0, rn: 2, rm: 3, amount: 56, asr: false, sub: true,
            wide: true, shift_kind: 1,
        },
    ];
    let mut jit = Jit::new();
    jit.compile(&block(ops)).unwrap();
    jit.enter(&mut state);
    assert_eq!(state.x[0], 0xdf, "hash chain must match qemu reference");
}

#[test]
fn invalidate_all_forgets_translated_blocks() {
    let mut state = CpuState::new(0x1000, 0x8000, 0);
    unsafe { sys::set_gs_base(&state).unwrap() };
    let mut jit = Jit::new();
    jit.compile(&block(vec![IrOp::Movz { rd: 0, imm: 7, shift: 0, wide: true }])).unwrap();
    assert!(jit.lookup(0x1000).is_some());
    jit.invalidate_all();
    assert!(jit.lookup(0x1000).is_none());
    assert_eq!(jit.enter(&mut state), crate::ExitReason::Miss(0x1000));
}

#[test]
fn sub_reg_shift_32_zero_extends() {
    let mut state = CpuState::new(0x1000, 0x8000, 0);
    state.x[9] = 28;
    unsafe { sys::set_gs_base(&state).unwrap() };
    let mut jit = Jit::new();
    jit.compile(&block(vec![IrOp::AddRegShift {
        rd: 10, rn: 9, rm: 9, amount: 3, asr: false, sub: true,
        wide: false, shift_kind: 0,
    }])).unwrap();
    jit.enter(&mut state);
    assert_eq!(state.x[10], 0xffff_ff3c);
}

#[test]
fn block_3b8aa24_arithmetic_matches_architecture() {
    // clz x9,x8; eor w9,w9,#0x3f; sub w10,w9,w9,lsl#3;
    // sub w9,w9,w10,lsl#3; lsr w20,w9,#9 -- with x8=8.
    let mut state = CpuState::new(0x1000, 0x8000, 0);
    state.x[8] = 8;
    state.x[1] = 0x1234;
    unsafe { sys::set_gs_base(&state).unwrap() };
    let ops = vec![
        IrOp::Clz { rd: 9, rn: 8, wide: true },
        IrOp::Ucvtf { vd: 8, rn: 8, wide: true, dbl: true },
        IrOp::Movz { rd: 8, imm: 16384, shift: 32, wide: true },
        IrOp::Orr { rd: 21, rn: 31, rm: 1, flags: FlagInfo::default(), wide: true, invert_rm: false },
        IrOp::OrrImm { rd: 9, rn: 9, imm: 63, sf: false, eor: true },
        IrOp::Movk { rd: 8, imm: 16527, shift: 48, wide: true },
        IrOp::AddRegShift { rd: 10, rn: 9, rm: 9, amount: 3, asr: false, sub: true, wide: false, shift_kind: 0 },
        IrOp::FmovFromGpr { vd: 0, rn: 8, wide: true },
        IrOp::AddRegShift { rd: 9, rn: 9, rm: 10, amount: 3, asr: false, sub: true, wide: false, shift_kind: 0 },
        IrOp::LsrImm { rd: 20, rn: 9, amount: 9, wide: false },
        IrOp::Ucvtf { vd: 1, rn: 20, wide: false, dbl: true },
    ];
    let mut jit = Jit::new();
    jit.compile(&block(ops)).unwrap();
    jit.enter(&mut state);
    assert_eq!(state.x[10], 0xffff_ffeb);
    assert_eq!(state.x[9], 0xab);
    assert_eq!(state.x[20], 0);
}

#[test]
fn clone_for_child_starts_with_empty_lookup() {
    let mut jit = Jit::new();
    jit.compile(&block(vec![IrOp::Movz { rd: 0, imm: 7, shift: 0, wide: true }])).unwrap();
    assert!(jit.lookup(0x1000).is_some());
    let child = jit.clone_for_child();
    assert!(child.lookup(0x1000).is_none());
    assert!(!child.has_translator(0x1000));
    assert_eq!(child.features(), jit.features());
}

#[test]
fn ldxr_stlxr_cas_loop_matches_architecture() {
    // Mirrors 0x1826b5c: mov x16,x0; ldxr x0,[x2]; cmp x0,x16;
    // b.ne done; stlxr w17,x1,[x2]; cbnz w17,loop; ret
    let mut state = CpuState::new(0x1000, 0x8000, 0);
    let mut cell = 5u64;
    let data = &cell as *const u64 as u64;
    state.x[2] = data;
    state.x[0] = 5;
    state.x[1] = 9;
    unsafe {
        sys::set_gs_base(&state).unwrap();
    }
    let ops = vec![
        IrOp::Orr { rd: 16, rn: 31, rm: 0, flags: FlagInfo::default(), wide: true, invert_rm: false },
        IrOp::Ldxr { rt: 0, base: 2, acquire: false, size: 8 },
        IrOp::Cmp { rn: 0, rm: 16, wide: true, shift_kind: 0, amount: 0, negate: false },
        IrOp::BCond { cond: ir::Cond::Ne, target: 0x1030 },
        IrOp::Stxr { rs: 17, rt: 1, base: 2, release: true, size: 8 },
        IrOp::CBz { rn: 17, target: 0x1000, nonzero: true },
    ];
    let mut jit = Jit::new();
    jit.compile(&block(ops)).unwrap();
    let reason = jit.enter(&mut state);
    assert_eq!(state.x[0], 5, "ldxr returns the old value");
    assert_eq!(state.x[17], 0, "stlxr succeeds");
    assert_eq!(cell, 9, "store happened");
    assert_eq!(reason, crate::ExitReason::BlockEnd(0x1018));
}

#[test]
fn floating_compare_keeps_hot_x3_through_the_block() {
    // r8-r11 hold guest X3-X6. The FCMP flag lowering used them as scratch,
    // so a value computed in X3 before the compare (a stack address passed as
    // the fourth argument at the call site) arrived as zero in the callee.
    let mut state = CpuState::new(0x1000, 0x8000, 0);
    unsafe { sys::set_gs_base(&state).unwrap() };
    let ops = vec![
        IrOp::AddImm { rd: 3, rn: 32, imm: 16, flags: FlagInfo::default(), wide: true },
        IrOp::Fcmp { vn: 0, vm: 1, size: 8 },
        IrOp::Orr {
            rd: 0, rn: 31, rm: 3,
            flags: FlagInfo::default(), wide: true, invert_rm: false,
        },
    ];
    let mut jit = Jit::new();
    jit.compile(&block(ops)).unwrap();
    jit.enter(&mut state);
    assert_eq!(state.x[3], 0x8010, "FCMP must not clobber guest X3");
    assert_eq!(state.x[0], 0x8010, "X3 value must survive to the next op");
}

#[test]
fn floating_compare_zero_keeps_hot_x3_through_the_block() {
    let mut state = CpuState::new(0x1000, 0x8000, 0);
    unsafe { sys::set_gs_base(&state).unwrap() };
    let ops = vec![
        IrOp::AddImm { rd: 3, rn: 32, imm: 16, flags: FlagInfo::default(), wide: true },
        IrOp::FcmpZero { vn: 0, size: 8 },
        IrOp::Orr {
            rd: 0, rn: 31, rm: 3,
            flags: FlagInfo::default(), wide: true, invert_rm: false,
        },
    ];
    let mut jit = Jit::new();
    jit.compile(&block(ops)).unwrap();
    jit.enter(&mut state);
    assert_eq!(state.x[3], 0x8010, "FCMPZERO must not clobber guest X3");
    assert_eq!(state.x[0], 0x8010);
}

#[test]
fn signal_op_publishes_sigill_at_the_trap_pc() {
    // HotSpot's deopt-on-return marker is a dcps1, which the guest must see
    // as SIGILL at the instruction itself: the handler rewrites the PC to the
    // nmethod's deopt entry, so the exit may not advance past the trap.
    let mut state = CpuState::new(0x1000, 0x8000, 0);
    unsafe { sys::set_gs_base(&state).unwrap() };
    let b = IrBlock {
        pc_start: 0x1000,
        ops: vec![IrOp::Signal { signo: 4 }],
        pc_map: vec![(0, 0x1000)],
        ..Default::default()
    };
    let mut jit = Jit::new();
    jit.compile(&b).unwrap();
    let reason = jit.enter(&mut state);
    assert_eq!(state.pending_signal, 4);
    assert_eq!(reason, ExitReason::BlockEnd(0x1000));
}

#[test]
fn cmp_writes_zf_for_32bit_sub() {
    let mut state = CpuState::new(0x1000, 0x8000, 0);
    state.x[8] = 0x78;
    unsafe { sys::set_gs_base(&state).unwrap() };
    let flags = ir::FlagInfo { flags_read: false, flags_written: true, carry_inverted: true };
    let b = IrBlock {
        pc_start: 0x1000,
        ops: vec![IrOp::SubImm { rd: 31, rn: 8, imm: 0x78, flags, wide: false }],
        pc_map: vec![(0, 0x1000)],
        ..Default::default()
    };
    let mut jit = Jit::new();
    jit.compile(&b).unwrap();
    jit.enter(&mut state);
    assert_ne!(state.nzcv & 4, 0, "Z must be set");
}

#[test]
fn flags_survive_a_tail_branch_into_a_csel_block() {
    // Bun's extension lookup ends a block with `cmp w8,#imm; b next`, and the
    // target block selects with CSEL EQ. Losing ZF across the boundary picks
    // XZR instead of the resolved enum and panics.
    let mut state = CpuState::new(0x1000, 0x8000, 0);
    state.x[8] = 0x78;
    state.x[9] = 0x31701f;
    unsafe { sys::set_gs_base(&state).unwrap() };
    let flags = ir::FlagInfo { flags_read: false, flags_written: true, carry_inverted: true };
    let first = IrBlock {
        pc_start: 0x1000,
        ops: vec![
            IrOp::SubImm { rd: 31, rn: 8, imm: 0x78, flags, wide: false },
            IrOp::Br { target: 0x2000 },
        ],
        pc_map: vec![(0, 0x1000), (1, 0x1004)],
        ..Default::default()
    };
    let second = IrBlock {
        pc_start: 0x2000,
        ops: vec![
            IrOp::Csel { rd: 8, rn: 9, rm: 31, cond: ir::Cond::Eq },
            IrOp::Ret { rn: 30 },
        ],
        pc_map: vec![(0, 0x2000), (1, 0x2004)],
        ..Default::default()
    };
    let mut jit = Jit::new();
    jit.compile(&first).unwrap();
    jit.compile(&second).unwrap();
    assert_eq!(jit.enter(&mut state), ExitReason::BlockEnd(0x2000));
    state.pc = 0x2000;
    jit.enter(&mut state);
    assert_eq!(state.x[8], 0x31701f, "ZF from the CMP must reach CSEL");
}

#[test]
fn translator_fp_exit_marks_full_guest_pc_native_only() {
    let pc = 0x7fff_f51b_0354u64;
    let mut jit = Jit::new();
    let reason = jit.lower_unsupported(ExitReason::Unsupported(pc as u32), pc, pc - 0x54);
    assert!(jit.is_native_only(pc), "full guest PC must be marked native-only");
    assert_eq!(reason, ExitReason::Miss(pc));
}

#[test]
fn a_native_only_pc_requests_native_compilation_despite_its_translator_block() {
    // An FP exit marks the next PC native-only while the dispatcher may
    // already hold a translator block for it. compile_at used to see that
    // block, return Ok without emitting native code, and let enter report
    // Miss forever; signal-resumed threads then spun on one interpreter PC.
    let mut source = Box::new([0u8; 8]);
    let pc = source.as_mut_ptr() as u64;
    source[..4].copy_from_slice(&0xd503_201f_u32.to_le_bytes()); // nop
    source[4..].copy_from_slice(&0xd65f_03c0_u32.to_le_bytes()); // ret
    let mut jit = Jit::new();
    jit.compile_translator(&source[..], pc).unwrap();
    assert!(jit.has_translator(pc), "test block did not compile");
    assert!(!jit.needs_native_compile(pc), "a fresh translator block is enough");

    jit.native_only.insert(pc);
    assert!(
        jit.needs_native_compile(pc),
        "a native-only PC must force compile_at to emit native code"
    );
}

#[test]
fn hotspot_interpreter_fp_handler_compiles_natively() {
    // The wedge hit this exact HotSpot interpreter handler: an FP-exit PC
    // marked native-only, with a translator block cached at the same address.
    // compile_at now compiles it with our emitter, so the emitter must lower
    // the post/pre-index loads, the scalar FCVT and the dispatch table load.
    let words: [u32; 6] = [
        0xbc40_8680, // ldr s0, [x20], #8
        0x1e22_c000, // fcvt d0, s0
        0x3840_1ec8, // ldrb w8, [x22, #1]!
        0x111c_0109, // add w9, w8, #0x700
        0xf869_5aa9, // ldr x9, [x21, w9, uxtw #3]
        0xd61f_0120, // br x9
    ];
    let bytes = words.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>();
    let mut jit = Jit::new();
    let block = decoder::decode_block(&bytes, 0x4000, 16);
    assert_eq!(block.ops.len(), words.len(), "decoder split the handler block");
    jit.compile(&block)
        .expect("native emitter must lower the interpreter FP handler");
}

#[test]
fn uzp1_takes_even_lanes_and_uzp2_takes_odd_lanes() {
    // glibc 2.44 builds `_rtld_global_ro` pairs with
    // `ldr dN; ldr dM; uzp1 vN.2d, vN.2d, vM.2d; str qN`, so a swapped lane
    // index silently zeroes `_dl_pagesize` and breaks `__minimal_calloc`.
    let mut state = CpuState::new(0x1000, 0x8000, 0);
    unsafe { sys::set_gs_base(&state).unwrap() };
    let mut jit = Jit::new();
    jit.context.vregs[16..32].copy_from_slice(&[
        0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11,
        0x22, 0x22, 0x22, 0x22, 0x22, 0x22, 0x22, 0x22,
    ]);
    jit.context.vregs[32..48].copy_from_slice(&[
        0x33, 0x33, 0x33, 0x33, 0x33, 0x33, 0x33, 0x33,
        0x44, 0x44, 0x44, 0x44, 0x44, 0x44, 0x44, 0x44,
    ]);
    jit.compile(&block(vec![IrOp::NeonUzp { vd: 0, vn: 1, vm: 2, elem_bytes: 8, q: true, part: 1 }])).unwrap();
    jit.enter(&mut state);
    assert_eq!(&jit.context.vregs[0..16], &[
        0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11,
        0x33, 0x33, 0x33, 0x33, 0x33, 0x33, 0x33, 0x33,
    ], "UZP1 must take lane 0 of each operand");

    jit.compile(&block(vec![IrOp::NeonUzp { vd: 0, vn: 1, vm: 2, elem_bytes: 8, q: true, part: 2 }])).unwrap();
    jit.enter(&mut state);
    assert_eq!(&jit.context.vregs[0..16], &[
        0x22, 0x22, 0x22, 0x22, 0x22, 0x22, 0x22, 0x22,
        0x44, 0x44, 0x44, 0x44, 0x44, 0x44, 0x44, 0x44,
    ], "UZP2 must take lane 1 of each operand");
}

#[test]
fn uzp1_bytes_interleave_even_bytes_of_both_operands() {
    let mut state = CpuState::new(0x1000, 0x8000, 0);
    unsafe { sys::set_gs_base(&state).unwrap() };
    let mut jit = Jit::new();
    for i in 0..16 {
        jit.context.vregs[16 + i] = i as u8;
        jit.context.vregs[32 + i] = 0x80 | i as u8;
    }
    jit.compile(&block(vec![IrOp::NeonUzp { vd: 0, vn: 1, vm: 2, elem_bytes: 1, q: true, part: 1 }])).unwrap();
    jit.enter(&mut state);
    let expect: Vec<u8> = (0..8).map(|i| (2 * i) as u8)
        .chain((0..8).map(|i| 0x80 | (2 * i) as u8)).collect();
    assert_eq!(&jit.context.vregs[0..16], expect.as_slice());
}

#[test]
fn ld1_lane_loads_the_indexed_vector_half() {
    let mut state = CpuState::new(0x1000, 0x8000, 0);
    let data = 0x1122_3344_5566_7788u64;
    state.x[16] = &data as *const u64 as u64;
    unsafe { sys::set_gs_base(&state).unwrap() };
    let block = IrBlock {
        pc_start: 0x1000,
        ops: vec![IrOp::NeonLd1Lane { vt: 4, base: 16, index: 1, elem_bytes: 8, post: false }],
        pc_map: vec![(0, 0x1000)],
        ..Default::default()
    };
    let mut jit = Jit::new();
    jit.compile(&block).unwrap();
    jit.enter(&mut state);
    let off = 4 * 16 + 8;
    assert_eq!(u64::from_le_bytes(jit.context.vregs[off..off + 8].try_into().unwrap()), data);
    assert_eq!(u64::from_le_bytes(jit.context.vregs[4 * 16..4 * 16 + 8].try_into().unwrap()), 0);
}

#[test]
fn cmn_then_cset_hi_uses_the_add_carry() {
    // libzstd's ZSTD_isError: `cmn x0, #0x78; cset w0, hi`.  CMN is an ADD,
    // so the guest carry is the x86 carry (not inverted); a negative error
    // code has carry-out and must report hi = 1.
    for (input, expect) in [(-20i64, 1u64), (-1, 1), (-120, 0), (10240, 0)] {
        let mut state = CpuState::new(0x1000, 0x8000, 0);
        state.x[0] = input as u64;
        unsafe { sys::set_gs_base(&state).unwrap() };
        let block = IrBlock {
            pc_start: 0x1000,
            ops: vec![
                IrOp::AddImm {
                    rd: 31,
                    rn: 0,
                    imm: 0x78,
                    flags: FlagInfo { flags_written: true, ..Default::default() },
                    wide: true,
                },
                IrOp::Cset { rd: 1, cond: ir::Cond::Cs },
                IrOp::Cset { rd: 2, cond: ir::Cond::Hi },
            ],
            pc_map: vec![(0, 0x1000)],
            ..Default::default()
        };
        let mut jit = Jit::new();
        jit.compile(&block).unwrap();
        jit.enter(&mut state);
        assert_eq!(state.x[1], u64::from((input as u64).wrapping_add(0x78) < input as u64), "cmn {input} then cset.cs");
        assert_eq!(state.x[2], expect, "cmn {input} then cset.hi");
    }
}

#[test]
fn scalar_d_add_carries_across_64_bits() {
    let mut state = CpuState::new(0x1000, 0x8000, 0);
    unsafe { sys::set_gs_base(&state).unwrap() };
    let mut jit = Jit::new();
    jit.context.vregs[16..24].copy_from_slice(&u64::MAX.to_le_bytes());
    jit.context.vregs[16 + 8..16 + 16].copy_from_slice(&0xdead_beef_u64.to_le_bytes());
    jit.context.vregs[32..40].copy_from_slice(&1u64.to_le_bytes());
    let block = IrBlock {
        pc_start: 0x1000,
        ops: vec![IrOp::NeonAddScalar64 { vd: 0, vn: 1, vm: 2, sub: false }],
        pc_map: vec![(0, 0x1000)],
        ..Default::default()
    };
    jit.compile(&block).unwrap();
    jit.enter(&mut state);
    assert_eq!(
        u64::from_le_bytes(jit.context.vregs[0..8].try_into().unwrap()),
        0,
        "MAX + 1 must wrap to zero, not stop at 32 bits"
    );
    assert_eq!(
        u64::from_le_bytes(jit.context.vregs[8..16].try_into().unwrap()),
        0,
        "a scalar SIMD write zeroes the upper half"
    );
}

#[test]
fn uxtl_zero_extends_instead_of_duplicating_bytes() {
    let mut state = CpuState::new(0x1000, 0x8000, 0);
    unsafe { sys::set_gs_base(&state).unwrap() };
    let mut jit = Jit::new();
    // v1 = { 0x11223344, 0x55667788 } as two dwords.
    jit.context.vregs[16..20].copy_from_slice(&0x1122_3344u32.to_le_bytes());
    jit.context.vregs[20..24].copy_from_slice(&0x5566_7788u32.to_le_bytes());
    let block = IrBlock {
        pc_start: 0x1000,
        ops: vec![IrOp::NeonUxtl { vd: 0, vn: 1, elem_bytes: 4, high: false }],
        pc_map: vec![(0, 0x1000)],
        ..Default::default()
    };
    jit.compile(&block).unwrap();
    jit.enter(&mut state);
    assert_eq!(
        u64::from_le_bytes(jit.context.vregs[0..8].try_into().unwrap()),
        0x1122_3344,
        "low byte must be zero-extended, not duplicated"
    );
    assert_eq!(
        u64::from_le_bytes(jit.context.vregs[8..16].try_into().unwrap()),
        0x5566_7788,
        "second dword must widen into the high qword"
    );
}

#[test]
fn xtn_narrows_full_source_vector_and_xtn2_preserves_lower_half() {
    let src: [u8; 16] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
    let mut dst = [0xAAu8; 16];
    unsafe { crate::context::phoenix_xtn(dst.as_mut_ptr(), src.as_ptr(), 1, false) };
    assert_eq!(&dst[..8], &[1, 3, 5, 7, 9, 11, 13, 15], "xtn .8b keeps each low byte");
    assert_eq!(&dst[8..], &[0; 8], "xtn zeroes the upper vector half");

    let mut dst2 = [0xAAu8; 16];
    unsafe { crate::context::phoenix_xtn(dst2.as_mut_ptr(), src.as_ptr(), 1, true) };
    assert_eq!(&dst2[..8], &[0xAA; 8], "xtn2 preserves the lower half");
    assert_eq!(&dst2[8..], &[1, 3, 5, 7, 9, 11, 13, 15], "xtn2 fills the upper half");

    let mut dst4 = [0u8; 16];
    unsafe { crate::context::phoenix_xtn(dst4.as_mut_ptr(), src.as_ptr(), 2, false) };
    let expect: Vec<u8> = src.chunks(4).flat_map(|c| [c[0], c[1]]).collect();
    assert_eq!(&dst4[..8], &expect[..], "xtn .4h keeps both low bytes of each word");
}

#[test]
fn st1_multi_stores_consecutive_vectors_and_post_increments() {
    let mut state = CpuState::new(0x1000, 0x8000, 0);
    let mut buf = [0u8; 64];
    state.x[16] = buf.as_mut_ptr() as u64;
    unsafe { sys::set_gs_base(&state).unwrap() };
    let mut jit = Jit::new();
    for lane in 0..16 {
        jit.context.vregs[4 * 16 + lane] = lane as u8;
        jit.context.vregs[5 * 16 + lane] = 0x80 | lane as u8;
    }
    let block = IrBlock {
        pc_start: 0x1000,
        ops: vec![IrOp::NeonSt1Multi { vt: 4, count: 2, base: 16, elem_bytes: 16, post: true }],
        pc_map: vec![(0, 0x1000)],
        ..Default::default()
    };
    jit.compile(&block).unwrap();
    jit.enter(&mut state);
    assert_eq!(&buf[..16], &jit.context.vregs[4 * 16..5 * 16]);
    assert_eq!(&buf[16..32], &jit.context.vregs[5 * 16..6 * 16]);
    assert_eq!(state.x[16], buf.as_ptr() as u64 + 32, "post-index must advance by count * vector bytes");
    assert!(buf[32..].iter().all(|b| *b == 0), "store must not touch beyond the vectors");
}

#[test]
fn fmadd_matches_fused_multiply_add() {
    let mut state = CpuState::new(0x1000, 0x8000, 0);
    unsafe { sys::set_gs_base(&state).unwrap() };
    let mut jit = Jit::new();
    let a = 2.0f64;
    let b = 1.4f64;
    let c = -0.3f64;
    jit.context.vregs[29 * 16..29 * 16 + 8].copy_from_slice(&a.to_le_bytes());
    jit.context.vregs[30 * 16..30 * 16 + 8].copy_from_slice(&b.to_le_bytes());
    jit.context.vregs[28 * 16..28 * 16 + 8].copy_from_slice(&c.to_le_bytes());
    let block = IrBlock {
        pc_start: 0x1000,
        ops: vec![IrOp::Fmadd { vd: 27, vn: 29, vm: 30, va: 28, size: 8, sub: false, neg: false }],
        pc_map: vec![(0, 0x1000)],
        ..Default::default()
    };
    jit.compile(&block).unwrap();
    jit.enter(&mut state);
    let got = f64::from_le_bytes(jit.context.vregs[27 * 16..27 * 16 + 8].try_into().unwrap());
    assert_eq!(got, a.mul_add(b, c));
}

#[test]
fn fmul_scalar_double_uses_vn_times_vm() {
    let mut state = CpuState::new(0x1000, 0x8000, 0);
    unsafe { sys::set_gs_base(&state).unwrap() };
    let mut jit = Jit::new();
    jit.context.vregs[31 * 16..31 * 16 + 8].copy_from_slice(&1.0f64.to_le_bytes());
    jit.context.vregs[25 * 16..25 * 16 + 8].copy_from_slice(&0.5f64.to_le_bytes());
    let block = IrBlock {
        pc_start: 0x1000,
        ops: vec![IrOp::Fmul { vd: 21, vn: 31, vm: 25, size: 8 }],
        pc_map: vec![(0, 0x1000)],
        ..Default::default()
    };
    jit.compile(&block).unwrap();
    jit.enter(&mut state);
    assert_eq!(
        f64::from_le_bytes(jit.context.vregs[21 * 16..21 * 16 + 8].try_into().unwrap()),
        0.5
    );
}

#[test]
fn movz_shift_32_materialises_full_guest_value() {
    // First instruction of the Bun JIT block at guest PC 0x7ffff51b0314.
    let mut state = CpuState::new(0x1000, 0x8000, 0);
    unsafe { sys::set_gs_base(&state).unwrap() };
    let block = IrBlock {
        pc_start: 0x1000,
        ops: vec![IrOp::Movz { rd: 2, imm: 0x6aab, shift: 32, wide: true }],
        pc_map: vec![(0, 0x1000)],
        ..Default::default()
    };
    let mut jit = Jit::new();
    jit.compile(&block).unwrap();
    jit.enter(&mut state);
    assert_eq!(state.x[2], 0x6aab_0000_0000);
}

#[test]
fn cmp_b_hi_uses_inverted_carry_from_sub() {
    // The Bun JIT dtoa dispatch compares an exponent with #62 and takes
    // B.hi. For SUB/CMP the guest carry is the inverse of the x86 carry, so
    // B.hi must use the inverted carry polarity tracked by the emitter.
    let branch = || vec![
        IrOp::SubImm {
            rd: 31, rn: 0, imm: 62,
            flags: FlagInfo { flags_written: true, carry_inverted: true, ..Default::default() },
            wide: false,
        },
        IrOp::BCond { cond: ir::Cond::Hi, target: 0x2000 },
        IrOp::Movz { rd: 1, imm: 7, shift: 0, wide: true },
    ];

    let mut above = CpuState::new(0x1000, 0x8000, 0);
    above.x[0] = 63;
    unsafe { sys::set_gs_base(&above).unwrap() };
    let mut jit = Jit::new();
    jit.compile(&block(branch())).unwrap();
    assert_eq!(jit.enter(&mut above), crate::ExitReason::BlockEnd(0x2000));
    assert_eq!(above.x[1], 0, "B.hi must be taken when the exponent is above 62");

    let mut equal = CpuState::new(0x1000, 0x8000, 0);
    equal.x[0] = 62;
    unsafe { sys::set_gs_base(&equal).unwrap() };
    let mut jit = Jit::new();
    jit.compile(&block(branch())).unwrap();
    jit.enter(&mut equal);
    assert_eq!(equal.x[1], 7, "B.hi must not be taken on equality");
}

#[test]
fn sub_sp_immediate_uses_sp_sentinel() {
    // Prologue of the uv_tty_reset_mode frame: sub sp, sp, #0xc0.
    let mut state = CpuState::new(0x1000, 0x8000, 0);
    unsafe { sys::set_gs_base(&state).unwrap() };
    let block = IrBlock {
        pc_start: 0x1000,
        ops: vec![IrOp::SubImm {
            rd: 32, rn: 32, imm: 0xc0,
            flags: ir::FlagInfo::default(), wide: true,
        }],
        pc_map: vec![(0, 0x1000)],
        ..Default::default()
    };
    let mut jit = Jit::new();
    jit.compile(&block).unwrap();
    jit.enter(&mut state);
    assert_eq!(state.sp, 0x8000 - 0xc0);
}

#[test]
fn cmp_b_cs_uses_inverted_carry_from_cmp() {
    // libuv's pointer-increment loop at guest PC 0x194a5c4:
    //   cmp x25, x8; b.cs exit   (ARM C=1 means x25 >= x8).
    let branch = || vec![
        IrOp::Cmp { rn: 25, rm: 8, wide: true, shift_kind: 0, amount: 0, negate: false },
        IrOp::BCond { cond: ir::Cond::Cs, target: 0x2000 },
        IrOp::Movz { rd: 1, imm: 7, shift: 0, wide: true },
    ];

    let mut ge = CpuState::new(0x1000, 0x8000, 0);
    ge.x[25] = 5;
    ge.x[8] = 5;
    unsafe { sys::set_gs_base(&ge).unwrap() };
    let mut jit = Jit::new();
    jit.compile(&block(branch())).unwrap();
    assert_eq!(jit.enter(&mut ge), crate::ExitReason::BlockEnd(0x2000));
    assert_eq!(ge.x[1], 0, "B.cs must be taken when x25 >= x8");

    let mut lt = CpuState::new(0x1000, 0x8000, 0);
    lt.x[25] = 4;
    lt.x[8] = 5;
    unsafe { sys::set_gs_base(&lt).unwrap() };
    let mut jit = Jit::new();
    jit.compile(&block(branch())).unwrap();
    jit.enter(&mut lt);
    assert_eq!(lt.x[1], 7, "B.cs must not be taken when x25 < x8");
}

#[test]
fn load_from_sp_offset_writes_the_full_guest_register() {
    let data = 0x497c_d700_0000u64;
    let mut state = CpuState::new(0x1000, &data as *const u64 as u64 - 8, 0);
    unsafe { sys::set_gs_base(&state).unwrap() };
    let block = crate::tests::block(vec![IrOp::Load {
        rt: 23, base: 32, disp: 8, size: 8, signed: false,
    }]);
    let mut jit = Jit::new();
    jit.compile(&block).unwrap();
    jit.enter(&mut state);
    assert_eq!(state.x[23], data, "ldr x23, [sp, #8] must load 64 bits");
}

#[test]
fn sub_add_sp_immediate_roundtrip() {
    let mut state = CpuState::new(0x1000, 0x8000, 0);
    unsafe { sys::set_gs_base(&state).unwrap() };
    let block = crate::tests::block(vec![
        IrOp::SubImm { rd: 32, rn: 32, imm: 0xf0, flags: ir::FlagInfo::default(), wide: true },
        IrOp::AddImm { rd: 32, rn: 32, imm: 0xf0, flags: ir::FlagInfo::default(), wide: true },
    ]);
    let mut jit = Jit::new();
    jit.compile(&block).unwrap();
    jit.enter(&mut state);
    assert_eq!(state.sp, 0x8000, "sub sp/add sp must round-trip exactly");
}

#[test]
fn store_to_sp_offset_writes_the_full_guest_register() {
    let mut slot = 0u64;
    let sp = &slot as *const u64 as u64 - 8;
    let mut state = CpuState::new(0x1000, sp, 0);
    state.x[9] = 0x43e0_d700_0000;
    unsafe { sys::set_gs_base(&state).unwrap() };
    let block = crate::tests::block(vec![IrOp::Store {
        rt: 9, base: 32, disp: 8, size: 8,
    }]);
    let mut jit = Jit::new();
    jit.compile(&block).unwrap();
    jit.enter(&mut state);
    assert_eq!(slot, 0x43e0_d700_0000, "str x9, [sp, #8] must write 64 bits");
}

#[test]
fn ldar_reads_full_64_bit_acquire_value() {
    let data = 0x9900_9400_4800_009fu64;
    let mut state = CpuState::new(0x1000, 0x8000, 0);
    state.x[9] = &data as *const u64 as u64;
    unsafe { sys::set_gs_base(&state).unwrap() };
    let block = crate::tests::block(vec![IrOp::Ldar { rt: 8, base: 9, size: 8 }]);
    let mut jit = Jit::new();
    jit.compile(&block).unwrap();
    jit.enter(&mut state);
    assert_eq!(state.x[8], data, "ldar x8, [x9] must load 64 bits");
}

#[test]
fn neon_cmlt_zero_sets_lanes_for_negative_bytes() {
    let mut state = CpuState::new(0x1000, 0x8000, 0);
    unsafe { sys::set_gs_base(&state).unwrap() };
    let mut jit = Jit::new();
    let input: [u8; 16] = [0, 1, 0xff, 0x80, 0x7f, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    jit.context.vregs[0..16].copy_from_slice(&input);
    let block = crate::tests::block(vec![IrOp::NeonCmltZero { vd: 0, vn: 0, elem_bytes: 1 }]);
    jit.compile(&block).unwrap();
    jit.enter(&mut state);
    let out = &jit.context.vregs[0..16];
    assert_eq!(out[2], 0xff, "0xff is negative");
    assert_eq!(out[3], 0xff, "0x80 is negative");
    assert_eq!(out[0], 0, "zero is not negative");
    assert_eq!(out[4], 0, "0x7f is positive");
}

#[test]
fn dczid_matches_qemu() {
    let mut state = CpuState::new(0x1000, 0x8000, 0);
    unsafe { sys::set_gs_base(&state).unwrap() };
    let block = crate::tests::block(vec![IrOp::Mrs { rt: 0, sysreg: ir::SysReg::DczidEl0 }]);
    let mut jit = Jit::new();
    jit.compile(&block).unwrap();
    jit.enter(&mut state);
    assert_eq!(state.x[0], 4, "DCZID_EL0.BS=4: 64-byte zero blocks");
}

#[test]
fn dc_zva_zeroes_only_its_aligned_block() {
    let mut buf = [0xffu8; 192];
    let base = buf.as_mut_ptr() as usize;
    let dirty = base + 0x25;
    let start = dirty & !63;
    let mut state = CpuState::new(0x1000, 0x8000, 0);
    state.x[1] = dirty as u64;
    unsafe { sys::set_gs_base(&state).unwrap() };
    let block = crate::tests::block(vec![IrOp::DcZva { rn: 1 }]);
    let mut jit = Jit::new();
    jit.compile(&block).unwrap();
    jit.enter(&mut state);
    let lo = start - base;
    assert!(lo + 64 <= buf.len(), "test buffer must cover the block");
    assert!(buf[lo..lo + 64].iter().all(|&b| b == 0), "block must be zeroed");
    assert!(buf[..lo].iter().all(|&b| b == 0xff), "bytes before the block untouched");
    assert!(buf[lo + 64..].iter().all(|&b| b == 0xff), "bytes after the block untouched");
}

#[test]
fn neon_cmp_zero_scalar_uses_signed_64_bit_lanes() {
    let cases: [(u8, i64, u64); 8] = [
        (0, -1, 0),
        (0, 0, 0),
        (0, 1, u64::MAX),
        (1, 0, u64::MAX),
        (1, -1, 0),
        (2, 0, u64::MAX),
        (2, 1, 0),
        (3, -1, u64::MAX),
    ];
    for (kind, input, want) in cases {
        let mut state = CpuState::new(0x1000, 0x8000, 0);
        unsafe { sys::set_gs_base(&state).unwrap() };
        let mut jit = Jit::new();
        jit.context.vregs[0..8].copy_from_slice(&input.to_le_bytes());
        // The upper lane is input garbage and must not leak into the result.
        jit.context.vregs[8..16].copy_from_slice(&0x7fff_ffff_ffff_ffffu64.to_le_bytes());
        let block = crate::tests::block(vec![IrOp::NeonCmpZeroScalar { vd: 1, vn: 0, kind }]);
        jit.compile(&block).unwrap();
        jit.enter(&mut state);
        let got = u64::from_le_bytes(jit.context.vregs[16..24].try_into().unwrap());
        assert_eq!(got, want, "kind {kind}, input {input}");
        assert_eq!(&jit.context.vregs[24..32], &[0u8; 8], "upper half must be zero");
    }
}

#[test]
fn neon_load_register_offset_reads_the_indexed_bytes() {
    let data: [u8; 16] = [0, 0, 0, 0, 0x80, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    let mut state = CpuState::new(0x1000, 0x8000, 0);
    state.x[19] = data.as_ptr() as u64 - 8;
    state.x[8] = 8;
    unsafe { sys::set_gs_base(&state).unwrap() };
    let block = crate::tests::block(vec![IrOp::NeonStoreReg {
        vt: 0, base: 19, index: 8, lsl: 0, store: false, size: 8,
    }]);
    let mut jit = Jit::new();
    jit.compile(&block).unwrap();
    jit.enter(&mut state);
    let v = &jit.context.vregs[0..8];
    assert_eq!(v[0], 0, "unscaled register offset must read [x19 + x8]");
    assert_eq!(v[4], 0x80);
}

#[test]
fn cpyfp_copies_and_advances_both_pointers() {
    let src = [1u8, 2, 3, 4, 5, 6, 7, 8];
    let mut dst = [0u8; 16];
    let mut state = CpuState::new(0x1000, 0x8000, 0);
    state.x[1] = src.as_ptr() as u64;
    state.x[2] = 8;
    state.x[3] = dst.as_ptr() as u64;
    unsafe { sys::set_gs_base(&state).unwrap() };
    let block = crate::tests::block(vec![IrOp::Cpyfp { dst: 3, src: 1, count: 2 }]);
    let mut jit = Jit::new();
    jit.compile(&block).unwrap();
    jit.enter(&mut state);
    assert_eq!(dst[..8], src, "cpyfp must copy count bytes");
    assert_eq!(state.x[1], src.as_ptr() as u64 + 8);
    assert_eq!(state.x[3], dst.as_ptr() as u64 + 8);
    assert_eq!(state.x[2], 0, "MOPS must consume the count register");
}

#[test]
fn setm_fills_once_and_consumes_the_count() {
    let mut dst = [0xaa_u8; 24];
    let mut state = CpuState::new(0x1000, 0x8000, 0);
    state.x[1] = 0x55;
    state.x[2] = 16;
    state.x[3] = dst.as_ptr() as u64;
    unsafe { sys::set_gs_base(&state).unwrap() };
    let block = crate::tests::block(vec![IrOp::Setm { dst: 3, value: 1, count: 2 }]);
    let mut jit = Jit::new();
    jit.compile(&block).unwrap();
    jit.enter(&mut state);
    assert_eq!(dst[..16], [0x55; 16], "setp must fill exactly the count");
    assert_eq!(dst[16..], [0xaa; 8], "setp must not write past the count");
    assert_eq!(state.x[3], dst.as_ptr() as u64 + 16);
    assert_eq!(state.x[2], 0, "MOPS must consume the count register");
}

#[test]
fn sub_x15_from_itself_decrements() {
    let mut state = CpuState::new(0x1000, 0x8000, 0);
    state.x[15] = 0xf;
    unsafe { sys::set_gs_base(&state).unwrap() };
    let block = crate::tests::block(vec![IrOp::SubImm {
        rd: 15, rn: 15, imm: 1, flags: ir::FlagInfo::default(), wide: true,
    }]);
    let mut jit = Jit::new();
    jit.compile(&block).unwrap();
    jit.enter(&mut state);
    assert_eq!(state.x[15], 0xe);
}

#[test]
fn casal_writes_new_value_and_returns_old() {
    let mut mem = 0u64;
    let expected = 0u64;
    let new = 0x1234_5678u64;
    let mut state = CpuState::new(0x1000, 0x8000, 0);
    state.x[2] = &mem as *const u64 as u64;
    state.x[0] = expected;
    state.x[1] = new;
    unsafe { sys::set_gs_base(&state).unwrap() };
    let block = crate::tests::block(vec![IrOp::Cas { rs: 0, rt: 1, base: 2, size: 8 }]);
    let mut jit = Jit::new();
    jit.compile(&block).unwrap();
    jit.enter(&mut state);
    assert_eq!(state.x[0], expected, "CAS returns the old value in Rs");
    assert_eq!(mem, new, "CAS writes the new value to memory");
}

#[test]
fn casl_with_unit_increment_matches_qemu() {
    // First atomics helper call in qemu at 0x1826b54: x0=0, x1=1, mem=0.
    let mut mem = 0u64;
    let mut state = CpuState::new(0x1000, 0x8000, 0);
    state.x[0] = 0;
    state.x[1] = 1;
    state.x[2] = &mem as *const u64 as u64;
    unsafe { sys::set_gs_base(&state).unwrap() };
    let block = crate::tests::block(vec![IrOp::Cas { rs: 0, rt: 1, base: 2, size: 8 }]);
    let mut jit = Jit::new();
    jit.compile(&block).unwrap();
    jit.enter(&mut state);
    assert_eq!(state.x[0], 0);
    assert_eq!(mem, 1);
}

#[test]
fn lse_swp_writes_new_value_and_returns_old() {
    // The exact helper glibc uses before FUTEX_WAIT_PRIVATE: swap 2 into the
    // futex word. A plain-load decode left the word at 1 and hung forever.
    let mut mem = 1u32;
    let mut state = CpuState::new(0x1000, 0x8000, 0);
    state.x[0] = 2;
    state.x[1] = &mem as *const u32 as u64;
    unsafe { sys::set_gs_base(&state).unwrap() };
    let block = crate::tests::block(vec![IrOp::AtomicRmw {
        operation: 8, source: 0, destination: 0, base: 1, size: 4,
    }]);
    let mut jit = Jit::new();
    jit.compile(&block).unwrap();
    jit.enter(&mut state);
    assert_eq!(state.x[0], 1, "SWP returns the old word");
    assert_eq!(mem, 2, "SWP publishes the new word to the futex address");
}

#[test]
fn lse_set_uses_cmpxchg_retry() {
    let mut mem = 1u32;
    let mut state = CpuState::new(0x1000, 0x8000, 0);
    state.x[0] = 2;
    state.x[1] = &mem as *const u32 as u64;
    unsafe { sys::set_gs_base(&state).unwrap() };
    let block = crate::tests::block(vec![IrOp::AtomicRmw {
        operation: 3, source: 0, destination: 0, base: 1, size: 4,
    }]);
    let mut jit = Jit::new();
    jit.compile(&block).unwrap();
    jit.enter(&mut state);
    assert_eq!(state.x[0], 1, "LDSET returns the old word");
    assert_eq!(mem, 3, "LDSET ORs the operand into memory");
}

#[test]
fn ldr_d_cmlt_fmov_scan_detects_negative_byte() {
    // The hot loop Bun spins in: add x8,x8,x10; add x10,x10,#8; and x8,x8,x9;
    // ldr d0,[x19,x8]; cmlt v0.8b,v0.8b,#0; fmov x11,d0. A negative byte in
    // the loaded word must make x11 nonzero.
    let mut buf = [0u8; 64];
    buf[16] = 0x80;
    let mut state = CpuState::new(0x1000, 0x8000, 0);
    state.x[8] = 8;
    state.x[9] = 63;
    state.x[10] = 8;
    state.x[19] = buf.as_ptr() as u64;
    unsafe { sys::set_gs_base(&state).unwrap() };
    let block = crate::tests::block(vec![
        IrOp::AddReg { rd: 8, rn: 8, rm: 10, flags: FlagInfo { flags_read: false, flags_written: false, carry_inverted: false }, wide: true },
        IrOp::AddImm { rd: 10, rn: 10, imm: 8, flags: FlagInfo { flags_read: false, flags_written: false, carry_inverted: false }, wide: true },
        IrOp::And { rd: 8, rn: 8, rm: 9, flags: FlagInfo { flags_read: false, flags_written: false, carry_inverted: false }, wide: true, invert_rm: false },
        IrOp::NeonStoreReg { vt: 0, base: 19, index: 8, lsl: 0, store: false, size: 8 },
        IrOp::NeonCmltZero { vd: 0, vn: 0, elem_bytes: 1 },
        IrOp::FmovToGpr { rd: 11, vn: 0, wide: true },
    ]);
    let mut jit = Jit::new();
    jit.compile(&block).unwrap();
    jit.enter(&mut state);
    assert_eq!(state.x[8], 16, "masked index");
    assert_eq!(state.x[10], 16, "stride");
    assert_ne!(state.x[11], 0, "negative byte must set a lane in x11");
}

#[test]
fn load_64_preserves_js_tagged_pointer_high_bits() {
    // Bun stores a tagged object pointer in the TLS slot read by libc's
    // __getauxval-style helper. The upper tag bits (0x7fff) decide bit 50 of
    // the value later tested by tbnz; a 32-bit load would silently drop them.
    let tagged = 0x7fffbff47fc77fffu64;
    let mut state = CpuState::new(0x1000, 0x8000, 0);
    state.x[1] = &tagged as *const u64 as u64;
    unsafe { sys::set_gs_base(&state).unwrap() };
    let block = crate::tests::block(vec![
        IrOp::Load { rt: 0, base: 1, disp: 0, size: 8, signed: false },
    ]);
    let mut jit = Jit::new();
    jit.compile(&block).unwrap();
    jit.enter(&mut state);
    assert_eq!(state.x[0], tagged);
    assert_eq!((state.x[0] >> 50) & 1, 1);
}

#[test]
fn add_imm_from_tagged_sp_keeps_upper_bits() {
    // ld.so writes SP+64 into the TLS slot that later decides the `tbnz x0,#50`
    // branch. Keep all 64 bits of the stack pointer when it is used as data.
    const TAGGED_SP: u64 = 0x7fffbff47fc77fbf;
    let mut state = CpuState::new(0x1000, TAGGED_SP, 0);
    unsafe { sys::set_gs_base(&state).unwrap() };
    let block = crate::tests::block(vec![
        IrOp::AddImm { rd: 1, rn: 32, imm: 64, flags: FlagInfo { flags_read: false, flags_written: false, carry_inverted: false }, wide: true },
    ]);
    let mut jit = Jit::new();
    jit.compile(&block).unwrap();
    jit.enter(&mut state);
    assert_eq!(state.x[1], TAGGED_SP + 64);
    assert_eq!((state.x[1] >> 50) & 1, 1);
}

#[test]
fn cmp_b_ge_uses_signed_comparison() {
    let branch = || vec![
        IrOp::Cmp { rn: 23, rm: 22, wide: true, shift_kind: 0, amount: 0, negate: false },
        IrOp::BCond { cond: ir::Cond::Ge, target: 0x2000 },
        IrOp::Movz { rd: 1, imm: 7, shift: 0, wide: true },
    ];
    let mut st = CpuState::new(0x1000, 0x8000, 0);
    st.x[23] = 10; st.x[22] = 5;
    unsafe { sys::set_gs_base(&st).unwrap() };
    let mut jit = Jit::new();
    jit.compile(&block(branch())).unwrap();
    assert_eq!(jit.enter(&mut st), crate::ExitReason::BlockEnd(0x2000));
    assert_eq!(st.x[1], 0);

    let mut st2 = CpuState::new(0x1000, 0x8000, 0);
    st2.x[23] = 0; st2.x[22] = 0x440000;
    unsafe { sys::set_gs_base(&st2).unwrap() };
    let mut jit2 = Jit::new();
    jit2.compile(&block(branch())).unwrap();
    jit2.enter(&mut st2);
    assert_eq!(st2.x[1], 7, "0 >= huge must be false");
}

#[test]
fn sbc_entry_uses_architectural_carry_not_x86_borrow() {
    // Entering a block with C=1 must make SBB use CF=0 (no borrow), because
    // x86 CF is the borrow while ARM C is its inverse. The old emitter
    // reused the previous instruction's polarity, which is unknown at a
    // block boundary.
    let mut state = CpuState::new(0x1000, 0x8000, 0);
    state.x[1] = 1;
    state.x[2] = 2;
    state.nzcv = 2; // C = 1
    unsafe { sys::set_gs_base(&state).unwrap() };
    let mut jit = Jit::new();
    jit.compile(&block(vec![IrOp::AdcSbc { rd: 0, rn: 1, rm: 2, sbc: true, wide: true }]))
        .unwrap();
    jit.enter(&mut state);
    assert_eq!(state.x[0], u64::MAX, "1 - 2 with C=1 is -1, not -2");
}

#[test]
fn adc_after_sbcs_adds_architectural_carry() {
    // SBCS leaves carry inverted in host CF; the following ADC must add the
    // architectural C, not the raw borrow bit.
    let mut state = CpuState::new(0x1000, 0x8000, 0);
    state.x[1] = 2;
    state.x[2] = 2;
    state.x[4] = 0;
    state.x[5] = 0;
    state.nzcv = 2; // C = 1
    unsafe { sys::set_gs_base(&state).unwrap() };
    let mut jit = Jit::new();
    jit.compile(&block(vec![
        IrOp::AdcSbc { rd: 3, rn: 1, rm: 2, sbc: true, wide: true },
        IrOp::AdcSbc { rd: 0, rn: 4, rm: 5, sbc: false, wide: true },
    ]))
    .unwrap();
    jit.enter(&mut state);
    assert_eq!(state.x[3], 0, "2 - 2 with C=1 is 0");
    assert_eq!(state.x[0], 1, "ADC after SBCS must add C=1");
}

#[test]
fn fcmp_equal_sets_zero_and_gt_is_false() {
    for (cond, expect) in [(ir::Cond::Eq, 1u64), (ir::Cond::Gt, 0u64)] {
        let mut state = CpuState::new(0x1000, 0x8000, 0);
        unsafe { sys::set_gs_base(&state).unwrap() };
        let mut jit = Jit::new();
        let one = 1.0f64.to_bits().to_le_bytes();
        jit.context.vregs[16..24].copy_from_slice(&one);
        jit.context.vregs[32..40].copy_from_slice(&one);
        jit.compile(&block(vec![
            IrOp::Fcmp { vn: 1, vm: 2, size: 8 },
            IrOp::Cset { rd: 0, cond },
        ]))
        .unwrap();
        jit.enter(&mut state);
        assert_eq!(state.x[0], expect, "FCMP 1,1 then CSET {cond:?}");
    }
}

#[test]
fn ucvtf_single_from_u64_is_unsigned() {
    let v = (1u64 << 63) + 12345;
    let mut state = CpuState::new(0x1000, 0x8000, 0);
    state.x[0] = v;
    unsafe { sys::set_gs_base(&state).unwrap() };
    let mut jit = Jit::new();
    jit.compile(&block(vec![IrOp::Ucvtf { vd: 1, rn: 0, wide: true, dbl: false }]))
        .unwrap();
    jit.enter(&mut state);
    let got = f32::from_le_bytes(jit.context.vregs[16..20].try_into().unwrap());
    assert_eq!(got, v as f32, "ucvtf s1, x0 must treat X0 as unsigned");
}

#[test]
fn mvni_zero_fills_the_lanes_with_ones() {
    // `mvni v0.2s, #0` (0x2f000400) must produce all ones; the hashmap
    // sentinel was zeroed by an over-broad MOVI-zero decoder arm.
    let mut state = CpuState::new(0x1000, 0x8000, 0);
    unsafe { sys::set_gs_base(&state).unwrap() };
    let mut jit = Jit::new();
    jit.compile(&block(vec![IrOp::NeonMvni { vd: 0, imm8: 0, elem_bytes: 4, q: false }]))
        .unwrap();
    jit.enter(&mut state);
    let lo = u64::from_le_bytes(jit.context.vregs[0..8].try_into().unwrap());
    assert_eq!(lo, u64::MAX, "mvni #0 must store all ones");
}

#[test]
fn mvni_q_register_form_uses_the_immediate() {
    // `mvni v30.4s, #0x26` (0x6f0104de) is a 128-bit modified immediate.
    // Rejecting bit 30 left the destination zero and broke zlib's tail
    // counter in vectorized copy loops (gzip CRC failures).
    let mut state = CpuState::new(0x1000, 0x8000, 0);
    unsafe { sys::set_gs_base(&state).unwrap() };
    let mut jit = Jit::new();
    jit.compile(&block(vec![IrOp::NeonMvni { vd: 30, imm8: 0x26, elem_bytes: 4, q: true }]))
        .unwrap();
    jit.enter(&mut state);
    let bytes = &jit.context.vregs[30 * 16..31 * 16];
    for lane in 0..4 {
        let v = u32::from_le_bytes(bytes[lane * 4..lane * 4 + 4].try_into().unwrap());
        assert_eq!(v, 0xffff_ffd9, "mvni #0x26 lane {lane}");
    }
}

#[test]
fn neon_fdiv_2s_divides_two_lanes_and_zeroes_the_upper_half() {
    // PineconeMC's launcher reaches `fdiv v8.2s, v8.2s, v2.2s` (0x2e22fd08).
    let mut state = CpuState::new(0x1000, 0x8000, 0);
    unsafe { sys::set_gs_base(&state).unwrap() };
    let mut jit = Jit::new();
    for (lane, v) in [1.0f32, 2.0, 3.0, 4.0].into_iter().enumerate() {
        jit.context.vregs[16 + lane * 4..20 + lane * 4].copy_from_slice(&v.to_le_bytes());
    }
    for (lane, v) in [2.0f32, 4.0, 8.0, 16.0].into_iter().enumerate() {
        jit.context.vregs[32 + lane * 4..36 + lane * 4].copy_from_slice(&v.to_le_bytes());
    }
    jit.context.vregs[0..16].fill(0xAA);
    jit.compile(&block(vec![IrOp::NeonFdiv { vd: 0, vn: 1, vm: 2, size: 4, q: false }]))
        .unwrap();
    jit.enter(&mut state);
    assert_eq!(&jit.context.vregs[0..8], &[0.5f32.to_le_bytes(), 0.5f32.to_le_bytes()].concat()[..]);
    assert!(jit.context.vregs[8..16].iter().all(|b| *b == 0), "Q=0 result must zero the upper 64 bits");
}

#[test]
fn pac_hints_are_rewritten_to_nop() {
    let source = [0x3f, 0x23, 0x03, 0xd5, 0xbf, 0x23, 0x03, 0xd5, 0x1f, 0x20, 0x03, 0xd5];
    let patched = pac_hints_to_nops(&source);
    assert_eq!(&patched[0..4], 0xD503_201Fu32.to_le_bytes());
    assert_eq!(&patched[4..8], 0xD503_201Fu32.to_le_bytes());
    assert_eq!(&patched[8..12], 0xD503_201Fu32.to_le_bytes());
}

#[test]
fn stela_system_profile_services_tpidr_and_cache_words() {
    std::env::set_var("PHOENIX_SYSTEM_EXITS", "1");
    // MRS TPIDR_EL0, X1; DC ZVA, X0; RET. The plain user profile refuses
    // the system class, so the bridge must retry with System exits.
    let words: [u32; 2] = [0xd53b_d041, 0xd50b_7420];
    let source: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let (native, budgeted) = translator::compile_budgeted(&source, 0x1000).unwrap();
    assert!(!budgeted, "system blocks must not carry a loop budget");
    let block = translator::NativeBlock::new(native, &source, budgeted).unwrap();
    let mut guest = translator::to_translator_state(&CpuState::new(0x1000, 0x8000, 0));
    let exit = unsafe { block.enter_guest(&mut guest) };
    assert_eq!(exit.kind, ExitKind::System as u64, "MRS must exit to the runtime");
    let mut state = CpuState::new(0x1000, 0x8000, 0x7000);
    let next = translator::apply_system_exit(&mut guest, &mut state, exit.next_pc, words[0]).unwrap();
    assert_eq!(next, 0x1004);
    assert_eq!(guest.x[1], 0x7000);
    translator::apply_state(&mut state, &guest);
    assert_eq!(state.x[1], 0x7000);
}

#[test]
fn stela_system_profile_writes_tpidr_el0() {
    std::env::set_var("PHOENIX_SYSTEM_EXITS", "1");
    let words: [u32; 1] = [0xd51b_d041];
    let source: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let (native, budgeted) = translator::compile_budgeted(&source, 0x1000).unwrap();
    let block = translator::NativeBlock::new(native, &source, budgeted).unwrap();
    let mut guest = translator::to_translator_state(&CpuState::new(0x1000, 0x8000, 0));
    guest.x[1] = 0xdead_beef;
    unsafe { block.enter_guest(&mut guest) };
    let mut state = CpuState::new(0x1000, 0x8000, 0);
    assert!(translator::apply_system_exit(&mut guest, &mut state, 0x1000, words[0]).is_some());
    assert_eq!(state.tpidr_el0, 0xdead_beef);
}

#[test]
fn stela_system_profile_exits_for_ctr_and_dczid() {
    std::env::set_var("PHOENIX_SYSTEM_EXITS", "1");
    for (word, expected) in [(0xd53b0020_u32, 0x8003_8003), (0xd53b00e0, 4)] {
        let source = word.to_le_bytes().to_vec();
        let (native, _) = translator::compile_budgeted(&source, 0x1000).unwrap();
        let block = translator::NativeBlock::new(native, &source, false).unwrap();
        let mut guest = translator::to_translator_state(&CpuState::new(0x1000, 0x8000, 0));
        let exit = unsafe { block.enter_guest(&mut guest) };
        assert_eq!(exit.kind, ExitKind::System as u64, "{word:#x}");
        let mut state = CpuState::new(0x1000, 0x8000, 0);
        assert!(translator::apply_system_exit(&mut guest, &mut state, 0x1000, word).is_some());
        assert_eq!(guest.x[0], expected, "{word:#x}");
    }
}

#[test]
fn stela_system_profile_exits_for_full_mrs_sequence() {
    std::env::set_var("PHOENIX_SYSTEM_EXITS", "1");
    let words: [u32; 7] = [
        0xd53bd040, 0xd51bd041, 0xd53bd041, 0xd53bd062, 0xd51bd040, 0xd53b0023, 0xd53b00e4,
    ];
    let source: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let (native, budgeted) = translator::compile_budgeted(&source, 0x4004c8).unwrap();
    assert!(!budgeted);
    let block = translator::NativeBlock::new(native, &source, false).unwrap();
    let mut guest = translator::to_translator_state(&CpuState::new(0x4004c8, 0x8000, 0));
    let exit = unsafe { block.enter_guest(&mut guest) };
    assert_eq!(exit.kind, ExitKind::System as u64, "first MRS exit");
    assert_eq!(exit.next_pc, 0x4004c8);
    let mut state = CpuState::new(0x4004c8, 0x8000, 0x7000);
    let next = translator::apply_system_exit(&mut guest, &mut state, exit.next_pc, words[0]).unwrap();
    assert_eq!(next, 0x4004cc);
}


#[test]
fn code_flush_is_reconciled_before_entering_a_cached_block() {
    // A guest thread can post an IC IVAU after the dispatcher's last drain
    // and before the next block entry. The stale translation must be dropped
    // before it is looked up, not after it has already executed.
    let mut source = Box::new([0u8; 8]);
    let pc = source.as_mut_ptr() as u64;
    source[..4].copy_from_slice(&0xd503_201f_u32.to_le_bytes()); // nop
    source[4..].copy_from_slice(&0xd65f_03c0_u32.to_le_bytes()); // ret
    let mut jit = Jit::new();
    jit.compile_translator(&source[..], pc).unwrap();
    assert!(jit.has_translator(pc), "test block did not compile");

    note_code_flush(pc, pc + 4);

    let mut state = CpuState::new(pc, 0x8000, 0);
    state.x[30] = 0;
    let reason = jit.enter(&mut state);
    assert!(
        !jit.has_translator(pc),
        "flush was not applied before entry (exit {reason:?})"
    );
}

#[test]
fn a_self_locked_flush_log_forces_a_rebuild_instead_of_deadlock() {
    // A guest signal can resume execution on the thread that is recording a
    // flush. Its reconcile cannot wait for the mutex it already owns, and the
    // range being written is not visible yet, so the cache must be dropped.
    let mut source = Box::new([0u8; 8]);
    let pc = source.as_mut_ptr() as u64;
    source[..4].copy_from_slice(&0xd503_201f_u32.to_le_bytes()); // nop
    source[4..].copy_from_slice(&0xd65f_03c0_u32.to_le_bytes()); // ret
    let mut jit = Jit::new();
    jit.compile_translator(&source[..], pc).unwrap();
    note_code_flush(pc, pc + 4);

    let guard = match FLUSH_LOG.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    };
    FLUSH_HOLDER.store(current_tid(), std::sync::atomic::Ordering::Release);
    jit.sync_code_epoch();
    FLUSH_HOLDER.store(0, std::sync::atomic::Ordering::Release);
    drop(guard);

    assert!(!jit.has_translator(pc), "self-locked log left a stale block cached");
}

#[test]
fn range_invalidation_clears_the_indirect_cache() {
    // The generated indirect-dispatch cache stores a raw entry address. If a
    // flush drops that block without clearing the cache, the next indirect
    // branch tail-calls freed/reused arena memory instead of re-resolving.
    let mut source = Box::new([0u8; 8]);
    let pc = source.as_mut_ptr() as u64;
    source[..4].copy_from_slice(&0xd503_201f_u32.to_le_bytes()); // nop
    source[4..].copy_from_slice(&0xd65f_03c0_u32.to_le_bytes()); // ret
    let mut jit = Jit::new();
    jit.compile_translator(&source[..], pc).unwrap();
    jit.context.icache_pc[0] = pc;
    jit.context.icache_addr[0] = 0xdead_beef;

    jit.invalidate_range(pc, pc + 4);

    assert_ne!(jit.context.icache_pc[0], pc, "stale indirect target survived");
    assert_eq!(jit.context.icache_addr[0], 0, "stale entry address survived");
}
