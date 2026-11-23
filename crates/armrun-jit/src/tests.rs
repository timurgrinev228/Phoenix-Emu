use super::*;
use armrun_ir::{FlagInfo, IrBlock, IrOp};

fn block(ops: Vec<IrOp>) -> IrBlock {
    IrBlock { pc_start: 0x1000, ops, ..Default::default() }
}

fn emit(ops: Vec<IrOp>) -> Vec<u8> {
    emit::emit_block(&block(ops), CpuFeatures::detect()).unwrap().code
}

fn contains(code: &[u8], pat: &[u8]) -> bool {
    code.windows(pat.len()).any(|w| w == pat)
}

#[test]
fn add_imm_uses_lea_when_flags_are_dead() {
    // add x0, x1, #8 -> mov rax,r12; lea rax,[rax+8]; mov rbx,rax
    let code = emit(vec![IrOp::AddImm {
        rd: 0,
        rn: 1,
        imm: 8,
        flags: FlagInfo::default(),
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
    }]);
    // iced picks `add rax, imm32` for an i32 operand: 48 05 08 00 00 00
    assert!(contains(&code, &[0x48, 0x05, 0x08, 0x00, 0x00, 0x00]), "add missing: {:02x?}", code);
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
