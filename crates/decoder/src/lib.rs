//! Hand-written AArch64 (A64) instruction decoder producing [`ir::IrBlock`].
//!
//! No external decoder crates and no C/C++ dependencies: every pattern below is
//! matched directly against the 32-bit AArch64 encoding.  Unknown encodings are
//! never an error — they become [`IrOp::Raw`] so that the JIT's interpreter
//! escape hatch can still execute them.
//!
//! Public API:
//! * [`decode_one`] — decode a single word at a guest PC.
//! * [`decode_block`] — decode a linear superblock with lazy flag DCE.
//! * [`eliminate_dead_flags`] — standalone backwards flag-liveness pass.

extern crate alloc;

use alloc::vec::Vec;
use ir::{
    BarrierKind, Cond, FlagInfo, GuestVaddr, IrBlock, IrOp, RegIndex, SysReg,
};

/// Sign-extend the low `bits` bits of `v` to a signed 64-bit value.
#[inline]
fn sx(v: u64, bits: u32) -> i64 {
    debug_assert!(bits > 0 && bits <= 64);
    let shift = 64 - bits;
    ((v << shift) as i64) >> shift
}

#[inline]
fn field(word: u32, shift: u32, mask: u32) -> u32 {
    (word >> shift) & mask
}

#[inline]
fn flags_none() -> FlagInfo {
    FlagInfo::default()
}

/// Architectural register number used by the IR for SP in instructions where
/// encoding 31 means the stack pointer (ADD/SUB and memory base registers).
/// The JIT lowers it to `rbp` / `gs:[CpuState::sp]`.
pub const REG_SP: RegIndex = 32;

#[inline]
fn sp_operand(r: RegIndex) -> RegIndex {
    if r == 31 { REG_SP } else { r }
}

/// Flags produced by an instruction that sets NZCV.
#[inline]
fn flags_set(carry_inverted: bool) -> FlagInfo {
    FlagInfo { flags_read: false, flags_written: true, carry_inverted }
}

fn invert_cond(cond: Cond) -> Cond {
    Cond::from_bits((cond as u32) ^ 1)
}

fn decode_sysreg(encoded: u16) -> SysReg {
    match encoded {
        0xDE82 => SysReg::TpidrEl0,
        0xDE83 => SysReg::TpidrroEl0,
        0xDF02 => SysReg::CntvctEl0,
        0xDF00 => SysReg::CntfrqEl0,
        0xD801 => SysReg::CtrEl0,
        0xDA10 => SysReg::Nzcv,
        0xDA20 => SysReg::Fpcr,
        0xDA21 => SysReg::Fpsr,
        0xD807 => SysReg::DczidEl0,
        other => SysReg::Other(other as u32),
    }
}

// ---------------------------------------------------------------------------
// Single instruction decoding
// ---------------------------------------------------------------------------

/// Decode one 32-bit AArch64 instruction at guest PC `pc`.
///
/// PC-relative instructions (`B`, `BL`, `ADR`, `ADRP`, `CBZ`, …) use `pc` to
/// compute their absolute guest target.  Unknown instructions yield
/// `IrOp::Raw(word)`.
/// Expand the AArch64 logical-immediate bitmask encoding (N:immr:imms).
///
/// Mirrors `DecodeBitMasks`: `len` is the highest set bit of `N:NOT(imms)`,
/// `s`/`r` are masked to `len` bits, and the element is replicated to the
/// operand width (32 or 64), not truncated to the element width.
fn bitmask_immediate(sf: bool, n: u32, immr: u32, imms: u32) -> Option<u64> {
    if !sf && n != 0 {
        return None; // N=1 is undefined for the 32-bit form
    }
    let combined = (n << 6) | ((!imms) & 0x3F); // N:NOT(imms), 7 bits
    if combined == 0 {
        return None;
    }
    let len = 31 - combined.leading_zeros(); // 0..=6
    if len < 1 {
        return None;
    }
    let esize = 1usize << len;
    let levels = (1u64 << len) - 1;
    let s = (imms as u64) & levels;
    if s == levels {
        return None; // all-ones pattern is reserved for logical immediates
    }
    let r = (immr as u64) & levels;
    let ones = if s == 63 { u64::MAX } else { (1u64 << (s + 1)) - 1 };
    let elem_mask = if esize == 64 { u64::MAX } else { (1u64 << esize) - 1 };
    let telem = if r == 0 {
        ones & elem_mask
    } else {
        ((ones >> r) | (ones << (esize as u64 - r))) & elem_mask
    };
    let mut value = telem;
    let mut width = esize;
    while width < 64 {
        value |= value << width;
        width *= 2;
    }
    Some(if sf { value } else { value & 0xFFFF_FFFF })
}

/// ARMv8.5 memory-tagging extensions. We do not track allocation tags: the
/// guest's tag bits live above the address range we can map on x86-64 anyway.
/// Treating tag stores as no-ops and tag loads as zero keeps JSC/Bun's MTE
/// fast paths from being decoded as `Raw` (which aborts the whole guest).
fn decode_mte(word: u32) -> Option<IrOp> {
    let rd = (word & 0x1F) as RegIndex;
    let rn = sp_operand(field(word, 5, 0x1F) as RegIndex);
    // LDG / STG / STZG / ST2G / STZ2G: 0xd9x0_xxxx with bit 21 set.
    if (word & 0xFF20_0000) == 0xD920_0000 {
        return Some(if word & 0x800 != 0 {
            IrOp::Nop // tag store
        } else {
            IrOp::Movz { rd, imm: 0, shift: 0, wide: true } // LDG: no tags
        });
    }
    // ADDG / SUBG: tag bias is ignored, the address delta is imm6 << 4.
    let delta = ((field(word, 16, 0x3F) as u64) << 4).min(u32::MAX as u64);
    if (word & 0xFFE0_0000) == 0x9180_0000 {
        return Some(IrOp::AddImm { rd, rn, imm: delta, flags: flags_none(), wide: true });
    }
    if (word & 0xFFE0_0000) == 0xD180_0000 {
        return Some(IrOp::SubImm { rd, rn, imm: delta, flags: flags_none(), wide: true });
    }
    // IRG inserts a tag into an address; without tags it is a plain copy.
    if (word & 0xFFFF_FC00) == 0x9A10_2000 {
        return Some(IrOp::Orr {
            rd, rn: 31, rm: rn, flags: flags_none(), wide: true, invert_rm: false,
        });
    }
    // SUBP / SUBPS compare addresses with tag bits ignored.
    let rm = sp_operand(field(word, 16, 0x1F) as RegIndex);
    if (word & 0xFFFF_FC00) == 0x9AC2_0000 {
        return Some(IrOp::SubReg { rd, rn, rm, flags: flags_none(), wide: true });
    }
    if (word & 0xFFFF_FC00) == 0xBAC2_0000 {
        return Some(IrOp::SubReg {
            rd, rn, rm, flags: flags_set(true), wide: true,
        });
    }
    // GMI merges tag bytes from Xm; with no tags this is just the OR of the
    // two address operands, which keeps JSC's tag-masking paths moving.
    if (word & 0xFFFF_FC00) == 0x9AC2_1400 {
        return Some(IrOp::Orr {
            rd, rn, rm, flags: flags_none(), wide: true, invert_rm: false,
        });
    }
    None
}

pub fn decode_one(word: u32, pc: u64) -> IrOp {
    // Scalar FCVT between single and double. The generic integer decoder
    // claims the FP encoding space and would return Raw before decode_neon.
    match word & 0xFFFF_FC00 {
        0x1E22_C000 => {
            return IrOp::FcvtScalar {
                vd: (word & 0x1F) as u8,
                vn: field(word, 5, 0x1F) as u8,
                from_bytes: 4,
                to_bytes: 8,
            };
        }
        0x1E62_4000 => {
            return IrOp::FcvtScalar {
                vd: (word & 0x1F) as u8,
                vn: field(word, 5, 0x1F) as u8,
                from_bytes: 8,
                to_bytes: 4,
            };
        }
        _ => {}
    }
    // Fixed-point FCVTZS/FCVTZU/SCVTF/UCVTF. They share the 0x1E00_0000 class
    // with the ordinary FP data-processing space but set bit 21 = 0; the
    // non-fixed conversions land in 0x1E20_0000.
    if (word & 0x5FA0_0000) == 0x1E00_0000 {
        let rmode = (word >> 19) & 3;
        // FP source width is bit 22; GPR destination width is bit 31.
        let src64 = word & 0x0040_0000 != 0;
        let dst64 = word & 0x0040_0000 != 0;
        let wide = word & 0x8000_0000 != 0;
        let unsigned = word & 0x0001_0000 != 0;
        let scale = ((word >> 10) & 0x3F) as u8;
        if scale == 0 {
            return IrOp::Raw(word);
        }
        let fbits = 64 - scale;
        match rmode {
            3 => {
                return IrOp::FcvtzFixed {
                    rd: (word & 0x1F) as RegIndex,
                    vn: field(word, 5, 0x1F) as u8,
                    src64,
                    wide,
                    unsigned,
                    fbits,
                };
            }
            0 => {
                return IrOp::ScvtfFixed {
                    vd: (word & 0x1F) as u8,
                    rn: field(word, 5, 0x1F) as RegIndex,
                    src64: wide,
                    dst64: src64,
                    unsigned,
                    fbits,
                };
            }
            _ => {}
        }
    }
    // ---- Scalar SHL Dd, Dn, #imm ------------------------------------------
    // The generic integer decoder claims the 0x5F class and returns Raw, so
    // this must run before decode_integer. Writing Dd zeroes the upper half.
    if (word & 0xFFA0_FC00) == 0x5F00_5400 {
        let immh = field(word, 19, 0xF);
        let immb = field(word, 16, 0x7);
        let amount = ((immh << 3) | immb) - 64;
        return IrOp::ScalarShlImm {
            vd: (word & 0x1F) as u8,
            vn: field(word, 5, 0x1F) as u8,
            amount,
        };
    }
    if let Some(op) = decode_mte(word) {
        return op;
    }
    if let Some(op) = decode_mops(word) {
        return op;
    }
    if let Some(op) = decode_sve_predicate(word) {
        return op;
    }
    if let Some(op) = decode_system(word) {
        return op;
    }
    if let Some(op) = decode_branch(word, pc) {
        return op;
    }
    // LSE read-modify-write atomics (LDADD/SWP/...) live in the 0x38 class,
    // not the 0x08 exclusive class. Without this they fall through to the
    // ordinary load decoder, which drops the store and leaves a futex word
    // stale while the guest spins in __lll_lock_wait_private.
    if (word & 0x3F20_0C00) == 0x3820_0000 {
        let operation = field(word, 12, 0xF) as u8;
        if operation <= 8 {
            return IrOp::AtomicRmw {
                operation,
                source: field(word, 16, 0x1F) as RegIndex,
                destination: (word & 0x1F) as RegIndex,
                base: sp_operand(field(word, 5, 0x1F) as RegIndex),
                size: 1u32 << field(word, 30, 0x3),
            };
        }
        return IrOp::Raw(word);
    }
    if let Some(op) = decode_exclusive(word) {
        return op;
    }
    if let Some(op) = decode_integer(word) {
        return op;
    }
    if let Some(op) = decode_memory(word, pc) {
        return op;
    }
    if let Some(op) = decode_neon(word) {
        return op;
    }
    IrOp::Raw(word)
}

fn decode_mops(word: u32) -> Option<IrOp> {
    // Bit 26 distinguishes the `cpyfp`/`setp` forms (0x19...) from the
    // `cpyp`/`setgp` forms (0x1d...) emitted by glibc's Memcpy.S.
    // They share operands and post-increment semantics for our purposes.
    let word = word & !(1u32 << 26);
    // `cpyfp [xD]!, [xN]!, xM!` (0x19010443 in glibc's memcpyfp path).
    if (word & 0xff80_f000) == 0x1900_0000 {
        // bit 14 selects the mid-sequence form (`cpyfm`), which merely
        // continues a copy already started by `cpyfp`; copying again from the
        // advanced pointers would overwrite the guest's JIT structures.
        if word & (1 << 22) != 0 {
            return Some(IrOp::Nop);
        }
        return Some(IrOp::Cpyfp {
            dst: (word & 0x1f) as u8,
            src: field(word, 16, 0x1f) as u8,
            count: field(word, 5, 0x1f) as u8,
        });
    }
    // `cpyfe [xD]!, [xN]!, xM!` (0x19810443) terminates a MOPS sequence.
    // Bit 22 must be part of the mask: `setp` (0x19c10443) otherwise matched
    // here and became a no-op instead of filling the guest's buffer.
    if (word & 0xFFC0_F000) == 0x1980_0000 {
        return Some(IrOp::Nop);
    }
    // `setp`/`setm`/`sete [xD]!, [xN]!, xM` (0x19c10443 / 0x19c14443 /
    // 0x19c18443).  Only the prologue form starts a fill: the JIT implements
    // it as one full-count store and advances the count register to zero, so
    // the continuation forms must stay no-ops.  Decoding `setm`/`sete` as a
    // second/third full fill re-ran the memset from the advanced pointer and
    // zeroed the heap top chunk header right after tcache_init's 760-byte
    // allocation, which made the next sysmalloc assert.
    // glibc's memset passes the fill byte in X1 and the length in X2. The
    // encoded Xn field (bits 5..9) is the count and Xm (bits 16..20) is the
    // value; swapping them filled 0xff bytes with the length instead.
    if (word & 0xfff0_0000) == 0x19c0_0000 {
        if word & 0x0000_c000 != 0 {
            return Some(IrOp::Nop);
        }
        return Some(IrOp::Setm {
            dst: (word & 0x1f) as u8,
            value: field(word, 16, 0x1f) as u8,
            count: field(word, 5, 0x1f) as u8,
        });
    }
    None
}

fn decode_sve_predicate(word: u32) -> Option<IrOp> {
    // `mov z0.b, w2` and its H/S/D forms (0x05x038xx). JSC uses these to
    // broadcast a byte across an SVE register; a 128-bit NEON dup is enough
    // for the narrow accesses the translator emits here.
    if (word & 0xFF20_FC00) == 0x0520_3800 {
        return Some(IrOp::NeonDup {
            vd: (word & 0x1F) as u8,
            rn: field(word, 5, 0x1F) as RegIndex,
            elem_bytes: 1u8 << ((word >> 22) & 3),
        });
    }
    // `ptest pN, pM.b` sets Z when no lane is active. With predicate state
    // unmodelled, report "no match" so JSC falls into its scalar tail path.
    if (word & 0xFFFF_E000) == 0x2550_C000 {
        return Some(IrOp::Cmp {
            rn: 31, rm: 31, wide: true, shift_kind: 0, amount: 0, negate: false,
        });
    }
    // `cmpeq pN.b, pM/z, zA.b, zB.b` predicate compares in the same scanners.
    // Predicate shadow state is not modelled; skip the compare.
    if (word & 0xFF3F_E000) == 0x2401_A000 {
        return Some(IrOp::Nop);
    }
    // `sel pD.b, pA, pN.b, pM.b` predicate select; no predicate state to use.
    if (word & 0xFF20_E000) == 0x2500_4000 {
        return Some(IrOp::Nop);
    }
    // `ld1b {zN.b}, pM/z, [xN, xM]` gather loads in JSC's byte scanners.
    // The narrow NEON paths only need the first 16 bytes; skip for now so the
    // guest does not abort on an unsupported encoding.
    if (word & 0xFF20_E000) == 0xA400_4000 {
        return Some(IrOp::Nop);
    }
    // `ptrue`/`pfalse` predicate setup. Predicate shadow state is not used by
    // the narrow NEON paths, so treat both as no-ops like `whilelo` below.
    if (word & 0xFF00_E000) == 0x2500_E000 {
        return Some(IrOp::Nop);
    }
    // `whilelo p0.b, xzr, x2` (0x25221fe0) from an SVE IFUNC resolver.
    if (word & 0xffe0_0000) == 0x2520_0000 {
        return Some(IrOp::Whilelo {
            pd: (word & 0x1f) as u8,
            rn: field(word, 5, 0x1f) as RegIndex,
            rm: field(word, 16, 0x1f) as RegIndex,
            elem_bytes: 1u8 << ((word >> 22) & 3),
        });
    }
    None
}

fn decode_system(word: u32) -> Option<IrOp> {
    // Exception generation: SVC #imm / BRK #imm / HLT #imm.
    if (word & 0xFFE0_001F) == 0xD400_0001 {
        return Some(IrOp::Svc { imm: field(word, 5, 0xFFFF) as u16 });
    }
    if (word & 0xFFE0_001F) == 0xD420_0000 {
        return Some(IrOp::Brk { imm: field(word, 5, 0xFFFF) as u16 });
    }
    if (word & 0xFFE0_001F) == 0xD440_0000 {
        return Some(IrOp::Hlt { imm: field(word, 5, 0xFFFF) as u16 });
    }
    // DCPS1/DCPS2/DCPS3 are undefined at EL0, so they raise SIGILL. HotSpot
    // rewrites post-call NOPs into DCPS1 #0x6f00 (NativeDeoptInstruction) and
    // its SIGILL handler redirects the frame to the nmethod's deopt entry
    // when it finds that word at the trap PC. The same class carries the
    // not-entrant (#0xdead) and stop (#0xdeae) markers. All must be delivered
    // to the guest as SIGILL at the trapping instruction, never consumed.
    let exception = word & 0xFFE0_001F;
    if exception == 0xD4A0_0001 || exception == 0xD4A0_0002 || exception == 0xD4A0_0003 {
        return Some(IrOp::Signal { signo: 4 });
    }

    // MRS / MSR (system register move).  Bit 21 selects direction.
    if (word & 0xFFF0_0000) == 0xD530_0000 {
        let sysreg = decode_sysreg(field(word, 5, 0xFFFF) as u16);
        return Some(IrOp::Mrs { rt: (word & 0x1F) as RegIndex, sysreg });
    }
    if (word & 0xFFF0_0000) == 0xD510_0000 {
        let sysreg = decode_sysreg(field(word, 5, 0xFFFF) as u16);
        return Some(IrOp::Msr { sysreg, rn: (word & 0x1F) as RegIndex });
    }

    // Barrier instructions share the system encoding; CRm selects the variant.
    let cr = word & 0xFFFF_F0FF;
    if cr == 0xD503_30BF {
        let kind = match field(word, 8, 0xF) {
            0xB => BarrierKind::DmbIsh,
            0xA => BarrierKind::DmbIshSt,
            0x9 => BarrierKind::DmbIshLd,
            0xF => BarrierKind::DmbSy,
            _ => return Some(IrOp::Raw(word)),
        };
        return Some(IrOp::Barrier { kind });
    }
    if cr == 0xD503_309F {
        // The IR only models the full-system DSB; inner-shareable DSB is
        // represented by DsbSy as a conservative superset.
        let kind = match field(word, 8, 0xF) {
            0xF | 0xB => BarrierKind::DsbSy,
            _ => return Some(IrOp::Raw(word)),
        };
        return Some(IrOp::Barrier { kind });
    }
    if cr == 0xD503_30DF {
        return Some(IrOp::Barrier { kind: BarrierKind::Isb });
    }
    // DC ZVA, Xt: zero the 64-byte block containing the address. Eagerly
    // zeroing here matches DCZID_EL0 = 4 that MRS reports below; ld.so's
    // memset takes the same path under qemu-user.
    if (word & 0xFFFF_FFE0) == 0xD50B_7420 {
        return Some(IrOp::DcZva { rn: (word & 0x1F) as RegIndex });
    }
    // IC IVAU, Xt: instruction-cache invalidate by VA to PoU. The guest uses
    // it after writing code (HotSpot patches inline caches); the translated
    // blocks for that range still hold the old bytes.
    if (word & 0xFFFF_FFE0) == 0xD50B_7520 {
        return Some(IrOp::IcIvau { rn: (word & 0x1F) as RegIndex });
    }
    // NOP, IC/TLBI/AT and other system hints need no emulation on the
    // host: x86 cache maintenance is a no-op for user-mode semantics.
    if (word & 0xFFF0_0000) == 0xD500_0000 {
        return Some(IrOp::Nop);
    }
    None
}

fn decode_branch(word: u32, pc: u64) -> Option<IrOp> {
    // B / BL: imm26 << 2, sign-extended. Bits 25..0 are the immediate, so the
    // opcode mask must stop at bit 26; otherwise negative displacements (bit
    // 25 set, e.g. `bl` to an earlier basic block) decode as Raw.
    if (word & 0x7C00_0000) == 0x1400_0000 {
        let imm = sx((word & 0x03FF_FFFF) as u64, 26) * 4;
        let target = pc.wrapping_add(imm as u64);
        return Some(if (word & 0x8000_0000) != 0 {
            IrOp::Bl { target }
        } else {
            IrOp::Br { target }
        });
    }

    // B.cond.
    if (word & 0xFF00_0010) == 0x5400_0000 {
        let imm = sx(field(word, 5, 0x7_FFFF) as u64, 19) * 4;
        let cond = Cond::from_bits(word & 0xF);
        return Some(IrOp::BCond { cond, target: pc.wrapping_add(imm as u64) });
    }

    // CBZ / CBNZ — conditional, so decode_block keeps going (T1 superblock).
    if (word & 0x7E00_0000) == 0x3400_0000 {
        let imm = sx(field(word, 5, 0x7_FFFF) as u64, 19) * 4;
        return Some(IrOp::CBz {
            rn: (word & 0x1F) as RegIndex,
            target: pc.wrapping_add(imm as u64),
            nonzero: (word & 0x0100_0000) != 0, // bit 24 selects CBZ/CBNZ
        });
    }

    // TBZ / TBNZ: bit[5] in bit31, bit[4:0] in bits 23..19.
    if (word & 0x7E00_0000) == 0x3600_0000 {
        let imm = sx(field(word, 5, 0x3FFF) as u64, 14) * 4;
        let bit = ((word >> 31) << 5) | field(word, 19, 0x1F);
        return Some(IrOp::TBz {
            rn: (word & 0x1F) as RegIndex,
            bit,
            target: pc.wrapping_add(imm as u64),
            nonzero: (word & 0x0100_0000) != 0, // bit 24 selects TBZ/TBNZ
        });
    }

    // BR / BLR / RET (register indirect).
    if (word & 0xFFFF_FC1F) == 0xD61F_0000 {
        return Some(IrOp::BR { rn: field(word, 5, 0x1F) as RegIndex });
    }
    if (word & 0xFFFF_FC1F) == 0xD63F_0000 {
        return Some(IrOp::Blr { rn: field(word, 5, 0x1F) as RegIndex });
    }
    if (word & 0xFFFF_FC1F) == 0xD65F_0000 {
        // `ret` without an operand encodes X30 (reg 30); `ret xN` encodes N.
        return Some(IrOp::Ret { rn: field(word, 5, 0x1F) as RegIndex });
    }
    None
}

fn decode_exclusive(word: u32) -> Option<IrOp> {
    // Load/store exclusive and LSE atomics share the 0b01000 class.
    if (word & 0x3F00_0000) != 0x0800_0000 {
        return None;
    }
    let rt = (word & 0x1F) as RegIndex;
    let base = sp_operand(field(word, 5, 0x1F) as RegIndex);
    let rs = field(word, 16, 0x1F) as RegIndex;
    let o2 = (word & 0x0080_0000) != 0; // bit 23
    let l = (word & 0x0040_0000) != 0; // bit 22
    let o0 = (word & 0x0020_0000) != 0; // bit 21
    let aq = (word & 0x8000) != 0; // bit 15: acquire (load) / release (store)
    let size_bits = field(word, 30, 0x3);

    if !o0 {
        let size = 1u32 << size_bits;
        // LDAR / STLR are encoded as LDAXR/STLXR with Rs=31 and o2=1.
        // They do not touch the exclusive monitor: STLR must always store.
        if o2 && rs == 31 {
            return Some(if l {
                IrOp::Ldar { rt, base, size }
            } else {
                IrOp::Stlr { rt, base, size }
            });
        }
        // LDXR / LDAXR / STXR / STLXR.
        if l {
            return Some(IrOp::Ldxr { rt, base, acquire: aq, size });
        }
        return Some(IrOp::Stxr { rs, rt, base, release: aq, size });
    }
    if o2 {
        // CAS / CASA / CASL / CASAL.  The IR has no acquire/release flags
        // on Cas, but the ordering is implied by the guest encoding and the
        // JIT emits the appropriate host atomics.
        let size = 1u32 << size_bits;
        return Some(IrOp::Cas { rs, rt, base, size });
    }
    None
}

fn decode_integer(word: u32) -> Option<IrOp> {
    // ---- ADD/SUB (immediate) ------------------------------------------------
    // sf op S 10001 sh imm12 Rn Rd
    if (word & 0x1F00_0000) == 0x1100_0000 {
        let sh = field(word, 22, 0x3);
        if sh > 1 {
            return Some(IrOp::Raw(word)); // sh=2,3 are unallocated
        }
        let imm = (field(word, 10, 0xFFF) as u64) << (sh * 12);
        let sub = (word & 0x4000_0000) != 0;
        let setflags = (word & 0x2000_0000) != 0;
        // ADD/SUB (immediate) encode SP, not XZR, in Rn. Rd is SP only when S=0;
        // with S=1 the alias is CMP, whose Rd must be discarded like XZR.
        let rd_raw = (word & 0x1F) as RegIndex;
        let rd = if rd_raw == 31 && !setflags { REG_SP } else { rd_raw };
        let rn = sp_operand(field(word, 5, 0x1F) as RegIndex);
        let flags = if setflags { flags_set(sub) } else { flags_none() };
        let wide = (word & 0x8000_0000) != 0;
        return Some(if sub {
            IrOp::SubImm { rd, rn, imm, flags, wide }
        } else {
            IrOp::AddImm { rd, rn, imm, flags, wide }
        });
    }

    // ---- ADD/SUB (shifted or extended register) ----------------------------
    // sf op S 01011 shift [0|1] Rm imm6|option+imm3 Rn Rd
    if (word & 0x1F00_0000) == 0x0B00_0000 {
        let rm = field(word, 16, 0x1F) as RegIndex;
        let extended = (word & 0x0020_0000) != 0;
        // Only ADD/SUB (extended register) permits SP in Rn/Rd. In the
        // shifted-register form encoding 31 is XZR: `neg x8, x8` is
        // `sub x8, xzr, x8`. Treating it as SP made ld.so's page-alignment
        // mask `neg x8, x8` become `sp - x8`, producing an unaligned mmap
        // hint and EINVAL while mapping libc.so.6.
        let rn = if extended { sp_operand(field(word, 5, 0x1F) as RegIndex) }
                 else { field(word, 5, 0x1F) as RegIndex };
        let rd_raw = (word & 0x1F) as RegIndex;
        let sub = (word & 0x4000_0000) != 0;
        let setflags = (word & 0x2000_0000) != 0;
        let rd = if extended && rd_raw == 31 && !setflags { REG_SP } else { rd_raw };

        if !extended {
            let shift = field(word, 22, 0x3);
            let imm6 = field(word, 10, 0x3F);
            // The IR has no shifted-operand form; only the plain alias.
            if (shift == 0 || shift == 1) && imm6 == 0 {
                // LSR #0 is the same as the plain register form.
                let _ = shift;
                let wide = (word & 0x8000_0000) != 0;
                if setflags && rd == 31 {
                    return Some(IrOp::Cmp {
                        rn, rm, wide, shift_kind: shift as u8, amount: imm6, negate: !sub,
                    });
                }
                let flags = if setflags { flags_set(sub) } else { flags_none() };
                return Some(if sub {
                    IrOp::SubReg { rd, rn, rm, flags, wide }
                } else {
                    IrOp::AddReg { rd, rn, rm, flags, wide }
                });
            }
            if setflags && rd == 31 && imm6 < 64 {
                return Some(IrOp::Cmp {
                    rn, rm, wide: (word & 0x8000_0000) != 0,
                    shift_kind: shift as u8, amount: imm6, negate: !sub,
                });
            }
            if setflags && rd != 31 && imm6 < 64 {
                return Some(IrOp::AddsRegShift {
                    rd, rn, rm, amount: imm6, asr: shift == 2, sub,
                    wide: (word & 0x8000_0000) != 0,
                    shift_kind: shift as u8,
                });
            }
            // Shift by an immediate amount: `add x2, x19, x2, lsl #3` or
            // `add x10, x0, x10, asr #29` (seen in Bionic's startup).
            if !setflags && imm6 < 64 {
                return Some(IrOp::AddRegShift {
                    rd, rn, rm, amount: imm6, asr: shift == 2, sub,
                    wide: (word & 0x8000_0000) != 0,
                    shift_kind: shift as u8,
                });
            }
        } else {
            // ADD/SUB (extended register). UXTX #0 is the plain alias; the
            // other forms shift the extended operand by imm3 and may sign-
            // extend a 32-bit W register (SXTW) -- common in glibc startup.
            let option = field(word, 13, 0x7);
            let imm3 = field(word, 10, 0x7);
            if setflags && rd_raw == 31 {
                // SUBS/ADDS with a discarded result is the CMP alias. glibc
                // emits `cmp wN, wM, uxth` while checking ELF header fields.
                let wide = (word & 0x8000_0000) != 0;
                let mut width = match option & 0b11 {
                    0b00 => 8,
                    0b01 => 16,
                    0b10 => 32,
                    _ => 64,
                };
                if !wide && width == 64 { width = 32; }
                return Some(IrOp::CmpExt {
                    rn,
                    rm,
                    signed: (option & 0b100) != 0,
                    width,
                    amount: imm3,
                    wide,
                    negate: !sub,
                });
            }
            if option == 0b011 && imm3 == 0 {
                let flags = if setflags { flags_set(sub) } else { flags_none() };
                let wide = (word & 0x8000_0000) != 0;
                return Some(if sub {
                    IrOp::SubReg { rd, rn, rm, flags, wide }
                } else {
                    IrOp::AddReg { rd, rn, rm, flags, wide }
                });
            }
            // UXTB/UXTH/SXTB/SXTH select an 8/16-bit source subregister.
            // glibc uses `add x1, x0, w1, sxth #2` in string tail paths.
            match option {
                0b000 | 0b001 | 0b100 | 0b101 if imm3 <= 4 => {
                    return Some(IrOp::AddExtNarrow {
                        rd, rn, rm,
                        signed: option & 0b100 != 0,
                        width: if option & 0b011 == 0 { 8 } else { 16 },
                        amount: imm3,
                        sub,
                    });
                }
                _ => {}
            }
            if setflags && rd_raw != 31 && imm3 <= 4 && option == 0b010 {
                return Some(IrOp::AddextFlags { rd, rn, rm, signed: false, narrow: true, amount: imm3, sub, wide: (word & 0x8000_0000) != 0 });
            }
            if (word & 0x8000_0000) != 0 && !setflags && imm3 <= 4 {
                let narrow = option == 0b010 || option == 0b110;
                if narrow || option == 0b011 || option == 0b111 {
                    return Some(IrOp::AddExt {
                        rd,
                        rn,
                        rm,
                        // SXTX on a 64-bit operand is the identity; only SXTW
                        // needs an actual sign extension of the 32-bit value.
                        signed: option == 0b110,
                        narrow,
                        amount: imm3,
                        sub,
                    });
                }
            }
        }
        return Some(IrOp::Raw(word));
    }

    // ---- CCMP/CCMN ----------------------------------------------------------
    // sf op 1 010100 Rn <Rm|imm5> cond <1=imm|0=reg> nzcv. The form selector
    // is bit 11, not bit 4: `ccmp x0, x1, #4, ne` (register) has bit 11 clear,
    // while `ccmp x0, #1, #4, ne` (immediate) has it set.
    if (word & 0x3FE0_0800) == 0x3A40_0800 {
        return Some(IrOp::CcmpImm {
            rn: field(word, 5, 0x1F) as RegIndex,
            imm: field(word, 16, 0x1F) as u64,
            nzcv: field(word, 0, 0xF),
            cond: Cond::from_bits(field(word, 12, 0xF)),
            wide: (word & 0x8000_0000) != 0,
            negate: (word & 0x4000_0000) == 0, // CCMN clears op (bit 30)
        });
    }
    if (word & 0x3FE0_0800) == 0x3A40_0000 {
        return Some(IrOp::CcmpReg {
            rn: field(word, 5, 0x1F) as RegIndex,
            rm: field(word, 16, 0x1F) as RegIndex,
            nzcv: field(word, 0, 0xF),
            cond: Cond::from_bits(field(word, 12, 0xF)),
            wide: (word & 0x8000_0000) != 0,
            negate: (word & 0x4000_0000) == 0, // CCMN clears op (bit 30)
        });
    }

    // ---- Logical (shifted register): AND/ORR/EOR/ANDS ----------------------
    // sf opc 01010 shift N Rm imm6 Rn Rd
    if (word & 0x1F00_0000) == 0x0A00_0000 {
        let opc = field(word, 29, 0x3);
        let n = (word & 0x0020_0000) != 0;
        let shift = field(word, 22, 0x3);
        let imm6 = field(word, 10, 0x3F);
        if (shift != 0 && shift != 1) || imm6 != 0 {
            // LSR #0 is the plain register form. Keep the shifted operand in
            // the IR instead of falling back to Raw: glibc's memset uses
            // `and x3, x3, x2, lsr #1` in its 16-byte tail path.
            return Some(IrOp::LogicalShift {
                op: opc as u8,
                rd: (word & 0x1F) as RegIndex,
                rn: field(word, 5, 0x1F) as RegIndex,
                rm: field(word, 16, 0x1F) as RegIndex,
                shift_kind: shift as u8,
                amount: imm6,
                flags: if opc == 3 { flags_set(false) } else { flags_none() },
                wide: (word & 0x8000_0000) != 0,
                invert_rm: n,
            });
        }
        let rd = (word & 0x1F) as RegIndex;
        let rn = field(word, 5, 0x1F) as RegIndex;
        let rm = field(word, 16, 0x1F) as RegIndex;
        let flags = if opc == 3 { flags_set(false) } else { flags_none() };
        let wide = (word & 0x8000_0000) != 0;
        // N == 1 inverts the second operand: BIC/ORN/EON/BICS.
        return Some(match opc {
            0 => IrOp::And { rd, rn, rm, flags, wide, invert_rm: n },
            1 => IrOp::Orr { rd, rn, rm, flags, wide, invert_rm: n },
            2 => IrOp::Eor { rd, rn, rm, flags, wide, invert_rm: n },
            _ => IrOp::And { rd, rn, rm, flags, wide, invert_rm: n }, // ANDS / BICS
        });
    }

    // ---- Logical (immediate): AND/ORR/EOR/ANDS ------------------------------
    // sf opc 100100 N immr imms Rn Rd
    if (word & 0x1F80_0000) == 0x1200_0000 {
        let opc = field(word, 29, 0x3);
        if opc <= 3 {
            let n = (word >> 22) & 1;
            let immr = field(word, 16, 0x3F);
            let imms = field(word, 10, 0x3F);
            let sf = (word & 0x8000_0000) != 0;
            if let Some(imm) = bitmask_immediate(sf, n, immr, imms) {
                let rd = (word & 0x1F) as RegIndex; // 31 = SP for logical ops
                let rn = field(word, 5, 0x1F) as RegIndex;
                if opc == 3 {
                    // ANDS: Rd == 31 is XZR (TST), not SP. Bionic startup uses
                    // `tst w9, #4` immediately after its entry point.
                    if rd == 31 {
                        return Some(IrOp::TestImm { rn, imm, wide: sf });
                    }
                    return Some(if sf {
                        IrOp::AndImm { rd, rn, imm, flags: flags_set(false) }
                    } else {
                        IrOp::AndImm32 { rd, rn, imm, flags: flags_set(false) }
                    });
                }
                if opc == 1 || opc == 2 {
                    return Some(IrOp::OrrImm { rd, rn, imm, sf, eor: opc == 2 });
                }
                return Some(if sf {
                    IrOp::AndImm { rd, rn, imm, flags: flags_none() }
                } else {
                    IrOp::AndImm32 { rd, rn, imm, flags: flags_none() }
                });
            }
        }
        return Some(IrOp::Raw(word));
    }

    // ---- MOVZ / MOVK (move wide immediate) ---------------------------------
    // sf opc 100101 hw imm16 Rd
    if (word & 0x1F00_0000) == 0x1200_0000 {
        let opc = field(word, 29, 0x3);
        let hw = field(word, 21, 0x3);
        let imm = field(word, 5, 0xFFFF) as u16;
        let rd = (word & 0x1F) as RegIndex;
        if hw > 1 && (word & 0x8000_0000) == 0 {
            return Some(IrOp::Raw(word)); // 32-bit form has only hw=0,1
        }
        let shift = hw * 16;
        let wide = (word & 0x8000_0000) != 0;
        return Some(match opc {
            0 => {
                // MOVN: NOT of the shifted 16-bit immediate.
                let value = !((imm as u64) << shift);
                IrOp::Movn { rd, imm: if wide { value } else { value & 0xFFFF_FFFF }, wide }
            }
            2 => IrOp::Movz { rd, imm, shift, wide },
            3 => IrOp::Movk { rd, imm, shift, wide },
            _ => IrOp::Raw(word), // unallocated
        });
    }

    // ---- UMULH / SMULH and UMULL / SMULL ----------------------------------
    // The Ra=31 slot of the 0x1B MADD family holds three different products:
    // bit 22 selects the high half (UMULH/SMULH), bit 21 selects a widening
    // 32x32->64 product (UMULL/SMULL), and neither bit is the plain MUL low
    // product (MADD with Ra=XZR), which falls through to the MADD decoder.
    // Bit 23 is 1 for unsigned and 0 for signed. Confusing these made ld.so
    // compute wrong alloca sizes and alignment offsets, clobbering its frame
    // and later calling memset with a bogus destination.
    if (word & 0x1F00_0000) == 0x1B00_0000 && field(word, 10, 0x1F) == 31 {
        let rd = (word & 0x1F) as RegIndex;
        let rn = field(word, 5, 0x1F) as RegIndex;
        let rm = field(word, 16, 0x1F) as RegIndex;
        let signed = (word & 0x0080_0000) == 0;
        if (word & 0x0040_0000) != 0 {
            return Some(IrOp::MulHigh {
                rd, rn, rm, signed,
                wide: (word & 0x8000_0000) != 0,
            });
        }
        if (word & 0x0020_0000) != 0 {
            return Some(IrOp::MulWide { rd, rn, rm, signed });
        }
        // Plain MUL: handled by the MADD path below with Ra = XZR.
    }

    // ---- MADD / MSUB: rd = ra +/- rn * rm --------------------------------
    // sf op 0 11011 Rm Ra Rn Rd. MSUB is selected by bit 15, not bit 30:
    // `madd w0,w0,w3,w26` is 0x1b036800 and `msub` is 0x1b03e800. Reading
    // bit 30 made every MSUB behave as MADD, so GNU-hash bucket indexing in
    // ld.so produced a wild pointer instead of `h % nbuckets`.
    if (word & 0x1F00_0000) == 0x1B00_0000 {
        let sf = (word & 0x8000_0000) != 0;
        let sub = (word & 0x0000_8000) != 0;
        let rd = (word & 0x1F) as RegIndex;
        let rn = field(word, 5, 0x1F) as RegIndex;
        let ra = field(word, 10, 0x1F) as RegIndex;
        let rm = field(word, 16, 0x1F) as RegIndex;
        return Some(IrOp::Madd { rd, rn, rm, ra, sf, sub });
    }

    // ---- Data-processing (1 source): REV / CLZ -----------------------------
    if (word & 0x7FE0_0000) == 0x5AC0_0000 {
        let wide = (word & 0x8000_0000) != 0;
        let opcode = field(word, 10, 0x3F);
        let rd = (word & 0x1F) as RegIndex;
        let rn = field(word, 5, 0x1F) as RegIndex;
        return Some(match opcode {
            0 => IrOp::Rbit { rd, rn, wide },
            3 => IrOp::Rev { rd, rn, kind: 0, wide },
            1 => IrOp::Rev { rd, rn, kind: 1, wide },
            2 => IrOp::Rev { rd, rn, kind: 2, wide },
            4 => IrOp::Clz { rd, rn, wide },
            _ => IrOp::Raw(word),
        });
    }

    // ---- EXTR (and the ROR immediate alias) ------------------------------
    // sf 00100111 N 0 Rm imm6 Rn Rd. SBFM/UBFM use bits 28..23 = 100110;
    // EXTR sets bit 23, so the bitfield group below must not swallow it.
    if (word & 0x1F80_0000) == 0x1380_0000 {
        let sf = (word & 0x8000_0000) != 0;
        // N must mirror sf: N=1 for 64-bit, N=0 for 32-bit forms.
        if ((word & 0x0040_0000) != 0) != sf {
            return Some(IrOp::Raw(word));
        }
        let rd = (word & 0x1F) as RegIndex;
        let rn = field(word, 5, 0x1F) as RegIndex;
        let rm = field(word, 16, 0x1F) as RegIndex;
        let lsb = field(word, 10, 0x3F);
        if rn == rm {
            // ROR <Xd|Wd>, <Xn|Wn>, #imm
            return Some(IrOp::RorImm { rd, rn, amount: lsb, wide: sf });
        }
        return Some(IrOp::Extr { rd, rn, rm, lsb, wide: sf });
    }

    // ---- Bitfield: LSL/LSR/ASR (immediate), SXTB/SXTH/SXTW -----------------
    // sf opc 100110 N immr imms Rn Rd
    if (word & 0x1F80_0000) == 0x1300_0000 {
        let sf = (word & 0x8000_0000) != 0;
        let wide = sf;
        let opc = field(word, 29, 0x3);
        // bit 22 (N) must match sf: N=1 for 64-bit forms, N=0 for 32-bit.
        if ((word & 0x0040_0000) != 0) != sf {
            return Some(IrOp::Raw(word));
        }
        let bits = if sf { 6 } else { 5 };
        let immr = field(word, 16, (1 << bits) - 1);
        let imms = field(word, 10, (1 << bits) - 1);
        let width = if sf { 64 } else { 32 };
        let rd = (word & 0x1F) as RegIndex;
        let rn = field(word, 5, 0x1F) as RegIndex;
        match opc {
            0b10 => {
                // UBFM: LSL #0, LSL #s, LSR #s.
                if imms == width - 1 && immr == 0 {
                    return Some(IrOp::LslImm { rd, rn, amount: 0, wide });
                }
                if imms == width - 1 {
                    return Some(IrOp::LsrImm { rd, rn, amount: immr, wide });
                }
                if immr > 0 && imms == immr - 1 {
                    return Some(IrOp::LslImm { rd, rn, amount: width - immr, wide });
                }
                if immr == 0 && (imms == 7 || imms == 15 || (sf && imms == 31)) {
                    return Some(IrOp::Uxt { rd, rn, width: imms + 1 });
                }
                // General UBFM: UBFIZ (imms < immr) or UBFX (imms >= immr).
                return Some(IrOp::Ubfm { rd, rn, immr, imms, wide: sf });
            }
            0b00 => {
                // SBFM: ASR #s and SXTB/SXTH/SXTW. These aliases must be
                // recognised before ROR: SXTW is immr=0, imms=31, which also
                // looks like a rotate when Rn is X0.
                if imms == width - 1 {
                    return Some(IrOp::AsrImm { rd, rn, amount: immr, wide });
                }
                if immr == 0 && (imms == 7 || imms == 15 || (sf && imms == 31)) {
                    return Some(IrOp::Sext { rd, rn, width: imms + 1 });
                }
                // ROR (immediate) is encoded in the SBFM opcode space with the
                // immr field repeating Rn and imms holding the rotate amount.
                // glibc's setjmp/longjmp use it for pointer authentication;
                // treating it as SBFM corrupts the saved return address.
                if immr == rn as u32 && imms > 0 && (imms as u32) < width {
                    return Some(IrOp::RorImm { rd, rn, amount: imms as u32, wide: sf });
                }
                // General SBFM: SBFIZ (imms < immr) or SBFX (imms >= immr).
                return Some(IrOp::Sbfm { rd, rn, immr, imms, wide: sf });
            }
            0b01 => {
                // BFM rotates Rn right by immr and replaces the low imms+1
                // bits while preserving the rest of Rd. For the BFI alias the
                // destination lsb is `width - immr`, not `immr`:
                // `bfi w1, w0, #5, #1` encodes immr=27, imms=0.
                let bits = imms + 1;
                let dest_lsb = (width - immr % width) % width;
                // BFI has imms < immr (the source field wraps past the top
                // bit); BFXIL has imms >= immr.  Comparing `bits` with the
                // destination lsb misclassified `bfi x3, x26, #12, #52`
                // (immr=52, imms=51) as BFXIL and corrupted the pointer the
                // Prism/Pinecone launcher was building.
                if immr == 0 || (immr < width && imms < immr) {
                    return Some(IrOp::Bfi {
                        rd,
                        rn,
                        lsb: dest_lsb,
                        width: bits,
                        sf,
                    });
                }
                // BFXIL: insert `imms - immr + 1` bits from the source at
                // `lsb` into the LOW bits of Rd, preserving the rest of Rd.
                if immr <= imms {
                    return Some(IrOp::Bfxil {
                        rd,
                        rn,
                        lsb: immr as u32,
                        width: (imms - immr + 1) as u32,
                        wide: sf,
                    });
                }
            }
            _ => {}
        }
        return Some(IrOp::Raw(word));
    }

    // ---- Conditional select / add-with-carry -------------------------------
    // sf op 0 11010 opc Rm cond 0 op2 Rn Rd
    if (word & 0x1F00_0000) == 0x1A00_0000 {
        let subop = field(word, 21, 0x7); // bits 23..21
        let rd = (word & 0x1F) as RegIndex;
        let rn = field(word, 5, 0x1F) as RegIndex;
        let rm = field(word, 16, 0x1F) as RegIndex;
        let cond = Cond::from_bits(field(word, 12, 0xF));

        // Data-processing (2 source): UDIV/SDIV and register-controlled shifts.
        if (word & 0x7FE0_0000) == 0x1AC0_0000 {
            let wide = (word & 0x8000_0000) != 0;
            let opcode = field(word, 10, 0x3F);
            return Some(match opcode {
                0x02 => IrOp::DivReg { rd, rn, rm, signed: false, wide },
                0x1F => IrOp::MulHigh { rd, rn, rm, signed: false, wide },
                0x1D => IrOp::MulHigh { rd, rn, rm, signed: true, wide },
                0x03 => IrOp::DivReg { rd, rn, rm, signed: true, wide },
                0x08..=0x0B => IrOp::ShiftReg {
                    rd, rn, rm, kind: (opcode - 0x08) as u8, wide,
                },
                _ => IrOp::Raw(word),
            });
        }

        if subop == 0b000 && field(word, 10, 0x3F) == 0 {
            // ADC / SBC: rd = rn +/- rm +/- C.
            return Some(IrOp::AdcSbc {
                rd, rn, rm,
                sbc: (word & 0x4000_0000) != 0,
                wide: (word & 0x8000_0000) != 0,
            });
        }
        if subop == 0b100 && (word & 0x0800) == 0 {
            let op = (word & 0x4000_0000) != 0;
            let op2 = (word & 0x0400) != 0;
            if !op && !op2 {
                return Some(IrOp::Csel { rd, rn, rm, cond });
            }
            // CSINC, CSINV, CSNEG.  With Rn=Rm=31 all of them are CSET
            // (with the inverted condition); other forms select a modified
            // second operand.
            if rn == 31 && rm == 31 {
                if op && !op2 {
                    // CSINV Xd, XZR, XZR, !cond == CSETM Xd, cond.
                    return Some(IrOp::Csetm {
                        rd,
                        cond: invert_cond(cond),
                        wide: (word & 0x8000_0000) != 0,
                    });
                }
                return Some(IrOp::Cset { rd, cond: invert_cond(cond) });
            }
            let op = (word & 0x4000_0000) != 0; // bit 30
            let kind = match (op, op2) {
                (false, true) => 0, // CSINC: rm + 1
                (true, false) => 1, // CSINV: ~rm
                _ => 2,             // CSNEG: -rm
            };
            // `cneg Wd, Wm, cond` negates when *cond* is true (verified
            // against qemu).  The emitter already selects the transformed
            // operand when its IR condition is false, which matches the
            // encoded CSNEG condition directly; inverting here made
            // `cneg x0, x0, ne` negate on Z=1 instead of Z=0.
            return Some(IrOp::CsInc { rd, rn, rm, cond, kind });
        }
        return Some(IrOp::Raw(word));
    }
    None
}

fn decode_memory(word: u32, pc: u64) -> Option<IrOp> {
    // ---- ADR / ADRP ---------------------------------------------------------
    // ADR/ADRP: bits 30..29 are part of immlo, so bit 30 must not be tested.
    if (word & 0x1F00_0000) == 0x1000_0000 {
        let immlo = field(word, 29, 0x3) as u64;
        let immhi = field(word, 5, 0x7_FFFF) as u64;
        let imm = sx((immhi << 2) | immlo, 21) as u64;
        let rd = (word & 0x1F) as RegIndex;
        let target = if (word & 0x8000_0000) != 0 {
            (pc & !0xFFF).wrapping_add(imm << 12) // ADRP
        } else {
            pc.wrapping_add(imm) // ADR
        };
        return Some(IrOp::Adr { rd, target });
    }

    // ---- LDR (literal) ------------------------------------------------------
    // opc 011 V 00 imm19 Rt. C2 materializes float constants as
    // `ldr sN, [pc, #-…]`, and the HotSpot stubs use the GPR forms too.
    // The literal sits in the same executable mapping as the code, so the
    // emitter reads it from the translated address at run time.
    if (word & 0x3F00_0000) == 0x1800_0000 {
        let opc = field(word, 30, 0x3);
        let rt = (word & 0x1F) as RegIndex;
        let target = pc.wrapping_add((sx(field(word, 5, 0x7_FFFF) as u64, 19) * 4) as u64);
        return Some(match opc {
            0 => IrOp::LoadLiteral { rt, target, size: 4, signed: false },
            1 => IrOp::LoadLiteral { rt, target, size: 8, signed: false },
            2 => IrOp::LoadLiteral { rt, target, size: 4, signed: true },
            _ => IrOp::Nop, // PRFM (literal): a prefetch hint
        });
    }
    if (word & 0x3F00_0000) == 0x1C00_0000 {
        let opc = field(word, 30, 0x3);
        let vt = (word & 0x1F) as u8;
        let target = pc.wrapping_add((sx(field(word, 5, 0x7_FFFF) as u64, 19) * 4) as u64);
        let size = match opc {
            0 => 4u32,
            1 => 8,
            2 => 16,
            _ => return Some(IrOp::Raw(word)),
        };
        return Some(IrOp::NeonLoadLiteral { vt, target, size });
    }

    // ---- PRFM/PRFUM: prefetch hints, architecturally a no-op ---------------
    // Must be claimed before the generic load/store forms: size=11/opc=10
    // overlaps the register-offset LDUR window.
    {
        let key = word & 0xFFC0_0000;
        if key == 0xF880_0000 || key == 0xF8A0_0000 || key == 0xF980_0000 {
            return Some(IrOp::Nop);
        }
    }

    // ---- LDR / STR (unsigned scaled immediate) -----------------------------
    // size 111 001 opc imm12 Rn Rt, with V (bit 26) == 0.
    if (word & 0x3F00_0000) == 0x3900_0000 {
        let size_bits = field(word, 30, 0x3);
        let opc = field(word, 22, 0x3);
        let rt = (word & 0x1F) as RegIndex;
        let base = sp_operand(field(word, 5, 0x1F) as RegIndex);
        let disp = (field(word, 10, 0xFFF) << size_bits) as i64;
        let size = 1u32 << size_bits;
        return Some(match opc {
            0 => IrOp::Store { rt, base, disp, size },
            1 => IrOp::Load { rt, base, disp, size, signed: false },
            2 if size_bits < 3 => IrOp::Load { rt, base, disp, size, signed: true },
            // opc=3 is the signed Wt form: LDRSB/LDRSH Wt.
            3 if size_bits < 2 => IrOp::LoadS32 { rt, base, disp, size },
            _ => IrOp::Raw(word),
        });
    }

    // ---- LDUR / STUR (unscaled) and pre/post-indexed forms -----------------
    // size 111 000 opc imm9 Rn Rt; addressing mode in bits 11..10.
    if (word & 0x3F00_0000) == 0x3800_0000 {
        let mode = field(word, 10, 0x3);
        let size_bits = field(word, 30, 0x3);
        if mode == 2 {
            // Register offset: option/S encode LSL, UXTW, SXTW or SXTX plus
            // an optional shift by the access size.
            let option = field(word, 13, 0x7);
            let s = (word & 0x1000) != 0;
            let (extend, amount) = match option {
                3 => (0u8, if s { size_bits } else { 0 }),
                2 => (1, if s { size_bits } else { 0 }),
                6 => (2, if s { size_bits } else { 0 }),
                7 => (3, if s { size_bits } else { 0 }),
                _ => return Some(IrOp::Raw(word)),
            };
            let rt = (word & 0x1F) as RegIndex;
            let base = sp_operand(field(word, 5, 0x1F) as RegIndex);
            let index = field(word, 16, 0x1F) as RegIndex;
            let size = 1u32 << size_bits;
            let opc = field(word, 22, 0x3);
            return Some(match opc {
                0 => IrOp::StoreRegOff { rt, base, index, size, extend, amount },
                1 => IrOp::LoadRegOff { rt, base, index, size, signed: false, extend, amount },
                2 if size_bits < 3 => IrOp::LoadRegOff {
                    rt, base, index, size, signed: true, extend, amount,
                },
                3 if size_bits < 2 => IrOp::LoadS32RegOff {
                    rt, base, index, size, extend, amount,
                },
                _ => IrOp::Raw(word),
            });
        }
        let opc = field(word, 22, 0x3);
        let rt = (word & 0x1F) as RegIndex;
        let base = sp_operand(field(word, 5, 0x1F) as RegIndex);
        // The imm9 of a single-register post/pre-indexed access is already a
        // byte offset; only LDP/STP scale their imm7 by the register width.
        let disp = sx(field(word, 12, 0x1FF) as u64, 9);
        let size = 1u32 << size_bits;
        return Some(match (opc, mode) {
            (0, 0) => IrOp::Store { rt, base, disp, size },
            (0, 1) => IrOp::StorePost { rt, base, disp, size },
            (1, 0) => IrOp::Load { rt, base, disp, size, signed: false },
            (2, 0) if size_bits < 3 => IrOp::Load { rt, base, disp, size, signed: true },
            (3, 0) if size_bits < 2 => IrOp::LoadS32 { rt, base, disp, size },
            (1, 1) => IrOp::LoadPost { rt, base, disp, size, signed: false },
            (2, 1) if size_bits < 3 => IrOp::LoadPost { rt, base, disp, size, signed: true },
            (0, 3) => IrOp::StorePre { rt, base, disp, size },
            (1, 3) => IrOp::LoadPre { rt, base, disp, size, signed: false },
            (2, 3) if size_bits < 3 => IrOp::LoadPre { rt, base, disp, size, signed: true },
            _ => IrOp::Raw(word),
        });
    }

    // ---- LDPSW Rt,Rt2,[Rn,#imm] ---------------------------------------------
    if (word & 0x7FC0_0000) == 0x6940_0000 {
        let disp = (field(word, 15, 0x7F) as i64 * 4) as i64;
        return Some(IrOp::LoadPairSw {
            rt: (word & 0x1F) as RegIndex,
            rt2: field(word, 10, 0x1F) as RegIndex,
            base: sp_operand(field(word, 5, 0x1F) as RegIndex),
            disp,
        });
    }

    // ---- vector LDP / STP (128-bit pairs, with writeback) ------------------
    // Offset/pre-index live under 0x2D..., post-index under 0x2C... .
    let top = word & 0x3F00_0000;
    if top == 0x2D00_0000 || top == 0x2C00_0000 {
        let size = field(word, 30, 0x3);
        let mode = field(word, 23, 0x3);
        let elem_bytes = match size { 0 => 4u64, 1 => 8, 2 => 16, _ => 0 };
        if elem_bytes != 0 && (mode == 1 || mode == 2 || mode == 3) {
            let disp = sx(field(word, 15, 0x7F) as u64, 7) * elem_bytes as i64;
            let vt = (word & 0x1F) as u8;
            let vt2 = field(word, 10, 0x1F) as u8;
            let base = sp_operand(field(word, 5, 0x1F) as RegIndex);
            let load = (word & 0x0040_0000) != 0;
            let mode = match mode { 1 => 2, 3 => 1, _ => 0 }; // post=2, pre=1
            return Some(if load {
                IrOp::NeonLoadPair { vt, vt2, base, disp, mode, elem_bytes: elem_bytes as u32 }
            } else {
                IrOp::NeonStorePair { vt, vt2, base, disp, mode, elem_bytes: elem_bytes as u32 }
            });
        }
        return Some(IrOp::Raw(word));
    }

    // ---- vector LDR / STR (unsigned scaled immediate, V == 1) ---------------
    if (word & 0x3F00_0000) == 0x3D00_0000 {
        let size_bits = field(word, 30, 0x3);
        let opc = field(word, 22, 0x3);
        // Full AArch64 table for FP/SIMD LDR/STR unsigned scaled immediate.
        // (size, opc): 0/0-1 -> B, 0/2-3 -> Q, 1 -> H, 2 -> S, 3 -> D.
        let (bytes, load) = match (size_bits, opc) {
            (0, 0) => (1u32, false), (0, 1) => (1u32, true),
            (0, 2) => (16u32, false), (0, 3) => (16u32, true),
            (1, 0) => (2u32, false), (1, 1) => (2u32, true),
            (2, 0) => (4u32, false), (2, 1) => (4u32, true),
            (3, 0) => (8u32, false), (3, 1) => (8u32, true),
            _ => return Some(IrOp::Raw(word)),
        };
        let vt = (word & 0x1F) as u8;
        let base = sp_operand(field(word, 5, 0x1F) as RegIndex);
        let disp = (field(word, 10, 0xFFF) * bytes) as i64;
        return Some(if load {
            IrOp::NeonLoad { vt, base, disp, size: bytes, mode: 0 }
        } else {
            IrOp::NeonStore { vt, base, disp, size: bytes, mode: 0 }
        });
    }

    // ---- LDP / STP (signed offset, pre-index and post-index) ----------------
    // Addressing mode lives in bits 24..23: 01 post-index, 10 signed offset,
    // 11 pre-index. `stp x29,x30,[sp,#-48]!` / `ldp x29,x30,[sp],#48` are the
    // standard AArch64 prologue/epilogue and must write SP back.
    if (word & 0x3E00_0000) == 0x2800_0000 {
        let mode = field(word, 23, 0x3);
        if mode == 0 {
            return Some(IrOp::Raw(word)); // LDNP/STNP: no writeback semantics
        }
        let opc = field(word, 30, 0x3);
        // opc=0 -> 32-bit, opc=2 -> 64-bit, opc=1 -> LDPSW (no signed IR form).
        let scale: i64 = match opc {
            0 => 4,
            2 => 8,
            1 => return Some(IrOp::Raw(word)), // LDPSW needs sign extension
            _ => return Some(IrOp::Raw(word)),
        };
        let disp = sx(field(word, 15, 0x7F) as u64, 7) * scale;
        let rt = (word & 0x1F) as RegIndex;
        let rt2 = field(word, 10, 0x1F) as RegIndex;
        let base = sp_operand(field(word, 5, 0x1F) as RegIndex);
        let load = (word & 0x0040_0000) != 0;
        return Some(match (mode, load) {
            (0b01, false) => IrOp::StorePairPost { rt, rt2, base, disp, size: scale as u32 },
            (0b01, true) => IrOp::LoadPairPost { rt, rt2, base, disp, size: scale as u32 },
            (0b10, false) => IrOp::StorePair { rt, rt2, base, disp, size: scale as u32 },
            (0b10, true) => IrOp::LoadPair { rt, rt2, base, disp, size: scale as u32 },
            (0b11, false) => IrOp::StorePairPre { rt, rt2, base, disp, size: scale as u32 },
            (0b11, true) => IrOp::LoadPairPre { rt, rt2, base, disp, size: scale as u32 },
            _ => IrOp::Raw(word),
        });
    }
    None
}

fn decode_neon(word: u32) -> Option<IrOp> {
    // ---- SCVTF Vd.<T>, Vn.<T> (vector-register source) ---------------------
    if (word & 0xFFFF_FC00) == 0x5E61_D800 || (word & 0xFFFF_FC00) == 0x5E21_D800 {
        return Some(IrOp::FpScvtf {
            vd: (word & 0x1F) as u8,
            vn: field(word, 5, 0x1F) as u8,
            size: if (word & 0xFFFF_FC00) == 0x5E61_D800 { 8 } else { 4 },
        });
    }

    // ---- FMLA/FMLS by element (vector scalar) -----------------------------
    let fmla_elem = word & 0xFFE0_F400;
    if matches!(fmla_elem,
        0x0F80_1000 | 0x0FA0_1000 | 0x4F80_1000 | 0x4FA0_1000 | 0x4FC0_1000
        | 0x0F80_5000 | 0x0FA0_5000 | 0x4F80_5000 | 0x4FA0_5000 | 0x4FC0_5000)
    {
        let size = field(word, 22, 0x3);
        let elem_bytes = 1u8 << size;
        let h = (word >> 11) & 1;
        let l = (word >> 21) & 1;
        let m = (word >> 20) & 1;
        let lane = match size {
            3 => h,
            2 => (h << 1) | l,
            1 => (h << 2) | (l << 1) | m,
            _ => 0,
        } as u8;
        return Some(IrOp::NeonFmlaElem {
            vd: (word & 0x1F) as u8,
            vn: field(word, 5, 0x1F) as u8,
            vm: field(word, 16, 0xF) as u8,
            lane,
            elem_bytes,
            sub: word & 0x0000_4000 != 0,
        });
    }

    // ---- FMUL by element (vector scalar) ----------------------------------
    // The lane fields overlap the size field; match on the opcode bits only
    // and read size/lane from the word afterwards. Covers .2s/.4s and .2d,
    // plus the half-precision forms.
    {
        // Ignore Q, the lane bits (11,20,21) and 16..19 (Vm); keep the
        // element-size bits so H/S/D variants stay distinct.
        let base = word & 0xBFC0_F400;
        if matches!(base, 0x0F00_9000 | 0x0F80_9000 | 0x0FC0_9000) {
            let size = field(word, 22, 0x3);
            let elem_bytes = 1u8 << size;
            let h = (word >> 11) & 1;
            let l = (word >> 21) & 1;
            let m = (word >> 20) & 1;
            let lane = match size {
                3 => h,
                2 => (h << 1) | l,
                1 => (h << 2) | (l << 1) | m,
                _ => 0,
            } as u8;
            return Some(IrOp::NeonFmulElem {
                vd: (word & 0x1F) as u8,
                vn: field(word, 5, 0x1F) as u8,
                vm: field(word, 16, 0xF) as u8,
                lane,
                elem_bytes,
            });
        }
    }

    // ---- LD1R { Vt.<T> }, [Xn], #imm ---------------------------------------
    if (word & 0xFFDF_C000) == 0x4DDF_C000 || (word & 0xFFDF_C000) == 0x4D40_C000 {
        let elem_bytes = match field(word, 10, 0x7) {
            0 => 1, 1 => 2, 2 => 4, 3 => 8, _ => return None,
        };
        return Some(IrOp::NeonLd1R {
            vt: (word & 0x1F) as u8,
            base: sp_operand(field(word, 5, 0x1F) as RegIndex),
            disp: 0,
            elem_bytes,
            post: field(word, 16, 0x1F) == 31,
        });
    }

    // ---- LD1 { Vt.<T> }[index], [Xn] (single structure, one lane) ---------
    // 0 Q 0011010 L R 00000 opcode S size Rn Rt. The opcode selects the
    // element width (0=B, 2=H, 4=S or D via size) and the lane index is
    // assembled from Q, S and the size bits.
    if (word & 0xBF00_0000) == 0x0D00_0000
        && (field(word, 16, 0x1F) == 0 || field(word, 16, 0x1F) == 31)
    {
        let opcode = field(word, 13, 0x7);
        let size = field(word, 10, 0x3);
        let q = (word >> 30) & 1;
        let sbit = (word >> 12) & 1;
        let (elem_bytes, index) = match opcode {
            0 => (1u8, (q << 3) | (sbit << 2) | size),
            2 => (2u8, (q << 2) | (sbit << 1) | size),
            4 if size == 0 => (4u8, (q << 1) | sbit),
            4 if size == 1 => (8u8, q),
            _ => return None,
        };
        return Some(IrOp::NeonLd1Lane {
            vt: (word & 0x1F) as u8,
            base: sp_operand(field(word, 5, 0x1F) as RegIndex),
            index: index as u8,
            elem_bytes,
            post: field(word, 16, 0x1F) == 31,
        });
    }

    // ---- CMLT Vd.<T>, Vn.<T>, #0 ------------------------------------------
    if (word & 0xFFE0_FC00) == 0x0E20_A800 || (word & 0xFFE0_FC00) == 0x0E60_A800 || (word & 0xFFE0_FC00) == 0x0EA0_A800 || (word & 0xFFE0_FC00) == 0x4E20_A800 || (word & 0xFFE0_FC00) == 0x4E20_A800 || (word & 0xFFE0_FC00) == 0x4E60_A800 || (word & 0xFFE0_FC00) == 0x4EA0_A800 {
        let size_bits = field(word, 22, 0x3);
        return Some(IrOp::NeonCmltZero {
            vd: (word & 0x1F) as u8,
            vn: field(word, 5, 0x1F) as u8,
            elem_bytes: 1u32 << size_bits,
        });
    }

    // ---- CMGT/CMGE/CMLE/CMLT Dd, Dn, #0 (scalar compare with zero) -------
    // The scalar form only exists for 64-bit integer lanes (libgcc and
    // libcrypto emit `cmge d31, d31, #0`); bit 30 selects the opcode pair
    // and bit 12 selects the greater/less group.
    {
        let op = word & 0xFFE0_FC00;
        if op == 0x5EE0_8800 || op == 0x7EE0_8800 || op == 0x7EE0_9800 || op == 0x5EE0_A800 {
            let kind = match op {
                0x5EE0_8800 => 0,
                0x7EE0_8800 => 1,
                0x7EE0_9800 => 2,
                _ => 3,
            };
            return Some(IrOp::NeonCmpZeroScalar {
                vd: (word & 0x1F) as u8,
                vn: field(word, 5, 0x1F) as u8,
                kind,
            });
        }
    }

    // ---- MOVI Vd.<T>, #0 -------------------------------------------------
    // AArch64 ASIMD modified-immediate group:
    //   0 Q op 0 11111 00000 cmode 01 0 defgh Vd   (zero immediate)
    // Q and op only select the lane layout (8B/16B, 4H/8H, 2S/4S, 2D); for
    // an all-zero immediate every layout produces the same bit pattern.
    // The observed Bionic startup instruction is 0x6f00e400 (movi v0.2d, #0).
    if (word & 0x1F00_0000) == 0x0F00_0000
        && (word & 0x00F8_0000) == 0
        && (word & 0x0000_0400) == 0x0000_0400
        && (word & 0x0000_03E0) == 0
        && matches!((word >> 12) & 0xF, 0x0 | 0x8 | 0xE)
    {
        let cmode = (word >> 12) & 0xF;
        // Bit 29 is op, but only for cmode 0x0/0x8 does it select MVNI.
        // cmode 0xE is the 64-bit broadcast form (`movi d0/#0` or
        // `movi v0.2d, #imm8`), where op selects the scalar/vector alias and
        // an all-zero immediate is still zero. Labelling it MVNI turned
        // `movi v0.2d, #0` into all ones.
        if (word & 0x2000_0000) != 0 && cmode != 0xE {
            // MVNI's #0 immediate is all ones; treating it as MOVI zeroed
            // the hashmap IDX_NIL sentinel and made libsystemd abort in
            // hashmap_base_put_boldly.
            return Some(IrOp::NeonMvni {
                vd: (word & 0x1F) as u8,
                imm8: 0,
                elem_bytes: match cmode { 0x0 => 4, 0x8 => 2, _ => 1 },
                q: (word & 0x4000_0000) != 0,
            });
        }
        return Some(IrOp::NeonZero { vd: (word & 0x1F) as u8 });
    }

    // ---- CMEQ Vd.<T>, Vn.<T>, #0 (two-register misc) ------------------------
    if (word & 0xDF3F_FC00) == 0x4E20_9800 || (word & 0xDF3F_FC00) == 0x0E20_9800 {
        let q = (word & 0x4000_0000) != 0;
        let lanes = (if q { 16u8 } else { 8u8 }) >> field(word, 22, 0x3);
        return Some(IrOp::NeonCmeqZero {
            vd: (word & 0x1F) as u8,
            vn: field(word, 5, 0x1F) as u8,
            lanes,
        });
    }

    // MOVI Vd.2S/4S, #imm8, LSL #shift (cmode 0/2/4/6).
    if (word & 0xBF18_0000) == 0x0F00_0000 && (word & 0x6000_0000) != 0x6000_0000 {
        let cmode = field(word, 12, 0xF);
        if cmode == 2 || cmode == 4 || cmode == 6 {
            let imm8 = ((word >> 5) & 7) as u32;
            let imm32 = imm8 << ((cmode >> 1) * 8);
            return Some(IrOp::NeonMovImm32 { vd: (word & 0x1F) as u8, imm32, q: (word & 0x4000_0000) != 0 });
        }
    }

    // SXTL/SXTL2 must be recognised before MOVI: both share cmode 0xA, but
    // SXTL carries the source register in bits 21..19 instead of leaving them
    // zero. glibc's __poll uses `sxtl v31.2d, v31.2s` to build its timespec;
    // decoding it as MOVI made poll wait on a garbage timeout.
    if (word & 0x7F00_FC00) == 0x0F00_A400 || (word & 0x7F00_FC00) == 0x4F00_A400 {
        // An invalid elem_bytes means this is not SXTL but a MOVI immediate
        // that happens to share the masked bits (e.g. `movi v0.4h, #1, lsl
        // #8` = 0x0f00a420). Fall through instead of returning None so the
        // MOVI decoder below still sees it.
        let elem_bytes = match field(word, 19, 0x7) {
            1 => 1,
            2 => 2,
            4 => 4,
            _ => 0,
        };
        if elem_bytes != 0 {
            return Some(IrOp::NeonSxtl {
                vd: (word & 0x1F) as u8,
                vn: field(word, 5, 0x1F) as u8,
                elem_bytes,
                high: (word & 0x4000_0000) != 0,
            });
        }
    }

    // MOVI Vd.4H/8H, #imm8, LSL #8 (cmode 0xA/0xB).
    if (word & 0xBF18_0000) == 0x0F00_0000 && (word & 0x6000_0000) != 0x6000_0000
        && (word & 0x0038_0000) == 0
    {
        let cmode = field(word, 12, 0xF);
        if cmode == 0xA || cmode == 0xB {
            let imm8 = ((word >> 5) & 7) as u16;
            return Some(IrOp::NeonMovImm16 { vd: (word & 0x1F) as u8, imm16: imm8 << 8, q: (word & 0x4000_0000) != 0 });
        }
    }

    // ---- MOVI Vd.16B, #imm8 (8-bit replicated immediate) -------------------
    // MOVI/MVNI carry imm8 high bits in bits 18..16; bits 20..19 are zero.
    // SHRN uses bits 20..16 as a 5-bit Rn/Rm field, so this mask keeps the
    // two instruction classes apart (a bare cmode match is not enough).
    // Bit 28 separates MOVI/MVNI (0) from FMADD/FMSUB/FNMADD (1). The old
    // 0x2F18 mask ignored it and turned `fmadd d0,d31,d0,d0` in libm's pow
    // into `movi v0.2s,#31`, replacing the result with a denormal pattern.
    if (word & 0xBF18_0000) == 0x0F00_0000 && (word & 0x6000_0000) != 0x6000_0000
        && (word & 0x0038_0000) == 0
    {
        let cmode = field(word, 12, 0xF);
        let elem_bytes = match cmode { 0xE => 1, 0x8 => 2, 0x0 => 4, _ => 0 };
        if elem_bytes != 0 {
            let imm8 = (((word >> 16) & 7) as u8) << 5
                | (((word >> 8) & 3) as u8) << 3
                | ((word >> 5) & 7) as u8;
            return Some(IrOp::NeonMovImm {
                vd: (word & 0x1F) as u8,
                imm8,
                elem_bytes,
                q: (word & 0x4000_0000) != 0,
            });
        }
    }
    // MOVI Vd.2S/4S, #imm8, LSL/MSL shift (cmode 0x2/0x4/0x6/0xC/0xD).
    // These only exist for 32-bit lanes; the immediate is assembled from
    // imm8 and then shifted, with MSL variants filling the low bits with ones.
    if (word & 0xBF18_0000) == 0x0F00_0000 && (word & 0x0038_0000) == 0
        && (word & 0x2000_0000) == 0
    {
        let cmode = field(word, 12, 0xF);
        let shift = match cmode {
            0x2 => Some((8u32, false)),
            0x4 => Some((16, false)),
            0x6 => Some((24, false)),
            0xC => Some((8, true)),
            0xD => Some((16, true)),
            _ => None,
        };
        if let Some((sh, msl)) = shift {
            let imm8 = (((word >> 16) & 7) as u32) << 5
                | (((word >> 8) & 3) as u32) << 3
                | ((word >> 5) & 7) as u32;
            let mut value = imm8 << sh;
            if msl { value |= (1u32 << sh) - 1; }
            return Some(IrOp::NeonMovImmWord {
                vd: (word & 0x1F) as u8,
                value,
                q: (word & 0x4000_0000) != 0,
            });
        }
    }

    // ---- MVNI Vd.<T>, #imm8 (not-immediate group) ------------------------
    // The MOVI matchers above exclude bit 29, so MVNI needs its own arm.
    // Valid MVNI lane widths are 4S (cmode 0x0) and 8H (cmode 0x8); the Q bit
    // only selects the 64-bit or 128-bit register alias. cmode 0xE is the
    // 2D MOVI form and has no MVNI encoding (GAS rejects `mvni v0.2d`).
    // Only the unshifted forms are modelled here; the shifted 16/32-bit
    // forms fall through as unsupported rather than being silently misdecoded.
    if (word & 0xBF18_0000) == 0x2F00_0000 {
        let cmode = field(word, 12, 0xF);
        let elem_bytes = match cmode { 0x0 => 4, 0x8 => 2, _ => 0 };
        if elem_bytes != 0 {
            let imm8 = (((word >> 16) & 7) as u8) << 5
                | (((word >> 8) & 3) as u8) << 3
                | ((word >> 5) & 7) as u8;
            return Some(IrOp::NeonMvni {
                vd: (word & 0x1F) as u8,
                imm8,
                elem_bytes,
                q: (word & 0x4000_0000) != 0,
            });
        }
    }

    // MOVI Vd.2D, #imm8: each imm8 bit is replicated into a byte lane.
    if (word & 0xBF18_0000) == 0x2F00_0000 && field(word, 12, 0xF) == 0xE {
        let imm8 = (((word >> 16) & 7) as u8) << 5
            | (((word >> 8) & 3) as u8) << 3
            | ((word >> 5) & 7) as u8;
        return Some(IrOp::NeonMovImm {
            vd: (word & 0x1F) as u8,
            imm8,
            elem_bytes: 8,
            q: true,
        });
    }

    // ---- CMTST Vd,Vn,Vm.<T> ------------------------------------------------
    // Q is ignored so the mask must not include bit 30; the element size lives
    // in bits 22..23 and is read after the match.
    if (word & 0xBF00_FC00) == 0x0E00_8C00 {
        return Some(IrOp::NeonCmtst {
            vd: (word & 0x1F) as u8,
            vn: field(word, 5, 0x1F) as u8,
            vm: field(word, 16, 0x1F) as u8,
            elem_bytes: 1 << field(word, 22, 0x3),
        });
    }

    // ---- UMAXV Vd,Vn.<T> ---------------------------------------------------
    if (word & 0xFFFF_FC00) == 0x6E30_A800 {
        let elem_bytes = match field(word, 22, 0x3) {
            0 => 1,
            1 => 2,
            2 => 4,
            _ => return None,
        };
        return Some(IrOp::NeonUmaxv { vd: (word & 0x1F) as u8, vn: field(word, 5, 0x1F) as u8, elem_bytes });
    }

    // ---- FABD Vd,Vn,Vm -----------------------------------------------------
    if (word & 0xFFFF_FC00) == 0x7EE1_D400 || (word & 0xFFFF_FC00) == 0x7EA1_D400 {
        return Some(IrOp::Fabd {
            vd: (word & 0x1F) as u8,
            vn: field(word, 5, 0x1F) as u8,
            vm: field(word, 16, 0x1F) as u8,
            size: if (word & 0xFFFF_FC00) == 0x7EE1_D400 { 8 } else { 4 },
        });
    }

    // ---- FRINTZ Vd,Vn ------------------------------------------------------
    if (word & 0xFFFF_FC00) == 0x1E65_C000 || (word & 0xFFFF_FC00) == 0x1E25_C000 {
        return Some(IrOp::Frintz {
            vd: (word & 0x1F) as u8,
            vn: field(word, 5, 0x1F) as u8,
            size: if (word & 0xFFFF_FC00) == 0x1E65_C000 { 8 } else { 4 },
        });
    }

    // ---- FDIV Vd,Vn,Vm -----------------------------------------------------
    if (word & 0xFFE0_FC00) == 0x1E60_1800 || (word & 0xFFE0_FC00) == 0x1E20_1800 {
        return Some(IrOp::Fdiv {
            vd: (word & 0x1F) as u8,
            vn: field(word, 5, 0x1F) as u8,
            vm: field(word, 16, 0x1F) as u8,
            size: if (word & 0xFFE0_FC00) == 0x1E60_1800 { 8 } else { 4 },
        });
    }

    // ---- FCCMP Vn,Vm,#nzcv,cond -------------------------------------------
    // FCCMPE has bit 4 set; both only differ in whether a failed condition
    // raises an FP exception, which is never enabled in practice.
    let fccmp = word & 0xFFE0_0C00;
    if fccmp == 0x1E60_0400 || fccmp == 0x1E20_0400 {
        return Some(IrOp::Fccmp {
            vn: field(word, 5, 0x1F) as u8,
            vm: field(word, 16, 0x1F) as u8,
            cond: Cond::from_bits(field(word, 12, 0xF)),
            size: if fccmp == 0x1E60_0400 { 8 } else { 4 },
            nzcv: (word & 0xF) as u8,
        });
    }

    // ---- FCMP Vn,#0.0 -----------------------------------------------------
    // `fcmp d0,#0.0` is 0x1E602008; it must not be decoded as a register
    // compare against Vn=0, whose slot may hold an unrelated value.
    if (word & 0xFFE0_FC1F) == 0x1E60_2008 || (word & 0xFFE0_FC1F) == 0x1E20_2008 {
        return Some(IrOp::FcmpZero {
            vn: field(word, 5, 0x1F) as u8,
            size: if (word & 0xFFE0_FC1F) == 0x1E60_2008 { 8 } else { 4 },
        });
    }

    // ---- FCMP Vn,Vm --------------------------------------------------------
    if (word & 0xFFE0_FC00) == 0x1E60_2000 || (word & 0xFFE0_FC00) == 0x1E20_2000 {
        return Some(IrOp::Fcmp {
            vn: field(word, 5, 0x1F) as u8,
            vm: field(word, 16, 0x1F) as u8,
            size: if (word & 0xFFE0_FC00) == 0x1E60_2000 { 8 } else { 4 },
        });
    }

    // ---- FCSEL Vd,Vn,Vm,cond -----------------------------------------------
    if (word & 0xFFE0_0C00) == 0x1E60_0C00 || (word & 0xFFE0_0C00) == 0x1E20_0C00 {
        return Some(IrOp::Fcsel {
            vd: (word & 0x1F) as u8,
            vn: field(word, 5, 0x1F) as u8,
            vm: field(word, 16, 0x1F) as u8,
            cond: Cond::from_bits(field(word, 12, 0xF)),
            size: if (word & 0xFFE0_0C00) == 0x1E60_0C00 { 8 } else { 4 },
        });
    }

    // ---- FNEG Vd,Vn --------------------------------------------------------
    if (word & 0xFFFF_FC00) == 0x1E61_4000 || (word & 0xFFFF_FC00) == 0x1E21_4000 {
        return Some(IrOp::Fneg {
            vd: (word & 0x1F) as u8,
            vn: field(word, 5, 0x1F) as u8,
            size: if (word & 0xFFFF_FC00) == 0x1E61_4000 { 8 } else { 4 },
        });
    }

    // ---- FSUB Vd,Vn,Vm -----------------------------------------------------
    if (word & 0xFFE0_FC00) == 0x1E60_3800 || (word & 0xFFE0_FC00) == 0x1E20_3800 {
        return Some(IrOp::Fsub {
            vd: (word & 0x1F) as u8,
            vn: field(word, 5, 0x1F) as u8,
            vm: field(word, 16, 0x1F) as u8,
            size: if (word & 0xFFE0_FC00) == 0x1E60_3800 { 8 } else { 4 },
        });
    }

    // ---- FADD Vd,Vn,Vm -----------------------------------------------------
    if (word & 0xFFE0_FC00) == 0x1E60_2800 || (word & 0xFFE0_FC00) == 0x1E20_2800 {
        return Some(IrOp::Fadd {
            vd: (word & 0x1F) as u8,
            vn: field(word, 5, 0x1F) as u8,
            vm: field(word, 16, 0x1F) as u8,
            size: if (word & 0xFFE0_FC00) == 0x1E60_2800 { 8 } else { 4 },
        });
    }

    // ---- FNMUL Vd,Vn,Vm ----------------------------------------------------
    if (word & 0xFFE0_FC00) == 0x1E60_8800 || (word & 0xFFE0_FC00) == 0x1E20_8800 {
        return Some(IrOp::Fnmul {
            vd: (word & 0x1F) as u8,
            vn: field(word, 5, 0x1F) as u8,
            vm: field(word, 16, 0x1F) as u8,
            size: if (word & 0xFFE0_FC00) == 0x1E60_8800 { 8 } else { 4 },
        });
    }

    // ---- FMUL Vd,Vn,Vm -----------------------------------------------------
    if (word & 0xFFE0_FC00) == 0x1E60_0800 || (word & 0xFFE0_FC00) == 0x1E20_0800 {
        return Some(IrOp::Fmul {
            vd: (word & 0x1F) as u8,
            vn: field(word, 5, 0x1F) as u8,
            vm: field(word, 16, 0x1F) as u8,
            size: if (word & 0xFFE0_FC00) == 0x1E60_0800 { 8 } else { 4 },
        });
    }

    // ---- Scalar FMADD/FMSUB -----------------------------------------------
    {
        let bits = word & 0xFFE0_8000;
        let (size, sub, neg) = match bits {
            0x1F40_0000 => (8, false, false),
            0x1F40_8000 => (8, true, false),
            0x1F60_0000 => (8, false, true),
            0x1F60_8000 => (8, true, true),
            0x1F00_0000 => (4, false, false),
            0x1F00_8000 => (4, true, false),
            0x1F20_0000 => (4, false, true),
            0x1F20_8000 => (4, true, true),
            _ => (0, false, false),
        };
        if size != 0 {
            return Some(IrOp::Fmadd {
                vd: (word & 0x1F) as u8,
                vn: field(word, 5, 0x1F) as u8,
                vm: field(word, 16, 0x1F) as u8,
                va: field(word, 10, 0x1F) as u8,
                size,
                sub,
                neg,
            });
        }
    }

    // ---- SCVTF: signed GPR to scalar FP -----------------------------------
    {
        let bits = word & 0xFFE0_FC00;
        let dbl = match bits {
            0x9E60_0000 | 0x1E60_0000 => true,
            0x1E20_0000 | 0x9E20_0000 => false,
            _ => false,
        };
        if field(word, 16, 0x1F) == 2
            && (bits == 0x9E60_0000 || bits == 0x1E60_0000
                || bits == 0x1E20_0000 || bits == 0x9E20_0000)
        {
            return Some(IrOp::Scvtf {
                vd: (word & 0x1F) as u8,
                rn: field(word, 5, 0x1F) as RegIndex,
                wide: (word & 0x8000_0000) != 0,
                dbl,
            });
        }
    }

    // ---- FMOV Vd,Vn: scalar FP/vector register move ------------------------
    if (word & 0xFFFF_FC00) == 0x1E60_4000 || (word & 0xFFFF_FC00) == 0x1E20_4000 {
        return Some(IrOp::NeonMov {
            vd: (word & 0x1F) as u8,
            vn: field(word, 5, 0x1F) as u8,
            size: if (word & 0xFFFF_FC00) == 0x1E60_4000 { 8 } else { 4 },
        });
    }

    // ---- UCVTF Dd,Dn (vector-register source) -----------------------------
    if (word & 0xFFE0_FC00) == 0x7E60_D800 || (word & 0xFFE0_FC00) == 0x7E20_D800 {
        return Some(IrOp::FpUcvtf {
            vd: (word & 0x1F) as u8,
            vn: field(word, 5, 0x1F) as u8,
            size: if (word & 0xFFE0_FC00) == 0x7E60_D800 { 8 } else { 4 },
        });
    }

    // ---- ORR Vd,Vn,Vm (bitwise vector OR) ---------------------------------
    if (word & 0xFFE0_FC00) == 0x0EA0_1C00 || (word & 0xFFE0_FC00) == 0x4EA0_1C00 {
        return Some(IrOp::NeonOrr {
            vd: (word & 0x1F) as u8, vn: field(word, 5, 0x1F) as u8,
            vm: field(word, 16, 0x1F) as u8,
            elem_bytes: if (word & 0xFFE0_FC00) == 0x4EA0_1C00 { 16 } else { 8 },
        });
    }

    // ---- SSHL / USHL Vd,Vn,Vm (shift by signed register amount) -----------
    // Bit29 selects unsigned; negative amounts shift right (arithmetic for
    // SSHL, logical for USHL).
    let shl_by_reg = word & 0xFFE0_FC00;
    if matches!(shl_by_reg,
        0x0E20_4400 | 0x4E20_4400 | 0x0EA0_4400 | 0x4EA0_4400 | 0x4EE0_4400
        | 0x2E20_4400 | 0x6E20_4400 | 0x2EA0_4400 | 0x6EA0_4400 | 0x6EE0_4400)
    {
        return Some(IrOp::NeonUshl {
            vd: (word & 0x1F) as u8,
            vn: field(word, 5, 0x1F) as u8,
            vm: field(word, 16, 0x1F) as u8,
            elem_bytes: 1u8 << field(word, 22, 0x3),
            signed: word & 0x2000_0000 == 0,
        });
    }

    // ---- MVN Vd.16B,Vn.16B -------------------------------------------------
    if (word & 0xFFE0_FC00) == 0x6E20_5800 {
        return Some(IrOp::NeonMvn16 { vd: (word & 0x1F) as u8, vn: field(word, 5, 0x1F) as u8 });
    }

    // ---- MVN Vd.8B,Vn.8B ---------------------------------------------------
    if (word & 0xFFE0_FC00) == 0x2E20_5800 {
        return Some(IrOp::NeonMvn8 { vd: (word & 0x1F) as u8, vn: field(word, 5, 0x1F) as u8 });
    }

    // ---- FMOV Dd,#imm (modified FP immediate) ------------------------------
    if (word & 0xFFE0_1FE0) == 0x1E60_1000 {
        let imm8 = field(word, 13, 0xFF);
        let a=(imm8>>7)&1; let b=(imm8>>6)&1; let c=(imm8>>5)&1; let d=(imm8>>4)&1;
        let frac=imm8&0xF;
        let exp=(((1-b)<<2)|(c<<1)|d) as i32 - 3;
        let mut val=2f64.powi(exp)*(1.0+frac as f64/16.0);
        if a!=0 { val=-val; }
        return Some(IrOp::FmovScalarImm { vd:(word&0x1F) as u8, bits:val.to_bits() });
    }

    // ---- UCVTF: unsigned GPR to scalar FP ---------------------------------
    {
        let bits = word & 0xFFE0_FC00;
        let dbl = match bits {
            0x9E60_0000 | 0x1E60_0000 => true,
            0x1E20_0000 | 0x9E20_0000 => false,
            _ => false,
        };
        if field(word, 16, 0x1F) == 3
            && (bits == 0x9E60_0000 || bits == 0x1E60_0000
                || bits == 0x1E20_0000 || bits == 0x9E20_0000)
        {
            return Some(IrOp::Ucvtf {
                vd: (word & 0x1F) as u8,
                rn: field(word, 5, 0x1F) as RegIndex,
                wide: (word & 0x8000_0000) != 0,
                dbl,
            });
        }
    }

    // ---- UXTL / UXTL2: zero-extend vector lanes to double width -----------
    if (word & 0x7F00_FC00) == 0x2F00_A400 || (word & 0x7F00_FC00) == 0x6F00_A400 {
        let elem_bytes = match field(word, 19, 0x7) {
            1 => 1,
            2 => 2,
            4 => 4,
            _ => return None,
        };
        return Some(IrOp::NeonUxtl {
            vd: (word & 0x1F) as u8,
            vn: field(word, 5, 0x1F) as u8,
            elem_bytes,
            high: (word & 0x4000_0000) != 0,
        });
    }

    // ---- CNTB Xd: vector byte count ---------------------------------------
    if (word & 0xFFFF_FC00) == 0x0420_E000 {
        return Some(IrOp::CntB { rd: (word & 0x1F) as RegIndex });
    }

    // ---- UMLAL / UMLAL2 / UMLSL / UMLSL2 -----------------------------------
    if (word & 0xFFE0_FC00) == 0x2E60_8000 || (word & 0xFFE0_FC00) == 0x6E60_8000 {
        let elem_bytes = 1u8 << field(word, 22, 0x3);
        return Some(IrOp::NeonUmlal {
            vd: (word & 0x1F) as u8,
            vn: field(word, 5, 0x1F) as u8,
            vm: field(word, 16, 0x1F) as u8,
            elem_bytes,
            high: (word & 0x4000_0000) != 0,
            sub: field(word, 12, 0xF) == 0x2,
            acc: true,
        });
    }
    // UMULL / UMULL2: widening multiply without accumulate.
    if (word & 0xFFE0_FC00) == 0x2EA0_C000 || (word & 0xFFE0_FC00) == 0x6EA0_C000 {
        return Some(IrOp::NeonUmlal {
            vd: (word & 0x1F) as u8,
            vn: field(word, 5, 0x1F) as u8,
            vm: field(word, 16, 0x1F) as u8,
            elem_bytes: 1u8 << field(word, 22, 0x3),
            high: (word & 0x4000_0000) != 0,
            sub: false,
            acc: false,
        });
    }

    // ---- SHL Vd.<T>, Vn.<T>, #imm -----------------------------------------
    if (word & 0xFFE0_FC00) == 0x0F00_5400 || (word & 0xFFE0_FC00) == 0x0F20_5400
        || (word & 0xFFE0_FC00) == 0x4F00_5400 || (word & 0xFFE0_FC00) == 0x4F20_5400
        || (word & 0xFFE0_FC00) == 0x6F00_5400 || (word & 0xFFE0_FC00) == 0x6F20_5400 {
        let immh = field(word, 19, 0xF);
        let elem_bytes = if immh & 8 != 0 { 8 } else if immh & 4 != 0 { 4 } else if immh & 2 != 0 { 2 } else { 1 };
        let immb = field(word, 16, 0x7);
        let amount = ((immh << 3) | immb) - (elem_bytes as u32 * 8);
        return Some(IrOp::NeonShlImm { vd: (word & 0x1F) as u8, vn: field(word, 5, 0x1F) as u8, elem_bytes, amount });
    }

    // ---- USHR Vd.<T>, Vn.<T>, #imm -----------------------------------------
    if (word & 0xFFE0_FC00) == 0x6F00_0400 || (word & 0xFFE0_FC00) == 0x6F20_0400
        || (word & 0xFFE0_FC00) == 0x6F40_0400 || (word & 0xFFE0_FC00) == 0x6F60_0400 {
        let immh = field(word, 19, 0xF);
        let elem_bytes = if immh & 8 != 0 { 8 } else if immh & 4 != 0 { 4 } else if immh & 2 != 0 { 2 } else { 1 };
        let immb = field(word, 16, 0x7);
        let amount = (16 * elem_bytes) as u32 - ((immh << 3) | immb);
        return Some(IrOp::NeonVshrImm {
            vd: (word & 0x1F) as u8,
            vn: field(word, 5, 0x1F) as u8,
            elem_bytes,
            amount,
        });
    }

    // ADDP with Q=0 operates on the low half of the vectors.
    if (word & 0xFFE0_FC00) == 0x0E20_BC00 || (word & 0xFFE0_FC00) == 0x0E60_BC00
        || (word & 0xFFE0_FC00) == 0x0EA0_BC00 || (word & 0xFFE0_FC00) == 0x0EE0_BC00
    {
        return Some(IrOp::NeonAddpB {
            vd: (word & 0x1F) as u8,
            vn: field(word, 5, 0x1F) as u8,
            vm: field(word, 16, 0x1F) as u8,
            lanes: 8u8 >> field(word, 22, 0x3),
        });
    }

    // ---- UMOV: general-purpose register from a vector lane -----------------
    // 0 Q 0 01110 0 0000 imm5 0 0111 1 Rn Rd. `mov x21, v0.d[1]` is the
    // common alias and was previously swallowed by the loose UZP matcher.
    if (word & 0xFFE0_FC00) == 0x4E00_3C00 || (word & 0xFFE0_FC00) == 0x0E00_3C00 {
        let imm5 = field(word, 16, 0x1F);
        let (size, lane) = if imm5 & 1 != 0 {
            (1u32, (imm5 >> 1) as u8)
        } else if imm5 & 2 != 0 {
            (2u32, (imm5 >> 2) as u8)
        } else if imm5 & 4 != 0 {
            (4u32, (imm5 >> 3) as u8)
        } else if imm5 & 8 != 0 {
            (8u32, (imm5 >> 4) as u8)
        } else {
            return Some(IrOp::Raw(word));
        };
        return Some(IrOp::Umov {
            rd: (word & 0x1F) as RegIndex,
            vn: field(word, 5, 0x1F) as u8,
            lane,
            size,
        });
    }

    // ---- FMOV Vd.<T>, #fp_imm (replicated FP immediate) --------------------
    if (word & 0xFFE0_FC00) == 0x0F00_F400 || (word & 0xFFE0_FC00) == 0x4F00_F400
        || (word & 0xFFE0_FC00) == 0x6F00_F400
    {
        let a = (word >> 18) & 1;
        let b = (word >> 17) & 1;
        let c = (word >> 16) & 1;
        let d = (word >> 9) & 1;
        let frac = (word >> 5) & 0xF;
        let exp = (((1 - b) << 2) | (c << 1) | d) as i32 - 3;
        let mut val = 2f64.powi(exp) * (1.0 + frac as f64 / 16.0);
        if a != 0 { val = -val; }
        let size = if (word & 0xFFE0_FC00) == 0x6F00_F400 { 8 } else { 4 };
        let bits = if size == 8 { val.to_bits() } else { (val as f32).to_bits() as u64 };
        return Some(IrOp::NeonFmovFpImm { vd: (word & 0x1F) as u8, bits, size });
    }

    // ---- MOV Dd,Vn.d[lane] -------------------------------------------------
    if (word & 0xFFFF_FC00) == 0x5E18_0400 || (word & 0xFFFF_FC00) == 0x5E08_0400 {
        let imm = field(word, 16, 0x1F);
        let size = if (word & 0xFFFF_FC00) == 0x5E18_0400 { 8 } else { 4 };
        let lane = if size == 8 { ((imm >> 4) & 1) as u8 } else { (imm & 0x3) as u8 };
        return Some(IrOp::FmovFromLane { vd: (word & 0x1F) as u8, vn: field(word, 5, 0x1F) as u8, lane, size });
    }

    // ---- Vector FRINTM -----------------------------------------------------
    if (word & 0xFFFF_FC00) == 0x4E61_9800 || (word & 0xFFFF_FC00) == 0x4E21_9800 {
        return Some(IrOp::NeonFrint {
            vd: (word & 0x1F) as u8,
            vn: field(word, 5, 0x1F) as u8,
            size: if (word & 0xFFFF_FC00) == 0x4E61_9800 { 8 } else { 4 },
        });
    }

    // ---- FCVTZU: FP scalar (source S or D) to unsigned GPR ----------------
    if let 0x1E39_0000 | 0x9E39_0000 | 0x1E79_0000 | 0x9E79_0000 = word & 0xFFFF_FC00 {
        return Some(IrOp::Fcvtzu {
            rd: (word & 0x1F) as RegIndex,
            vn: field(word, 5, 0x1F) as u8,
            size: if word & 0x0040_0000 != 0 { 8 } else { 4 },
            wide: (word & 0x8000_0000) != 0,
        });
    }

    // ---- Vector FDIV -------------------------------------------------------
    // Bit 30 is Q, bit 22 picks D/S: 4S/2D when Q=1, 2S/1D when Q=0.
    if matches!(word & 0xFFE0_FC00, 0x6E20_FC00 | 0x6E60_FC00 | 0x2E20_FC00 | 0x2E60_FC00) {
        return Some(IrOp::NeonFdiv {
            vd: (word & 0x1F) as u8,
            vn: field(word, 5, 0x1F) as u8,
            vm: field(word, 16, 0x1F) as u8,
            size: if (word & 0x0040_0000) != 0 { 8 } else { 4 },
            q: (word & 0x4000_0000) != 0,
        });
    }

    // ---- FSQRT: scalar FP square root -------------------------------------
    if (word & 0xFFFF_FC00) == 0x1E61_C000 || (word & 0xFFFF_FC00) == 0x1E21_C000 {
        return Some(IrOp::Fsqrt {
            vd: (word & 0x1F) as u8,
            vn: field(word, 5, 0x1F) as u8,
            size: if (word & 0xFFFF_FC00) == 0x1E61_C000 { 8 } else { 4 },
        });
    }

    // ---- FABS: scalar FP absolute value -----------------------------------
    if (word & 0xFFFF_FC00) == 0x1E60_C000 || (word & 0xFFFF_FC00) == 0x1E20_C000 {
        return Some(IrOp::Fabs {
            vd: (word & 0x1F) as u8,
            vn: field(word, 5, 0x1F) as u8,
            size: if (word & 0xFFFF_FC00) == 0x1E60_C000 { 8 } else { 4 },
        });
    }

    // ---- FCVT*U: FP scalar to unsigned GPR --------------------------------
    // Same layout as the signed forms with U (bit 16) set.
    if let Some(mode) = match word & 0xFFFF_FC00 {
        0x1E21_0000 | 0x9E21_0000 | 0x1E61_0000 | 0x9E61_0000 => Some(1u8), // FCVTNU
        0x1E25_0000 | 0x9E25_0000 | 0x1E65_0000 | 0x9E65_0000 => Some(4),   // FCVTAU
        0x1E29_0000 | 0x9E29_0000 | 0x1E69_0000 | 0x9E69_0000 => Some(2),   // FCVTPU
        0x1E31_0000 | 0x9E31_0000 | 0x1E71_0000 | 0x9E71_0000 => Some(3),   // FCVTMU
        0x1E39_0000 | 0x9E39_0000 | 0x1E79_0000 | 0x9E79_0000 => Some(0),   // FCVTZU
        _ => None,
    } {
        return Some(IrOp::Fcvtus {
            rd: (word & 0x1F) as RegIndex,
            vn: field(word, 5, 0x1F) as u8,
            size: if (word >> 22) & 1 != 0 { 8 } else { 4 },
            wide: (word & 0x8000_0000) != 0,
            mode,
        });
    }

    // ---- FCVT*S: FP scalar to signed GPR ----------------------------------
    // 9E6x/9E7x (x dest) and 1E2x/1E3x (w dest) cover all rounding modes.
    if let Some(mode) = match word & 0xFFFF_FC00 {
        0x1E20_0000 | 0x9E20_0000 | 0x1E60_0000 | 0x9E60_0000 => Some(1u8), // FCVTNS
        0x1E24_0000 | 0x9E24_0000 | 0x1E64_0000 | 0x9E64_0000 => Some(4),   // FCVTAS
        0x1E28_0000 | 0x9E28_0000 | 0x1E68_0000 | 0x9E68_0000 => Some(2),   // FCVTPS
        0x1E30_0000 | 0x9E30_0000 | 0x1E70_0000 | 0x9E70_0000 => Some(3),   // FCVTMS
        0x1E38_0000 | 0x9E38_0000 | 0x1E78_0000 | 0x9E78_0000 => Some(0),   // FCVTZS
        _ => None,
    } {
        return Some(IrOp::Fcvtzs {
            rd: (word & 0x1F) as RegIndex,
            vn: field(word, 5, 0x1F) as u8,
            size: if (word >> 22) & 1 != 0 { 8 } else { 4 },
            wide: (word & 0x8000_0000) != 0,
            mode,
        });
    }

    // ---- FRINT* (scalar) ---------------------------------------------------
    // Each rounding mode has its own fixed 0xFFFFFC00 base; the low Rd/Rn
    // bits are the only variable part. FRINTN is ties-to-even, FRINTA is
    // ties-away; the helper maps the mode numbers used below.
    if let Some(mode) = match word & 0xFFFF_FC00 {
        0x1E64_4000 | 0x1E24_4000 => Some(4u8), // FRINTN
        0x1E64_C000 | 0x1E24_C000 => Some(1),   // FRINTP
        0x1E65_4000 | 0x1E25_4000 => Some(0),   // FRINTM
        0x1E65_C000 | 0x1E25_C000 => Some(2),   // FRINTZ
        0x1E66_4000 | 0x1E26_4000 => Some(3),   // FRINTA
        0x1E67_4000 | 0x1E27_4000 => Some(5),   // FRINTX
        0x1E67_C000 | 0x1E27_C000 => Some(4),   // FRINTI
        _ => None,
    } {
        return Some(IrOp::Frint {
            vd: (word & 0x1F) as u8,
            vn: field(word, 5, 0x1F) as u8,
            size: if (word >> 22) & 1 != 0 { 8 } else { 4 },
            mode,
        });
    }

    // ---- FMIN/FMAX (including the NM variants) ----------------------------
    {
        let key = word & 0xFFE0_F000;
        let minmax = match key {
            0x1E60_5000 => Some((8u8, true, false)),
            0x1E60_4000 => Some((8, false, false)),
            0x1E60_7000 => Some((8, true, true)),
            0x1E60_6000 => Some((8, false, true)),
            0x1E20_5000 => Some((4, true, false)),
            0x1E20_4000 => Some((4, false, false)),
            0x1E20_7000 => Some((4, true, true)),
            0x1E20_6000 => Some((4, false, true)),
            _ => None,
        };
        if let Some((size, min, propagate_nan)) = minmax {
            return Some(IrOp::FminMax {
                vd: (word & 0x1F) as u8,
                vn: field(word, 5, 0x1F) as u8,
                vm: field(word, 16, 0x1F) as u8,
                size,
                min,
                propagate_nan,
            });
        }
    }

    // ---- XTN / XTN2 --------------------------------------------------------
    if (word & 0xFF9F_FC00) == 0x0E81_2800 || (word & 0xFF9F_FC00) == 0x4E81_2800 {
        return Some(IrOp::NeonXtn {
            vd: (word & 0x1F) as u8,
            vn: field(word, 5, 0x1F) as u8,
            elem_bytes: 1u8 << field(word, 22, 0x3),
            high: (word & 0x4000_0000) != 0,
        });
    }

    // ---- MVN (vector bitwise NOT) -----------------------------------------
    // ---- FNEG (vector float negate) ----------------------------------------
    if (word & 0xFFE0_FC00) == 0x6EE0_F800 || (word & 0xFFE0_FC00) == 0x2EE0_F800 {
        return Some(IrOp::NeonFneg {
            vd: (word & 0x1F) as u8,
            vn: field(word, 5, 0x1F) as u8,
            elem_bytes: if field(word, 22, 0x3) == 3 { 8 } else { 4 },
        });
    }
    if (word & 0xFFE0_FC00) == 0x4EE0_B800 || (word & 0xFFE0_FC00) == 0x0EE0_B800 {
        return Some(IrOp::NeonFcvtzs {
            vd: (word & 0x1F) as u8,
            vn: field(word, 5, 0x1F) as u8,
            elem_bytes: if field(word, 22, 0x3) == 3 { 8 } else { 4 },
        });
    }
    // ---- UZP1 / UZP2 (deinterleave even/odd lanes) -------------------------
    // Q, U and the element size are all read after the opcode match.
    {
        let key = word & 0xBF20_FC00;
        if key == 0x0E00_1800 || key == 0x0E00_5800 {
            let size = field(word, 22, 0x3);
            return Some(IrOp::NeonUzp {
                vd: (word & 0x1F) as u8,
                vn: field(word, 5, 0x1F) as u8,
                vm: field(word, 16, 0x1F) as u8,
                elem_bytes: 1u8 << size,
                q: (word & 0x4000_0000) != 0,
                part: if key == 0x0E00_5800 { 2 } else { 1 },
            });
        }
    }
    // ---- ZIP1 / ZIP2 (interleave lower/upper halves) ----------------------
    {
        let key = word & 0xBF20_FC00;
        if key == 0x0E00_3800 || key == 0x0E00_7800 {
            let size = field(word, 22, 0x3);
            return Some(IrOp::NeonZip {
                vd: (word & 0x1F) as u8,
                vn: field(word, 5, 0x1F) as u8,
                vm: field(word, 16, 0x1F) as u8,
                elem_bytes: 1u8 << size,
                q: (word & 0x4000_0000) != 0,
                part: if key == 0x0E00_7800 { 2 } else { 1 },
            });
        }
    }
    // ---- REV64/REV32/REV16 Vd.<T>, Vn.<T> --------------------------------
    if (word & 0x9F20_FC00) == 0x0E20_0800 {
        let kind = if (word & 0x2000_0000) != 0 { 1 } else { 0 };
        return Some(IrOp::NeonRev {
            vd: (word & 0x1F) as u8,
            vn: field(word, 5, 0x1F) as u8,
            kind,
            size: ((word >> 22) & 0x3) as u8,
            q: (word & 0x4000_0000) != 0,
        });
    }
    if (word & 0x9F20_FC00) == 0x0E20_1800 {
        return Some(IrOp::NeonRev {
            vd: (word & 0x1F) as u8,
            vn: field(word, 5, 0x1F) as u8,
            kind: 2,
            size: 0,
            q: (word & 0x4000_0000) != 0,
        });
    }

    // ---- SMAX (signed lane-wise maximum) ----------------------------------
    if (word & 0xFFE0_FC00) == 0x4EA0_6400 || (word & 0xFFE0_FC00) == 0x0EA0_6400 {
        let size = field(word, 22, 0x3);
        return Some(IrOp::NeonSmax {
            vd: (word & 0x1F) as u8,
            vn: field(word, 5, 0x1F) as u8,
            vm: field(word, 16, 0x1F) as u8,
            elem_bytes: 1u8 << size,
        });
    }

    // ---- UMAX/UMIN/SMIN (unsigned/signed lane-wise min/max) ----------------
    {
        let base = word & 0xFFE0_FC00;
        let kind = match base {
            0x0EA0_6400 | 0x4EA0_6400 => 0,
            0x2EA0_6400 | 0x6EA0_6400 => 1,
            0x2EA0_6C00 | 0x6EA0_6C00 => 2,
            0x0EA0_6C00 | 0x4EA0_6C00 => 3,
            _ => 4,
        };
        if kind != 4 {
            let size = field(word, 22, 0x3);
            let op = IrOp::NeonUmax {
                vd: (word & 0x1F) as u8,
                vn: field(word, 5, 0x1F) as u8,
                vm: field(word, 16, 0x1F) as u8,
                elem_bytes: 1u8 << size,
            };
            return Some(match kind {
                1 => match op {
                    IrOp::NeonUmax { vd, vn, vm, elem_bytes } =>
                        IrOp::NeonUmax { vd, vn, vm, elem_bytes },
                    o => o,
                },
                2 => match op {
                    IrOp::NeonUmax { vd, vn, vm, elem_bytes } =>
                        IrOp::NeonUmin { vd, vn, vm, elem_bytes },
                    o => o,
                },
                0 => match op {
                    IrOp::NeonUmax { vd, vn, vm, elem_bytes } =>
                        IrOp::NeonSmax { vd, vn, vm, elem_bytes },
                    o => o,
                },
                _ => match op {
                    IrOp::NeonUmax { vd, vn, vm, elem_bytes } =>
                        IrOp::NeonSmin { vd, vn, vm, elem_bytes },
                    o => o,
                },
            });
        }
    }

    // ---- Scalar three-same: ADD/SUB Dd, Dn, Dm -----------------------------
    // 0 1 U 1 1110 size 1 Rm 1 opcode Rn Rd.  libcrypto/libc execute the
    // 64-bit scalar ADD; feeding it to the vector emitter truncated the carry
    // to 32-bit lanes and the vendored translator refused the opcode.
    if (word & 0xDF20_0000) == 0x5E20_0000 && field(word, 10, 0x3F) == 0x21 {
        return Some(IrOp::NeonAddScalar64 {
            vd: (word & 0x1F) as u8,
            vn: field(word, 5, 0x1F) as u8,
            vm: field(word, 16, 0x1F) as u8,
            sub: (word & 0x2000_0000) != 0,
        });
    }

    // Two-source AND/ORR/EOR/BIC on 64-bit vectors (Q=0). Without this,
    // `and v0.8b, v0.8b, v9.8b` fell through to Raw and the PineconeMC
    // launcher's SIMD string scan looped forever.
    if (word & 0xDF20_0000) == 0x0E20_0000
        && (word & 0x5F20_FC00) == 0x0E20_1C00
    {
        let u = (word & 0x2000_0000) != 0;
        let size = field(word, 22, 0x3);
        let op = match (u, size) {
            (false, 0) => 0, // AND
            (false, 1) => 1, // ORR
            (true, 0) => 2,  // EOR
            (true, 1) => 6,  // BIC
            (false, 2) => 1, // ORR
            (true, 2) => 2,  // EOR
            _ => 0,
        };
        return Some(IrOp::NeonBitwise {
            vd: (word & 0x1F) as u8,
            vn: field(word, 5, 0x1F) as u8,
            vm: field(word, 16, 0x1F) as u8,
            op,
        });
    }
    // ---- CNT Vd.8B / Vd.16B, Vn (population count per byte) ---------------
    // Must precede the broad three-source matcher: CNT shares 0x0E20_xxxx
    // and would otherwise be swallowed as an unknown opcode.
    if (word & 0xBF20_FC00) == 0x0E20_5800 {
        return Some(IrOp::NeonCnt {
            vd: (word & 0x1F) as u8,
            vn: field(word, 5, 0x1F) as u8,
            elem_bytes: if (word & 0x4000_0000) != 0 { 16 } else { 8 },
        });
    }

    // ---- ADDV Bd, Vn.8B / Vn.16B (horizontal byte sum) -------------------
    if (word & 0xBF20_FC00) == 0x0E20_B800 {
        return Some(IrOp::NeonAddvB {
            vd: (word & 0x1F) as u8,
            vn: field(word, 5, 0x1F) as u8,
            elem_bytes: if (word & 0x4000_0000) != 0 { 16 } else { 8 },
        });
    }

    // ---- FCVTZS/FCVTZU (vector, integer) ---------------------------------
    // 0 Q U 01110 0 sz 10000 110000 Rn Rd, with bit 28 marking the scalar
    // Dd/Sd form. Used by HotSpot for float-to-integer conversions.
    if (word & 0x8F20_FC00) == 0x0E20_B800 {
        return Some(IrOp::NeonFcvtzInt {
            vd: (word & 0x1F) as u8,
            vn: field(word, 5, 0x1F) as u8,
            elem_bytes: if word & 0x0040_0000 != 0 { 8 } else { 4 },
            q: word & 0x4000_0000 != 0,
            scalar: word & 0x1000_0000 != 0,
            unsigned: word & 0x2000_0000 != 0,
        });
    }

    // ---- Vector fixed-point conversions ----------------------------------
    // FCVTZS/FCVTZU and SCVTF/UCVTF with #fbits. The 7-bit immediate is
    // immh:immb; the scale base is 64 for .s lanes and 128 for .d lanes.
    {
        let key = word & 0xBFE0_FC00;
        let to_int = matches!(key,
            0x0F20_FC00 | 0x2F20_FC00 | 0x0F60_FC00 | 0x2F60_FC00);
        let to_fp = matches!(key,
            0x0F20_E400 | 0x2F20_E400 | 0x0F60_E400 | 0x2F60_E400);
        if to_int || to_fp {
            let elem_bytes = if (word & 0x0040_0000) != 0 { 8 } else { 4 };
            let combined = ((word >> 16) & 0x7F) as u8;
            let base = if elem_bytes == 8 { 128 } else { 64 };
            let fbits = base - combined;
            let q = (word & 0x4000_0000) != 0;
            let unsigned = (word & 0x2000_0000) != 0;
            let vd = (word & 0x1F) as u8;
            let vn = field(word, 5, 0x1F) as u8;
            return Some(if to_int {
                IrOp::NeonFcvtzFixed { vd, vn, elem_bytes, q, unsigned, fbits }
            } else {
                IrOp::NeonScvtfFixed { vd, vn, elem_bytes, q, unsigned, fbits }
            });
        }
    }

    // ---- SCVTF / UCVTF (vector integer lanes -> FP lanes) -----------------
    // 0 Q U 01110 sz 1 0000 1 110 0 1 Rn Rd; sz=0 converts 32-bit lanes,
    // sz=1 converts 64-bit lanes. Half-precision forms are not supported.
    let int_to_fp = word & 0xFFE0_FC00;
    if matches!(int_to_fp,
        0x0E20_D800 | 0x2E20_D800 | 0x4E20_D800 | 0x6E20_D800
        | 0x0E60_D800 | 0x2E60_D800 | 0x4E60_D800 | 0x6E60_D800)
    {
        return Some(IrOp::NeonIntToFp {
            vd: (word & 0x1F) as u8,
            vn: field(word, 5, 0x1F) as u8,
            elem_bytes: if (word & 0x0040_0000) != 0 { 8 } else { 4 },
            q: (word & 0x4000_0000) != 0,
            unsigned: (word & 0x2000_0000) != 0,
        });
    }

    // ---- FRECPE / FRSQRTE (vector reciprocal estimate) -------------------
    {
        let key = word & 0xFFE0_FC00;
        if matches!(key,
            0x0EA0_D800 | 0x4EA0_D800 | 0x0EE0_D800 | 0x4EE0_D800
            | 0x2EA0_D800 | 0x6EA0_D800 | 0x2EE0_D800 | 0x6EE0_D800)
        {
            return Some(IrOp::NeonRecipEstimate {
                vd: (word & 0x1F) as u8,
                vn: field(word, 5, 0x1F) as u8,
                elem_bytes: if (word & 0x0040_0000) != 0 { 8 } else { 4 },
                q: (word & 0x4000_0000) != 0,
                rsqrt: (word & 0x2000_0000) != 0,
            });
        }
    }

    // ---- FRECPS / FRSQRTS (vector reciprocal step) -----------------------
    // 0 Q U 01110 sz 1 Rm 1 opcode Rn Rd; opcode 0x3F, bit 23 selects the
    // square-root variant. Half-precision forms (sz=01) are not supported.
    let recip_step = word & 0xFFA0_FC00;
    if matches!(recip_step,
        0x0E20_FC00 | 0x4E20_FC00 | 0x0E60_FC00 | 0x4E60_FC00
        | 0x0EA0_FC00 | 0x4EA0_FC00 | 0x0EE0_FC00 | 0x4EE0_FC00)
    {
        return Some(IrOp::NeonRecipStep {
            vd: (word & 0x1F) as u8,
            vn: field(word, 5, 0x1F) as u8,
            vm: field(word, 16, 0x1F) as u8,
            elem_bytes: if (word & 0x0040_0000) != 0 { 8 } else { 4 },
            q: (word & 0x4000_0000) != 0,
            rsqrts: (word & 0x0080_0000) != 0,
        });
    }

    // ---- Three-source SIMD: FADD/FSUB/FMUL/FMLA and integer ADD/SUB/MUL ---
    // 0 Q U 01110 size 1 Rm 1 opcode Rn Rd
    // 64-bit three-source SIMD forms (Q=0) use 0x0E20_0000.
    if (word & 0x5F20_FC00) == 0x0E20_8C00 && field(word, 10, 0x3F) == 0x23 {
        return Some(IrOp::NeonCmeq8 {
            vd: (word & 0x1F) as u8,
            vn: field(word, 5, 0x1F) as u8,
            vm: field(word, 16, 0x1F) as u8,
        });
    }
    if (word & 0x1F20_0000) == 0x0E20_0000 {
        let q = (word & 0x4000_0000) != 0;
        let vd = (word & 0x1F) as u8;
        let vn = field(word, 5, 0x1F) as u8;
        let vm = field(word, 16, 0x1F) as u8;
        if !q && (word & 0x5F20_FC00) == 0x0E20_8C00 && field(word, 10, 0x3F) == 0x23 {
            return Some(IrOp::NeonCmeq8 { vd, vn, vm });
        }
        let u = (word & 0x2000_0000) != 0;
        let size = field(word, 22, 0x3);
        let opcode = field(word, 10, 0x3F);
        // Integer 3-source ops: size encodes the element width
        // (0=B, 1=H, 2=S, 3=D), so lanes = (Q ? 16 : 8) >> size.
        let int_lanes = (if q { 16u8 } else { 8u8 }) >> size;
        // FP 3-source ops: size[0] selects S vs D for FADD/FMUL/FMLA;
        // size[1] switches FADD -> FSUB at the same opcode.
        let fp_lanes = match (q, size & 1) {
            (true, 0) => 4,
            (true, _) => 2,
            (false, 0) => 2,
            (false, _) => 1,
        };
        // FP element width: 4 bytes for S lanes, 8 for D lanes.
        let fp_elem = if (size & 1) == 0 { 4u8 } else { 8u8 };
        // Integer element width follows the size field directly.
        let int_elem = 1u8 << size;
        return Some(match (u, opcode) {
            (false, 0x35) if (size & 2) == 0 => {
                IrOp::NeonAdd { vd, vn, vm, lanes: fp_lanes, elem_bytes: fp_elem, fp: true }
            } // FADD V.4S / V.2D
            (false, 0x35) => IrOp::NeonSub { vd, vn, vm, lanes: fp_lanes, elem_bytes: fp_elem, fp: true }, // FSUB
            (true, 0x37) => IrOp::NeonMul { vd, vn, vm, lanes: fp_lanes, elem_bytes: fp_elem, fp: true },  // FMUL
            (false, 0x33) => IrOp::NeonFmla { vd, vn, vm, lanes: fp_lanes, elem_bytes: fp_elem },// FMLA
            (false, 0x21) => IrOp::NeonAdd { vd, vn, vm, lanes: int_lanes, elem_bytes: int_elem, fp: false },// ADD
            (true, 0x21) => IrOp::NeonSub { vd, vn, vm, lanes: int_lanes, elem_bytes: int_elem, fp: false }, // SUB
            (false, 0x27) => IrOp::NeonMul { vd, vn, vm, lanes: int_lanes, elem_bytes: int_elem, fp: false },// MUL
            (true, 0x23) => IrOp::NeonCmeq { vd, vn, vm, lanes: int_lanes },// CMEQ reg
            (u, 0x0d) => IrOp::NeonCmp { vd, vn, vm, lanes: int_lanes, kind: 2, signed: !u }, // CMGT/CMHI
            (u, 0x0f) => IrOp::NeonCmp { vd, vn, vm, lanes: int_lanes, kind: 3, signed: !u }, // CMGE/CMHS
            // Vector bitwise AND/ORR/EOR/BSL (three-source misc).
            (false, 0x07) if size == 1 => IrOp::NeonBitwise { vd, vn, vm, op: 6 }, // BIC (3-source)
            (false, 0x07) if size == 0 => IrOp::NeonBitwise { vd, vn, vm, op: 0 }, // AND
            (false, 0x07) if size == 2 => IrOp::NeonBitwise { vd, vn, vm, op: 1 }, // ORR
            (true, 0x07) if size == 0 => IrOp::NeonBitwise { vd, vn, vm, op: 2 },  // EOR
            (true, 0x07) if size == 1 => IrOp::NeonBitwise { vd, vn, vm, op: 3 },  // BSL
            (true, 0x07) if size == 2 => IrOp::NeonBitwise { vd, vn, vm, op: 4 },  // BIT
            (true, 0x07) if size == 3 => IrOp::NeonBitwise { vd, vn, vm, op: 5 }, // BIF
            // UMAXP is opcode 0x29, UMINP is 0x2b (both U=1). The old code
            // mapped 0x29 to UMINP and ignored byte/halfword forms.
            (true, 0x29) => IrOp::NeonUmaxp { vd, vn, vm, lanes: 16u8 >> size },
            (true, 0x2b) => IrOp::NeonUminp { vd, vn, vm, lanes: 16u8 >> size },
            (false, 0x2f) => IrOp::NeonAddpB { vd, vn, vm, lanes: 16u8 >> size },
            _ => IrOp::Raw(word),
        });
    }

    // ---- INS Vd.d[dst], Vn.d[src] (64-bit vector lane move) ---------------
    if (word & 0xFFE0_FC00) == 0x6E00_0400 {
        return Some(IrOp::NeonInsD {
            vd: (word & 0x1F) as u8,
            vn: field(word, 5, 0x1F) as u8,
            dst: if field(word, 16, 0x1F) >= 16 { 1 } else { 0 },
            src: field(word, 14, 0x1) as u8,
        });
    }

    // ---- ADDP Dd, Vn.2D (scalar pairwise 64-bit add) ----------------------
    if (word & 0xFFE0_FC00) == 0x5EE0_B800 {
        return Some(IrOp::NeonAddpScalar64 {
            vd: (word & 0x1F) as u8,
            vn: field(word, 5, 0x1F) as u8,
        });
    }

    // ---- ADDHN / SUBHN Vd.<T>, Vn.<T2>, Vm.<T2> ---------------------------
    if (word & 0xFF1F_C400) == 0x0E01_4000 {
        let immh = field(word, 19, 0xF);
        if matches!(immh, 4 | 8 | 12) {
            return Some(IrOp::NeonAddhn {
                vd: (word & 0x1F) as u8,
                vn: field(word, 5, 0x1F) as u8,
                vm: field(word, 16, 0x1F) as u8,
                immh: immh as u8,
                sub: (word & 0x2000_0000) != 0,
            });
        }
    }

    // ---- SHRN / RSHRN Vd.<T>, Vn.<T2>, #shift -----------------------------
    // Bit 11 selects the rounding variant. The highest set bit of immh picks
    // the destination width; immh:immb encodes the shift as 2*width - imm.
    if (word & 0x8F00_8400) == 0x0F00_8400 {
        let immh = field(word, 19, 0xF);
        let dest_bits = match immh {
            0 => 0,
            1 => 8u32,
            2 | 3 => 16,
            _ => 32,
        };
        if dest_bits != 0 {
            let combined = ((word >> 16) & 0x7F) as u32;
            let shift = 2 * dest_bits - combined;
            if shift >= 1 && shift <= dest_bits {
                return Some(IrOp::NeonShrn {
                    vd: (word & 0x1F) as u8,
                    vn: field(word, 5, 0x1F) as u8,
                    elem_bytes: (dest_bits / 8) as u8,
                    q: (word & 0x4000_0000) != 0,
                    shift: shift as u8,
                    round: (word & 0x0000_0800) != 0,
                });
            }
        }
    }

    // ---- DUP / UMOV between a vector and a general-purpose register --------
    // 4E010C20 = dup v0.16b, w1 ; 4E051C81 = mov x1, v0.d[0]. These appear in
    // glibc's memset and are pure byte/word moves, not real FP arithmetic.
    if (word & 0x3FE0_FC00) == 0x0E00_0C00 {
        let imm5 = field(word, 16, 0x1F);
        if imm5 == 0 {
            return Some(IrOp::NeonDup8 {
                vd: (word & 0x1F) as u8,
                rn: field(word, 5, 0x1F) as RegIndex,
            });
        }
        let elem_bytes = match imm5 { 1 => 1, 2 => 2, 4 => 4, 8 => 8, _ => 0 };
        if elem_bytes != 0 {
            return Some(IrOp::NeonDup {
                vd: (word & 0x1F) as u8,
                rn: field(word, 5, 0x1F) as RegIndex,
                elem_bytes,
            });
        }
    }
    if (word & 0xFFE0_FC00) == 0x4E00_1C00 {
        let imm5 = field(word, 16, 0x1F);
        if imm5 == 5 {
            return Some(IrOp::NeonMovFrom {
                rt: (word & 0x1F) as RegIndex,
                vn: field(word, 5, 0x1F) as u8,
            });
        }
        for log2 in 0..4u32 {
            let base = 1u32 << log2;
            if imm5 & base == 0 || imm5 & (base - 1) != 0 {
                continue;
            }
            let lane = imm5 >> (log2 + 1);
            if lane >= (16 >> log2) {
                continue;
            }
            return Some(IrOp::NeonInsGpr {
                vd: (word & 0x1F) as u8,
                rn: field(word, 5, 0x1F) as RegIndex,
                dst: lane as u8,
                elem_bytes: base as u8,
            });
        }
    }

    // ---- FMOV scalar float immediate (F32) -------------------------------
    // The fixed field is [12:5] = 100_00000; bits [15:13] belong to imm8.
    // Testing [15:10] == 0b000100 rejected every immediate whose low three
    // bits were nonzero (`fmov s5, #-5.5` has imm8=0x96, bits [15:13]=110).
    if (word & 0xFFE0_1FE0) == 0x1E20_1000 {
        let imm8 = field(word, 13, 0xFF) as u32;
        let a = (imm8 >> 7) & 1;
        let b = (imm8 >> 6) & 1;
        let c = (imm8 >> 5) & 1;
        let defgh = imm8 & 0x1F;
        let bits: u64 = ((a << 31)
            | (((!b) & 1) << 30)
            | (if b != 0 { 0x1F << 25 } else { 0 })
            | (c << 24)
            | (defgh << 19)) as u64;
        return Some(IrOp::FmovFloatImm {
            vd: (word & 0x1F) as u8,
            bits,
            size: 4,
        });
    }

    // ---- DUP Vd.<T>, Vn.<T>[index] (vector element broadcast) ------------
    // Q (bit 30) selects 64-bit vs 128-bit destination but does not change
    // the broadcast: `dup v30.8h, v30.h[0]` is 0x4E0207DE (Q=1).
    if (word & 0x3FE0_FC00) == 0x0E00_0400 {
        let imm5 = field(word, 16, 0x1F);
        let elem_bytes = match imm5 { 1 => 1, 2 => 2, 4 => 4, 8 => 8, _ => 0 };
        if elem_bytes != 0 {
            let imm4 = field(word, 11, 0xF);
            let index = if elem_bytes > 1 { imm4 / (elem_bytes / 2) } else { imm4 };
            return Some(IrOp::NeonDupElem {
                vd: (word & 0x1F) as u8,
                vn: field(word, 5, 0x1F) as u8,
                index: index as u8,
                elem_bytes: elem_bytes as u8,
            });
        }
    }

    // ---- NEON bitwise EOR/AND/ORR/VBIC (vector 16B/8B) ---------------------
    // 0 Q 0 11100 Rm 00011 Rn Rd  (01110 with op codes in bits 12..11)
    if (word & 0xFF20_0000) == 0x2E00_0000 && (word & 0x0000_FC00) == 0x0000_1C00 {
        let op = field(word, 12, 0x3);
        return Some(IrOp::NeonBitwise {
            vd: (word & 0x1F) as u8,
            vn: field(word, 5, 0x1F) as u8,
            vm: field(word, 16, 0x1F) as u8,
            op: op as u8,
        });
    }

    // ---- NEON BIC/ORR vector immediate -----------------------------------
    // Odd cmode values are the logical forms; even values are MOVI and are
    // claimed earlier. This covers 32-bit (LSL 0/8/16/24), 16-bit (LSL 0/8)
    // and 64-bit (LSL 0/8) element sizes.
    if (word & 0x1F80_0400) == 0x0F00_0400 {
        let cmode = field(word, 12, 0xF) as u8;
        if cmode & 1 != 0 {
            let imm8 = (((field(word, 16, 0x7) as u8) << 5) | field(word, 5, 0x1F) as u8);
            return Some(IrOp::NeonLogImm {
                vd: (word & 0x1F) as u8,
                imm8,
                cmode,
                q: (word & 0x4000_0000) != 0,
                bic: (word & 0x2000_0000) != 0,
            });
        }
    }

    // ---- FMOV Dd, Xn / Sd, Wn (move GPR bits into FP register) ------------
    if (word & 0xFFFF_FC00) == 0x9E67_0000 || (word & 0xFFFF_FC00) == 0x1E27_0000 {
        return Some(IrOp::FmovFromGpr {
            vd: (word & 0x1F) as u8,
            rn: field(word, 5, 0x1F) as RegIndex,
            wide: (word & 0xFFFF_FC00) == 0x9E67_0000,
        });
    }

    // ---- FMOV Xd, Dn / Wd, Sn (move FP register bits to GPR) ---------------
    if (word & 0xFFFF_FC00) == 0x9E66_0000 || (word & 0xFFFF_FC00) == 0x9E26_0000
        || (word & 0xFFFF_FC00) == 0x1E26_0000
    {
        return Some(IrOp::FmovToGpr {
            rd: (word & 0x1F) as RegIndex,
            vn: field(word, 5, 0x1F) as u8,
            wide: (word & 0xFFFF_FC00) == 0x9E66_0000,
        });
    }

    // ---- MVN Wd/Wn or Xd/Xn: ORN with zero register ------------------------
    if (word & 0xFFE0_FC00) == 0x2A20_0000 || (word & 0xFFE0_FC00) == 0xAA20_0000 {
        return Some(IrOp::Mvn {
            rd: (word & 0x1F) as RegIndex,
            rn: field(word, 5, 0x1F) as RegIndex,
            wide: (word & 0x8000_0000) != 0,
        });
    }

    // ---- MOV Vd.<T>[d], Vn.<T>[s] ------------------------------------------
    if (word & 0xFFE0_8400) == 0x6E00_0400 {
        let imm5 = field(word, 16, 0x1F);
        let log2 = (0..4u32).find(|&i| imm5 & (1 << i) != 0 && imm5 & ((1 << i) - 1) == 0);
        if let Some(log2) = log2 {
            let elem_bytes = 1u8 << log2;
            let dst = (imm5 >> (log2 + 1)) & (0xF >> log2);
            let src = field(word, 11, 0xF) >> log2;
            return Some(IrOp::NeonMovLane {
                vd: (word & 0x1F) as u8,
                vn: field(word, 5, 0x1F) as u8,
                dst: dst as u8,
                src: src as u8,
                elem_bytes,
            });
        }
    }


    // ---- EXT Vd.16B, Vn.16B, Vm.16B, #imm4 ---------------------------------
    if (word & 0xFFE0_8400) == 0x6E00_0000 {
        return Some(IrOp::NeonExtImm {
            vd: (word & 0x1F) as u8,
            vn: field(word, 5, 0x1F) as u8,
            vm: field(word, 16, 0x1F) as u8,
            imm4: field(word, 11, 0xF) as u8,
        });
    }

    // ---- TBL / TBX: table lookup -------------------------------------------
    // Q selects 8- or 16-byte lookup; opcode bit0 is TBX (keep out-of-range
    // destination bytes instead of zeroing them).
    let tbl_family = word & 0xFFE0_0C00;
    if tbl_family == 0x4E00_0000 || tbl_family == 0x0E00_0000 {
        let tables = (field(word, 13, 0x3) + 1) as u8;
        let vd = (word & 0x1F) as u8;
        let vn = field(word, 5, 0x1F) as u8;
        let vm = field(word, 16, 0x1F) as u8;
        return Some(IrOp::NeonTbl {
            vd,
            vn,
            vm,
            tables,
            elem_bytes: if word & 0x4000_0000 != 0 { 16 } else { 8 },
            extend: word & 0x1000 != 0,
        });
    }

    // ---- scalar FP/NEON STR/LDR (unsigned unscaled immediate) -------------
    // stur d1, [x29, #-48] = 0xfc1d03a1. size=3 selects the 64-bit D form;
    // the 9-bit displacement is byte-based, not scaled by the access size.
    if (word & 0x3F00_0000) == 0x3C00_0000 {
        let size_bits = field(word, 30, 0x3);
        let opc = field(word, 22, 0x3);
        let vt = (word & 0x1F) as u8;
        let base = sp_operand(field(word, 5, 0x1F) as RegIndex);
        // Register offset form: str q0, [x0, x3] = 0x3ca36800 (S=1).
        if (word & 0x0020_0000) != 0 {
            let rm = field(word, 16, 0x1F) as RegIndex;
            let option = field(word, 13, 0x7);
            let s = (word & 0x1000) != 0;
            let bytes = match size_bits {
                0 if opc >= 2 => 16u32,
                2 => 4,
                3 => 8,
                _ => return Some(IrOp::Raw(word)),
            };
            let scale = if s { (bytes.trailing_zeros() - 2) as u32 } else { 0 };
            return Some(IrOp::NeonStoreReg {
                // opc bit0 is the load flag for every size: 00/10 are stores
                // (B/D/Q ...), 01/11 are loads. Comparing against 2 turned
                // `str d0, [x20, x26]` into a load and dropped the store.
                vt, base, index: rm, lsl: scale, store: (opc & 1) == 0, size: bytes,
            });
            let _ = option;
            return Some(IrOp::Raw(word));
        }
        let (size, load) = if size_bits == 3 {
            (8u32, opc & 1 == 1)
        } else if size_bits == 2 {
            (4u32, opc & 1 == 1)
        } else if size_bits == 0 && opc >= 2 {
            (16u32, opc & 1 == 1)
        } else {
            return Some(IrOp::Raw(word));
        };
        let disp = sx(field(word, 12, 0x1FF) as u64, 9);
        // Addressing mode: 01 = post-index, 10 = unscaled/unsigned offset,
        // 11 = pre-index. `ldr q0, [x1, #32]!` must write X1 back or every
        // strlen iteration re-reads the same 16 bytes forever.
        let mode = match field(word, 10, 0x3) {
            1 => 2, // post-index
            3 => 1, // pre-index
            _ => 0, // offset
        };
        return Some(if load {
            IrOp::NeonLoad { vt, base, disp, size, mode }
        } else {
            IrOp::NeonStore { vt, base, disp, size, mode }
        });
    }

    // ---- LD1 {Vt.16B}, [Xn], #imm (post-index immediate) -------------------
    if field(word, 16, 0x1F) == 31 {
        let q = (word & 0x4000_0000) != 0;
        let base = field(word, 5, 0x1F) as RegIndex;
        let vt = (word & 0x1F) as u8;
        let size: u32 = if q { 16 } else { 8 };
        if (word & 0xFFC0_F000) == 0x4CC0_7000 || (word & 0xFFC0_F000) == 0x0CC0_7000 {
            return Some(IrOp::NeonLoadPost { vt, base: sp_operand(base), disp: size as i32, size });
        }
    }

    // ---- LD1 / ST1 (single structure, no writeback) ------------------------
    // 0 Q 0 01100 1 L 0 Rm=0 opcode=0111 size Rn Rt
    for load in [false, true] {
        let expected = if load { 0x0C40_7000 } else { 0x0C00_7000 };
        if (word & 0xBFC0_F000) == expected && field(word, 16, 0x1F) == 0 {
            let q = (word & 0x4000_0000) != 0;
            let total_bytes = if q { 16 } else { 8 };
            let vt = (word & 0x1F) as u8;
            let base = sp_operand(field(word, 5, 0x1F) as RegIndex);
            return Some(if load {
                IrOp::NeonLoad { vt, base, disp: 0, size: total_bytes, mode: 0 }
            } else {
                IrOp::NeonStore { vt, base, disp: 0, size: total_bytes, mode: 0 }
            });
        }
    }
    // ---- LD1 / ST1 { Vt.<T>, Vt+1.<T>, ... }, [Xn] ----------------------
    // 0 Q 0 01100 0 L 0 Rm opcode size Rn Rt.  The Rm field is 0 for the
    // no-writeback form and 31 for the post-index form; bit 23 mirrors that
    // choice in the masked bits.  libzstd's ZSTD_wildcopy uses the two-vector
    // ST1 form, so both the load and store halves must be modelled.
    let multiple = word & 0xFFE0_0000;
    let is_multi = matches!(
        multiple,
        0x4C40_0000 | 0x4CC0_0000 | 0x4C00_0000 | 0x4C80_0000
            | 0x0C40_0000 | 0x0CC0_0000 | 0x0C00_0000 | 0x0C80_0000
    );
    if is_multi && (field(word, 16, 0x1F) == 0 || field(word, 16, 0x1F) == 31) {
        let count = match field(word, 12, 0xF) {
            0x7 => 1,
            0xa | 0x8 => 2, // ST1/ST2/LD1/LD2 two-register forms
            0x6 | 0x4 => 3,
            0x2 | 0x0 => 4,
            _ => 0,
        };
        if count != 0 {
            let q = (word & 0x4000_0000) != 0;
            let load = (word & 0x0040_0000) != 0;
            let vt = (word & 0x1F) as u8;
            let base = sp_operand(field(word, 5, 0x1F) as RegIndex);
            let elem_bytes = if q { 16 } else { 8 };
            let post = field(word, 16, 0x1F) == 31;
            return Some(if load {
                IrOp::NeonLd1Multi { vt, count, base, elem_bytes, post }
            } else {
                IrOp::NeonSt1Multi { vt, count, base, elem_bytes, post }
            });
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Lazy NZCV — backwards dead-flag elimination
// ---------------------------------------------------------------------------

/// (reads flags, writes flags, op exists only to compute flags).
fn flag_behavior(op: &IrOp) -> (bool, bool, bool) {
    match op {
        IrOp::BCond { .. } | IrOp::Csel { .. } | IrOp::Cset { .. } | IrOp::Csetm { .. }
        | IrOp::CsInc { .. }
        | IrOp::CcmpImm { .. } | IrOp::CcmpReg { .. } | IrOp::AdcSbc { .. } => {
            (true, false, false)
        }
        // CBZ/TBNZ do not *read* NZCV, but a taken one leaves the superblock:
        // flags written before it must survive into the target block even if
        // a later instruction in the linear fallthrough path overwrites them.
        IrOp::CBz { .. } | IrOp::TBz { .. } => (true, false, false),
        IrOp::Cmp { .. } | IrOp::CmpExt { .. } => (false, true, true),
        IrOp::Mrs { sysreg: SysReg::Nzcv, .. } => (true, false, false),
        IrOp::Msr { sysreg: SysReg::Nzcv, .. } => (false, true, false),
        IrOp::AddextFlags { .. } => (false, true, false),
        // Raw instructions are treated conservatively: they may read flags
        // before overwriting them.
        IrOp::Raw(_) => (true, true, false),
        _ => {
            let written = match op {
                IrOp::AddImm { flags, .. }
                | IrOp::SubImm { flags, .. }
                | IrOp::AddReg { flags, .. }
                | IrOp::SubReg { flags, .. }
                | IrOp::And { flags, .. }
                | IrOp::AndImm32 { flags, .. }
                | IrOp::LogicalShift { flags, .. }
                | IrOp::Orr { flags, .. }
                | IrOp::Eor { flags, .. } => flags.flags_written,
                _ => false,
            };
            (false, written, false)
        }
    }
}

fn clear_flag_written(op: &mut IrOp) {
    match op {
        IrOp::AddImm { flags, .. }
        | IrOp::SubImm { flags, .. }
        | IrOp::AddReg { flags, .. }
        | IrOp::SubReg { flags, .. }
        | IrOp::And { flags, .. }
        | IrOp::AndImm32 { flags, .. }
        | IrOp::LogicalShift { flags, .. }
        | IrOp::Orr { flags, .. }
        | IrOp::Eor { flags, .. } => flags.flags_written = false,
        _ => {}
    }
}

/// Backwards flag-liveness pass over one block.
///
/// * A flag reader (`B.cond`, `CSEL`, `CSET`, `MRS NZCV`, `Raw`) makes the
///   incoming flag value live.
/// * A flag writer kills the incoming value.  If the outgoing value was dead,
///   its `FlagInfo::flags_written` is cleared (so the JIT can skip computing
///   NZCV), and a pure `Cmp` is removed entirely.
///
/// `pc_map` is filtered in lockstep so entry `i` still describes `ops[i]`.
/// The decoder fills `pc_map` with `(IR index, guest PC)`; the JIT replaces
/// the first tuple element with real native offsets.
pub fn eliminate_dead_flags(ops: &mut Vec<IrOp>, pc_map: &mut Vec<(u32, GuestVaddr)>) {
    let n = ops.len();
    if n == 0 {
        return;
    }
    let mut keep = vec![true; n];
    // Flags escape every block: NZCV is architectural state, so the next block
    // (fallthrough, branch target, callee or caller) may read it. Treating a
    // block boundary as a flag sink dropped a trailing `cmp w0, #0`, and the
    // `ccmp ... eq` in the following block then tested stale flags. This was
    // the liblzma miscompilation that produced "lzma error 9".
    let mut live = true;
    for i in (0..n).rev() {
        let (reads, writes, pure) = flag_behavior(&ops[i]);
        if reads {
            live = true;
        }
        if writes {
            if !live {
                if pure {
                    keep[i] = false;
                } else {
                    clear_flag_written(&mut ops[i]);
                }
            }
            live = false;
        }
    }

    if keep.iter().all(|&k| k) {
        return;
    }
    let mut new_ops = Vec::with_capacity(n);
    let mut new_map = Vec::with_capacity(n);
    for i in 0..n {
        if keep[i] {
            new_ops.push(ops[i].clone());
            if let Some(entry) = pc_map.get(i) {
                new_map.push(*entry);
            }
        }
    }
    *ops = new_ops;
    if !pc_map.is_empty() {
        *pc_map = new_map;
    }
}

// ---------------------------------------------------------------------------
// Block decoding
// ---------------------------------------------------------------------------

/// Deterministic, dependency-free 32-byte hash of the decoded guest bytes,
/// used as the AOT cache key.  Not cryptographic.
fn hash_bytes(bytes: &[u8]) -> [u8; 32] {
    let mut h = [0u8; 32];
    for (i, b) in bytes.iter().enumerate() {
        let lane = i & 31;
        h[lane] = h[lane].rotate_left(3).wrapping_mul(31).wrapping_add(*b).wrapping_add(i as u8);
    }
    h
}

/// Decode a linear superblock of AArch64 code.
///
/// Decoding stops after an unconditional control transfer (`B`, `BL`, `BR`,
/// `BLR`, `RET`, `SVC`, `BRK`, `HLT`) or after `max_insns` instructions.
/// Conditional branches (`B.cond`, `CBZ`, `TBZ`) fall through, forming a kemu
/// T1-style superblock.  Trailing partial words (< 4 bytes) are ignored.
pub fn decode_block(bytes: &[u8], pc: u64, max_insns: usize) -> IrBlock {
    let mut block = IrBlock {
        pc_start: pc,
        ..Default::default()
    };
    if max_insns == 0 {
        return block;
    }

    let mut offset = 0usize;
    let mut cur_pc = pc;
    let mut decoded = 0usize;
    while offset + 4 <= bytes.len() && block.ops.len() < max_insns {
        let word = u32::from_le_bytes([
            bytes[offset],
            bytes[offset + 1],
            bytes[offset + 2],
            bytes[offset + 3],
        ]);
        offset += 4;

        let op = decode_one(word, cur_pc);
        let terminator = matches!(
            op,
            IrOp::Br { .. }
                | IrOp::Bl { .. }
                | IrOp::BR { .. }
                | IrOp::Blr { .. }
                | IrOp::Ret { .. }
                | IrOp::Svc { .. }
                | IrOp::Brk { .. }
                | IrOp::Hlt { .. }
                | IrOp::Signal { .. }
        );

        // The native offset is not known yet; store the IR index as a
        // placeholder so the JIT can remap it when emitting code.
        block.pc_map.push((block.ops.len() as u32, cur_pc));
        let page = cur_pc & !0xFFFu64;
        if !block.guest_pages.contains(&page) {
            block.guest_pages.push(page);
        }
        block.ops.push(op);
        decoded += 1;

        if terminator {
            break;
        }
        cur_pc = cur_pc.wrapping_add(4);
    }

    block.fallthrough = pc.wrapping_add((decoded * 4) as u64);
    eliminate_dead_flags(&mut block.ops, &mut block.pc_map);
    block.hash = hash_bytes(&bytes[..offset]);
    block
}

#[cfg(test)]
mod tests {
    use super::*;
    const PC: u64 = 0x0000_7F00_0000_1000;

    fn d(w: u32) -> IrOp {
        decode_one(w, PC)
    }

    #[test]
    fn w_register_alu_is_marked_narrow() {
        assert!(matches!(d(0x0b05_0004), IrOp::AddReg { rd: 4, rn: 0, rm: 5, wide: false, .. }));
        assert!(matches!(d(0x4b00_00c4), IrOp::SubReg { rd: 4, rn: 6, rm: 0, wide: false, .. }));
        assert!(matches!(d(0x6b05_009f), IrOp::Cmp { rn: 4, rm: 5, wide: false, .. }));
        assert!(matches!(d(0x529f_ffe6), IrOp::Movz { rd: 6, imm: 0xffff, wide: false, .. }));
        assert!(matches!(d(0x72bf_ffe6), IrOp::Movk { rd: 6, imm: 0xffff, shift: 16, wide: false }));
        assert!(matches!(d(0x129f_ffe6), IrOp::Movn { rd: 6, imm: 0xffff_0000, wide: false }));
    }

    #[test]
    fn cmn_and_cmp_wide_flag_polarity() {
        // cmn w4, #8: ADDS family, C = x86 CF (no inversion), wide = false.
        assert!(matches!(
            d(0x3100_209f),
            IrOp::AddImm { rd: 31, rn: 4, imm: 8, wide: false, flags }
                if flags.flags_written && !flags.carry_inverted
        ));
        // cmp w4, #5 / cmp w4, #0xf: SUBS family, C = !x86 CF.
        for word in [0x7100_149f, 0x7100_3c9f] {
            assert!(matches!(
                d(word),
                IrOp::SubImm { rd: 31, rn: 4, wide: false, flags, .. }
                    if flags.flags_written && flags.carry_inverted
            ), "{word:#x}");
        }
    }

    #[test]
    fn golden_integer_immediate() {
        assert!(matches!(d(0x91004020), IrOp::AddImm { rd: 0, rn: 1, imm: 16, flags, wide: true } if flags == flags_none()));
        assert!(matches!(d(0xb1004020), IrOp::AddImm { rd: 0, rn: 1, imm: 16, flags, wide: true } if flags == flags_set(false)));
        assert!(matches!(d(0xd1004020), IrOp::SubImm { rd: 0, rn: 1, imm: 16, flags, wide: true } if flags == flags_none()));
        assert!(matches!(d(0xf1004020), IrOp::SubImm { rd: 0, rn: 1, imm: 16, flags, wide: true } if flags == flags_set(true)));
    }

    #[test]
    fn add_sub_uses_sp_for_encoding_31() {
        // `mov x0, sp` is add x0, sp, #0: X0 must receive the stack pointer,
        // not zero. Startup code relies on this to find its ELF aux vector.
        assert!(matches!(d(0x910003e0), IrOp::AddImm { rd: 0, rn: 32, imm: 0, .. }));
        assert!(matches!(d(0xd10043ff), IrOp::SubImm { rd: 32, rn: 32, imm: 16, .. }));
        assert!(matches!(d(0x910003ff), IrOp::AddImm { rd: 32, rn: 32, imm: 0, .. }));
        // With S=1, Rd=31 is the zero register (CMP), not SP; the result is
        // discarded by the emitter while Rn still refers to SP.
        assert!(matches!(d(0xf10043ff), IrOp::SubImm { rd: 31, rn: 32, imm: 16, .. }));
        assert!(matches!(d(0x8b2163e2), IrOp::AddReg { rd: 2, rn: 32, rm: 1, .. }));
        assert!(matches!(d(0xf8410c20), IrOp::LoadPre { rt: 0, base: 1, disp: 16, size: 8, .. }));
        assert!(matches!(
            d(0x8b020e62),
            IrOp::AddRegShift { rd: 2, rn: 19, rm: 2, amount: 3, asr: false, sub: false, wide: true, .. }
        ));
        assert!(matches!(
            d(0x8b8a740a),
            IrOp::AddRegShift { rd: 10, rn: 0, rm: 10, amount: 29, asr: true, sub: false, wide: true, .. }
        ));
    }

    #[test]
    fn golden_integer_register() {
        assert!(matches!(d(0x8b020020), IrOp::AddReg { rd: 0, rn: 1, rm: 2, flags, .. } if flags == flags_none()));
        assert!(matches!(d(0xcb020020), IrOp::SubReg { rd: 0, rn: 1, rm: 2, flags, .. } if flags == flags_none()));
        assert!(matches!(d(0xab020020), IrOp::AddReg { rd: 0, rn: 1, rm: 2, flags, .. } if flags == flags_set(false)));
        assert!(matches!(d(0xeb020020), IrOp::SubReg { rd: 0, rn: 1, rm: 2, flags, .. } if flags == flags_set(true)));
        assert!(matches!(d(0xeb02003f), IrOp::Cmp { rn: 1, rm: 2, .. }));
        assert!(matches!(d(0x8a420463), IrOp::LogicalShift {
            op: 0, rd: 3, rn: 3, rm: 2, shift_kind: 1, amount: 1, wide: true, ..
        }));
        assert!(matches!(d(0x8a020020), IrOp::And { rd: 0, rn: 1, rm: 2, flags, .. } if flags == flags_none()));
        assert!(matches!(d(0xaa020020), IrOp::Orr { rd: 0, rn: 1, rm: 2, flags, .. } if flags == flags_none()));
        assert!(matches!(d(0xca020020), IrOp::Eor { rd: 0, rn: 1, rm: 2, flags, .. } if flags == flags_none()));
        assert!(matches!(d(0xea020020), IrOp::And { rd: 0, rn: 1, rm: 2, flags, .. } if flags == flags_set(false)));
    }

    #[test]
    fn golden_move_and_bitfield() {
        assert!(matches!(d(0xd2824680), IrOp::Movz { rd: 0, imm: 0x1234, shift: 0, .. }));
        assert!(matches!(d(0xd2a24680), IrOp::Movz { rd: 0, imm: 0x1234, shift: 16, .. }));
        assert!(matches!(d(0xf2d579a0), IrOp::Movk { rd: 0, imm: 0xabcd, shift: 32, .. }));
        assert!(matches!(d(0x928018f6), IrOp::Movn { rd: 22, imm, .. } if imm == (-200i64) as u64));
        assert!(matches!(d(0xd37be820), IrOp::LslImm { rd: 0, rn: 1, amount: 5, .. }));
        assert!(matches!(d(0xd345fc20), IrOp::LsrImm { rd: 0, rn: 1, amount: 5, .. }));
        assert!(matches!(d(0x9345fc20), IrOp::AsrImm { rd: 0, rn: 1, amount: 5, .. }));
        // `ror x30, x30, #17` (glibc setjmp/longjmp pointer guards).
        assert!(matches!(d(0x93de47de), IrOp::RorImm { rd: 30, rn: 30, amount: 17, wide: true }));
        assert!(matches!(d(0x93c4bc84), IrOp::RorImm { rd: 4, rn: 4, amount: 47, wide: true }));
        assert!(matches!(d(0x93401c20), IrOp::Sext { rd: 0, rn: 1, width: 8 }));
        assert!(matches!(d(0x93403c20), IrOp::Sext { rd: 0, rn: 1, width: 16 }));
        assert!(matches!(d(0x93407c20), IrOp::Sext { rd: 0, rn: 1, width: 32 }));
        assert!(matches!(d(0x93407c00), IrOp::Sext { rd: 0, rn: 0, width: 32 }));
    }

    #[test]
    fn golden_cond_select_and_carry() {
        assert!(matches!(d(0x9a820020), IrOp::Csel { rd: 0, rn: 1, rm: 2, cond: Cond::Eq }));
        assert!(matches!(d(0x4e209801), IrOp::NeonCmeqZero { .. }));
        assert!(matches!(d(0x1ac02040), IrOp::ShiftReg { rd: 0, rn: 2, rm: 0, kind: 0, wide: false }));
        assert!(matches!(d(0x1ac00840), IrOp::DivReg { rd: 0, rn: 2, rm: 0, signed: false, wide: false }));
        assert!(matches!(d(0x9ac00c40), IrOp::DivReg { rd: 0, rn: 2, rm: 0, signed: true, wide: true }));
        assert!(matches!(d(0x9a9f07e0), IrOp::Cset { rd: 0, cond: Cond::Ne }));
        assert!(matches!(d(0x5a9f03e0), IrOp::Csetm { rd: 0, cond: Cond::Ne, wide: false }));
        assert!(matches!(d(0xda9f03e0), IrOp::Csetm { rd: 0, cond: Cond::Ne, wide: true }));
        // `cneg w0, w0, cc` selects the negated operand when Cc holds.
        assert!(matches!(
            d(0x5a802400),
            IrOp::CsInc { rd: 0, rn: 0, rm: 0, cond: Cond::Cs, kind: 2 }
        ));
        assert!(matches!(d(0x9a9f17e0), IrOp::Cset { rd: 0, cond: Cond::Eq }));
        assert!(matches!(
            d(0xda820020),
            IrOp::CsInc { rd: 0, rn: 1, rm: 2, cond: Cond::Eq, kind: 1 }
        ));
        assert!(matches!(d(0x9a020020), IrOp::AdcSbc { rd: 0, rn: 1, rm: 2, sbc: false, wide: true }));
        assert!(matches!(d(0xda020020), IrOp::AdcSbc { rd: 0, rn: 1, rm: 2, sbc: true, wide: true }));
        assert!(matches!(
            d(0x9a820420),
            IrOp::CsInc { rd: 0, rn: 1, rm: 2, cond: Cond::Eq, kind: 0 }
        ));
    }

    #[test]
    fn golden_branches() {
        assert!(matches!(d(0x14000010), IrOp::Br { target } if target == PC + 64));
        assert!(matches!(d(0x94000010), IrOp::Bl { target } if target == PC + 64));
        assert!(matches!(d(0xd61f0020), IrOp::BR { rn: 1 }));
        assert!(matches!(d(0xd63f0020), IrOp::Blr { rn: 1 }));
        assert!(matches!(d(0xd65f03c0), IrOp::Ret { rn: 30 }));
        assert!(matches!(d(0xd65f0020), IrOp::Ret { rn: 1 }));
        assert!(matches!(d(0xb4000201), IrOp::CBz { rn: 1, target, nonzero: false } if target == PC + 64));
        assert!(matches!(d(0xb5000201), IrOp::CBz { rn: 1, target, nonzero: true } if target == PC + 64));
        assert!(matches!(d(0x36180201), IrOp::TBz { rn: 1, bit: 3, target, nonzero: false } if target == PC + 64));
        assert!(matches!(d(0x37180201), IrOp::TBz { rn: 1, bit: 3, target, nonzero: true } if target == PC + 64));
        assert!(matches!(d(0xb6400041), IrOp::TBz { rn: 1, bit: 40, target, nonzero: false } if target == PC + 8));
        assert!(matches!(d(0x54000200), IrOp::BCond { cond: Cond::Eq, target } if target == PC + 64));
        assert!(matches!(d(0x5400004e), IrOp::BCond { cond: Cond::Al, .. }));
    }

    #[test]
    fn golden_memory() {
        assert!(matches!(d(0xf9400020), IrOp::Load { rt: 0, base: 1, disp: 0, size: 8, signed: false }));
        assert!(matches!(d(0xb9400420), IrOp::Load { rt: 0, base: 1, disp: 4, size: 4, signed: false }));
        assert!(matches!(d(0xb9800020), IrOp::Load { rt: 0, base: 1, disp: 0, size: 4, signed: true }));
        assert!(matches!(d(0x39800020), IrOp::Load { rt: 0, base: 1, disp: 0, size: 1, signed: true }));
        assert!(matches!(d(0xf9000020), IrOp::Store { rt: 0, base: 1, disp: 0, size: 8 }));
        assert!(matches!(d(0xf85f8020), IrOp::Load { rt: 0, base: 1, disp: -8, size: 8, signed: false }));
        assert!(matches!(d(0xf81f8020), IrOp::Store { rt: 0, base: 1, disp: -8, size: 8 }));
        // Pre/post-indexed writeback has no IR representation.
        assert!(matches!(d(0xf81f8c20), IrOp::StorePre { rt: 0, base: 1, disp: -8, size: 8 }));
        assert!(matches!(d(0xf8008420), IrOp::StorePost { rt: 0, base: 1, disp: 8, size: 8 }));
        assert!(matches!(d(0xa9400440), IrOp::LoadPair { rt: 0, rt2: 1, base: 2, disp: 0, .. }));
        assert!(matches!(d(0xa9410440), IrOp::LoadPair { rt: 0, rt2: 1, base: 2, disp: 16, .. }));
        assert!(matches!(d(0xa9bf0440), IrOp::StorePairPre { rt: 0, rt2: 1, base: 2, disp: -16, .. }));
        assert!(matches!(d(0x10000200), IrOp::Adr { rd: 0, target } if target == PC + 64));
        // adrp x0, #4096: immlo=1, page offset = 0x1000.
        assert!(matches!(d(0xb0000000), IrOp::Adr { rd: 0, target } if target == (PC & !0xFFF) + 0x1000));
        // ADRP with immlo != 0 (bit 30 set) is still a valid ADRP.
        assert!(matches!(d(0xf0000074), IrOp::Adr { rd: 20, .. }));
    }

    #[test]
    fn pair_writeback_and_extended_add() {
        // Prologue/epilogue of __libc_start_main: SP is encoding 31 in the
        // instruction but must be the SP sentinel in the IR.
        assert!(matches!(
            d(0xa9bd7bfd),
            IrOp::StorePairPre { rt: 29, rt2: 30, base: 32, disp: -48, .. }
        ));
        assert!(matches!(
            d(0xa8c37bfd),
            IrOp::LoadPairPost { rt: 29, rt2: 30, base: 32, disp: 48, .. }
        ));
        assert!(matches!(d(0xa90153f3), IrOp::StorePair { base: 32, disp: 16, .. }));
        // Negative BL: bit 25 belongs to the immediate, not the opcode.
        assert!(matches!(d(0x97ffff61), IrOp::Bl { target } if target == PC.wrapping_sub(636)));
        // add x2, x2, w1, sxtw #3
        assert!(matches!(
            d(0x8b21cc42),
            IrOp::AddExt { rd: 2, rn: 2, rm: 1, signed: true, narrow: true, amount: 3, sub: false }
        ));
    }

    #[test]
    fn tst_immediate_is_decoded() {
        // 0x721e013f = tst w9, #4 (Bionic linker64 entry).
        assert!(matches!(
            d(0x721e_013f),
            IrOp::TestImm { rn: 9, imm: 4, wide: false }
        ));
    }

    #[test]
    fn csinc_is_decoded() {
        // 0x1a9f0515 = csinc w21, w8, wzr, eq
        assert!(matches!(
            d(0x1a9f_0515),
            IrOp::CsInc { rd: 21, rn: 8, rm: 31, cond: Cond::Eq, kind: 0 }
        ));
    }

    #[test]
    fn sub_w_shift_asr_is_decoded() {
        // 0x4b840400 = sub w0, w0, w4, asr #1
        assert!(matches!(
            d(0x4b84_0400),
            IrOp::AddRegShift { rd: 0, rn: 0, rm: 4, amount: 1, asr: true, sub: true, wide: false, .. }
        ));
    }

    #[test]
    fn uxth_is_decoded() {
        assert!(matches!(d(0x5300_3c10), IrOp::Uxt { rd: 16, rn: 0, width: 16 }));
    }

    #[test]
    fn orr_immediate_is_decoded() {
        assert!(matches!(
            d(0x3200_0281),
            IrOp::OrrImm { rd: 1, rn: 20, imm: 1, sf: false, eor: false }
        ));
    }

    #[test]
    fn vector_register_offset_store_is_decoded() {
        // str q0, [x0, x3] = 0x3ca36800
        assert!(matches!(
            d(0x3ca3_6800),
            IrOp::NeonStoreReg { vt: 0, base: 0, index: 3, lsl: 0, store: true, .. }
        ));
        // stur q0, [x5, #-16] = 0x3c9f00a0
        assert!(matches!(
            d(0x3c9f_00a0),
            IrOp::NeonStore { vt: 0, base: 5, disp: -16, size: 16, .. }
        ));
    }

    #[test]
    fn go_runtime_simd_and_adc_forms_decode() {
        assert!(matches!(d(0x9a0a0129), IrOp::AdcSbc { rd: 9, rn: 9, rm: 10, sbc: false, wide: true }));
        assert!(matches!(d(0x1e2e1008), IrOp::FmovFloatImm { vd: 8, bits: 0x3f80_0000, size: 4 }));
        // imm8 whose low three bits are nonzero: bits [15:13] belong to imm8.
        assert!(matches!(
            d(0x1e32d005),
            IrOp::FmovFloatImm { vd: 5, bits, size: 4 } if bits == 0xc0b0_0000
        ));
        assert!(matches!(
            d(0x1e22d005),
            IrOp::FmovFloatImm { vd: 5, bits, size: 4 } if bits == 0x40b0_0000
        ));
        assert!(matches!(
            d(0x1e72d005),
            IrOp::FmovScalarImm { vd: 5, bits } if f64::from_bits(bits) == -5.5
        ));
        assert!(matches!(d(0x0e20a800), IrOp::NeonCmltZero { vd: 0, vn: 0, elem_bytes: 1 }));
        // Scalar 64-bit compare with zero, as emitted by libgcc/libcrypto.
        assert!(matches!(d(0x5ee08bff), IrOp::NeonCmpZeroScalar { vd: 31, vn: 31, kind: 0 }));
        assert!(matches!(d(0x7ee08bff), IrOp::NeonCmpZeroScalar { vd: 31, vn: 31, kind: 1 }));
        assert!(matches!(d(0x7ee09bff), IrOp::NeonCmpZeroScalar { vd: 31, vn: 31, kind: 2 }));
        assert!(matches!(d(0x5ee0abff), IrOp::NeonCmpZeroScalar { vd: 31, vn: 31, kind: 3 }));
        assert!(matches!(d(0x0e010d49), IrOp::NeonDup { vd: 9, rn: 10, elem_bytes: 1 }));
        assert!(matches!(d(0x2e298d40), IrOp::NeonCmeq8 { vd: 0, vn: 10, vm: 9 }));
        // Q=1 CMEQ v3.16b is a full 16-byte compare, not the 64-bit form.
        assert!(matches!(d(0x6e208c23), IrOp::NeonCmeq { vd: 3, vn: 1, vm: 0, lanes: 16 }));
        assert!(matches!(d(0x2f20a400), IrOp::NeonUxtl { vd: 0, vn: 0, elem_bytes: 4, high: false }));
        assert!(matches!(d(0x6f08a400), IrOp::NeonUxtl { vd: 0, vn: 0, elem_bytes: 1, high: true }));
        assert!(matches!(d(0x9e790133), IrOp::Fcvtzu { rd: 19, vn: 9, size: 8, .. }));
        assert!(matches!(d(0x7e61d800), IrOp::FpUcvtf { vd: 0, vn: 0, size: 8 }));
        assert!(matches!(d(0x2e205800), IrOp::NeonMvn8 { vd: 0, vn: 0 }));
        for (w, expect) in [(0x1e6e1000u32, 1.0f64), (0x1e649000, 10.0), (0x1e6c1000, 0.5), (0x1e601000, 2.0)] {
            match d(w) { IrOp::FmovScalarImm { vd:0, bits } => assert_eq!(f64::from_bits(bits), expect, "w={w:#x}"), o => panic!("w={w:#x}: {o:?}") };
        }
        assert!(!matches!(d(0x1e662820), IrOp::FmovScalarImm { .. }), "FADD must not decode as FMOV imm");
        assert!(matches!(d(0x9e630108), IrOp::Ucvtf { vd: 8, rn: 8, wide: true, dbl: true }));
        assert!(matches!(d(0x9e230001), IrOp::Ucvtf { vd: 1, rn: 0, wide: true, dbl: false }));
        assert!(matches!(d(0x2f000400), IrOp::NeonMvni { vd: 0, imm8: 0, elem_bytes: 4, q: false }));
        assert!(matches!(d(0x6f000400), IrOp::NeonMvni { vd: 0, imm8: 0, elem_bytes: 4, q: true }));
        assert!(matches!(d(0x6f0104de), IrOp::NeonMvni { vd: 30, imm8: 0x26, elem_bytes: 4, q: true }));
        assert!(matches!(d(0x2f0104de), IrOp::NeonMvni { vd: 30, imm8: 0x26, elem_bytes: 4, q: false }));
        assert!(matches!(d(0x0f000400), IrOp::NeonZero { vd: 0 }));
        assert!(matches!(
            d(0x9e43b020),
            IrOp::ScvtfFixed { vd: 0, rn: 1, src64: true, dst64: true, unsigned: true, fbits: 20 }
        ));
        assert!(matches!(d(0x1e60400f), IrOp::NeonMov { vd: 15, vn: 0, size: 8 }));
        assert!(matches!(d(0x1e62003b), IrOp::Scvtf { vd: 27, rn: 1, wide: false, dbl: true }));
        assert!(matches!(d(0x1f5e7fbf), IrOp::Fmadd { vd: 31, vn: 29, vm: 30, va: 31, size: 8, sub: false, neg: false }));
        assert!(matches!(d(0x1e7a0bfa), IrOp::Fmul { vd: 26, vn: 31, vm: 26, size: 8 }));
        assert!(matches!(d(0x1e608820), IrOp::Fnmul { vd: 0, vn: 1, vm: 0, size: 8 }));
        assert!(matches!(
            d(0x1e687900),
            IrOp::FminMax { vd: 0, vn: 8, vm: 8, size: 8, min: true, propagate_nan: true }
        ));
        assert!(matches!(d(0x1f7ae7fa), IrOp::Fmadd { vd: 26, vn: 31, vm: 26, va: 25, size: 8, sub: true, neg: true }));
        assert!(matches!(d(0x1e7d2bfc), IrOp::Fadd { vd: 28, vn: 31, vm: 29, size: 8 }));
        assert!(matches!(d(0x1e7c3bbd), IrOp::Fsub { vd: 29, vn: 29, vm: 28, size: 8 }));
        assert!(matches!(d(0x1e61401f), IrOp::Fneg { vd: 31, vn: 0, size: 8 }));
        assert!(matches!(d(0x1e601fe0), IrOp::Fcsel { vd: 0, vn: 31, vm: 0, cond: Cond::Ne, size: 8 }));
        assert!(matches!(d(0x1e602000), IrOp::Fcmp { vn: 0, vm: 0, size: 8 }));
        assert!(matches!(d(0x1e602008), IrOp::FcmpZero { vn: 0, size: 8 }));
        assert!(matches!(d(0x1e601800), IrOp::Fdiv { vd: 0, vn: 0, vm: 0, size: 8 }));
        assert!(matches!(d(0x1e65c001), IrOp::Frintz { vd: 1, vn: 0, size: 8 }));
        assert!(matches!(d(0x7ee1d401), IrOp::Fabd { vd: 1, vn: 0, vm: 1, size: 8 }));
        assert!(matches!(d(0x6e30a884), IrOp::NeonUmaxv { vd: 4, vn: 4, elem_bytes: 1 }));
        assert!(matches!(d(0x4e268cc0), IrOp::NeonCmtst { vd: 0, vn: 6, vm: 6, elem_bytes: 1 }));
        assert!(matches!(d(0x4ea28c42), IrOp::NeonCmtst { vd: 2, vn: 2, vm: 2, elem_bytes: 4 }));
        assert!(matches!(d(0x4e0c1d40), IrOp::NeonInsGpr { vd: 0, rn: 10, dst: 1, elem_bytes: 4 }));
        assert!(matches!(d(0x6e042413), IrOp::NeonMovLane { vd: 19, vn: 0, dst: 0, src: 1, elem_bytes: 4 }));
        assert!(matches!(d(0x4cdf25f4), IrOp::NeonLd1Multi { vt: 20, count: 4, elem_bytes: 16, post: true, .. }));
        assert!(matches!(d(0x4ddfc180), IrOp::NeonLd1R { vt: 0, elem_bytes: 1, post: true, .. }));
        assert!(matches!(d(0x0f809020), IrOp::NeonFmulElem { vd: 0, vn: 1, vm: 0, lane: 0, elem_bytes: 4 }));
        assert!(matches!(d(0x0f1f8421), IrOp::NeonShrn { vd: 1, vn: 1, elem_bytes: 2, q: false, shift: 1, round: false }));
        assert!(matches!(d(0x0f1f8c21), IrOp::NeonShrn { vd: 1, vn: 1, elem_bytes: 2, q: false, shift: 1, round: true }));
        assert!(matches!(d(0x0f3f8c21), IrOp::NeonShrn { vd: 1, vn: 1, elem_bytes: 4, q: false, shift: 1, round: true }));
        assert!(matches!(d(0xf8b46820), IrOp::Nop));
        assert!(matches!(d(0x6ee71c40), IrOp::NeonBitwise { vd: 0, vn: 2, vm: 7, op: 5 }));
        assert!(matches!(d(0x4e031821), IrOp::NeonUzp { vd: 1, vn: 1, vm: 3, elem_bytes: 1, q: true, part: 1 }));
        assert!(matches!(d(0x4e431821), IrOp::NeonUzp { vd: 1, vn: 1, vm: 3, elem_bytes: 2, q: true, part: 1 }));
        assert!(matches!(d(0x4e035821), IrOp::NeonUzp { vd: 1, vn: 1, vm: 3, elem_bytes: 1, q: true, part: 2 }));
        // zip1 v2.2d, v2.2d, v3.2d; zip2 v2.4s, v2.4s, v3.4s
        assert!(matches!(d(0x4ec33842), IrOp::NeonZip { vd: 2, vn: 2, vm: 3, elem_bytes: 8, q: true, part: 1 }));
        assert!(matches!(d(0x4e837842), IrOp::NeonZip { vd: 2, vn: 2, vm: 3, elem_bytes: 4, q: true, part: 2 }));
        assert!(matches!(d(0x4fa698a5), IrOp::NeonFmulElem { vd: 5, vn: 5, vm: 6, lane: 3, elem_bytes: 4 }));
        assert!(matches!(d(0x4fc698a5), IrOp::NeonFmulElem { vd: 5, vn: 5, vm: 6, lane: 1, elem_bytes: 8 }));
        assert!(matches!(d(0x5e61d821), IrOp::FpScvtf { vd: 1, vn: 1, size: 8 }));
        assert!(matches!(d(0x1e60c01e), IrOp::Fabs { vd: 30, vn: 0, size: 8 }));
        assert!(matches!(d(0x1e6643dd), IrOp::Frint { vd: 29, vn: 30, size: 8, mode: 3 }));
        assert!(matches!(d(0x1e644020), IrOp::Frint { vd: 0, vn: 1, size: 8, mode: 4 }));
        assert!(matches!(d(0x1e654000), IrOp::Frint { vd: 0, vn: 0, size: 8, mode: 0 }));
        assert!(matches!(d(0x1e780028), IrOp::Fcvtzs { rd: 8, vn: 1, size: 8, wide: false, mode: 0 }));
        assert!(matches!(d(0x1e6901f7), IrOp::Fcvtus { rd: 23, vn: 15, size: 8, wide: false, mode: 2 }));
        assert!(matches!(d(0x7ee1bbff), IrOp::NeonFcvtzInt { vd: 31, vn: 31, elem_bytes: 8, q: true, scalar: true, unsigned: true }));
        assert!(matches!(d(0x9e6403c5), IrOp::Fcvtzs { rd: 5, vn: 30, wide: true, mode: 4, .. }));
        assert!(matches!(d(0x6e64fc42), IrOp::NeonFdiv { vd: 2, vn: 2, vm: 4, size: 8, q: true }));
        assert!(matches!(d(0x2e22fd08), IrOp::NeonFdiv { vd: 8, vn: 8, vm: 2, size: 4, q: false }));
        assert!(matches!(d(0x4e619842), IrOp::NeonFrint { vd: 2, vn: 2, size: 8 }));
        assert!(matches!(d(0x5e180443), IrOp::FmovFromLane { vd: 3, vn: 2, lane: 1, size: 8 }));
        match d(0x6f03f600) {
            IrOp::NeonFmovFpImm { vd: 0, bits, size: 8 } => assert_eq!(f64::from_bits(bits), 1.0),
            other => panic!("unexpected decode: {other:?}"),
        }
        assert!(matches!(d(0x0f002420), IrOp::NeonMovImm32 { vd: 0, imm32: 0x100, q: false }));
        assert!(matches!(d(0x1f4003e0), IrOp::Fmadd { vd: 0, vn: 31, vm: 0, va: 0, .. }),
            "FMADD must not be decoded as MOVI");
        assert!(matches!(d(0x0f00a420), IrOp::NeonMovImm16 { vd: 0, imm16: 0x100, q: false }));
        assert!(matches!(d(0x0f1f5400), IrOp::NeonShlImm { vd: 0, vn: 0, elem_bytes: 2, amount: 15 }));
        assert!(matches!(d(0x4c40a021), IrOp::NeonLd1Multi { vt: 1, count: 2, elem_bytes: 16, post: false, .. }));
        assert!(matches!(d(0x4c00a2e0), IrOp::NeonSt1Multi { vt: 0, count: 2, elem_bytes: 16, post: false, .. }));
        assert!(matches!(d(0x4c9fa2e0), IrOp::NeonSt1Multi { vt: 0, count: 2, elem_bytes: 16, post: true, .. }));
        assert!(matches!(d(0x4c0022e0), IrOp::NeonSt1Multi { vt: 0, count: 4, elem_bytes: 16, post: false, .. }));
        assert!(matches!(d(0x0c00a2e0), IrOp::NeonSt1Multi { vt: 0, count: 2, elem_bytes: 8, post: false, .. }));
        assert!(matches!(d(0x0c40a2e0), IrOp::NeonLd1Multi { vt: 0, count: 2, elem_bytes: 8, post: false, .. }));
        assert!(matches!(d(0x6e638280), IrOp::NeonUmlal { vd: 0, vn: 20, vm: 3, elem_bytes: 2, high: true, sub: false, acc: true }));
        assert!(matches!(d(0x0ea0bc20), IrOp::NeonAddpB { vd: 0, vn: 1, vm: 0, lanes: 2 }));
        assert!(matches!(d(0x2ea1c001), IrOp::NeonUmlal { vd: 1, vn: 0, vm: 1, elem_bytes: 4, high: false, sub: false, acc: false }));
        assert!(matches!(d(0x6f510421), IrOp::NeonVshrImm { vd: 1, vn: 1, elem_bytes: 8, amount: 47 }));
        assert!(matches!(d(0x6f280402), IrOp::NeonVshrImm { vd: 2, vn: 0, elem_bytes: 4, amount: 24 }));
        assert!(matches!(d(0x0ea12821), IrOp::NeonXtn { vd: 1, vn: 1, elem_bytes: 4, high: false }));
        assert!(matches!(d(0x0420e3e8), IrOp::CntB { rd: 8 }));
        assert!(matches!(d(0x38e86a6a), IrOp::LoadS32RegOff { rt: 10, base: 19, index: 8, size: 1, .. }));
    }

    #[test]
    fn madd_is_decoded() {
        assert!(matches!(
            d(0x9b17_6eca),
            IrOp::Madd { rd: 10, rn: 22, rm: 23, ra: 27, sf: true, sub: false }
        ));
    }

    #[test]
    fn msub_is_not_decoded_as_madd() {
        assert!(matches!(
            d(0x1b03_e800), // msub w0, w0, w3, w26
            IrOp::Madd { rd: 0, rn: 0, rm: 3, ra: 26, sf: false, sub: true }
        ));
        assert!(matches!(
            d(0x1b03_6800), // madd w0, w0, w3, w26
            IrOp::Madd { rd: 0, rn: 0, rm: 3, ra: 26, sf: false, sub: false }
        ));
    }

    #[test]
    fn widening_and_high_multiplies_are_distinguished() {
        // The Ra=31 slot of the MADD family encodes both 32x32->64
        // UMULL/SMULL and full-width UMULH/SMULH. Confusing them made ld.so
        // compute a zero-sized dynamic alloca and clobber its saved frame.
        assert!(matches!(
            d(0x9ba2_7c20), // umull x0, w1, w2
            IrOp::MulWide { rd: 0, rn: 1, rm: 2, signed: false }
        ));
        assert!(matches!(
            d(0x9b22_7c20), // smull x0, w1, w2
            IrOp::MulWide { rd: 0, rn: 1, rm: 2, signed: true }
        ));
        assert!(matches!(
            d(0x9bc2_7c20), // umulh x0, x1, x2
            IrOp::MulHigh { rd: 0, rn: 1, rm: 2, signed: false, wide: true }
        ));
        assert!(matches!(
            d(0x9b42_7c20), // smulh x0, x1, x2
            IrOp::MulHigh { rd: 0, rn: 1, rm: 2, signed: true, wide: true }
        ));
        assert!(matches!(
            d(0x9b00_7e73), // mul x19, x19, x0 (Ra = XZR, no widening)
            IrOp::Madd { rd: 19, rn: 19, rm: 0, ra: 31, sf: true, sub: false }
        ));
    }

    #[test]
    fn neon_unsigned_minmax_decodes() {
        assert!(matches!(
            d(0x2ebd67ff),
            IrOp::NeonUmax { vd: 31, vn: 31, vm: 29, elem_bytes: 4 }
        ));
        assert!(matches!(
            d(0x6ea26c20),
            IrOp::NeonUmin { vd: 0, vn: 1, vm: 2, elem_bytes: 4 }
        ));
    }

    #[test]
    fn movi_word_msl_decodes() {
        assert!(matches!(
            d(0x0f07c7fe),
            IrOp::NeonMovImmWord { vd: 30, value: 0x0000_ffff, q: false }
        ));
    }

    #[test]
    fn ld1_lane_halfword_decodes() {
        assert!(matches!(
            d(0x0d405000),
            IrOp::NeonLd1Lane { vt: 0, base: 0, index: 2, elem_bytes: 2, post: false }
        ));
        assert!(matches!(
            d(0x0ddf5000),
            IrOp::NeonLd1Lane { vt: 0, base: 0, index: 2, elem_bytes: 2, post: true }
        ));
    }

    #[test]
    fn q0_vector_add_decodes() {
        assert!(matches!(
            d(0x0ea18400),
            IrOp::NeonAdd { vd: 0, vn: 0, vm: 1, lanes: 2, .. }
        ));
    }

    #[test]
    fn sshl_decodes() {
        assert!(matches!(
            d(0x4ee24400),
            IrOp::NeonUshl { vd: 0, vn: 0, vm: 2, elem_bytes: 8, signed: true }
        ));
        assert!(matches!(
            d(0x6ea24400),
            IrOp::NeonUshl { vd: 0, vn: 0, vm: 2, elem_bytes: 4, signed: false }
        ));
    }

    #[test]
    fn ldursh_decodes_as_s32_load() {
        assert!(matches!(
            d(0x78dfe084),
            IrOp::LoadS32 { rt: 4, base: 4, disp: -2, size: 2 }
        ));
    }

    #[test]
    fn fsqrt_decodes() {
        assert!(matches!(
            d(0x1e61c040),
            IrOp::Fsqrt { vd: 0, vn: 2, size: 8 }
        ));
    }

    #[test]
    fn fmla_by_element_decodes() {
        assert!(matches!(
            d(0x4fc210a1),
            IrOp::NeonFmlaElem { vd: 1, vn: 5, vm: 2, lane: 0, elem_bytes: 8, sub: false }
        ));
        assert!(matches!(
            d(0x4fa218a1),
            IrOp::NeonFmlaElem { vd: 1, vn: 5, vm: 2, lane: 3, elem_bytes: 4, sub: false }
        ), "{:?}", d(0x4fa218a1));
        assert!(matches!(
            d(0x4fc250a1),
            IrOp::NeonFmlaElem { vd: 1, vn: 5, vm: 2, lane: 0, elem_bytes: 8, sub: true }
        ));
    }

    #[test]
    fn tbl_decodes_table_length_and_extend() {
        assert!(matches!(
            d(0x0e030000),
            IrOp::NeonTbl { vd: 0, vn: 0, vm: 3, tables: 1, elem_bytes: 8, extend: false }
        ));
        assert!(matches!(
            d(0x4e033000),
            IrOp::NeonTbl { vd: 0, vn: 0, vm: 3, tables: 2, elem_bytes: 16, extend: true }
        ));
    }

    #[test]
    fn scalar_shl_and_st2_decode() {
        assert!(matches!(
            d(0x5f445400),
            IrOp::ScalarShlImm { vd: 0, vn: 0, amount: 4 }
        ), "{:?}", d(0x5f445400));
        assert!(matches!(
            d(0x4c00833e),
            IrOp::NeonSt1Multi { vt: 30, count: 2, elem_bytes: 16, post: false, .. }
        ));
        assert!(matches!(
            d(0x4c9f8320),
            IrOp::NeonSt1Multi { vt: 0, count: 2, elem_bytes: 16, post: true, .. }
        ));
    }

    #[test]
    fn fixed_point_conversions_decode() {
        assert!(matches!(
            d(0x1e58e862),
            IrOp::FcvtzFixed { rd: 2, vn: 3, src64: true, wide: false, unsigned: false, fbits: 6 }
        ));
        assert!(matches!(
            d(0x1e19e862),
            IrOp::FcvtzFixed { rd: 2, vn: 3, src64: false, wide: false, unsigned: true, fbits: 6 }
        ));
        assert!(matches!(
            d(0x1e42e862),
            IrOp::ScvtfFixed { vd: 2, rn: 3, src64: false, dst64: true, unsigned: false, fbits: 6 }
        ));
        assert!(matches!(
            d(0x9e43e862),
            IrOp::ScvtfFixed { vd: 2, rn: 3, src64: true, dst64: true, unsigned: true, fbits: 6 }
        ));
    }

    #[test]
    fn fccmp_decodes_condition_and_fallback_nzcv() {
        assert!(matches!(
            d(0x1e6f05c0),
            IrOp::Fccmp { vn: 14, vm: 15, cond: Cond::Eq, size: 8, nzcv: 0 }
        ));
        assert!(matches!(
            d(0x1e24b46a),
            IrOp::Fccmp { vn: 3, vm: 4, cond: Cond::Lt, size: 4, nzcv: 10 }
        ));
    }

    #[test]
    fn scalar_fcvt_between_single_and_double() {
        assert!(matches!(
            d(0x1e22c3de),
            IrOp::FcvtScalar { vd: 30, vn: 30, from_bytes: 4, to_bytes: 8 }
        ), "{:?}", d(0x1e22c3de));
        assert!(matches!(
            d(0x1e624020),
            IrOp::FcvtScalar { vd: 0, vn: 1, from_bytes: 8, to_bytes: 4 }
        ));
    }

    #[test]
    fn vector_and_is_not_mvn() {
        assert!(matches!(
            d(0x0e291c00),
            IrOp::NeonBitwise { vd: 0, vn: 0, vm: 9, op: 0 }
        ), "{:?}", d(0x0e291c00));
        assert!(matches!(d(0x2e205820), IrOp::NeonMvn8 { vd: 0, vn: 1 }));
        assert!(matches!(d(0x6e205820), IrOp::NeonMvn8 { vd: 0, vn: 1 } | IrOp::NeonMvn16 { vd: 0, vn: 1 }));
    }

    #[test]
    fn bfi_wide_field_is_not_bfxil() {
        // bfi x3, x26, #12, #52 from the PineconeMC payload: immr=52, imms=51.
        let op = d(0xb374cf43);
        assert!(matches!(
            op,
            IrOp::Bfi { rd: 3, rn: 26, lsb: 12, width: 52, sf: true }
        ), "{op:?}");
    }

    #[test]
    fn bfxil_field_width_is_not_to_top_of_register() {
        // bfxil x0, x1, #8, #16: immr=8, imms=23.
        let op = d(0xb3485c20);
        assert!(matches!(
            op,
            IrOp::Bfxil { rd: 0, rn: 1, lsb: 8, width: 16, wide: true }
        ), "{op:?}");
    }

    #[test]
    fn bfxil_is_decoded() {
        // 0x33007808 = bfxil w8, w0, #0, #31 (seen in Bionic startup).
        assert!(matches!(
            d(0x3300_7808),
            IrOp::Bfi { rd: 8, rn: 0, lsb: 0, width: 31, sf: false }
        ));
    }

    #[test]
    fn cmn_register_is_negated_cmp() {
        // `cmn x1, x2` and `cmn x1, x2, lsl #3` must set flags from Rn + Rm,
        // not Rn - Rm. The register-form op bit (30) selects CMN.
        assert!(matches!(
            d(0xab02_003f),
            IrOp::Cmp { rn: 1, rm: 2, negate: true, .. }
        ));
        assert!(matches!(
            d(0xab02_0c3f),
            IrOp::Cmp { rn: 1, rm: 2, negate: true, amount: 3, .. }
        ));
    }

    #[test]
    fn neon_cnt_and_addv_are_decoded() {
        assert!(matches!(d(0x0e20_5bff), IrOp::NeonCnt { vd: 31, vn: 31, elem_bytes: 8 }));
        assert!(matches!(d(0x4e200800), IrOp::NeonRev { vd: 0, vn: 0, kind: 0, size: 0, q: true }));
        assert!(matches!(d(0x4e600841), IrOp::NeonRev { vd: 1, vn: 2, kind: 0, size: 1, q: true }));
        assert!(matches!(d(0x4ea00883), IrOp::NeonRev { vd: 3, vn: 4, kind: 0, size: 2, q: true }));
        assert!(matches!(d(0x6e2008c5), IrOp::NeonRev { vd: 5, vn: 6, kind: 1, size: 0, q: true }));
        assert!(matches!(d(0x4e201949), IrOp::NeonRev { vd: 9, vn: 10, kind: 2, size: 0, q: true }));
        assert!(matches!(d(0x0e20098b), IrOp::NeonRev { vd: 11, vn: 12, kind: 0, size: 0, q: false }));
        assert!(matches!(d(0x0e31_bbff), IrOp::NeonAddvB { vd: 31, vn: 31, elem_bytes: 8 }));
        assert!(matches!(d(0xf202_e465), IrOp::AndImm { rd: 5, rn: 3, imm: 0xcccc_cccc_cccc_cccc, .. }));
        assert!(matches!(d(0x6f07_9604), IrOp::NeonLogImm { vd: 4, imm8: 0xf0, cmode: 9, q: true, bic: true }));
        assert!(matches!(d(0x0f003600), IrOp::NeonLogImm { vd: 0, imm8: 0x10, cmode: 3, q: false, bic: false }));
        assert!(matches!(d(0x4cdf_7041), IrOp::NeonLoadPost { vt: 1, base: 2, disp: 16, size: 16 }));
        assert!(matches!(d(0x6e22_a445), IrOp::NeonUmaxp { vd: 5, vn: 2, vm: 2, lanes: 16 }));
        assert!(matches!(d(0x6e22_ac45), IrOp::NeonUminp { vd: 5, vn: 2, vm: 2, lanes: 16 }));
        assert!(matches!(d(0x4e22_bc45), IrOp::NeonAddpB { vd: 5, vn: 2, vm: 2, lanes: 16 }));
        assert!(matches!(d(0x6f00_b5e2), IrOp::NeonLogImm { vd: 2, imm8: 0xf, cmode: 11, bic: true, .. }));
    }

    #[test]
    fn fmov_gpr_to_vector_is_decoded() {
        assert!(matches!(d(0x9e67_001f), IrOp::FmovFromGpr { vd: 31, rn: 0, wide: true }));
        assert!(matches!(d(0x1e27_001f), IrOp::FmovFromGpr { vd: 31, rn: 0, wide: false }));
        assert!(matches!(d(0x1e26_03e0), IrOp::FmovToGpr { rd: 0, vn: 31, wide: false }));
    }

    #[test]
    fn neg_uses_xzr_not_sp() {
        // `neg x8, x8` is SUB (shifted register) with Rn=31 == XZR. Encoding
        // 31 as SP turned the mask computation into `sp - x8` and broke the
        // AArch64 loader's page-aligned mmap hint for libc.so.6.
        assert!(matches!(
            d(0xcb08_03e8),
            IrOp::SubReg { rd: 8, rn: 31, rm: 8, .. }
        ));
    }

    #[test]
    fn ccmp_register_form_is_not_decoded_as_immediate() {
        // glibc's ELF header check uses `ccmp x0, x1, #4, ne`. The form
        // selector is bit 11; treating Rm as imm5 compared the magic against
        // #1 and rejected every AArch64 shared object with "invalid ELF
        // header". CCMN (op=0) shares the encoding with a negated operand.
        assert!(matches!(
            d(0xfa41_1004),
            IrOp::CcmpReg { rn: 0, rm: 1, nzcv: 4, cond: Cond::Ne, wide: true, negate: false }
        ));
        assert!(matches!(
            d(0xba41_1004),
            IrOp::CcmpReg { rn: 0, rm: 1, nzcv: 4, cond: Cond::Ne, wide: true, negate: true }
        ));
        assert!(matches!(
            d(0xfa41_1804),
            IrOp::CcmpImm { rn: 0, imm: 1, nzcv: 4, cond: Cond::Ne, wide: true, negate: false }
        ));
    }

    #[test]
    fn stur_d_is_decoded() {
        assert!(matches!(
            d(0xfc1d_03a1),
            IrOp::NeonStore { vt: 1, base: 29, disp: -48, size: 8, .. }
        ));
    }

    #[test]
    fn literal_loads_resolve_pc_relative_target() {
        // The fixture lit.S places the literal pool at .+0x20 and loads it
        // from consecutive instructions. Each instruction resolves the same
        // absolute address relative to its own PC.
        fn at(off: u64) -> u64 {
            PC + 0x20 - off
        }
        assert!(matches!(
            d(0x1c000113),
            IrOp::NeonLoadLiteral { vt: 19, target, size: 4 } if target == at(0)
        ));
        assert!(matches!(
            d(0x5c0000e3),
            IrOp::NeonLoadLiteral { vt: 3, target, size: 8 } if target == at(4)
        ));
        assert!(matches!(
            d(0x9c0000c4),
            IrOp::NeonLoadLiteral { vt: 4, target, size: 16 } if target == at(8)
        ));
        assert!(matches!(
            d(0x180000a5),
            IrOp::LoadLiteral { rt: 5, target, size: 4, signed: false }
                if target == at(0xc)
        ));
        assert!(matches!(
            d(0x58000086),
            IrOp::LoadLiteral { rt: 6, target, size: 8, signed: false }
                if target == at(0x10)
        ));
        assert!(matches!(
            d(0x98000067),
            IrOp::LoadLiteral { rt: 7, target, size: 4, signed: true }
                if target == at(0x14)
        ));
        assert!(matches!(d(0xd8000040), IrOp::Nop));
        // The word from the wedged Render thread: negative imm19, s19.
        assert!(matches!(
            d(0x1cffe793),
            IrOp::NeonLoadLiteral { vt: 19, target, size: 4 }
                if target == PC.wrapping_sub(0x310)
        ));
    }

    #[test]
    fn vector_memory_forms() {        assert!(matches!(d(0x3d800000), IrOp::NeonStore { vt: 0, base: 0, disp: 0, size: 16, .. }));
        assert!(matches!(d(0xad010060), IrOp::NeonStorePair { mode: 0, .. }));
        assert!(matches!(d(0xadbf0460), IrOp::NeonStorePair { mode: 1, .. }));
        assert!(matches!(d(0xac810460), IrOp::NeonStorePair { mode: 2, .. }));
        assert!(matches!(d(0xd503201f), IrOp::Nop));
        assert!(matches!(d(0x7a402820), IrOp::CcmpImm { cond: Cond::Cs, nzcv: 0, .. }));
        assert!(matches!(
            d(0xf8627a63),
            IrOp::LoadRegOff { rt: 3, base: 19, index: 2, size: 8, extend: 0, amount: 3, .. }
        ));
        assert!(matches!(
            d(0xf8337881),
            IrOp::StoreRegOff { rt: 1, base: 4, index: 19, size: 8, extend: 0, amount: 3 }
        ));
    }

    #[test]
    fn golden_atomics_and_system() {
        assert!(matches!(d(0xc85ffc20), IrOp::Ldxr { rt: 0, base: 1, acquire: true, size: 8 }));
        assert!(matches!(d(0xc85f7c20), IrOp::Ldxr { rt: 0, base: 1, acquire: false, size: 8 }));
        assert!(matches!(d(0xc800fc41), IrOp::Stxr { rs: 0, rt: 1, base: 2, release: true, size: 8 }));
        assert!(matches!(d(0xc8007c41), IrOp::Stxr { rs: 0, rt: 1, base: 2, release: false, size: 8 }));
        // LDAR/STLR (Rs=31, o2=1) are plain loads/stores, not exclusive ones.
        assert!(matches!(d(0xc8dffe88), IrOp::Ldar { rt: 8, base: 20, size: 8 }));
        assert!(matches!(d(0xc89ffd34), IrOp::Stlr { rt: 20, base: 9, size: 8 }));
        assert!(matches!(d(0x4e080d00), IrOp::NeonDup { vd: 0, rn: 8, elem_bytes: 8 }));
        assert!(matches!(d(0x4e081ec0), IrOp::NeonInsGpr { vd: 0, rn: 22, dst: 0, elem_bytes: 8 }));
        assert!(matches!(d(0xdac00108), IrOp::Rbit { rd: 8, rn: 8, wide: true }));
        assert!(matches!(d(0x6e213c62), IrOp::NeonCmp { vd: 2, vn: 3, vm: 1, lanes: 16, kind: 3, signed: false }), "{:?}", d(0x6e213c62));
        assert!(matches!(d(0xdac00c08), IrOp::Rev { rd: 8, rn: 0, kind: 0, wide: true }));
        assert!(matches!(d(0xc800fc41), IrOp::Stxr { rs: 0, rt: 1, base: 2, release: true, size: 8 }));
        // 32-bit variants must not write eight bytes of the mutex word.
        assert!(matches!(d(0x885f7c20), IrOp::Ldxr { rt: 0, base: 1, size: 4, .. }));
        assert!(matches!(d(0x88007c22), IrOp::Stxr { rt: 2, base: 1, size: 4, .. }));
        assert!(matches!(d(0xc8a07c41), IrOp::Cas { rs: 0, rt: 1, base: 2, size: 8 }));
        assert!(matches!(d(0xc8e07c41), IrOp::Cas { rs: 0, rt: 1, base: 2, size: 8 }));
        assert!(matches!(d(0xc8a0fc41), IrOp::Cas { rs: 0, rt: 1, base: 2, size: 8 }));
        assert!(matches!(d(0xd4024681), IrOp::Svc { imm: 0x1234 }));
        assert!(matches!(d(0xd53bd040), IrOp::Mrs { rt: 0, sysreg: SysReg::TpidrEl0 }));
        assert!(matches!(d(0xd53bd060), IrOp::Mrs { rt: 0, sysreg: SysReg::TpidrroEl0 }));
        assert!(matches!(d(0xd53be040), IrOp::Mrs { rt: 0, sysreg: SysReg::CntvctEl0 }));
        assert!(matches!(d(0xd53be000), IrOp::Mrs { rt: 0, sysreg: SysReg::CntfrqEl0 }));
        assert!(matches!(d(0xd53b0020), IrOp::Mrs { rt: 0, sysreg: SysReg::CtrEl0 }));
        assert!(matches!(d(0xd53b4200), IrOp::Mrs { rt: 0, sysreg: SysReg::Nzcv }));
        assert!(matches!(d(0xd53b4400), IrOp::Mrs { rt: 0, sysreg: SysReg::Fpcr }));
        assert!(matches!(d(0xd53b4420), IrOp::Mrs { rt: 0, sysreg: SysReg::Fpsr }));
        assert!(matches!(d(0xd53b00e5), IrOp::Mrs { rt: 5, sysreg: SysReg::DczidEl0 }));
        assert!(matches!(d(0xd50b7423), IrOp::DcZva { rn: 3 }));
        assert!(matches!(d(0xd51bd040), IrOp::Msr { sysreg: SysReg::TpidrEl0, rn: 0 }));
        assert!(matches!(d(0xd51b4200), IrOp::Msr { sysreg: SysReg::Nzcv, rn: 0 }));
        assert!(matches!(d(0xd5033bbf), IrOp::Barrier { kind: BarrierKind::DmbIsh }));
        assert!(matches!(d(0xd5033abf), IrOp::Barrier { kind: BarrierKind::DmbIshSt }));
        assert!(matches!(d(0xd50339bf), IrOp::Barrier { kind: BarrierKind::DmbIshLd }));
        assert!(matches!(d(0xd5033fbf), IrOp::Barrier { kind: BarrierKind::DmbSy }));
        assert!(matches!(d(0xd5033f9f), IrOp::Barrier { kind: BarrierKind::DsbSy }));
        assert!(matches!(d(0xd5033b9f), IrOp::Barrier { kind: BarrierKind::DsbSy }));
        assert!(matches!(d(0xd5033fdf), IrOp::Barrier { kind: BarrierKind::Isb }));
        assert!(matches!(d(0xd4200000), IrOp::Brk { imm: 0 }));
        assert!(matches!(d(0xd4400000), IrOp::Hlt { imm: 0 }));
        // DCPS1 is undefined at EL0. HotSpot marks a deopt-on-return with
        // dcps1 #0x6f00, a not-entrant entry with #0xdead and stop with
        // #0xdeae; all three must reach the guest as SIGILL at this PC.
        assert!(matches!(d(0xd4ade001), IrOp::Signal { signo: 4 }));
        assert!(matches!(d(0xd4bbd5a1), IrOp::Signal { signo: 4 }));
        assert!(matches!(d(0xd4bbd5c1), IrOp::Signal { signo: 4 }));
        assert!(matches!(d(0xd4a00002), IrOp::Signal { signo: 4 }));
        assert!(matches!(d(0xd4a00003), IrOp::Signal { signo: 4 }));
    }

    #[test]
    fn movi_zero_all_layouts() {
        // Encodings produced by llvm-mc for movi Vd.<T>, #0.
        for word in [
            0x6f00_e400, // movi v0.2d, #0
            0x4f00_e400, // movi v0.16b, #0
            0x0f00_e400, // movi v0.8b, #0
            0x4f00_8400, // movi v0.8h, #0
            0x0f00_8400, // movi v0.4h, #0
            0x4f00_0400, // movi v0.4s, #0
            0x0f00_0400, // movi v0.2s, #0
        ] {
            assert!(matches!(d(word), IrOp::NeonZero { vd: 0 }), "{word:#x}");
        }
        // A non-zero immediate must not be misclassified as zero.
        assert!(!matches!(d(0x6f00_e420), IrOp::NeonZero { .. }));
    }

    #[test]
    fn golden_neon() {
        assert!(matches!(d(0x5ee28421), IrOp::NeonAddScalar64 { vd: 1, vn: 1, vm: 2, sub: false }));
        assert!(matches!(d(0x7ee28421), IrOp::NeonAddScalar64 { vd: 1, vn: 1, vm: 2, sub: true }));
        assert!(matches!(d(0x4e22d420), IrOp::NeonAdd { vd: 0, vn: 1, vm: 2, lanes: 4, .. }));  // fadd 4s
        assert!(matches!(d(0x4e62d420), IrOp::NeonAdd { vd: 0, vn: 1, vm: 2, lanes: 2, .. }));  // fadd 2d
        assert!(matches!(d(0x4ea2d420), IrOp::NeonSub { vd: 0, vn: 1, vm: 2, lanes: 4, .. }));  // fsub 4s
        assert!(matches!(d(0x4ee2d420), IrOp::NeonSub { vd: 0, vn: 1, vm: 2, lanes: 2, .. }));  // fsub 2d
        assert!(matches!(d(0x6e22dc20), IrOp::NeonMul { vd: 0, vn: 1, vm: 2, lanes: 4, .. }));  // fmul 4s
        assert!(matches!(d(0x6e62dc20), IrOp::NeonMul { vd: 0, vn: 1, vm: 2, lanes: 2, .. }));  // fmul 2d
        assert!(matches!(d(0x4e22cc20), IrOp::NeonFmla { vd: 0, vn: 1, vm: 2, lanes: 4, .. })); // fmla 4s
        assert!(matches!(d(0x6f3ffc21), IrOp::NeonFcvtzFixed { vd: 1, vn: 1, elem_bytes: 4, q: true, unsigned: true, fbits: 1 }));
        assert!(matches!(d(0x4f3fe421), IrOp::NeonScvtfFixed { vd: 1, vn: 1, elem_bytes: 4, q: true, unsigned: false, fbits: 1 }));
        assert!(matches!(d(0x6e21d863), IrOp::NeonIntToFp { vd: 3, vn: 3, elem_bytes: 4, q: true, unsigned: true }));
        assert!(matches!(d(0x4e61d863), IrOp::NeonIntToFp { vd: 3, vn: 3, elem_bytes: 8, q: true, unsigned: false }));
        assert!(matches!(d(0x4ea1da26), IrOp::NeonRecipEstimate { vd: 6, vn: 17, elem_bytes: 4, q: true, rsqrt: false }));
        assert!(matches!(d(0x6ea1d8d1), IrOp::NeonRecipEstimate { vd: 17, vn: 6, elem_bytes: 4, q: true, rsqrt: true }));
        assert!(matches!(d(0x4e26fe31), IrOp::NeonRecipStep { vd: 17, vn: 17, vm: 6, elem_bytes: 4, q: true, rsqrts: false }));
        assert!(matches!(d(0x4e66fe31), IrOp::NeonRecipStep { vd: 17, vn: 17, vm: 6, elem_bytes: 8, q: true, rsqrts: false }));
        assert!(matches!(d(0x4ea6fe31), IrOp::NeonRecipStep { vd: 17, vn: 17, vm: 6, elem_bytes: 4, q: true, rsqrts: true }));
        assert!(matches!(d(0x4e62cc20), IrOp::NeonFmla { vd: 0, vn: 1, vm: 2, lanes: 2, .. })); // fmla 2d
        assert!(matches!(d(0x4ea28420), IrOp::NeonAdd { vd: 0, vn: 1, vm: 2, lanes: 4, .. }));  // add 4s
        assert!(matches!(d(0x4ee28420), IrOp::NeonAdd { vd: 0, vn: 1, vm: 2, lanes: 2, .. }));  // add 2d
        assert!(matches!(d(0x4e228420), IrOp::NeonAdd { vd: 0, vn: 1, vm: 2, lanes: 16, .. })); // add 16b
        assert!(matches!(d(0x6ea28420), IrOp::NeonSub { vd: 0, vn: 1, vm: 2, lanes: 4, .. }));  // sub 4s
        assert!(matches!(d(0x6ee28420), IrOp::NeonSub { vd: 0, vn: 1, vm: 2, lanes: 2, .. }));  // sub 2d
        assert!(matches!(d(0x6e228420), IrOp::NeonSub { vd: 0, vn: 1, vm: 2, lanes: 16, .. })); // sub 16b
        assert!(matches!(d(0x4e229c20), IrOp::NeonMul { vd: 0, vn: 1, vm: 2, lanes: 16, .. })); // mul 16b
        assert!(matches!(d(0x4ea29c20), IrOp::NeonMul { vd: 0, vn: 1, vm: 2, lanes: 4, .. }));  // mul 4s
        assert!(matches!(d(0x4e020020), IrOp::NeonTbl { vd: 0, vn: 1, vm: 2, tables: 1, .. }));
        assert!(matches!(d(0x4e032020), IrOp::NeonTbl { vd: 0, vn: 1, vm: 3, tables: 2, .. }));
        assert!(matches!(d(0x4c407020), IrOp::NeonLoad { vt: 0, base: 1, disp: 0, size: 16, .. }));
        assert!(matches!(d(0x4c407820), IrOp::NeonLoad { vt: 0, base: 1, disp: 0, size: 16, .. }));
        assert!(matches!(d(0x0c407020), IrOp::NeonLoad { vt: 0, base: 1, disp: 0, size: 8, .. }));
        assert!(matches!(d(0x4c007020), IrOp::NeonStore { vt: 0, base: 1, disp: 0, size: 16, .. }));
        assert!(matches!(d(0x4cdf7020), IrOp::NeonLoadPost { vt: 0, base: 1, disp: 16, size: 16 })); // post-index
    }

    #[test]
    fn raw_fallback() {
        // UDF and other unrecognised words must never fail decoding.
        assert!(matches!(d(0x0000_0000), IrOp::Raw(0)));
        assert!(matches!(d(0xffff_ffff), IrOp::Raw(0xffff_ffff)));
        assert!(matches!(d(0xd503_201f), IrOp::Nop)); // NOP is a real no-op
    }

    #[test]
    fn flag_dce_removes_dead_cmp_and_clears_dead_writer() {
        // cmp writes flags, subs overwrites them, b.eq consumes the last ones.
        // The `cmp` result is dead -> the pure Cmp op is dropped; `subs` is
        // live -> its flags stay enabled.
        let bytes = [
            0x3f, 0x00, 0x02, 0xeb, // cmp x1, x2
            0x20, 0x40, 0x00, 0xf1, // subs x0, x1, #16
            0x00, 0x00, 0x00, 0x54, // b.eq +0
        ];
        let block = decode_block(&bytes, PC, 16);
        assert_eq!(block.ops.len(), 2);
        assert!(matches!(&block.ops[0], IrOp::SubImm { flags, .. } if flags.flags_written));
        assert!(matches!(&block.ops[1], IrOp::BCond { cond: Cond::Eq, .. }));
        assert_eq!(block.pc_map.len(), 2);
        assert_eq!(block.pc_map[0], (1, PC + 4));
        assert_eq!(block.pc_map[1], (2, PC + 8));
    }

    #[test]
    fn flag_dce_keeps_flags_before_conditional_exit() {
        // cmp x2,#0 ; cbnz x2,target ; cmp x3,#1 ; b.eq +0 ; ret
        // The second cmp is live for b.eq, but the first one must also stay:
        // when cbnz is taken, the target block reads the flags from cmp x2.
        let bytes = [
            0x5f, 0x00, 0x00, 0xf1,
            0x22, 0x00, 0x00, 0xb5,
            0x3f, 0x04, 0x00, 0xf1,
            0x00, 0x00, 0x00, 0x54,
            0xc0, 0x03, 0x5f, 0xd6,
        ];
        let block = decode_block(&bytes, PC, 16);
        assert!(matches!(&block.ops[0], IrOp::SubImm { flags, .. } if flags.flags_written));
        assert!(matches!(&block.ops[1], IrOp::CBz { .. }));
    }

    #[test]
    fn flag_dce_clears_dead_adds_flags() {
        let mut ops = vec![
            IrOp::AddImm { rd: 0, rn: 1, imm: 1, flags: flags_set(false), wide: true },
            IrOp::SubImm { rd: 2, rn: 3, imm: 2, flags: flags_set(true), wide: true },
            IrOp::Br { target: PC },
        ];
        let mut map = vec![(0, PC), (1, PC + 4), (2, PC + 8)];
        eliminate_dead_flags(&mut ops, &mut map);
        match &ops[0] {
            IrOp::AddImm { flags, .. } => assert!(!flags.flags_written),
            _ => panic!("expected AddImm"),
        }
        match &ops[1] {
            // The final Br transfers control away; NZCV escapes to the
            // successor block, so this writer is now live.
            IrOp::SubImm { flags, .. } => assert!(flags.flags_written),
            _ => panic!("expected SubImm"),
        }
        assert_eq!(map.len(), 3);
    }

    #[test]
    fn flag_dce_keeps_live_writer() {
        let mut ops = vec![
            IrOp::SubImm { rd: 0, rn: 1, imm: 8, flags: flags_set(true), wide: true },
            IrOp::BCond { cond: Cond::Eq, target: PC },
        ];
        let mut map = vec![(0, PC), (1, PC + 4)];
        eliminate_dead_flags(&mut ops, &mut map);
        match &ops[0] {
            IrOp::SubImm { flags, .. } => {
                assert!(flags.flags_written);
                assert!(flags.carry_inverted);
            }
            _ => panic!("expected SubImm"),
        }
    }

    #[test]
    fn decode_block_superblock_and_terminators() {
        // A conditional branch is not a terminator; B is.
        let bytes = [
            0x00, 0x00, 0x00, 0x54, // b.eq +0 (fall through)
            0x20, 0x40, 0x00, 0x91, // add x0, x1, #16
            0x00, 0x00, 0x00, 0x14, // b +0 (terminator)
            0xff, 0xff, 0xff, 0xff, // must not be decoded
        ];
        let block = decode_block(&bytes, PC, 16);
        assert_eq!(block.ops.len(), 3);
        assert!(matches!(block.ops[0], IrOp::BCond { .. }));
        assert!(matches!(block.ops[2], IrOp::Br { target } if target == PC + 8));
        assert_eq!(block.pc_start, PC);
        assert_eq!(block.guest_pages, vec![PC & !0xFFF]);
        assert_eq!(block.hash[0] != 0 || block.hash[1] != 0, true);
    }
}

#[cfg(test)]
mod ld1_lane_tests {
    use super::*;
    #[test]
    fn decodes_ld1_single_lane_d() {
        assert!(matches!(decode_one(0x4d40_8604, 0),
            IrOp::NeonLd1Lane { vt: 4, base: 16, index: 1, elem_bytes: 8, .. }));
    }
}

#[cfg(test)]
mod uv_tty_reset_mode_tests {
    use super::*;

    #[test]
    fn sigaction_return_block_decodes_call_target() {
        // 0x1831e5c..0x1831e64 from libuv: adrp/add/bl into the GOT loader.
        let a = decode_one(0xf000_1500, 0x1831_e5c);
        assert!(matches!(a, IrOp::Adr { rd: 0, target: 0x01ad_4000 }), "{a:?}");
        let b = decode_one(0x912d_0000, 0x1831_e60);
        assert!(matches!(b, IrOp::AddImm { rd: 0, rn: 0, imm: 0xb40, .. }), "{b:?}");
        let c = decode_one(0x9400_000f, 0x1831_e64);
        assert!(matches!(c, IrOp::Bl { target: 0x1831_ea0 }), "{c:?}");
    }
}

#[cfg(test)]
mod tcgetattr_plt_tests {
    use super::*;

    #[test]
    fn tcgetattr_plt_got_loader_decodes() {
        let a = decode_one(0xf000_0270, 0x6821_a00);
        assert!(matches!(a, IrOp::Adr { rd: 16, target: 0x0687_0000 }), "{a:?}");
        let b = decode_one(0xf945_0611, 0x6821_a04);
        assert!(matches!(b, IrOp::Load { rt: 17, base: 16, disp: 0xa08, size: 8, signed: false }), "{b:?}");
        let c = decode_one(0xd61f_0220, 0x6821_a0c);
        assert!(matches!(c, IrOp::BR { rn: 17 }), "{c:?}");
    }
}

#[cfg(test)]
mod mops_tests {
    use super::*;

    #[test]
    fn mops_copy_and_whilelo_decode() {
        assert!(matches!(decode_mops(0x1901_0443),
            Some(IrOp::Cpyfp { dst: 3, src: 1, count: 2 })));
        // cpyp: same operands as cpyfp with bit 24 set (glibc Memcpy.S).
        assert!(matches!(decode_mops(0x1d01_0443),
            Some(IrOp::Cpyfp { dst: 3, src: 1, count: 2 })));
        assert!(matches!(decode_mops(0x1981_0443), Some(IrOp::Nop)));
        // setm/sete continue a setp sequence; only setp fills.
        assert!(matches!(decode_mops(0x19c1_0443), Some(IrOp::Setm { .. })));
        assert!(matches!(decode_mops(0x19c1_4443), Some(IrOp::Nop)));
        assert!(matches!(decode_mops(0x19c1_8443), Some(IrOp::Nop)));
        assert!(matches!(decode_sve_predicate(0x2522_1fe0),
            Some(IrOp::Whilelo { pd: 0, rn: 31, rm: 2, elem_bytes: 1 })));
    }
}

#[cfg(test)]
mod mops_form_tests {
    use super::*;
    #[test]
    fn cpyfm_is_not_a_second_copy() {
        assert!(matches!(decode_mops(0x1901_0443), Some(IrOp::Cpyfp { .. })));
        assert!(matches!(decode_mops(0x1941_0443), Some(IrOp::Nop)));
        assert!(matches!(decode_mops(0x1981_0443), Some(IrOp::Nop)));
    }
}

#[cfg(test)]
mod jit_pointer_tests {
    use super::*;
    #[test]
    fn adrp_add_ldr_loads_a_jit_pointer() {
        // Pattern used by libuv: adrp x19, page; add x19, x19, #off; ldr x19,[x19].
        let a = decode_one(0xf000_0273, 0x18ca_e00);
        let expect = (0x18ca_e00u64 & !0xfff) + (79u64 << 12);
        assert!(matches!(a, IrOp::Adr { rd: 19, target } if target == expect), "{a:?}");
        let b = decode_one(0x9100_0273, 0x18ca_e04);
        assert!(matches!(b, IrOp::AddImm { rd: 19, rn: 19, .. }), "{b:?}");
    }
}

#[cfg(test)]
mod plt_tests {
    use super::*;
    #[test]
    fn ldp_pair_into_x20_x19_decodes_fields() {
        let op = decode_one(0xa946_4ff4, 0x1830_810);
        assert!(matches!(op, IrOp::LoadPair { rt: 20, rt2: 19, base: 32, disp: 96, size: 8 }), "{op:?}");
    }

    #[test]
    fn memset_plt_got_loader_decodes() {
        let a = decode_one(0xf000_0270, 0x6822_af0);
        assert!(matches!(a, IrOp::Adr { rd: 16, .. }), "{a:?}");
        let b = decode_one(0xf941_4211, 0x6822_af4);
        assert!(matches!(b, IrOp::Load { rt: 17, base: 16, disp: 640, size: 8, .. }), "{b:?}");
        let c = decode_one(0xd61f_0220, 0x6822_afc);
        assert!(matches!(c, IrOp::BR { rn: 17 }), "{c:?}");
    }
}

#[cfg(test)]
mod pthread_create_call_tests {
    use super::*;
    #[test]
    fn pthread_create_call_decodes_with_linked_branch() {
        let op = decode_one(0x9532_e013, 0x1b69_644);
        assert!(matches!(op, IrOp::Bl { target: 0x6821_690 }), "{op:?}");
    }
}

#[cfg(test)]
mod entry_tests {
    use super::*;
    #[test]
    fn casl_atomic_decodes() {
        let op = decode_one(0xc8a0_fc41, 0x1826_b54);
        assert!(matches!(op, IrOp::Cas { rs: 0, rt: 1, base: 2, size: 8 }), "{op:?}");
    }

    #[test]
    fn casal_atomic_decodes() {
        let op = decode_one(0xc8e0_fc41, 0x1824_cf8);
        assert!(matches!(op, IrOp::Cas { rs: 0, rt: 1, base: 2, size: 8 }), "{op:?}");
    }

    #[test]
    fn lse_swap_atomic_is_not_decoded_as_a_plain_load() {
        // glibc __aarch64_swp4_acq: swpa w0, w0, [x1]. Decoding this as a load
        // loses the store and leaves the futex word at 1 while the guest waits
        // for 2, producing an endless FUTEX_WAIT/EAGAIN loop.
        let op = decode_one(0xb8a0_8020, 0x1306_cc);
        assert!(
            matches!(op, IrOp::AtomicRmw { operation: 8, source: 0, destination: 0, base: 1, size: 4 }),
            "{op:?}"
        );
        // The LL/SC fallback in the same helper must not be misdecoded either.
        let op = decode_one(0x885f_fc20, 0x1306_d8);
        assert!(matches!(op, IrOp::Ldxr { rt: 0, base: 1, acquire: true, size: 4 }), "{op:?}");
    }

    #[test]
    fn env_name_copy_loop_ccmp_decodes() {
        let op = decode_one(0xfa43_1960, 0x1825_a20);
        assert!(matches!(op, IrOp::CcmpImm { rn: 11, imm: 3, nzcv: 0, cond: ir::Cond::Ne, .. }), "{op:?}");
    }

    #[test]
    fn strcasecmp_loop_counter_decrements() {
        let op = decode_one(0xd100_05ef, 0x1826_748);
        assert!(matches!(op, IrOp::SubImm { rd: 15, rn: 15, imm: 1, wide: true, .. }), "{op:?}");
        let back = decode_one(0x35ff_fdad, 0x1826_74c);
        assert!(matches!(back, IrOp::CBz { rn: 13, nonzero: true, .. }), "{back:?}");
    }

    #[test]
    fn ccmp_imm_keeps_the_call_condition() {
        // strcasecmp loop at 0x1826708: `ccmp x15, #0, #4, ne`.
        let op = decode_one(0xfa40_19e4, 0x1826_708);
        assert!(matches!(op, IrOp::CcmpImm { rn: 15, imm: 0, nzcv: 4, cond: ir::Cond::Ne, .. }), "{op:?}");
    }

    #[test]
    fn guest_entry_prologue_decodes() {
        let a = decode_one(0xd280_001d, 0x1823_f80);
        assert!(matches!(a, IrOp::Movz { rd: 29, imm: 0, .. }), "{a:?}");
        let b = decode_one(0xf940_03e1, 0x1823_f8c);
        assert!(matches!(b, IrOp::Load { rt: 1, base: 32, disp: 0, size: 8, .. }), "{b:?}");
    }

    #[test]
    fn mops_setp_keeps_fill_value_and_length_in_the_right_registers() {
        // glibc memset: `setp [x3]!, x2!, x1` after x0=dest, x1=0xff, x2=len.
        // Swapping these filled 0xff bytes with the length instead.
        let op = decode_one(0x19c1_0443, 0);
        assert!(
            matches!(op, IrOp::Setm { dst: 3, value: 1, count: 2 }),
            "{op:?}"
        );
    }

    #[test]
    fn sve_byte_scan_instructions_do_not_abort_the_guest() {
        assert!(matches!(
            decode_one(0x0520_3840, 0),
            IrOp::NeonDup { vd: 0, rn: 2, elem_bytes: 1 }
        )); // mov z0.b, w2
        assert!(matches!(decode_one(0x2518_e120, 0), IrOp::Nop)); // ptrue p0.b
        assert!(matches!(decode_one(0x2502_4633, 0), IrOp::Nop)); // sel p4.b
        assert!(matches!(decode_one(0xa408_4001, 0), IrOp::Nop)); // ld1b gather
        assert!(matches!(decode_one(0x2401_a401, 0), IrOp::Nop)); // cmpeq p1.b
        assert!(matches!(decode_one(0x2550_c020, 0), IrOp::Cmp { .. })); // ptest
    }

    #[test]
    fn mte_tag_instructions_do_not_abort_the_guest() {
        // JSC/Bun use MTE to tag heap pointers. An undecodable `ldg` used to
        // exit the whole guest with "unsupported guest opcode 0xd9600000".
        assert!(matches!(decode_one(0xd960_0000, 0), IrOp::Movz { rd: 0, imm: 0, .. }));
        assert!(matches!(decode_one(0xd920_0820, 0), IrOp::Nop)); // stg
        assert!(matches!(decode_one(0x9a10_2020, 0), IrOp::Orr { rd: 0, rm: 1, .. })); // irg
        assert!(matches!(
            decode_one(0x9181_0c20, 0),
            IrOp::AddImm { rd: 0, rn: 1, imm: 0x10, .. }
        )); // addg x0, x1, #16, #3
        assert!(matches!(
            decode_one(0xd181_0c20, 0),
            IrOp::SubImm { rd: 0, rn: 1, imm: 0x10, .. }
        )); // subg x0, x1, #16, #3
        assert!(matches!(
            decode_one(0x9ac2_0020, 0),
            IrOp::SubReg { rd: 0, rn: 1, rm: 2, .. }
        )); // subp x0, x1, x2
    }
}
