//! Shared, dependency-free types for all phoenix-emu crates.
//!
//! This crate is the coordination point: every other crate depends on it and
//! nobody else owns these types. Keep it `no_std`-friendly (only `alloc`).

#![no_std]

extern crate alloc;
use alloc::vec::Vec;

pub type GuestVaddr = u64;
pub type HostVaddr = u64;

/// `AT_HWCAP` advertised to AArch64 guests: FP, ASIMD, LSE atomics, FP16,
/// CPUID, RDM, JSCVT, FCMA, LRCPC, DCPOP, ASIMDDP, SVE, ASIMDFHM, DIT,
/// USCAT, ILRCPC, FLAGM, SB and PACA. Crypto extensions stay clear until
/// the JIT decodes them, so libraries take their portable C paths instead
/// of faulting on `sha1h`/`aese`. `PHOENIX_NO_SVE` also clears the SVE bit.
pub const GUEST_HWCAP1: u64 = 0x0000_0001_2fd1_ff03;

/// `AT_HWCAP2` advertised to AArch64 guests (qemu-aarch64 CPU identity).
pub const GUEST_HWCAP2: u64 = 0x0000_bff4_7fc7_7fff;

/// The same capabilities as `/proc/cpuinfo` feature tokens. Must only list
/// what the decoder implements: libgcrypt parses this file and switches to
/// ARMv8 crypto assembly behind our back when `sha1`/`aes` appear here.
pub const GUEST_CPUINFO_FLAGS: &str =
    "fp asimd atomics fphp asimdhp cpuid asimdrdm jscvt fcma lrcpc dcpop";
/// 0..=30 = X0..X30, 31 = XZR, 32 = SP. Memory bases and ADD/SUB operands in
/// which AArch64 encoding 31 means SP are mapped to 32 by the decoder.
pub type RegIndex = u8;

/// Architectural condition codes (AArch64 `cond` field).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Cond {
    Eq = 0b0000,
    Ne = 0b0001,
    Cs = 0b0010,
    Cc = 0b0011,
    Mi = 0b0100,
    Pl = 0b0101,
    Vs = 0b0110,
    Vc = 0b0111,
    Hi = 0b1000,
    Ls = 0b1001,
    Ge = 0b1010,
    Lt = 0b1011,
    Gt = 0b1100,
    Le = 0b1101,
    Al = 0b1110,
    Nv = 0b1111,
}

impl Cond {
    pub fn from_bits(bits: u32) -> Self {
        // Safety: every 4-bit pattern maps to a variant.
        unsafe { core::mem::transmute((bits & 0xF) as u8) }
    }
}

/// Output of the flag-liveness analysis. The JIT uses this to elide NZCV
/// computation and to decide when to spill host EFLAGS into `CpuState`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FlagInfo {
    /// Flags are read by this instruction/block.
    pub flags_read: bool,
    /// Flags are written (and were live) by this instruction/block.
    pub flags_written: bool,
    /// Carry polarity: false = ARM C == x86 CF (after ADD),
    /// true = ARM C == !x86 CF (after SUB/CMP).
    pub carry_inverted: bool,
}

/// The guest CPU state. `#[repr(C)]` and stable field order are part of the
/// ABI: the JIT accesses spilled registers via `gs:[offset_of!(CpuState, ..)]`.
#[derive(Clone, Debug)]
#[repr(C, align(64))]
pub struct CpuState {
    /// X0..X30.
    pub x: [u64; 31],
    /// Stack pointer.
    pub sp: u64,
    /// Program counter.
    pub pc: u64,
    /// PSTATE.NZCV packed as N=bit3 Z=bit2 C=bit1 V=bit0.
    pub nzcv: u32,
    /// Padding to keep the following fields 8-byte aligned.
    pub _pad0: u32,
    /// TLS pointer (`TPIDR_EL0`).
    pub tpidr_el0: u64,
    /// Virtual counter (`CNTVCT_EL0`).
    pub cntvct_el0: u64,
    /// Floating-point status.
    pub fpsr: u32,
    /// Floating-point control.
    pub fpcr: u32,
    /// Saved host EFLAGS image (lazy-flag spills).
    pub host_eflags: u64,
    /// Per-thread exclusive monitor address (LDAXR/STLXR).
    pub excl_addr: u64,
    /// Per-thread exclusive monitor value.
    pub excl_val: u64,
    /// Pending host signal number for the guest, if any.
    pub pending_signal: u32,
    /// Epoch counter for self-modifying-code invalidation.
    pub epoch: u32,
}

// These offsets are baked into JIT code through `gs:[offset]`. Any field
// reordering must fail at compile time, not corrupt a running guest.
const _: () = {
    assert!(core::mem::offset_of!(CpuState, x) == 0);
    assert!(core::mem::offset_of!(CpuState, sp) == 248);
    assert!(core::mem::offset_of!(CpuState, pc) == 256);
    assert!(core::mem::offset_of!(CpuState, nzcv) == 264);
    assert!(core::mem::offset_of!(CpuState, tpidr_el0) == 272);
    assert!(core::mem::offset_of!(CpuState, cntvct_el0) == 280);
    assert!(core::mem::offset_of!(CpuState, fpsr) == 288);
    assert!(core::mem::offset_of!(CpuState, host_eflags) == 296);
    assert!(core::mem::offset_of!(CpuState, excl_addr) == 304);
    assert!(core::mem::offset_of!(CpuState, excl_val) == 312);
    assert!(core::mem::offset_of!(CpuState, pending_signal) == 320);
    assert!(core::mem::offset_of!(CpuState, epoch) == 324);
    assert!(core::mem::size_of::<CpuState>() == 384);
};

impl CpuState {
    pub fn new(entry: GuestVaddr, sp: GuestVaddr, tls: GuestVaddr) -> Self {
        Self {
            x: [0; 31],
            sp,
            pc: entry,
            nzcv: 0,
            _pad0: 0,
            tpidr_el0: tls,
            cntvct_el0: 0,
            fpsr: 0,
            fpcr: 0,
            host_eflags: 0,
            excl_addr: u64::MAX,
            excl_val: 0,
            pending_signal: 0,
            epoch: 0,
        }
    }

    /// Byte offset of `x[i]` inside `CpuState`, for `gs:[...]` addressing.
    pub fn reg_offset(i: RegIndex) -> usize {
        assert!(i < 31);
        core::mem::offset_of!(CpuState, x) + (i as usize) * 8
    }

    pub fn nzcv_flags(&self) -> (bool, bool, bool, bool) {
        (
            self.nzcv & 8 != 0,
            self.nzcv & 4 != 0,
            self.nzcv & 2 != 0,
            self.nzcv & 1 != 0,
        )
    }
}

/// Memory interface handed to the JIT and the syscall dispatcher.
/// Implementations live in `sys` / `loader`; this trait keeps
/// the shared crate independent of rustix.
pub trait GuestMemory {
    fn read_bytes(&self, addr: GuestVaddr, out: &mut [u8]) -> Result<(), Fault>;
    fn write_bytes(&mut self, addr: GuestVaddr, data: &[u8]) -> Result<(), Fault>;
    fn read_u64(&self, addr: GuestVaddr) -> Result<u64, Fault> {
        let mut b = [0u8; 8];
        self.read_bytes(addr, &mut b)?;
        Ok(u64::from_le_bytes(b))
    }
    fn write_u64(&mut self, addr: GuestVaddr, v: u64) -> Result<(), Fault> {
        self.write_bytes(addr, &v.to_le_bytes())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fault {
    pub addr: GuestVaddr,
    pub kind: FaultKind,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FaultKind {
    Unmapped,
    Permission,
    Alignment,
    Overflow,
}

pub type Result<T, E = Fault> = core::result::Result<T, E>;

/// Low-level IR. Decoder emits it; JIT lowers it.
///
/// `Raw` is the forward-compatibility escape hatch: an unimplemented
/// instruction is passed to the C-free interpreter helper in `jit`
/// instead of failing the whole block.
#[derive(Clone, Debug)]
pub enum IrOp {
    // ---- integer / logical ----
    AddImm { rd: RegIndex, rn: RegIndex, imm: u64, flags: FlagInfo, wide: bool },
    SubImm { rd: RegIndex, rn: RegIndex, imm: u64, flags: FlagInfo, wide: bool },
    AddReg { rd: RegIndex, rn: RegIndex, rm: RegIndex, flags: FlagInfo, wide: bool },
    /// MADD/MSUB: rd = ra +/- rn * rm (low 32 bits when `sf` is false).
    Madd { rd: RegIndex, rn: RegIndex, rm: RegIndex, ra: RegIndex, sf: bool, sub: bool },
    /// UMULL/SMULL: 32-bit sources, 64-bit product. `signed` selects SMULL.
    MulWide { rd: RegIndex, rn: RegIndex, rm: RegIndex, signed: bool },
    /// `add/sub xD, xN, xM, lsl #amount` (flags dead).
    AddRegShift { rd: RegIndex, rn: RegIndex, rm: RegIndex, amount: u32, asr: bool, sub: bool, wide: bool, shift_kind: u8 },
    /// ADDS/SUBS with a shifted register operand and a live result.
    AddsRegShift { rd: RegIndex, rn: RegIndex, rm: RegIndex, amount: u32, asr: bool, sub: bool, wide: bool, shift_kind: u8 },
    SubReg { rd: RegIndex, rn: RegIndex, rm: RegIndex, flags: FlagInfo, wide: bool },
    /// ADC / SBC with the incoming ARM carry bit.
    AdcSbc { rd: RegIndex, rn: RegIndex, rm: RegIndex, sbc: bool, wide: bool },
    And { rd: RegIndex, rn: RegIndex, rm: RegIndex, flags: FlagInfo, wide: bool, invert_rm: bool },
    /// Logical shifted-register form: op 0=AND, 1=ORR, 2=EOR, 3=ANDS.
    /// `shift_kind` is 0=LSL, 1=LSR, 2=ASR, 3=ROR; `amount` is imm6.
    LogicalShift {
        op: u8, rd: RegIndex, rn: RegIndex, rm: RegIndex,
        shift_kind: u8, amount: u32, flags: FlagInfo, wide: bool, invert_rm: bool,
    },
    /// Bitwise AND with an expanded AArch64 bitmask immediate.
    /// rd == 31 means the stack pointer (SP), not the zero register.
    AndImm { rd: RegIndex, rn: RegIndex, imm: u64, flags: FlagInfo },
    /// 32-bit AND immediate: zero-extend the W result into the host register.
    AndImm32 { rd: RegIndex, rn: RegIndex, imm: u64, flags: FlagInfo },
    /// TST (ANDS with Rd == XZR): write flags, discard the result.
    /// `wide` selects the 64-bit form; the 32-bit form zeroes-extends first.
    TestImm { rn: RegIndex, imm: u64, wide: bool },
    Orr { rd: RegIndex, rn: RegIndex, rm: RegIndex, flags: FlagInfo, wide: bool, invert_rm: bool },
    /// ORR/EOR with an expanded AArch64 bitmask immediate.
    OrrImm { rd: RegIndex, rn: RegIndex, imm: u64, sf: bool, eor: bool },
    /// CSINC/CSINV/CSNEG: select rn on true, otherwise rm+1 / ~rm / -rm.
    CsInc { rd: RegIndex, rn: RegIndex, rm: RegIndex, cond: Cond, kind: u8 },
    Eor { rd: RegIndex, rn: RegIndex, rm: RegIndex, flags: FlagInfo, wide: bool, invert_rm: bool },
    Movn { rd: RegIndex, imm: u64, wide: bool },
    Movz { rd: RegIndex, imm: u16, shift: u32, wide: bool },
    Movk { rd: RegIndex, imm: u16, shift: u32, wide: bool },
    /// UXTB/UXTH/UXTW: zero-extend a narrow subregister.
    Uxt { rd: RegIndex, rn: RegIndex, width: u32 },
    /// BFM/BFXIL/BFI: insert `width` low bits of rn at bit `lsb` of rd.
    Bfi { rd: RegIndex, rn: RegIndex, lsb: u32, width: u32, sf: bool },
    /// UBFM: unsigned bitfield move (UBFIZ when imms < immr, UBFX otherwise).
    Ubfm { rd: RegIndex, rn: RegIndex, immr: u32, imms: u32, wide: bool },
    Bfxil { rd: RegIndex, rn: RegIndex, lsb: u32, width: u32, wide: bool },
    /// SBFM/SBFIZ: sign-extending bitfield move.
    Sbfm { rd: RegIndex, rn: RegIndex, immr: u32, imms: u32, wide: bool },
    /// Register-controlled shift (LSLV/LSRV/ASRV/RORV). `kind` is 0..3.
    ShiftReg { rd: RegIndex, rn: RegIndex, rm: RegIndex, kind: u8, wide: bool },
    /// High half of a register multiply (UMULH/SMULH).
    MulHigh { rd: RegIndex, rn: RegIndex, rm: RegIndex, signed: bool, wide: bool },
    /// Register divide (UDIV/SDIV). AArch64 returns zero on divide-by-zero.
    DivReg { rd: RegIndex, rn: RegIndex, rm: RegIndex, signed: bool, wide: bool },
    /// Byte reverse (0 = full, 1 = halfwords, 2 = words).
    Rev { rd: RegIndex, rn: RegIndex, kind: u8, wide: bool },
    /// RBIT: reverse the bits of a register (distinct from REV's byte swap).
    Rbit { rd: RegIndex, rn: RegIndex, wide: bool },
    /// Count leading zeros.
    Clz { rd: RegIndex, rn: RegIndex, wide: bool },
    LslImm { rd: RegIndex, rn: RegIndex, amount: u32, wide: bool },
    LsrImm { rd: RegIndex, rn: RegIndex, amount: u32, wide: bool },
    AsrImm { rd: RegIndex, rn: RegIndex, amount: u32, wide: bool },
    /// ROR (immediate): rotate right by `amount` bits.
    RorImm { rd: RegIndex, rn: RegIndex, amount: u32, wide: bool },
    /// EXTR: concatenate Rn:Rm and take the low half after a right shift.
    Extr { rd: RegIndex, rn: RegIndex, rm: RegIndex, lsb: u32, wide: bool },
    Sext { rd: RegIndex, rn: RegIndex, width: u32 },
    Cmp { rn: RegIndex, rm: RegIndex, wide: bool, shift_kind: u8, amount: u32, negate: bool },
    /// CMP (extended register): compare Rn with an extended/shifted Rm.
    /// `width` is 8/16/32/64, `signed` selects SXT*/UXT*, and `amount` is the
    /// left shift applied after extension.
    CmpExt { rn: RegIndex, rm: RegIndex, signed: bool, width: u32, amount: u32, wide: bool, negate: bool },
    /// Conditional compare with an immediate: `ccmp Rn, #imm, #nzcv, cond`.
    CcmpImm { rn: RegIndex, imm: u64, nzcv: u32, cond: Cond, wide: bool, negate: bool },
    /// Conditional compare with a register: `ccmp Rn, Rm, #nzcv, cond`.
    /// `negate` selects CCMN semantics (compare against `-Rm`).
    CcmpReg { rn: RegIndex, rm: RegIndex, nzcv: u32, cond: Cond, wide: bool, negate: bool },
    /// No architectural side effect (NOP, hints).
    Nop,
    /// DC ZVA, Xt: zero the 64-byte block containing the address in Xt.
    DcZva { rn: RegIndex },
    /// IC IVAU, Xt: drop translated blocks for the guest code being published.
    IcIvau { rn: RegIndex },
    Csel { rd: RegIndex, rn: RegIndex, rm: RegIndex, cond: Cond },
    Cset { rd: RegIndex, cond: Cond },
    /// CSETM: -1 (all ones) when the condition holds, 0 otherwise.
    Csetm { rd: RegIndex, cond: Cond, wide: bool },

    // ---- memory ----
    Load { rt: RegIndex, base: RegIndex, disp: i64, size: u32, signed: bool },
    /// PC-relative `LDR (literal)`: the decoder resolves the address, the
    /// emitter reads guest memory at code-generation time-independent runtime.
    LoadLiteral { rt: RegIndex, target: GuestVaddr, size: u32, signed: bool },
    /// LDRSB/LDRSH Wt: sign-extend a narrow byte/halfword to 32 bits, then
    /// zero-extend the W register into the host 64-bit register.
    LoadS32 { rt: RegIndex, base: RegIndex, disp: i64, size: u32 },
    /// LDRSB/LDRSH Wt with a register offset.
    LoadS32RegOff { rt: RegIndex, base: RegIndex, index: RegIndex, size: u32, extend: u8, amount: u32 },
    /// Post-indexed load: load from [base], then base += disp.
    LoadPost { rt: RegIndex, base: RegIndex, disp: i64, size: u32, signed: bool },
    /// Pre-indexed load: base += disp, then load from [base].
    LoadPre { rt: RegIndex, base: RegIndex, disp: i64, size: u32, signed: bool },
    /// Pre-indexed store: base += disp, then store to [base].
    StorePre { rt: RegIndex, base: RegIndex, disp: i64, size: u32 },
    /// Register-offset access `[base, index, extend #amount]`.
    /// `extend`: 0 = LSL, 1 = UXTW, 2 = SXTW, 3 = SXTX.
    LoadRegOff { rt: RegIndex, base: RegIndex, index: RegIndex, size: u32, signed: bool, extend: u8, amount: u32 },
    StoreRegOff { rt: RegIndex, base: RegIndex, index: RegIndex, size: u32, extend: u8, amount: u32 },
    Store { rt: RegIndex, base: RegIndex, disp: i64, size: u32 },
    /// Post-indexed store: store to [base], then base += disp.
    StorePost { rt: RegIndex, base: RegIndex, disp: i64, size: u32 },
    LoadPair { rt: RegIndex, rt2: RegIndex, base: RegIndex, disp: i64, size: u32 },
    StorePair { rt: RegIndex, rt2: RegIndex, base: RegIndex, disp: i64, size: u32 },
    /// Write back the base before accessing: `[base, #disp]!`.
    StorePairPre { rt: RegIndex, rt2: RegIndex, base: RegIndex, disp: i64, size: u32 },
    LoadPairPre { rt: RegIndex, rt2: RegIndex, base: RegIndex, disp: i64, size: u32 },
    /// Access `[base]`, then add `disp` to the base: `[base], #disp`.
    StorePairPost { rt: RegIndex, rt2: RegIndex, base: RegIndex, disp: i64, size: u32 },
    LoadPairPost { rt: RegIndex, rt2: RegIndex, base: RegIndex, disp: i64, size: u32 },
    /// `add/sub xN, xM, <extend>(wR), #amount` used by glibc startup.
    AddExt { rd: RegIndex, rn: RegIndex, rm: RegIndex, signed: bool, narrow: bool, amount: u32, sub: bool },
    /// ADDS/SUBS (extended register); result written, flags left to subsequent ops.
    AddextFlags { rd: RegIndex, rn: RegIndex, rm: RegIndex, signed: bool, narrow: bool, amount: u32, sub: bool, wide: bool },
    /// LDPSW: load a pair of sign-extended 32-bit words.
    LoadPairSw { rt: RegIndex, rt2: RegIndex, base: RegIndex, disp: i64 },
    /// ADD/SUB (extended register) with an 8/16-bit source subregister.
    AddExtNarrow { rd: RegIndex, rn: RegIndex, rm: RegIndex, signed: bool, width: u32, amount: u32, sub: bool },
    Adr { rd: RegIndex, target: GuestVaddr },

    // ---- control flow ----
    Br { target: GuestVaddr },
    Bl { target: GuestVaddr },
    BR { rn: RegIndex },
    Blr { rn: RegIndex },
    Ret { rn: RegIndex },
    CBz { rn: RegIndex, target: GuestVaddr, nonzero: bool },
    TBz { rn: RegIndex, bit: u32, target: GuestVaddr, nonzero: bool },
    BCond { cond: Cond, target: GuestVaddr },

    // ---- system ----
    Svc { imm: u16 },
    Mrs { rt: RegIndex, sysreg: SysReg },
    Msr { sysreg: SysReg, rn: RegIndex },
    Barrier { kind: BarrierKind },
    Brk { imm: u16 },
    Hlt { imm: u16 },

    // ---- atomics ----
    Ldxr { rt: RegIndex, base: RegIndex, acquire: bool, size: u32 },
    Stxr { rs: RegIndex, rt: RegIndex, base: RegIndex, release: bool, size: u32 },
    /// LDAR: a plain acquire load, *not* an exclusive monitor load.
    Ldar { rt: RegIndex, base: RegIndex, size: u32 },
    /// STLR: a plain release store, *not* an exclusive monitor store.
    /// Encoding is STLXR with Rs=31; treating it as STXR silently drops
    /// every store whose address was not previously marked exclusive.
    Stlr { rt: RegIndex, base: RegIndex, size: u32 },
    Cas { rs: RegIndex, rt: RegIndex, base: RegIndex, size: u32 },
    /// LSE read-modify-write atomics (LDADD/SWP/...). `operation` uses the
    /// architectural opcode: 0=ADD, 1=CLR, 2=EOR, 3=SET, 4..7=min/max, 8=SWP.
    /// `source` is the operand register (Rs), `destination` receives the old
    /// memory value (Rt, 31 means discard). x86 LOCK operations give the
    /// acquire/release ordering the guest encoding requests.
    AtomicRmw { operation: u8, source: RegIndex, destination: RegIndex, base: RegIndex, size: u32 },

    // ---- NEON (subset; see jit) ----
    NeonAdd { vd: u8, vn: u8, vm: u8, lanes: u8, elem_bytes: u8, fp: bool },
    /// Scalar three-same 64-bit integer add/sub (`add/sub Dd, Dn, Dm`).
    /// Unlike the vector forms this carries across the whole 64-bit lane.
    NeonAddScalar64 { vd: u8, vn: u8, vm: u8, sub: bool },
    /// NEON bitwise EOR/AND/ORR on 128-bit vectors.
    NeonBitwise { vd: u8, vn: u8, vm: u8, op: u8 },
    /// SHRN: shift right and narrow vector elements.
    NeonShrn { vd: u8, vn: u8, elem_bytes: u8, q: bool, shift: u8, round: bool },
    /// ADDHN/SUBHN: add/subtract vectors then narrow the results.
    NeonAddhn { vd: u8, vn: u8, vm: u8, immh: u8, sub: bool },
    /// Vector compare-equal: Vd = (Vn == Vm) ? 0xff.. : 0.
    NeonCmeq { vd: u8, vn: u8, vm: u8, lanes: u8 },
    /// USXT/UXTL: widen integer lanes, zero-extending `elem_bytes` to double width.
    /// `high` selects the UXTLL2 form (source upper half).
    NeonUxtl { vd: u8, vn: u8, elem_bytes: u8, high: bool },
    /// SXTL/SXTL2: widen integer lanes, sign-extending `elem_bytes` to double width.
    NeonSxtl { vd: u8, vn: u8, elem_bytes: u8, high: bool },
    /// UCVTF: convert an unsigned GPR to a scalar FP register.
    Ucvtf { vd: u8, rn: RegIndex, wide: bool, dbl: bool },
    /// UCVTF with fixed-point scale: value = unsigned(GPR) / 2^fbits.
    /// FMOV between scalar FP/vector registers (64- or 32-bit).
    NeonMov { vd: u8, vn: u8, size: u8 },
    /// SCVTF: signed GPR to scalar FP.
    Scvtf { vd: u8, rn: RegIndex, wide: bool, dbl: bool },
    /// Scalar FMADD/FMSUB: Vd = Va +/- Vn * Vm.
    Fmadd { vd: u8, vn: u8, vm: u8, va: u8, size: u8, sub: bool, neg: bool },
    /// FMUL: scalar FP multiply (size 4 or 8).
    Fmul { vd: u8, vn: u8, vm: u8, size: u8 },
    /// Scalar FMIN/FMAX/FMINNM/FMAXNM: size is 4 or 8.
    FminMax { vd: u8, vn: u8, vm: u8, size: u8, min: bool, propagate_nan: bool },
    /// FNMUL: Vd = -(Vn * Vm).
    Fnmul { vd: u8, vn: u8, vm: u8, size: u8 },
    /// FADD: scalar FP addition (size 4 or 8).
    Fadd { vd: u8, vn: u8, vm: u8, size: u8 },
    /// FSUB: scalar FP subtraction (size 4 or 8).
    Fsub { vd: u8, vn: u8, vm: u8, size: u8 },
    /// FNEG: scalar FP negate (size 4 or 8).
    Fneg { vd: u8, vn: u8, size: u8 },
    /// FCSEL: conditional select between scalar FP/vector registers.
    Fcsel { vd: u8, vn: u8, vm: u8, cond: Cond, size: u8 },
    /// FCMP: compare two scalar FP values and write PSTATE.NZCV.
    Fcmp { vn: u8, vm: u8, size: u8 },
    /// FCCMP/FCCMPE: compare only when `cond` holds, otherwise install `nzcv`.
    Fccmp { vn: u8, vm: u8, cond: Cond, size: u8, nzcv: u8 },
    FcmpZero { vn: u8, size: u8 },
    /// FDIV: scalar FP division (size 4 or 8).
    Fdiv { vd: u8, vn: u8, vm: u8, size: u8 },
    /// FRINTZ: round scalar FP toward zero.
    Frintz { vd: u8, vn: u8, size: u8 },
    /// FRINTM/FINTRINTA etc: round scalar FP by mode (0=floor,1=ceil,2=trunc).
    Frint { vd: u8, vn: u8, size: u8, mode: u8 },
    Fabs { vd: u8, vn: u8, size: u8 },
    /// FSQRT: scalar FP square root.
    Fsqrt { vd: u8, vn: u8, size: u8 },
    /// FCVTZS: scalar FP to signed integer GPR.
    Fcvtzs { rd: RegIndex, vn: u8, size: u8, wide: bool, mode: u8 },
    /// FCVTNU/FCVTAU/FCVTPU/FCVTMU/FCVTZU (FP scalar to unsigned GPR).
    Fcvtus { rd: RegIndex, vn: u8, size: u8, wide: bool, mode: u8 },
    /// FCVTZU: scalar FP to unsigned integer GPR.
    Fcvtzu { rd: RegIndex, vn: u8, size: u8, wide: bool },
    /// FCVTZS/FCVTZU (fixed-point): scaled FP to integer.
    FcvtzFixed { rd: RegIndex, vn: u8, src64: bool, wide: bool, unsigned: bool, fbits: u8 },
    /// SCVTF/UCVTF (fixed-point): scaled integer to FP.
    ScvtfFixed { vd: u8, rn: RegIndex, src64: bool, dst64: bool, unsigned: bool, fbits: u8 },
    /// FCVT (scalar): convert between single and double precision in place.
    FcvtScalar { vd: u8, vn: u8, from_bytes: u8, to_bytes: u8 },
    /// Vector FP divide. `size` is the element width in bytes; `q` selects
    /// the 128-bit form (4S/2D) over the 64-bit form (2S/1D).
    NeonFdiv { vd: u8, vn: u8, vm: u8, size: u8, q: bool },
    /// Vector FRINTM (round toward minus infinity).
    NeonFrint { vd: u8, vn: u8, size: u8 },
    /// MOV Dd,Vn.d[lane]: extract a vector FP lane to a scalar register.
    FmovFromLane { vd: u8, vn: u8, lane: u8, size: u8 },
    /// UMOV: extract an integer lane to a general-purpose register.
    Umov { rd: RegIndex, vn: u8, lane: u8, size: u32 },
    /// FMOV Vd.<T>, #fp_imm: replicate an expanded FP immediate.
    NeonFmovFpImm { vd: u8, bits: u64, size: u8 },
    /// MOVI Vd.2S/4S, #imm8 shifted left by 0/8/16/24.
    NeonMovImm32 { vd: u8, imm32: u32, q: bool },
    /// MOVI Vd.4H/8H, #imm8, LSL #8.
    NeonMovImm16 { vd: u8, imm16: u16, q: bool },
    /// Vector logical shift-left immediate.
    NeonShlImm { vd: u8, vn: u8, elem_bytes: u8, amount: u32 },
    /// Scalar SHL Dd, Dn, #imm: shift the low 64 bits and zero the upper half.
    ScalarShlImm { vd: u8, vn: u8, amount: u32 },
    NeonUshl { vd: u8, vn: u8, vm: u8, elem_bytes: u8, signed: bool },
    NeonOrr { vd: u8, vn: u8, vm: u8, elem_bytes: u8 },
    /// ADD/SUB (extended register): Rn op (extend(Rm) << amount).
    /// FABD: absolute difference of two scalar FP values.
    Fabd { vd: u8, vn: u8, vm: u8, size: u8 },
    /// UMAXV: horizontal unsigned max across a vector, written as a scalar.
    NeonUmaxv { vd: u8, vn: u8, elem_bytes: u8 },
    /// CMTST: vector compare (Vn & Vm) != 0.
    NeonCmtst { vd: u8, vn: u8, vm: u8, elem_bytes: u8 },
    /// Vector lane move: Vd[dst] = Vn[src].
    NeonMovLane { vd: u8, vn: u8, dst: u8, src: u8, elem_bytes: u8 },
    /// UMLAL/UMLAL2/UMLSL/UMLSL2: widening multiply-add into 32/64-bit lanes.
    NeonUmlal { vd: u8, vn: u8, vm: u8, elem_bytes: u8, high: bool, sub: bool, acc: bool },
    /// USHR: vector unsigned shift-right immediate.
    NeonVshrImm { vd: u8, vn: u8, elem_bytes: u8, amount: u32 },
    /// XTN / XTN2: narrow vector elements to half width.
    NeonXtn { vd: u8, vn: u8, elem_bytes: u8, high: bool },
    /// LD1R: load one element and replicate it across the vector.
    NeonLd1R { vt: u8, base: RegIndex, disp: i64, elem_bytes: u8, post: bool },
    /// LD1 single-structure lane load: read `elem_bytes` into the indexed
    /// half of Vt (e.g. `ld1 {v4.d}[1], [x16]` writes vregs[4] + 8).
    NeonLd1Lane { vt: u8, base: RegIndex, index: u8, elem_bytes: u8, post: bool },
    /// FMUL Vd.<T>, Vn.<T>, Vm.<T>[lane]: multiply by a replicated element.
    NeonFmulElem { vd: u8, vn: u8, vm: u8, lane: u8, elem_bytes: u8 },
    /// FMLA/FMLS by element: Vd += or -= Vn * Vm[lane].
    NeonFmlaElem { vd: u8, vn: u8, vm: u8, lane: u8, elem_bytes: u8, sub: bool },
    /// SCVTF from a scalar FP/vector register (source is in Vn, not a GPR).
    FpScvtf { vd: u8, vn: u8, size: u8 },
    /// UCVTF Dd,Dn: unsigned scalar integer in a vector register to double.
    FpUcvtf { vd: u8, vn: u8, size: u8 },
    /// FMOV Dd,#imm: expanded scalar FP immediate.
    FmovScalarImm { vd: u8, bits: u64 },
    /// MVN Vd.8B,Vn.8B: bitwise complement of the low 64 bits.
    NeonMvn8 { vd: u8, vn: u8 },
    NeonMvn16 { vd: u8, vn: u8 },
    /// MVN Vd.<T>, Vn.<T>: bitwise NOT of vector lanes.
    NeonNot { vd: u8, vn: u8, elem_bytes: u8 },
    /// FNEG Vd.<T>, Vn.<T>: negate each floating-point lane.
    NeonFneg { vd: u8, vn: u8, elem_bytes: u8 },
    /// Vector signed integer -> floating point conversion.
    /// Vector floating point -> signed integer conversion (truncating).
    NeonFcvtzs { vd: u8, vn: u8, elem_bytes: u8 },
    /// UZP1: deinterleave even elements from two vectors.
    NeonUzp { vd: u8, vn: u8, vm: u8, elem_bytes: u8, q: bool, part: u8 },
    /// ZIP1/ZIP2: interleave the lower or upper halves of two vectors.
    NeonZip { vd: u8, vn: u8, vm: u8, elem_bytes: u8, q: bool, part: u8 },
    /// SMAX: lane-wise signed maximum of two vectors.
    NeonSmax { vd: u8, vn: u8, vm: u8, elem_bytes: u8 },
    /// Vector lane-wise unsigned maximum/minimum.
    NeonUmax { vd: u8, vn: u8, vm: u8, elem_bytes: u8 },
    NeonUmin { vd: u8, vn: u8, vm: u8, elem_bytes: u8 },
    /// Vector lane-wise signed minimum.
    NeonSmin { vd: u8, vn: u8, vm: u8, elem_bytes: u8 },
    /// Vector integer compare. kind: 2=GT, 3=GE, 4=LT, 5=LE.
    /// `signed` selects CMGT/CMGE vs CMHI/CMHS.
    NeonCmp { vd: u8, vn: u8, vm: u8, lanes: u8, kind: u8, signed: bool },
    /// Vector compare-equal against zero: Vd = (Vn == 0) ? 0xff.. : 0.
    NeonCmeqZero { vd: u8, vn: u8, lanes: u8 },
    /// NEON unsigned maximum across vector pairs (UMAXP).
    NeonUmaxp { vd: u8, vn: u8, vm: u8, lanes: u8 },
    /// NEON unsigned minimum across vector pairs (UMINP).
    NeonUminp { vd: u8, vn: u8, vm: u8, lanes: u8 },
    NeonSub { vd: u8, vn: u8, vm: u8, lanes: u8, elem_bytes: u8, fp: bool },
    NeonMul { vd: u8, vn: u8, vm: u8, lanes: u8, elem_bytes: u8, fp: bool },
    NeonFmla { vd: u8, vn: u8, vm: u8, lanes: u8, elem_bytes: u8 },
    /// FCVTZS/FCVTZU vector, fixed-point: FP lanes to integer lanes.
    NeonFcvtzFixed { vd: u8, vn: u8, elem_bytes: u8, q: bool, unsigned: bool, fbits: u8 },
    /// FCVTZS/FCVTZU (vector, integer): per-lane FP to integer, no scaling.
    /// `scalar` is the Dd/Sd form that writes only the low lane.
    NeonFcvtzInt { vd: u8, vn: u8, elem_bytes: u8, q: bool, scalar: bool, unsigned: bool },
    /// SCVTF/UCVTF vector, fixed-point: integer lanes to FP lanes.
    NeonScvtfFixed { vd: u8, vn: u8, elem_bytes: u8, q: bool, unsigned: bool, fbits: u8 },
    /// SCVTF/UCVTF vector: integer lanes to same-width FP lanes.
    NeonIntToFp { vd: u8, vn: u8, elem_bytes: u8, q: bool, unsigned: bool },
    /// FRECPE/FRSQRTE: reciprocal/square-root reciprocal estimate per lane.
    NeonRecipEstimate { vd: u8, vn: u8, elem_bytes: u8, q: bool, rsqrt: bool },
    /// FRECPS/FRSQRTS: reciprocal/square-root reciprocal step per lane.
    NeonRecipStep { vd: u8, vn: u8, vm: u8, elem_bytes: u8, q: bool, rsqrts: bool },
    NeonTbl { vd: u8, vn: u8, vm: u8, tables: u8, elem_bytes: u8, extend: bool },
    /// NEON EXT: concatenate vn:vm bytes and extract 16 bytes starting at lsb.
    NeonExt { vd: u8, vn: u8, vm: u8, lsb: u32 },
    /// EXT Vd.16B, Vn.16B, Vm.16B, #imm4 — extract bytes from Vn:Vm.
    NeonExtImm { vd: u8, vn: u8, vm: u8, imm4: u8 },
    /// NEON UZP1/UZP2: deinterleave even/odd elements of two vectors.
    /// Bitwise NOT: ARM MNV alias of ORN with zero register.
    Mvn { rd: RegIndex, rn: RegIndex, wide: bool },
    /// FMOV Xd, Dn: move 64-bit FP register bits to a GPR.
    FmovToGpr { rd: RegIndex, vn: u8, wide: bool },
    FmovFromGpr { vd: u8, rn: RegIndex, wide: bool },
    NeonCnt { vd: u8, vn: u8, elem_bytes: u32 },
    /// REV64/REV32/REV16 Vd.<T>, Vn.<T>. kind: 0=REV64, 1=REV32, 2=REV16.
    NeonRev { vd: u8, vn: u8, kind: u8, size: u8, q: bool },    NeonAddvB { vd: u8, vn: u8, elem_bytes: u32 },
    NeonLogImm { vd: u8, imm8: u8, cmode: u8, q: bool, bic: bool },
    NeonLoadPost { vt: u8, base: RegIndex, disp: i32, size: u32 },
    NeonAddpB { vd: u8, vn: u8, vm: u8, lanes: u8 },
    /// ADDP Dd, Vn.2D: horizontal add of the two 64-bit lanes.
    NeonAddpScalar64 { vd: u8, vn: u8 },
    /// INS Vd.d[dst], Vn.d[src]: copy one 64-bit vector lane.
    NeonInsD { vd: u8, vn: u8, dst: u8, src: u8 },
    /// Vector pair load/store. `mode`: 0 = signed offset, 1 = pre-index,
    /// 2 = post-index (base writeback happens around the 2 x 16-byte access).
    NeonLoadPair { vt: u8, vt2: u8, base: RegIndex, disp: i64, mode: u8, elem_bytes: u32 },
    NeonStorePair { vt: u8, vt2: u8, base: RegIndex, disp: i64, mode: u8, elem_bytes: u32 },
    /// DUP Vd.<T>, Xn: broadcast a GPR element to all vector lanes.
    /// `elem_bytes` is 1/2/4/8 (B/H/S/D).
    NeonDup { vd: u8, rn: RegIndex, elem_bytes: u8 },
    /// DUP Vd.8B, Wn: replicate a byte in the low 64 bits, zero the high half.
    NeonDup8 { vd: u8, rn: RegIndex },
    /// DUP Vd.<T>, Vn.<T>[index]: broadcast one vector lane.
    NeonDupElem { vd: u8, vn: u8, index: u8, elem_bytes: u8 },
    /// FMOV Vd.<T>, #imm: write the expanded IEEE bit pattern to a V register.
    FmovFloatImm { vd: u8, bits: u64, size: u32 },
    /// CMLT Vd.<T>, Vn.<T>, #0: signed less-than-zero lane mask.
    NeonCmltZero { vd: u8, vn: u8, elem_bytes: u32 },
    /// CMGT/CMGE/CMLE/CMLT Dd, Dn, #0: scalar 64-bit compare with zero.
    /// `kind` is 0 = GT, 1 = GE, 2 = LE, 3 = LT; the upper 64 bits are zeroed.
    NeonCmpZeroScalar { vd: u8, vn: u8, kind: u8 },
    /// CMEQ Vd.8B, Vn.8B, Vm.8B (64-bit vector compare).
    NeonCmeq8 { vd: u8, vn: u8, vm: u8 },
    /// CNTB Xd: number of bytes in a vector register (fixed 16 here).
    CntB { rd: RegIndex },
    /// INS Vd.<T>[index], Xn: insert a GPR element into one vector lane.
    NeonInsGpr { vd: u8, rn: RegIndex, dst: u8, elem_bytes: u8 },
    /// UMOV Xt, Vn.D[0]: low 64 bits of a vector into a GPR.
    NeonMovFrom { rt: RegIndex, vn: u8 },
    NeonLoad { vt: u8, base: RegIndex, disp: i64, size: u32, mode: u8 },
    /// PC-relative `LDR (literal)` for an FP/SIMD register.
    NeonLoadLiteral { vt: u8, target: GuestVaddr, size: u32 },
    /// LD1 {Vt.<T>, ...}, [Xn]: load `count` consecutive vectors.
    NeonLd1Multi { vt: u8, count: u8, base: RegIndex, elem_bytes: u32, post: bool },
    /// ST1 {Vt.<T>, ...}, [Xn]: store `count` consecutive vectors.
    NeonSt1Multi { vt: u8, count: u8, base: RegIndex, elem_bytes: u32, post: bool },
    NeonStore { vt: u8, base: RegIndex, disp: i64, size: u32, mode: u8 },
    /// Vector load/store with a register offset: [base + (index << lsl)].
    NeonStoreReg { vt: u8, base: RegIndex, index: RegIndex, lsl: u32, store: bool, size: u32 },
    /// MOVI Vd.<T>, #0: zero the whole 128-bit vector register.
    NeonZero { vd: u8 },
    /// MOVI Vd.16B, #imm8 (each byte replicated).
    NeonMovImm { vd: u8, imm8: u8, elem_bytes: u8, q: bool },
    /// MOVI Vd.2S/4S, #imm32 (LSL #8/#16/#24 or MSL #8/#16 variants).
    NeonMovImmWord { vd: u8, value: u32, q: bool },
    /// MVNI: like NeonMovImm, but the replicated lanes are inverted.
    NeonMvni { vd: u8, imm8: u8, elem_bytes: u8, q: bool },

    /// Fallback: raw 32-bit guest instruction, handled by the interpreter.
    /// AArch64 MOPS `cpyfp [xD]!, [xN]!, xM!`: copy xM bytes, post-increment.
    Cpyfp { dst: RegIndex, src: RegIndex, count: RegIndex },
    /// AArch64 MOPS `setm [xD]!, [xN]!, xM`: memory fill, post-increment.
    Setm { dst: RegIndex, value: RegIndex, count: RegIndex },
    /// SVE `whilelo Pd.<T>, xN, xM`: shadow predicate setup.
    Whilelo { pd: u8, rn: RegIndex, rm: RegIndex, elem_bytes: u8 },
    /// An instruction whose only architectural effect is a synchronous
    /// exception. `signo` is the Linux signal number delivered at this PC.
    /// HotSpot patches post-call NOPs into `dcps1` (DCPS1 is undefined at
    /// EL0, hence SIGILL) and expects its handler to see the trap PC so it
    /// can redirect the frame to the nmethod's deoptimization entry.
    Signal { signo: u8 },
    Raw(u32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SysReg {
    TpidrEl0,
    TpidrroEl0,
    CntvctEl0,
    CntfrqEl0,
    CtrEl0,
    Nzcv,
    Fpcr,
    Fpsr,
    DczidEl0,
    Other(u32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BarrierKind {
    DmbIsh,
    DmbIshSt,
    DmbIshLd,
    DmbSy,
    DsbSy,
    Isb,
}

#[derive(Clone, Debug, Default)]
pub struct IrBlock {
    pub pc_start: GuestVaddr,
    /// PC just past the last decoded guest instruction, captured before
    /// dead-flag elimination can drop the final op.
    pub fallthrough: GuestVaddr,
    pub ops: Vec<IrOp>,
    /// Native code bytes (filled by the JIT).
    pub code: Vec<u8>,
    /// Guest PCs corresponding to native instruction boundaries.
    pub pc_map: Vec<(u32, GuestVaddr)>,
    /// Guest pages read by this block (for invalidation).
    pub guest_pages: Vec<GuestVaddr>,
    /// Hash of the guest bytes, used as the AOT cache key.
    pub hash: [u8; 32],
}

pub mod syscalls {
    /// AArch64 Linux syscall numbers used in the dispatcher.
    pub const READ: u64 = 63;
    pub const WRITE: u64 = 64;
    /// AArch64 `readv`/`writev`/`preadv`/`pwritev`.
    pub const READV: u64 = 65;
    pub const WRITEV: u64 = 66;
    pub const PREADV: u64 = 69;
    pub const PWRITEV: u64 = 70;
    pub const OPENAT: u64 = 56;
    pub const CLOSE: u64 = 57;
    pub const FSTAT: u64 = 62;
    /// AArch64 `chdir`/`fchdir` (asm-generic; x86_64 uses 80/81).
    pub const CHDIR: u64 = 49;
    pub const SYNC_FILE_RANGE: u64 = 84;
    /// AArch64 `__NR_fallocate` (asm-generic; x86_64 uses 285).
    pub const FALLOCATE: u64 = 47;
    pub const FCHDIR: u64 = 50;
    pub const MMAP: u64 = 222;
    pub const MPROTECT: u64 = 226;
    pub const MUNMAP: u64 = 215;
    pub const BRK: u64 = 214;
    pub const RT_SIGACTION: u64 = 134;
    pub const RT_SIGPROCMASK: u64 = 135;
    pub const RT_SIGRETURN: u64 = 139;
    /// AArch64 `__NR_sigaltstack` (asm-generic; x86_64 uses 131).
    pub const SIGALTSTACK: u64 = 132;
    pub const IOCTL: u64 = 29;
    /// AArch64 `__NR_fcntl` (asm-generic; x86_64 uses 72).
    pub const FCNTL: u64 = 25;
    /// AArch64 `__NR_close_range` (asm-generic).
    pub const CLOSE_RANGE: u64 = 436;
    /// AArch64 `__NR_sched_getaffinity` (asm-generic; x86_64 uses 204).
    pub const SCHED_GETAFFINITY: u64 = 123;
    /// AArch64 `sched_*scheduler` / priority range. Qt's QThread::start probes
    /// the range; -ENOSYS makes it warn and later abort in glibc's futex path.
    pub const SCHED_SETPARAM: u64 = 118;
    pub const SCHED_SETSCHEDULER: u64 = 119;
    pub const SCHED_GETSCHEDULER: u64 = 120;
    pub const SCHED_GETPARAM: u64 = 121;
    pub const SCHED_GET_PRIORITY_MAX: u64 = 125;
    pub const SCHED_GET_PRIORITY_MIN: u64 = 126;
    pub const SCHED_RR_GET_INTERVAL: u64 = 127;
    /// AArch64 `__NR_readlinkat` (asm-generic; x86_64 uses 267).
    pub const READLINKAT: u64 = 78;
    /// AArch64 `getrusage` / `msync` / `process_vm_readv`.
    pub const EVENTFD2: u64 = 19;
    pub const TGKILL: u64 = 131;
    pub const SETSID: u64 = 157;
    /// AArch64 process-group syscalls. There is no `getpgrp`; glibc uses
    /// `getpgid(0)`, and bash fails to initialise job control when it is
    /// missing (libc6's preinst aborts with ENOSYS).
    pub const SETPGID: u64 = 154;
    pub const GETPGID: u64 = 155;
    pub const GETSID: u64 = 156;
    pub const MREMAP: u64 = 216;
    pub const LSEEK: u64 = 62;
    pub const GETRUSAGE: u64 = 165;
    /// AArch64 `__NR_getcpu` (asm-generic; x86_64 uses 309).
    pub const GETCPU: u64 = 168;
    pub const MSYNC: u64 = 227;
    pub const PROCESS_VM_READV: u64 = 270;
    pub const FUTEX: u64 = 98;
    pub const CLONE: u64 = 220;
    pub const CLONE3: u64 = 435;
    pub const EXECVE: u64 = 221;
    pub const EXECVEAT: u64 = 281;
    pub const EXIT: u64 = 93;
    pub const EXIT_GROUP: u64 = 94;
    pub const GETPID: u64 = 172;
    /// AArch64 `__NR_gettid` (x86_64 uses 186).
    pub const GETTID: u64 = 178;
    /// AArch64 `__NR_clock_gettime` (x86_64 uses 228).
    pub const CLOCK_GETTIME: u64 = 113;
    pub const GETRANDOM: u64 = 278;
    pub const SET_TID_ADDRESS: u64 = 96;
    pub const ARCH_PRCTL: u64 = 122;
    pub const PRCTL: u64 = 167;
    /// AArch64 `__NR_uname` (asm-generic; x86_64 uses 63).
    pub const UNAME: u64 = 160;
}
