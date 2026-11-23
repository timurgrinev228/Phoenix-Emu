//! Shared, dependency-free types for all armrun crates.
//!
//! This crate is the coordination point: every other crate depends on it and
//! nobody else owns these types. Keep it `no_std`-friendly (only `alloc`).

#![no_std]

extern crate alloc;
use alloc::vec::Vec;

pub type GuestVaddr = u64;
pub type HostVaddr = u64;
pub type RegIndex = u8; // 0..=30 = X0..X30; 31 is encoded as ZR/SP by the decoder.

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
/// Implementations live in `armrun-sys` / `armrun-loader`; this trait keeps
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
/// instruction is passed to the C-free interpreter helper in `armrun-jit`
/// instead of failing the whole block.
#[derive(Clone, Debug)]
pub enum IrOp {
    // ---- integer / logical ----
    AddImm { rd: RegIndex, rn: RegIndex, imm: u64, flags: FlagInfo },
    SubImm { rd: RegIndex, rn: RegIndex, imm: u64, flags: FlagInfo },
    AddReg { rd: RegIndex, rn: RegIndex, rm: RegIndex, flags: FlagInfo },
    SubReg { rd: RegIndex, rn: RegIndex, rm: RegIndex, flags: FlagInfo },
    And { rd: RegIndex, rn: RegIndex, rm: RegIndex, flags: FlagInfo },
    /// Bitwise AND with an expanded AArch64 bitmask immediate.
    /// rd == 31 means the stack pointer (SP), not the zero register.
    AndImm { rd: RegIndex, rn: RegIndex, imm: u64 },
    Orr { rd: RegIndex, rn: RegIndex, rm: RegIndex, flags: FlagInfo },
    Eor { rd: RegIndex, rn: RegIndex, rm: RegIndex, flags: FlagInfo },
    Movz { rd: RegIndex, imm: u16, shift: u32 },
    Movk { rd: RegIndex, imm: u16, shift: u32 },
    LslImm { rd: RegIndex, rn: RegIndex, amount: u32 },
    LsrImm { rd: RegIndex, rn: RegIndex, amount: u32 },
    AsrImm { rd: RegIndex, rn: RegIndex, amount: u32 },
    Sext { rd: RegIndex, rn: RegIndex, width: u32 },
    Cmp { rn: RegIndex, rm: RegIndex },
    Csel { rd: RegIndex, rn: RegIndex, rm: RegIndex, cond: Cond },
    Cset { rd: RegIndex, cond: Cond },

    // ---- memory ----
    Load { rt: RegIndex, base: RegIndex, disp: i64, size: u32, signed: bool },
    /// Post-indexed load: load from [base], then base += disp.
    LoadPost { rt: RegIndex, base: RegIndex, disp: i64, size: u32, signed: bool },
    Store { rt: RegIndex, base: RegIndex, disp: i64, size: u32 },
    LoadPair { rt: RegIndex, rt2: RegIndex, base: RegIndex, disp: i64 },
    StorePair { rt: RegIndex, rt2: RegIndex, base: RegIndex, disp: i64 },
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
    Ldxr { rt: RegIndex, base: RegIndex, acquire: bool },
    Stxr { rs: RegIndex, rt: RegIndex, base: RegIndex, release: bool },
    Cas { rs: RegIndex, rt: RegIndex, base: RegIndex, size: u32 },

    // ---- NEON (subset; see armrun-jit) ----
    NeonAdd { vd: u8, vn: u8, vm: u8, lanes: u8 },
    NeonSub { vd: u8, vn: u8, vm: u8, lanes: u8 },
    NeonMul { vd: u8, vn: u8, vm: u8, lanes: u8 },
    NeonFmla { vd: u8, vn: u8, vm: u8, lanes: u8 },
    NeonTbl { vd: u8, vn: u8, vm: u8, tables: u8 },
    NeonLoad { vt: u8, base: RegIndex, disp: i64, size: u32 },
    NeonStore { vt: u8, base: RegIndex, disp: i64, size: u32 },

    /// Fallback: raw 32-bit guest instruction, handled by the interpreter.
    Raw(u32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SysReg {
    TpidrEl0,
    TpidrroEl0,
    CntvctEl0,
    CntfrqEl0,
    Nzcv,
    Fpcr,
    Fpsr,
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
    pub const OPENAT: u64 = 56;
    pub const CLOSE: u64 = 57;
    pub const FSTAT: u64 = 62;
    pub const MMAP: u64 = 222;
    pub const MPROTECT: u64 = 226;
    pub const MUNMAP: u64 = 215;
    pub const BRK: u64 = 214;
    pub const RT_SIGACTION: u64 = 134;
    pub const RT_SIGPROCMASK: u64 = 135;
    pub const RT_SIGRETURN: u64 = 139;
    pub const IOCTL: u64 = 29;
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
}
