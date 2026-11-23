//! AAPCS64 <-> System V AMD64 argument/return conversion tables and helpers.
//!
//! # Forward direction (guest calls host)
//!
//! AAPCS64 integer args `x0..x7` map to SysV `rdi,rsi,rdx,rcx,r8,r9`; FP args
//! `v0..v7` map to `xmm0..xmm7`. AAPCS64 has 8 integer arg registers, SysV only
//! 6, so `x6/x7` typically spill to the host outgoing stack area. Stack
//! arguments keep their 8-byte slot packing; the whole outgoing area is
//! rounded up to 16 bytes so `rsp % 16 == 8` at the call site (SysV requires
//! 16-byte alignment *before* `call`, which pushes the return address).
//!
//! # Reverse direction (host calls guest, critical path)
//!
//! The host enters a Rust `extern "C"` trampoline with SysV args. We translate
//! them back into a [`CpuState`] (x0..x7 / v0..v7) and call the guest PC through
//! [`crate::GuestCall`]. Returns are converted the other way.
//!
//! # Documented ABI gaps
//!
//! * `phoenix_emu_ir::CpuState` has **no** `v0..v7` fields. FP/SIMD state lives in
//!   the companion [`FpRegs`] buffer that the JIT must keep in sync. Until
//!   `phoenix-emu-ir` grows a `v` array, FP args/returns require that buffer.
//! * Sub-64-bit integer args are transferred as full 64-bit register images;
//!   sign/zero extension rules are the caller's responsibility (both ABIs
//!   agree for typical C `int`/`unsigned` prototypes).
//! * Homogeneous Aggregates (HFA/HVA) are classified as FP-class, but only the
//!   low 64 bits of each `v` register are transferred; 128-bit NEON vectors
//!   and HFA of 3-4 doubles are **not** supported.
//! * Structs larger than 16 bytes, sret (hidden return pointer), and varargs
//!   (`AL` / `x8` in AAPCS64, `al` in SysV) are **not** supported.
//! * Reverse callbacks with SysV stack args (>6 integer or >8 FP args) or
//!   guest stack args (>8 integer / >8 FP) are passed as zero.

use phoenix_emu_ir::CpuState;
use crate::spec::AbiType;

/// SysV AMD64 integer argument register order (`rdi, rsi, rdx, rcx, r8, r9`).
pub const SYSV_INT_REGS: [&str; 6] = ["rdi", "rsi", "rdx", "rcx", "r8", "r9"];
/// SysV AMD64 SSE argument registers (`xmm0..xmm7`).
pub const SYSV_SSE_REGS: [&str; 8] = [
    "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7",
];
/// AAPCS64 integer argument registers (`x0..x7`).
pub const AAPCS64_INT_REGS: [&str; 8] = ["x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7"];
/// AAPCS64 FP/SIMD argument registers (`v0..v7`; v8..v15 are callee-saved).
pub const AAPCS64_FP_REGS: [&str; 8] = ["v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7"];

const fn align_up(v: u32, a: u32) -> u32 {
    (v + a - 1) & !(a - 1)
}

fn stack_bytes_for(ty: AbiType) -> u32 {
    let s = ty.size_bytes() as u32;
    if s <= 8 { 8 } else { align_up(s, 8) }
}

/// Companion FP/SIMD register file. `CpuState` (phoenix-emu-ir) currently exposes
/// only the integer registers, so the JIT keeps this buffer alongside it.
#[repr(C, align(16))]
#[derive(Clone, Debug)]
pub struct FpRegs {
    pub v: [u128; 32],
    pub fpsr: u32,
    pub fpcr: u32,
}

impl Default for FpRegs {
    fn default() -> Self {
        Self::new()
    }
}

impl FpRegs {
    pub fn new() -> Self {
        Self { v: [0; 32], fpsr: 0, fpcr: 0 }
    }
}

/// Where a value lives on the AAPCS64 (guest) side.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GuestLoc {
    /// Integer register `xN`. A 16-byte struct occupies `xN` and `xN+1`.
    Gpr(u8),
    /// FP/SIMD register `vN` (only the low 64 bits are transferred).
    Fp(u8),
    /// Byte offset from the guest stack pointer at the call site.
    Stack(u32),
}

/// Where a value lives on the SysV AMD64 (host) side.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HostLoc {
    /// Integer register index 0..5 (rdi..r9). A 16-byte struct occupies `i,i+1`.
    Gpr(u8),
    /// SSE register index 0..7 (xmm0..xmm7).
    Xmm(u8),
    /// Byte offset in the outgoing argument area.
    Stack(u32),
}

/// One argument's placement in both ABIs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArgSlot {
    pub ty: AbiType,
    pub guest: GuestLoc,
    pub host: HostLoc,
}

/// Result of classifying a signature. Pure data; safe to build in tests
/// without executing translated code.
#[derive(Clone, Debug, Default)]
pub struct AbiLayout {
    pub slots: Vec<ArgSlot>,
    pub guest_gprs_used: u8,
    pub guest_fprs_used: u8,
    pub host_gprs_used: u8,
    pub host_xmms_used: u8,
    /// Guest stack argument area, rounded to 16 bytes.
    pub guest_stack_bytes: u32,
    /// Host outgoing stack argument area, rounded to 16 bytes.
    pub host_stack_bytes: u32,
}

/// Classify `args` into [`AbiLayout`].
pub fn build_layout(args: &[AbiType]) -> AbiLayout {
    let mut out = AbiLayout::default();
    let (mut g64, mut f64c, mut gs) = (0u8, 0u8, 0u32);
    let (mut hg, mut hx, mut hs) = (0u8, 0u8, 0u32);

    for &ty in args {
        if ty.is_void() {
            continue;
        }
        let fp = ty.is_fp_class();
        let ng = ty.gpr_slots();

        let guest = if fp {
            if f64c < 8 {
                let r = f64c;
                f64c += 1;
                GuestLoc::Fp(r)
            } else {
                let o = gs;
                gs += stack_bytes_for(ty);
                GuestLoc::Stack(o)
            }
        } else if g64 + ng <= 8 {
            let r = g64;
            g64 += ng;
            GuestLoc::Gpr(r)
        } else {
            let o = gs;
            gs += stack_bytes_for(ty);
            GuestLoc::Stack(o)
        };

        let host = if fp {
            if hx < 8 {
                let r = hx;
                hx += 1;
                HostLoc::Xmm(r)
            } else {
                let o = hs;
                hs += stack_bytes_for(ty);
                HostLoc::Stack(o)
            }
        } else if hg + ng <= 6 {
            let r = hg;
            hg += ng;
            HostLoc::Gpr(r)
        } else {
            let o = hs;
            hs += stack_bytes_for(ty);
            HostLoc::Stack(o)
        };

        out.slots.push(ArgSlot { ty, guest, host });
    }

    out.guest_gprs_used = g64;
    out.guest_fprs_used = f64c;
    out.host_gprs_used = hg;
    out.host_xmms_used = hx;
    out.guest_stack_bytes = align_up(gs, 16);
    out.host_stack_bytes = align_up(hs, 16);
    out
}

/// A materialized SysV call frame, ready for the JIT to load into host regs.
#[derive(Clone, Debug, Default)]
pub struct HostCallFrame {
    /// `rdi..r9` bit patterns.
    pub gpr: [u64; 6],
    /// low 64 bits of `xmm0..xmm7`.
    pub xmm: [u64; 8],
    /// Outgoing stack area; length equals [`AbiLayout::host_stack_bytes`].
    pub stack: Vec<u8>,
}

fn read_guest_arg<F>(
    cpu: &CpuState,
    fp: &FpRegs,
    slot: &ArgSlot,
    mut read_stack: F,
) -> [u8; 16]
where
    F: FnMut(u32) -> u8,
{
    let mut b = [0u8; 16];
    let n = slot.ty.size_bytes() as usize;
    match slot.guest {
        GuestLoc::Gpr(r) => {
            let lo = cpu.x[r as usize].to_le_bytes();
            b[..8.min(n)].copy_from_slice(&lo[..8.min(n)]);
            if n > 8 && (r as usize) + 1 < 31 {
                let hi = cpu.x[r as usize + 1].to_le_bytes();
                b[8..n].copy_from_slice(&hi[..n - 8]);
            }
        }
        GuestLoc::Fp(r) => {
            let lo = (fp.v[r as usize] as u64).to_le_bytes();
            b[..8.min(n)].copy_from_slice(&lo[..8.min(n)]);
        }
        GuestLoc::Stack(off) => {
            for i in 0..n {
                b[i] = read_stack(off + i as u32);
            }
        }
    }
    b
}

fn write_host_arg(frame: &mut HostCallFrame, slot: &ArgSlot, b: &[u8; 16]) {
    let n = slot.ty.size_bytes() as usize;
    match slot.host {
        HostLoc::Gpr(i) => {
            frame.gpr[i as usize] = u64::from_le_bytes(b[..8].try_into().unwrap());
            if n > 8 && (i as usize) + 1 < 6 {
                frame.gpr[i as usize + 1] = u64::from_le_bytes(b[8..16].try_into().unwrap());
            }
        }
        HostLoc::Xmm(i) => {
            frame.xmm[i as usize] = u64::from_le_bytes(b[..8].try_into().unwrap());
        }
        HostLoc::Stack(off) => {
            let end = off as usize + n;
            if end <= frame.stack.len() {
                frame.stack[off as usize..end].copy_from_slice(&b[..n]);
            }
        }
    }
}

/// Build the host call frame from a guest `CpuState` + `FpRegs`.
///
/// `read_stack(byte_offset_from_guest_sp)` supplies guest stack argument bytes;
/// pass `|_| 0` if the caller has no stack args (the common case).
pub fn build_forward_frame<F>(
    cpu: &CpuState,
    fp: &FpRegs,
    layout: &AbiLayout,
    mut read_stack: F,
) -> HostCallFrame
where
    F: FnMut(u32) -> u8,
{
    let mut frame = HostCallFrame {
        stack: vec![0u8; layout.host_stack_bytes as usize],
        ..Default::default()
    };
    for slot in &layout.slots {
        let b = read_guest_arg(cpu, fp, slot, &mut read_stack);
        write_host_arg(&mut frame, slot, &b);
    }
    frame
}

/// Return value bit patterns coming back from a host call.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ReturnBits {
    /// `rax` (and `rdx` for `int2` when needed).
    pub int: u64,
    pub int2: u64,
    /// low 64 bits of `xmm0` (reinterpret as f32/f64 by the caller).
    pub fp: u64,
}

/// Write a host return value into the guest state.
pub fn host_return_to_guest(cpu: &mut CpuState, fp: &mut FpRegs, ret: AbiType, bits: ReturnBits) {
    match ret {
        AbiType::Void => {}
        AbiType::F32 => {
            fp.v[0] = u64::from(bits.fp as u32) as u128;
        }
        AbiType::F64 => {
            fp.v[0] = bits.fp as u128;
        }
        AbiType::Struct { size, float_aggregate } => {
            if float_aggregate {
                fp.v[0] = bits.fp as u128;
            } else if size as usize > 8 {
                cpu.x[0] = bits.int;
                cpu.x[1] = bits.int2;
            } else {
                cpu.x[0] = bits.int;
            }
        }
        _ => cpu.x[0] = bits.int,
    }
}

/// Read a guest return value for delivery back to the host.
pub fn guest_return_to_host(cpu: &CpuState, fp: &FpRegs, ret: AbiType) -> ReturnBits {
    match ret {
        AbiType::Void => ReturnBits::default(),
        // AAPCS64 writes the float result to the low 32 bits of v0; the upper
        // bits of the NEON register are unspecified. SysV returns f32 in the
        // low 32 bits of xmm0, so strip the garbage before building ReturnBits
        // (the trampoline materializes it as an f64 image).
        AbiType::F32 => ReturnBits { fp: (fp.v[0] as u32) as u64, ..Default::default() },
        AbiType::F64 => ReturnBits { fp: fp.v[0] as u64, ..Default::default() },
        AbiType::Struct { size, float_aggregate } => {
            if float_aggregate {
                ReturnBits { fp: fp.v[0] as u64, ..Default::default() }
            } else if size as usize > 8 {
                ReturnBits { int: cpu.x[0], int2: cpu.x[1], ..Default::default() }
            } else {
                ReturnBits { int: cpu.x[0], ..Default::default() }
            }
        }
        _ => ReturnBits { int: cpu.x[0], ..Default::default() },
    }
}

/// Fill guest registers from SysV argument registers (reverse direction).
///
/// `ints` are `rdi..r9`, `sse` are the low 64 bits of `xmm0..xmm7`.
/// `write_stack(byte_offset, bytes)` writes guest stack args when available;
/// SysV stack args in the reverse direction are currently unsupported (zero).
pub fn fill_guest_args_from_sysv(
    cpu: &mut CpuState,
    fp: &mut FpRegs,
    layout: &AbiLayout,
    ints: &[u64; 6],
    sse: &[u64; 8],
    write_stack: &mut dyn FnMut(u32, &[u8]),
) {
    for slot in &layout.slots {
        let mut b = [0u8; 16];
        let n = slot.ty.size_bytes() as usize;
        match slot.host {
            HostLoc::Gpr(i) => {
                b[..8.min(n)].copy_from_slice(&ints[i as usize].to_le_bytes()[..8.min(n)]);
                if n > 8 && (i as usize) + 1 < 6 {
                    b[8..n].copy_from_slice(&ints[i as usize + 1].to_le_bytes()[..n - 8]);
                }
            }
            HostLoc::Xmm(i) => {
                b[..8.min(n)].copy_from_slice(&sse[i as usize].to_le_bytes()[..8.min(n)]);
            }
            HostLoc::Stack(_) => {
                // Gap: host stack args in reverse callbacks are not transferred.
                continue;
            }
        }
        match slot.guest {
            GuestLoc::Gpr(r) => {
                cpu.x[r as usize] = u64::from_le_bytes(b[..8].try_into().unwrap());
                if n > 8 && (r as usize) + 1 < 31 {
                    cpu.x[r as usize + 1] = u64::from_le_bytes(b[8..16].try_into().unwrap());
                }
            }
            GuestLoc::Fp(r) => {
                fp.v[r as usize] = u64::from_le_bytes(b[..8].try_into().unwrap()) as u128;
            }
            GuestLoc::Stack(off) => write_stack(off, &b[..n]),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spec::AbiType::*;

    #[test]
    fn abi_map_tables_are_correct() {
        assert_eq!(SYSV_INT_REGS, ["rdi", "rsi", "rdx", "rcx", "r8", "r9"]);
        assert_eq!(AAPCS64_INT_REGS[7], "x7");
        assert_eq!(AAPCS64_FP_REGS[0], "v0");
        assert_eq!(SYSV_SSE_REGS[7], "xmm7");
    }

    #[test]
    fn layout_maps_first_args_to_regs() {
        let l = build_layout(&[I64, Ptr, F64, F32]);
        assert_eq!(l.slots.len(), 4);
        assert_eq!(l.slots[0].guest, GuestLoc::Gpr(0));
        assert_eq!(l.slots[0].host, HostLoc::Gpr(0));
        assert_eq!(l.slots[2].guest, GuestLoc::Fp(0));
        assert_eq!(l.slots[2].host, HostLoc::Xmm(0));
        assert_eq!(l.slots[3].guest, GuestLoc::Fp(1));
        assert_eq!(l.host_stack_bytes, 0);
    }

    #[test]
    fn layout_spills_x6_x7_to_host_stack_and_aligns_16() {
        // 7 integer args: x0..x6 on guest, rdi..r9 + 1 stack slot on host.
        let l = build_layout(&[I64, I64, I64, I64, I64, I64, I64]);
        assert_eq!(l.guest_gprs_used, 7);
        assert_eq!(l.host_gprs_used, 6);
        assert_eq!(l.slots[6].guest, GuestLoc::Gpr(6));
        assert_eq!(l.slots[6].host, HostLoc::Stack(0));
        assert_eq!(l.host_stack_bytes, 16);
        assert_eq!(l.guest_stack_bytes, 0);
    }

    #[test]
    fn layout_16_byte_struct_uses_two_regs() {
        let l = build_layout(&[AbiType::s(16, false), I32]);
        assert_eq!(l.slots[0].guest, GuestLoc::Gpr(0));
        assert_eq!(l.slots[1].guest, GuestLoc::Gpr(2));
        assert_eq!(l.slots[1].host, HostLoc::Gpr(2));
    }

    #[test]
    fn forward_conversion_moves_regs_and_stack() {
        // 7 integer args + 1 double: guest fits x0..x6, host spills the 7th
        // integer arg onto the outgoing stack area.
        let l = build_layout(&[I64, F64, I64, I64, I64, I64, I64, I64]);
        let mut cpu = CpuState::new(0, 0x1000, 0);
        let mut fp = FpRegs::new();
        cpu.x[0] = 11;
        cpu.x[1] = 22; // arg 2 (F64) uses v0, so x1 is arg 3
        cpu.x[2] = 33; // 4th arg -> rdx (not asserted)
        cpu.x[5] = 55;
        cpu.x[6] = 66;
        fp.v[0] = 1.5f64.to_bits() as u128;
        let frame = build_forward_frame(&cpu, &fp, &l, |off| (0xA0u8).wrapping_add(off as u8));
        assert_eq!(frame.gpr[0], 11);
        assert_eq!(frame.xmm[0], 1.5f64.to_bits());
        assert_eq!(frame.gpr[1], 22); // 3rd arg -> guest x1 -> rsi
        assert_eq!(frame.gpr[5], 55); // 6th int arg -> r9
        assert_eq!(frame.stack[0], 66); // 7th int arg: guest x6 -> host stack slot 0
    }

    #[test]
    fn forward_conversion_reads_guest_stack() {
        // 9 integer args: guest x0..x7 + 1 stack arg; host rdi..r9 + 3 stack args.
        let args = [I64; 9];
        let l = build_layout(&args);
        let cpu = CpuState::new(0, 0x2000, 0);
        let fp = FpRegs::new();
        let frame = build_forward_frame(&cpu, &fp, &l, |off| 0xC0u8.wrapping_add(off as u8));
        assert_eq!(l.guest_stack_bytes, 16);
        assert_eq!(l.host_stack_bytes, 32);
        assert_eq!(frame.stack[0], 0); // guest x6
        assert_eq!(frame.stack[8], 0); // guest x7
        assert_eq!(frame.stack[16], 0xC0); // guest stack arg -> host stack slot 16
    }

    #[test]
    fn return_conversion_roundtrip() {
        let mut cpu = CpuState::new(0, 0, 0);
        let mut fp = FpRegs::new();
        host_return_to_guest(&mut cpu, &mut fp, F64, ReturnBits { fp: 2.5f64.to_bits(), ..Default::default() });
        assert_eq!(fp.v[0] as u64, 2.5f64.to_bits());
        assert_eq!(guest_return_to_host(&cpu, &fp, F64).fp, 2.5f64.to_bits());
        // AAPCS64 f32 return: high 32 bits of v0 are garbage.
        fp.v[0] = 0xDEAD_BEEF_0000_0000u128 | (1.5f32.to_bits() as u64) as u128;
        assert_eq!(guest_return_to_host(&cpu, &fp, F32).fp, 1.5f32.to_bits() as u64);
        cpu.x[0] = 0x1234;
        assert_eq!(guest_return_to_host(&cpu, &fp, Ptr).int, 0x1234);
    }
}
