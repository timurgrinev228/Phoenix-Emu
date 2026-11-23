//! Pure-Rust KVM ioctl bindings.
//!
//! Linux' KVM ABI is defined in `<linux/kvm.h>` / `<asm/kvm.h>`.  We define
//! the subset we need here as `#[repr(C)]` Rust structs and implement
//! `rustix::ioctl::Ioctl` for them.  Opcode encoding is delegated to rustix'
//! `ioctl::opcode` helpers, which implement the exact `_IO/_IOR/_IOW/_IOWR`
//! bit layout for the target architecture (including the differing
//! POWERPC/SPARC layouts).  No C headers and no C shim are used.

#![allow(non_camel_case_types, missing_docs)]

use core::ffi::c_void;
use rustix::io::Result as IoResult;
use rustix::ioctl::{opcode, Ioctl, IoctlOutput, Opcode};
#[cfg(test)]
use core::mem::size_of;

/// `KVMIO` magic group from `<linux/kvm.h>`.
pub const KVMIO: u8 = 0xAE;

/// `_IO(group, nr)`.
#[inline]
pub const fn io(group: u8, nr: u8) -> Opcode {
    opcode::none(group, nr)
}
/// `_IOR(group, nr, T)`.
#[inline]
pub const fn ior<T>(group: u8, nr: u8) -> Opcode {
    opcode::read::<T>(group, nr)
}
/// `_IOW(group, nr, T)`.
#[inline]
pub const fn iow<T>(group: u8, nr: u8) -> Opcode {
    opcode::write::<T>(group, nr)
}
/// `_IOWR(group, nr, T)`.
#[inline]
pub const fn iowr<T>(group: u8, nr: u8) -> Opcode {
    opcode::read_write::<T>(group, nr)
}

// ---------------------------------------------------------------------------
// Kernel data structures (verified against linux 6.x headers on x86_64)
// ---------------------------------------------------------------------------

/// `struct kvm_userspace_memory_region` (32 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct kvm_userspace_memory_region {
    pub slot: u32,
    pub flags: u32,
    pub guest_phys_addr: u64,
    pub memory_size: u64,
    pub userspace_addr: u64,
}

/// `struct kvm_pit_config` (64 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct kvm_pit_config {
    pub flags: u32,
    pub pad: [u32; 15],
}

/// `struct kvm_clock_data` (48 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct kvm_clock_data {
    pub clock: u64,
    pub flags: u32,
    pub pad: [u32; 9],
}

/// `struct kvm_segment` (24 bytes on x86_64).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct kvm_segment {
    pub base: u64,
    pub limit: u32,
    pub selector: u16,
    pub type_: u8,
    pub present: u8,
    pub dpl: u8,
    pub db: u8,
    pub s: u8,
    pub l: u8,
    pub g: u8,
    pub avl: u8,
    pub unusable: u8,
    pub padding: u8,
}

/// `struct kvm_dtable` (16 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct kvm_dtable {
    pub base: u64,
    pub limit: u16,
    pub padding: [u16; 3],
}

/// `struct kvm_regs` (144 bytes = 18 u64).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct kvm_regs {
    pub rax: u64,
    pub rbx: u64,
    pub rcx: u64,
    pub rdx: u64,
    pub rsi: u64,
    pub rdi: u64,
    pub rsp: u64,
    pub rbp: u64,
    pub r8: u64,
    pub r9: u64,
    pub r10: u64,
    pub r11: u64,
    pub r12: u64,
    pub r13: u64,
    pub r14: u64,
    pub r15: u64,
    pub rip: u64,
    pub rflags: u64,
}

/// `struct kvm_sregs` (312 bytes on x86_64).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct kvm_sregs {
    pub cs: kvm_segment,
    pub ds: kvm_segment,
    pub es: kvm_segment,
    pub fs: kvm_segment,
    pub gs: kvm_segment,
    pub ss: kvm_segment,
    pub tr: kvm_segment,
    pub ldt: kvm_segment,
    pub gdt: kvm_dtable,
    pub idt: kvm_dtable,
    pub cr0: u64,
    pub cr2: u64,
    pub cr3: u64,
    pub cr4: u64,
    pub cr8: u64,
    pub efer: u64,
    pub apic_base: u64,
    pub interrupt_bitmap: [u64; 4],
}

/// `KVM_EXIT_IO` payload (union member at offset 32 of `kvm_run`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct kvm_run_io {
    pub direction: u8, // 0 = IN, 1 = OUT
    pub size: u8,
    pub port: u16,
    pub count: u32,
    pub data_offset: u64, // relative to start of kvm_run
}

/// `KVM_EXIT_MMIO` payload (union member at offset 32 of `kvm_run`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct kvm_run_mmio {
    pub phys_addr: u64,
    pub data: [u8; 8],
    pub len: u32,
    pub is_write: u8,
}

/// The exit union of `struct kvm_run`.  We only model IO and MMIO; the 256
/// byte tail matches the kernel's `char padding[256]` so the union keeps the
/// correct size/alignment and offsets of the members we read.
#[repr(C)]
#[derive(Clone, Copy)]
pub union kvm_run_exit {
    pub io: kvm_run_io,
    pub mmio: kvm_run_mmio,
    pub padding: [u8; 256],
}

/// The head of `struct kvm_run` (first 288 bytes).  The real structure is
/// 2352 bytes on x86_64; we mmap `KVM_GET_VCPU_MMAP_SIZE` bytes and only ever
/// access fields inside this modelled prefix, so the reduced Rust type is
/// ABI-correct for our use.
#[repr(C)]
pub struct kvm_run {
    pub request_interrupt_window: u8,
    pub immediate_exit: u8,
    pub padding1: [u8; 6],
    pub exit_reason: u32,
    pub ready_for_interrupt_injection: u8,
    pub if_flag: u8,
    pub flags: u16,
    pub cr8: u64,
    pub apic_base: u64,
    pub exit: kvm_run_exit,
}

// ---------------------------------------------------------------------------
// Exit reason constants
// ---------------------------------------------------------------------------
pub const KVM_EXIT_UNKNOWN: u32 = 0;
pub const KVM_EXIT_EXCEPTION: u32 = 1;
pub const KVM_EXIT_IO: u32 = 2;
pub const KVM_EXIT_HYPERCALL: u32 = 3;
pub const KVM_EXIT_DEBUG: u32 = 4;
pub const KVM_EXIT_HLT: u32 = 5;
pub const KVM_EXIT_MMIO: u32 = 6;
pub const KVM_EXIT_IRQ_WINDOW_OPEN: u32 = 7;
pub const KVM_EXIT_SHUTDOWN: u32 = 8;
pub const KVM_EXIT_FAIL_ENTRY: u32 = 9;
pub const KVM_EXIT_INTR: u32 = 10;

// ---------------------------------------------------------------------------
// Ioctl wrapper macros
// ---------------------------------------------------------------------------

macro_rules! ioctl_in {
    ($name:ident, $nr:expr, $ty:ty) => {
        #[repr(transparent)]
        pub struct $name(pub $ty);
        unsafe impl Ioctl for $name {
            type Output = i32;
            const IS_MUTATING: bool = true;
            #[inline]
            fn opcode(&self) -> Opcode {
                iow::<$ty>(KVMIO, $nr)
            }
            #[inline]
            fn as_ptr(&mut self) -> *mut c_void {
                &mut self.0 as *mut $ty as *mut c_void
            }
            #[inline]
            unsafe fn output_from_ptr(out: IoctlOutput, _p: *mut c_void) -> IoResult<i32> {
                Ok(out)
            }
        }
    };
}

macro_rules! ioctl_out {
    ($name:ident, $nr:expr, $ty:ty) => {
        #[repr(transparent)]
        pub struct $name(pub $ty);
        unsafe impl Ioctl for $name {
            type Output = $ty;
            const IS_MUTATING: bool = true;
            #[inline]
            fn opcode(&self) -> Opcode {
                ior::<$ty>(KVMIO, $nr)
            }
            #[inline]
            fn as_ptr(&mut self) -> *mut c_void {
                &mut self.0 as *mut $ty as *mut c_void
            }
            #[inline]
            unsafe fn output_from_ptr(_out: IoctlOutput, p: *mut c_void) -> IoResult<$ty> {
                Ok(core::ptr::read(p as *const $ty))
            }
        }
    };
}

macro_rules! ioctl_none {
    ($name:ident, $nr:expr, $out:ty) => {
        #[repr(transparent)]
        pub struct $name(pub ());
        unsafe impl Ioctl for $name {
            type Output = $out;
            const IS_MUTATING: bool = true;
            #[inline]
            fn opcode(&self) -> Opcode {
                io(KVMIO, $nr)
            }
            #[inline]
            fn as_ptr(&mut self) -> *mut c_void {
                core::ptr::null_mut()
            }
            #[inline]
            unsafe fn output_from_ptr(out: IoctlOutput, _p: *mut c_void) -> IoResult<$out> {
                Ok(out as $out)
            }
        }
    };
}

macro_rules! ioctl_arg {
    ($name:ident, $nr:expr, $arg:ty, $out:ty) => {
        #[repr(transparent)]
        pub struct $name(pub $arg);
        unsafe impl Ioctl for $name {
            type Output = $out;
            const IS_MUTATING: bool = true;
            #[inline]
            fn opcode(&self) -> Opcode {
                io(KVMIO, $nr)
            }
            #[inline]
            fn as_ptr(&mut self) -> *mut c_void {
                self.0 as usize as *mut c_void
            }
            #[inline]
            unsafe fn output_from_ptr(out: IoctlOutput, _p: *mut c_void) -> IoResult<$out> {
                Ok(out as $out)
            }
        }
    };
}

// System ioctls.
ioctl_none!(GetApiVersion, 0x00, i32);
ioctl_arg!(CheckExtension, 0x03, u32, i32);
ioctl_none!(GetVcpuMmapSize, 0x04, i32);
ioctl_arg!(CreateVm, 0x01, u32, i32);

// VM ioctls.
ioctl_in!(SetUserMemoryRegion, 0x46, kvm_userspace_memory_region);
ioctl_arg!(SetTssAddr, 0x47, u64, i32);
ioctl_in!(CreatePit2, 0x77, kvm_pit_config);
ioctl_in!(SetClock, 0x7b, kvm_clock_data);

// vCPU ioctls.
ioctl_arg!(CreateVcpu, 0x41, u32, i32);
ioctl_none!(Run, 0x80, i32);
ioctl_out!(GetRegs, 0x81, kvm_regs);
ioctl_in!(SetRegs, 0x82, kvm_regs);
ioctl_out!(GetSregs, 0x83, kvm_sregs);
ioctl_in!(SetSregs, 0x84, kvm_sregs);

// udmabuf ioctl (`<linux/udmabuf.h>`): `_IOW('u', 0x42, struct udmabuf_create)`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct udmabuf_create {
    pub memfd: u32,
    pub flags: u32,
    pub offset: u64,
    pub size: u64,
}
#[repr(transparent)]
pub struct UdmabufCreate(pub udmabuf_create);
unsafe impl Ioctl for UdmabufCreate {
    type Output = i32;
    const IS_MUTATING: bool = true;
    #[inline]
    fn opcode(&self) -> Opcode {
        iow::<udmabuf_create>(b'u', 0x42)
    }
    #[inline]
    fn as_ptr(&mut self) -> *mut c_void {
        &mut self.0 as *mut udmabuf_create as *mut c_void
    }
    #[inline]
    unsafe fn output_from_ptr(out: IoctlOutput, _p: *mut c_void) -> IoResult<i32> {
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Expected values produced by the host kernel headers (verified with a
    // native C probe against <linux/kvm.h> on x86_64).
    #[test]
    fn io_opcode_constants_match_kernel_headers() {
        assert_eq!(GetApiVersion(()).opcode() as u64, 0xae00);
        assert_eq!(CreateVm(0).opcode() as u64, 0xae01);
        assert_eq!(CheckExtension(0).opcode() as u64, 0xae03);
        assert_eq!(GetVcpuMmapSize(()).opcode() as u64, 0xae04);
        assert_eq!(CreateVcpu(0).opcode() as u64, 0xae41);
        assert_eq!(SetTssAddr(0).opcode() as u64, 0xae47);
        assert_eq!(Run(()).opcode() as u64, 0xae80);
        assert_eq!(SetUserMemoryRegion(Default::default()).opcode() as u64, 0x4020ae46);
        assert_eq!(CreatePit2(Default::default()).opcode() as u64, 0x4040ae77);
        assert_eq!(SetClock(Default::default()).opcode() as u64, 0x4030ae7b);
        assert_eq!(GetRegs(Default::default()).opcode() as u64, 0x8090ae81);
        assert_eq!(SetRegs(Default::default()).opcode() as u64, 0x4090ae82);
        assert_eq!(GetSregs(Default::default()).opcode() as u64, 0x8138ae83);
        assert_eq!(SetSregs(Default::default()).opcode() as u64, 0x4138ae84);
    }

    #[test]
    fn struct_sizes_match_x86_64_abi() {
        assert_eq!(size_of::<kvm_userspace_memory_region>(), 32);
        assert_eq!(size_of::<kvm_pit_config>(), 64);
        assert_eq!(size_of::<kvm_clock_data>(), 48);
        assert_eq!(size_of::<kvm_segment>(), 24);
        assert_eq!(size_of::<kvm_dtable>(), 16);
        assert_eq!(size_of::<kvm_regs>(), 144);
        assert_eq!(size_of::<kvm_sregs>(), 312);
        assert_eq!(size_of::<kvm_run_io>(), 16);
        assert_eq!(size_of::<kvm_run_mmio>(), 24);
        assert_eq!(core::mem::offset_of!(kvm_run, exit_reason), 8);
        assert_eq!(core::mem::offset_of!(kvm_run, cr8), 16);
        assert_eq!(core::mem::offset_of!(kvm_run, apic_base), 24);
        assert_eq!(core::mem::offset_of!(kvm_run, exit), 32);
    }

    #[test]
    fn udmabuf_opcode_matches_header() {
        // _IOW('u', 0x42, struct udmabuf_create{24}) == 0x4018'7542
        assert_eq!(UdmabufCreate(Default::default()).opcode() as u64, 0x4018_7542);
    }
}
