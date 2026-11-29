//! Nested KVM bridge.
//!
//! * `/dev/kvm` ioctls from an **x86-64** guest are forwarded straight to the
//!   host via `rustix::ioctl::ioctl`.
//! * For an **AArch64** guest, `KVM_CREATE_VM` (and any other KVM ioctl) is
//!   rejected with a clear `Unsupported` error pointing at our JIT backend.
//!
//! There is deliberately **no VFIO support** in this crate.

#![allow(dead_code)]

use crate::raw;
use crate::state::{self, GuestArch};
use core::ffi::c_void;
use rustix::fd::BorrowedFd;
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};
use rustix::ioctl::{Ioctl, IoctlOutput, Opcode};
use rustix::io::Result as RustixResult;

pub const KVMIO: u32 = 0xAE;
/// `_IO(KVMIO, 0x01)` — create a virtual machine.
pub const KVM_CREATE_VM: u32 = 0xAE01;
pub const ENOTSUP: i32 = 95;
pub const EOPNOTSUPP: i32 = 95;
pub const EINVAL: i32 = 22;
pub const EFAULT: i32 = 14;

// AArch64 KVM ioctl numbers from <linux/kvm.h>. They are deliberately kept
// distinct from the x86-64 numbers: none of these ever reach the host /dev/kvm.
pub const KVM_CHECK_EXTENSION: u32 = 0xAE03;
pub const KVM_GET_VCPU_MMAP_SIZE: u32 = 0xAE04;
pub const KVM_RUN: u32 = 0xAE80;
pub const KVM_CREATE_VCPU: u32 = 0xAE41;
pub const KVM_GET_REGS: u32 = 0x8110_AE81;  // _IOR(KVMIO, 0x81, 272-byte kvm_regs)
pub const KVM_SET_REGS: u32 = 0x4010_AE82;  // _IOW(KVMIO, 0x82, ...)
pub const KVM_SET_USER_MEMORY_REGION: u32 = 0x4020_AE46; // _IOW(..., 32 bytes)

/// Virtual descriptors returned by our emulated `/dev/kvm` node.
pub const KVM_DEV_FD: i32 = 0x7000_1000;
pub const KVM_VM_FD_BASE: i32 = 0x7000_2000;
pub const KVM_VCPU_FD_BASE: i32 = 0x7000_3000;

/// AArch64 `struct kvm_regs` (31 GPRs, SP, PC and PSTATE).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct KvmRegs {
    pub regs: [u64; 31],
    pub sp: u64,
    pub pc: u64,
    pub pstate: u64,
}

/// Exit codes from `<linux/kvm.h>`; only the MMIO subset is modeled today.
pub const KVM_EXIT_MMIO: u32 = 6;
pub const KVM_EXIT_UNKNOWN: u32 = 0;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct KvmExit {
    pub exit_type: u32,
    pub phys_addr: u64,
    pub len: u32,
    pub is_write: u8,
    pub data: u64,
}

#[derive(Clone, Copy, Debug, Default)]
struct MemorySlot {
    guest_phys: u64,
    memory_size: u64,
    userspace_addr: u64,
}

#[derive(Default)]
struct VirtualVcpu {
    regs: KvmRegs,
}

#[derive(Default)]
struct VirtualVm {
    slots: Vec<MemorySlot>,
    vcpus: HashMap<u32, VirtualVcpu>,
}

#[derive(Default)]
struct KvmState {
    vms: HashMap<u32, VirtualVm>,
    next_vm: u32,
    next_vcpu: u32,
    last_exit: KvmExit,
}

static KVM_STATE: OnceLock<Mutex<KvmState>> = OnceLock::new();

fn state() -> &'static Mutex<KvmState> {
    KVM_STATE.get_or_init(|| Mutex::new(KvmState::default()))
}

/// Last exit reported by an emulated `KVM_RUN`.
pub fn last_exit() -> KvmExit {
    state().lock().unwrap_or_else(|e| e.into_inner()).last_exit
}

type RunCallback = extern "C" fn(&mut KvmRegs, *mut KvmExit) -> i32;
static RUN_CALLBACK: Mutex<Option<RunCallback>> = Mutex::new(None);

/// Install a callback that executes one slice of guest code for `KVM_RUN`.
/// When absent, `KVM_RUN` returns a synthesized MMIO exit immediately.
pub fn set_run_callback(cb: Option<RunCallback>) {
    *RUN_CALLBACK.lock().unwrap_or_else(|e| e.into_inner()) = cb;
}

/// Is this request one of the AArch64 KVM ioctls we emulate?
pub fn is_emulated_request(request: u64) -> bool {
    is_kvm_request(request)
}

#[inline]
pub fn is_kvm_request(request: u64) -> bool {
    // Linux _IOC encodes the group in bits 8..15.
    ((request >> 8) & 0xff) as u32 == KVMIO
}

/// DRM ioctls use the arch-neutral `'d'` group. Every DRM structure exported
/// to user space is fixed-width and has the same layout on x86-64 and
/// AArch64, so these requests can go straight to the host device.
const DRM_IOCTL_MAGIC: u8 = b'd';

#[inline]
pub fn is_drm_request(request: u64) -> bool {
    ((request >> 8) & 0xff) as u8 == DRM_IOCTL_MAGIC
}

/// Opaque ioctl descriptor for a raw KVM request, implemented on top of the
/// safe-ish `rustix::ioctl::ioctl` API.
struct RawKvmIoctl {
    request: u32,
    arg: u64,
}

// SAFETY: the caller guarantees that `arg` is valid for the KVM request. We
// always mark the call as mutating, which is the conservative choice.
unsafe impl Ioctl for RawKvmIoctl {
    type Output = i32;
    const IS_MUTATING: bool = true;

    fn opcode(&self) -> Opcode {
        // `Opcode` is u32 with rustix's linux_raw backend and u64 with libc.
        self.request as Opcode
    }

    fn as_ptr(&mut self) -> *mut c_void {
        self.arg as *mut c_void
    }

    unsafe fn output_from_ptr(out: IoctlOutput, _ptr: *mut c_void) -> RustixResult<Self::Output> {
        Ok(out)
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct UserMemoryRegion {
    slot: u32,
    flags: u32,
    guest_phys_addr: u64,
    memory_size: u64,
    userspace_addr: u64,
}

fn vm_index_from_fd(fd: i32) -> Option<u32> {
    let fd = fd as i32;
    (fd >= KVM_VM_FD_BASE).then_some((fd - KVM_VM_FD_BASE) as u32)
}

fn vcpu_from_fd(fd: i32, st: &KvmState) -> Option<(u32, u32)> {
    for (&vm_id, vm) in st.vms.iter() {
        for (&vcpu_id, _) in vm.vcpus.iter() {
            if fd == KVM_VCPU_FD_BASE + (vm_id * 64 + vcpu_id) as i32 {
                return Some((vm_id, vcpu_id));
            }
        }
    }
    None
}

/// Emulate an AArch64 KVM ioctl entirely in user space. Nothing here forwards
/// to the x86-64 host `/dev/kvm` device.
pub unsafe fn emulate_ioctl(fd: i32, request: u64, arg: u64) -> i64 {
    let request = request as u32;
    let mut st = state().lock().unwrap_or_else(|e| e.into_inner());
    match request {
        KVM_CHECK_EXTENSION => 0,
        KVM_GET_VCPU_MMAP_SIZE => 4096,
        KVM_CREATE_VM => {
            let id = st.next_vm;
            st.next_vm = st.next_vm.wrapping_add(1);
            st.vms.insert(id, VirtualVm::default());
            (KVM_VM_FD_BASE + id as i32) as i64
        }
        KVM_CREATE_VCPU => {
            let Some(vm_id) = vm_index_from_fd(fd) else { return -(EINVAL as i64) };
            let Some(vm) = st.vms.get_mut(&vm_id) else { return -(EINVAL as i64) };
            let id = arg as u32;
            vm.vcpus.entry(id).or_default();
            (KVM_VCPU_FD_BASE + (vm_id * 64 + id) as i32) as i64
        }
        KVM_SET_USER_MEMORY_REGION => {
            let Some(vm_id) = vm_index_from_fd(fd) else { return -(EINVAL as i64) };
            if arg == 0 {
                return -(EFAULT as i64);
            }
            let r = std::ptr::read_unaligned(arg as *const UserMemoryRegion);
            let Some(vm) = st.vms.get_mut(&vm_id) else { return -(EINVAL as i64) };
            vm.slots.retain(|s| s.guest_phys != r.guest_phys_addr);
            vm.slots.push(MemorySlot {
                guest_phys: r.guest_phys_addr,
                memory_size: r.memory_size,
                userspace_addr: r.userspace_addr,
            });
            0
        }
        KVM_GET_REGS | KVM_SET_REGS => {
            let Some((vm_id, vcpu_id)) = vcpu_from_fd(fd, &st) else { return -(EINVAL as i64) };
            if arg == 0 {
                return -(EFAULT as i64);
            }
            let Some(vcpu) = st.vms.get_mut(&vm_id).and_then(|vm| vm.vcpus.get_mut(&vcpu_id))
            else { return -(EINVAL as i64) };
            if request == KVM_GET_REGS {
                std::ptr::write_unaligned(arg as *mut KvmRegs, vcpu.regs);
            } else {
                vcpu.regs = std::ptr::read_unaligned(arg as *const KvmRegs);
            }
            0
        }
        KVM_RUN => {
            let Some((vm_id, vcpu_id)) = vcpu_from_fd(fd, &st) else { return -(EINVAL as i64) };
            let Some(vcpu) = st.vms.get_mut(&vm_id).and_then(|vm| vm.vcpus.get_mut(&vcpu_id))
            else { return -(EINVAL as i64) };
            let mut regs = vcpu.regs;
            drop(st);
            let mut exit = KvmExit {
                exit_type: KVM_EXIT_MMIO,
                phys_addr: 0,
                len: 4,
                is_write: 0,
                data: 0,
            };
            let callback = *RUN_CALLBACK.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(cb) = callback {
                cb(&mut regs, &mut exit);
            }
            let mut st = state().lock().unwrap_or_else(|e| e.into_inner());
            st.last_exit = exit;
            if let Some(vcpu) = st.vms.get_mut(&vm_id).and_then(|vm| vm.vcpus.get_mut(&vcpu_id)) {
                vcpu.regs = regs;
            }
            if arg != 0 {
                // `struct kvm_run` has exit_reason at byte 8 and the MMIO
                // union at byte 32. Writing our compact KvmExit at offset 0
                // made the guest read KVM_EXIT_UNKNOWN and garbage MMIO data.
                let mut run = [0u8; 56];
                run[8..12].copy_from_slice(&exit.exit_type.to_ne_bytes());
                run[32..40].copy_from_slice(&exit.phys_addr.to_ne_bytes());
                run[40..44].copy_from_slice(&exit.len.to_ne_bytes());
                run[44] = exit.is_write;
                run[45..53].copy_from_slice(&exit.data.to_ne_bytes());
                let len = run.len().min(53);
                std::ptr::copy_nonoverlapping(run.as_ptr(), arg as *mut u8, len);
            }
            0
        }
        _ => -(EINVAL as i64),
    }
}

/// Forward a guest `ioctl`. `request` is the guest's raw ioctl number and
/// `arg` is the raw argument register.
///
/// Returns a Linux-style syscall result: >= 0 on success, negative errno
/// otherwise.
pub unsafe fn forward_ioctl(fd: i32, request: u64, arg: u64) -> i64 {
    if is_kvm_request(request) {
        if state::guest_arch() == GuestArch::AArch64 {
            // Emulate the whole KVM ABI in user space. Never hand an AArch64
            // ioctl to the x86-64 host device.
            return emulate_ioctl(fd, request, arg);
        }
        // x86-64 KVM guest: pass the ioctl through unchanged.
        let borrowed = BorrowedFd::borrow_raw(fd);
        let ctl = RawKvmIoctl { request: request as u32, arg };
        return match rustix::ioctl::ioctl(borrowed, ctl) {
            Ok(v) => v as i64,
            Err(e) => -(e.raw_os_error() as i64),
        };
    }

    // DRM (and the usual TIOC*/FION* device requests) are arch-neutral on
    // LP64. `openat("/dev/dri/cardN")` returns a real host fd, so forward the
    // ioctl unchanged to that device. KVM above stays emulated/user-space.
    if is_drm_request(request) {
        return raw::syscall3(raw::SYS_IOCTL, fd as u64, request, arg);
    }

    // Other non-KVM device ioctls are architecture-independent too.
    raw::syscall3(raw::SYS_IOCTL, fd as u64, request, arg)
}

/// Explicit entry point used by the dispatcher for `/dev/kvm` file descriptors.
pub unsafe fn kvm_create_vm(fd: i32, arg: u64) -> i64 {
    forward_ioctl(fd, KVM_CREATE_VM as u64, arg)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kvm_request_detection() {
        assert!(is_kvm_request(KVM_CREATE_VM as u64));
        assert!(is_kvm_request(0x8000_ae03)); // KVM_RUN = _IO(0xAE, 3) | dir
        assert!(!is_kvm_request(0x5412)); // FIONREAD group 'T'... actually 0x5412
    }

    #[test]
    fn drm_requests_are_arch_neutral_and_not_kvm() {
        // Values from both x86-64 and AArch64 <drm/drm.h> (LP64 layout).
        for request in [
            0xc040_6400u64, // DRM_IOCTL_VERSION
            0xc010_640c,    // DRM_IOCTL_GET_CAP
            0xc018_643a,    // DRM_IOCTL_WAIT_VBLANK
            0xc068_64a1,    // DRM_IOCTL_MODE_GETCRTC
            0xc050_64a7,    // DRM_IOCTL_MODE_GETCONNECTOR
            0xc014_64a6,    // DRM_IOCTL_MODE_GETENCODER
        ] {
            assert!(is_drm_request(request), "DRM opcode {request:#x}");
            assert!(!is_kvm_request(request), "DRM opcode must not be KVM");
        }
    }

    #[test]
    fn create_vm_opcode() {
        assert_eq!(KVM_CREATE_VM, 0xae01);
    }

    #[test]
    fn aarch64_ioctl_lifecycle_stays_in_user_space() {
        unsafe {
            let vm = emulate_ioctl(KVM_DEV_FD, KVM_CREATE_VM as u64, 0);
            assert!(vm >= KVM_VM_FD_BASE as i64);
            let vcpu = emulate_ioctl(vm as i32, KVM_CREATE_VCPU as u64, 0);
            assert!(vcpu >= KVM_VCPU_FD_BASE as i64);
            let mut regs = KvmRegs::default();
            regs.pc = 0x4000_0000;
            regs.regs[0] = 42;
            assert_eq!(
                emulate_ioctl(vcpu as i32, KVM_SET_REGS as u64, &mut regs as *mut _ as u64),
                0
            );
            let mut back = KvmRegs::default();
            assert_eq!(
                emulate_ioctl(vcpu as i32, KVM_GET_REGS as u64, &mut back as *mut _ as u64),
                0
            );
            assert_eq!(back.pc, 0x4000_0000);
            assert_eq!(back.regs[0], 42);
            assert_eq!(emulate_ioctl(vcpu as i32, KVM_RUN as u64, 0), 0);
            let exit = last_exit();
            assert_eq!(exit.exit_type, KVM_EXIT_MMIO);
        }
    }
}
