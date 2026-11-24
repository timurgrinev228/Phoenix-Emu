//! KVM driver: /dev/kvm, long-mode VM, N pinned vCPUs, zero-copy RAM and
//! `KVM_EXIT_IO` / `KVM_EXIT_MMIO` hand-off to a native host callback.
//!
//! The JIT-generated x86-64 code runs natively inside the vCPU.  MMIO/IO
//! exits are the only virtualization boundary; there is no software MMU.
//!
//! This driver never handles AArch64 KVM requests: those are emulated in
//! `phoenix-emu-sys::kvm` for system-mode guests. Extending this file to model
//! AArch64 EL1 registers and a software stage-1 MMU is future work.

use crate::ioctl::*;
use crate::mem::SharedRam;
use crate::{Error, Result};
use phoenix_emu_ir::GuestVaddr;
use core::mem::offset_of;
use core::ptr::NonNull;
use rustix::fd::{AsFd, OwnedFd};
use rustix::fs::{open, Mode, OFlags};
use rustix::ioctl::ioctl;
use rustix::mm::{mmap, munmap, MapFlags, ProtFlags};
use rustix::thread::{sched_setaffinity, CpuSet};
use std::os::fd::FromRawFd;

/// KVM capability numbers used here (from `<linux/kvm.h>`).
pub const KVM_CAP_NR_VCPUS: u32 = 9;
pub const KVM_CAP_MAX_VCPUS: u32 = 66;
/// `KVM_VM_X86_64` machine type (0 selects the default x86_64 machine).
pub const KVM_VM_X86_64: u32 = 0;

const PAGE: u64 = 4096;
const PML4_OFFSET: u64 = 0x1000;
const PDPT_OFFSET: u64 = 0x2000;
const PD_OFFSET: u64 = 0x3000;
const STACK_SIZE: u64 = 64 * 1024;

// x86-64 paging / control-register bits.
const PTE_P: u64 = 1 << 0;
const PTE_RW: u64 = 1 << 1;
const PTE_PS: u64 = 1 << 7;
const CR0_PE: u64 = 1 << 0;
const CR0_MP: u64 = 1 << 1;
const CR0_NE: u64 = 1 << 5;
const CR0_PG: u64 = 1 << 31;
const CR4_PAE: u64 = 1 << 5;
const EFER_SCE: u64 = 1 << 0;
const EFER_LME: u64 = 1 << 8;
const EFER_LMA: u64 = 1 << 10;

/// VM configuration, normally derived from the CLI `--cores` / `--ram`.
#[derive(Clone, Debug)]
pub struct VmConfig {
    pub cores: usize,
    pub ram_bytes: usize,
    /// Guest physical base of the RAM slot (must be 2 MiB aligned).
    pub guest_phys: GuestVaddr,
    /// Guest entry RIP, expressed as a guest physical address.
    pub entry: GuestVaddr,
    /// Address used for `KVM_SET_TSS_ADDR` (must be below 4 GiB).
    pub tss_addr: u64,
}

impl VmConfig {
    pub fn new(cores: usize, ram_mb: usize) -> Result<Self> {
        if cores == 0 {
            return Err(Error::InvalidConfig("--cores must be >= 1".into()));
        }
        let ram_bytes = ram_mb
            .checked_mul(1024 * 1024)
            .ok_or_else(|| Error::InvalidConfig("--ram overflow".into()))?;
        Self::with_bytes(cores, ram_bytes)
    }

    pub fn with_bytes(cores: usize, ram_bytes: usize) -> Result<Self> {
        if cores == 0 || ram_bytes < 64 * 1024 {
            return Err(Error::InvalidConfig("invalid cores/RAM".into()));
        }
        if ram_bytes as u64 & (2 * 1024 * 1024 - 1) != 0 {
            return Err(Error::InvalidConfig("RAM size must be 2 MiB aligned".into()));
        }
        Ok(Self {
            cores,
            ram_bytes,
            guest_phys: 0,
            entry: 0x1000_0000,
            tss_addr: 0x0040_0000,
        })
    }
}

/// Handle to the `/dev/kvm` character device.
pub struct Kvm {
    fd: OwnedFd,
}

impl Kvm {
    pub fn open() -> Result<Self> {
        let fd = open(
            "/dev/kvm",
            OFlags::RDWR | OFlags::CLOEXEC,
            Mode::from_bits_truncate(0),
        )?;
        Ok(Self { fd })
    }

    pub fn api_version(&self) -> Result<i32> {
        Ok(unsafe { ioctl(self.fd.as_fd(), GetApiVersion(())) }?)
    }

    pub fn check_extension(&self, ext: u32) -> Result<bool> {
        Ok(self.check_extension_raw(ext)? != 0)
    }

    /// Raw `KVM_CHECK_EXTENSION` result: some capabilities return a count
    /// (e.g. `KVM_CAP_MAX_VCPUS`), not a boolean.
    pub fn check_extension_raw(&self, ext: u32) -> Result<i32> {
        Ok(unsafe { ioctl(self.fd.as_fd(), CheckExtension(ext)) }?)
    }

    pub fn create_vm(&self, machine_type: u32) -> Result<Vm> {
        let fd = unsafe { ioctl(self.fd.as_fd(), CreateVm(machine_type)) }?;
        let run_mmap_size = unsafe { ioctl(self.fd.as_fd(), GetVcpuMmapSize(())) }?;
        if run_mmap_size <= 0 {
            return Err(Error::InvalidConfig("invalid KVM vCPU mmap size".into()));
        }
        Ok(Vm {
            fd: unsafe { OwnedFd::from_raw_fd(fd) },
            run_mmap_size: run_mmap_size as usize,
        })
    }

    #[inline]
    pub fn fd(&self) -> rustix::fd::BorrowedFd<'_> {
        self.fd.as_fd()
    }
}

/// A KVM virtual machine in x86-64 long mode.
pub struct Vm {
    fd: OwnedFd,
    run_mmap_size: usize,
}

impl Vm {
    /// Apply the x86 long-mode prerequisites: TSS address and clock.
    ///
    /// No in-kernel irqchip is created (this guest has no interrupts), so
    /// `KVM_CREATE_PIT2` is deliberately not issued: on modern kernels it
    /// requires `KVM_CREATE_IRQCHIP` and would fail VM setup.
    pub fn setup_long_mode(&self, tss_addr: u64) -> Result<()> {
        unsafe { ioctl(self.fd.as_fd(), SetTssAddr(tss_addr)) }?;
        unsafe { ioctl(self.fd.as_fd(), SetClock(kvm_clock_data::default())) }?;
        Ok(())
    }

    /// Register the zero-copy shared RAM as guest memory slot `slot`.
    pub fn map_ram(&self, slot: u32, ram: &SharedRam) -> Result<()> {
        let region = kvm_userspace_memory_region {
            slot,
            flags: 0,
            guest_phys_addr: ram.guest_phys(),
            memory_size: ram.len() as u64,
            userspace_addr: ram.userspace_addr(),
        };
        unsafe { ioctl(self.fd.as_fd(), SetUserMemoryRegion(region)) }?;
        Ok(())
    }

    pub fn create_vcpu(&self, id: u32) -> Result<Vcpu> {
        let raw_fd = unsafe { ioctl(self.fd.as_fd(), CreateVcpu(id)) }?;
        let fd = unsafe { OwnedFd::from_raw_fd(raw_fd) };
        // Safety: the vcpu fd is live; MAP_SHARED gives us the kvm_run page.
        let ptr = unsafe {
            mmap(
                core::ptr::null_mut(),
                self.run_mmap_size,
                ProtFlags::READ | ProtFlags::WRITE,
                MapFlags::SHARED,
                &fd,
                0,
            )?
        };
        let run = NonNull::new(ptr as *mut kvm_run)
            .ok_or_else(|| Error::InvalidConfig("vcpu kvm_run mmap returned NULL".into()))?;
        Ok(Vcpu { fd, id, run, mmap_len: self.run_mmap_size })
    }

    #[inline]
    pub fn fd(&self) -> rustix::fd::BorrowedFd<'_> {
        self.fd.as_fd()
    }
}

/// One virtual CPU with its mmap'd `kvm_run` control page.
pub struct Vcpu {
    fd: OwnedFd,
    id: u32,
    run: NonNull<kvm_run>,
    mmap_len: usize,
}

// Safety: the fd and mapping are owned by this struct.  A Vcpu is only moved
// into one thread at a time; the callback synchronizes access to shared RAM.
unsafe impl Send for Vcpu {}

impl Vcpu {
    #[inline]
    pub fn id(&self) -> u32 {
        self.id
    }

    pub fn get_regs(&self) -> Result<kvm_regs> {
        Ok(unsafe { ioctl(self.fd.as_fd(), GetRegs(kvm_regs::default())) }?)
    }

    pub fn set_regs(&self, regs: kvm_regs) -> Result<()> {
        unsafe { ioctl(self.fd.as_fd(), SetRegs(regs)) }?;
        Ok(())
    }

    pub fn get_sregs(&self) -> Result<kvm_sregs> {
        Ok(unsafe { ioctl(self.fd.as_fd(), GetSregs(kvm_sregs::default())) }?)
    }

    pub fn set_sregs(&self, sregs: kvm_sregs) -> Result<()> {
        unsafe { ioctl(self.fd.as_fd(), SetSregs(sregs)) }?;
        Ok(())
    }

    /// Enter the guest.  `EINTR` is reported as a spurious wake-up.
    pub fn run(&mut self) -> Result<Exit> {
        match unsafe { ioctl(self.fd.as_fd(), Run(())) } {
            Ok(_) => {}
            Err(rustix::io::Errno::INTR) => return Ok(Exit::Interrupted),
            Err(e) => return Err(Error::Io(e)),
        }
        let run = unsafe { self.run.as_ref() };
        Ok(match run.exit_reason {
            KVM_EXIT_IO => {
                let io = unsafe { run.exit.io };
                Exit::Io(io)
            }
            KVM_EXIT_MMIO => {
                let mmio = unsafe { run.exit.mmio };
                Exit::Mmio(mmio)
            }
            KVM_EXIT_HLT => Exit::Hlt,
            KVM_EXIT_SHUTDOWN => Exit::Shutdown,
            KVM_EXIT_INTR => Exit::Interrupted,
            KVM_EXIT_UNKNOWN => {
                // `union { hw: { u64 hardware_exit_reason; }, ... }` at offset 32.
                let mut b = [0u8; 8];
                b.copy_from_slice(unsafe { &run.exit.padding[0..8] });
                Exit::Unknown(u64::from_le_bytes(b))
            }
            other => Exit::Other(other),
        })
    }

    /// Raw pointer to the `kvm_run` control page (needed for IO data offsets).
    #[inline]
    pub fn run_ptr(&self) -> *mut u8 {
        self.run.as_ptr() as *mut u8
    }
}

impl Drop for Vcpu {
    fn drop(&mut self) {
        // Safety: exact values returned by mmap above.
        unsafe {
            let _ = munmap(self.run.as_ptr() as *mut core::ffi::c_void, self.mmap_len);
        }
    }
}

/// Decoded `KVM_RUN` exit.
#[derive(Clone, Copy, Debug)]
pub enum Exit {
    Io(kvm_run_io),
    Mmio(kvm_run_mmio),
    Hlt,
    Shutdown,
    Interrupted,
    Unknown(u64),
    Other(u32),
}

/// Read/write direction of a port-I/O exit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IoDirection {
    In,
    Out,
}

/// Host-side handler for guest IO/MMIO exits.  Implement this to perform the
/// native syscall or graphics operation directly on the shared RAM.
pub trait HostCallback: Send + Sync {
    fn on_io(
        &self,
        port: u16,
        direction: IoDirection,
        size: u8,
        count: u32,
        data: &mut [u8],
        ram: &GuestContext,
    ) -> Result<()>;

    fn on_mmio(
        &self,
        address: u64,
        is_write: bool,
        data: &mut [u8],
        ram: &GuestContext,
    ) -> Result<()>;
}

/// Raw handle to guest RAM passed to callbacks.  Synchronization between
/// vCPU threads and the callback is the callback's responsibility.
#[derive(Clone, Copy)]
pub struct GuestContext {
    pub ptr: *mut u8,
    pub len: usize,
    pub guest_phys: u64,
}

// Safety: see HostCallback docs — callers must synchronize mutation.
unsafe impl Send for GuestContext {}
unsafe impl Sync for GuestContext {}

impl GuestContext {
    /// Access guest RAM at a guest physical address.
    ///
    /// # Safety
    /// `addr..addr+len` must lie inside the shared region and no other thread
    /// may mutate it concurrently.
    pub unsafe fn slice_at(&self, addr: u64, len: usize) -> Option<&mut [u8]> {
        let off = addr.checked_sub(self.guest_phys)? as usize;
        if off.checked_add(len)? > self.len {
            return None;
        }
        Some(core::slice::from_raw_parts_mut(self.ptr.add(off), len))
    }
}

/// A no-op callback useful for smoke tests and hypervisor bring-up.
pub struct NopCallback;
impl HostCallback for NopCallback {
    fn on_io(&self, _p: u16, _d: IoDirection, _s: u8, _c: u32, _data: &mut [u8], _r: &GuestContext) -> Result<()> {
        Ok(())
    }
    fn on_mmio(&self, _a: u64, _w: bool, _data: &mut [u8], _r: &GuestContext) -> Result<()> {
        Ok(())
    }
}

/// Owns the VM, its vCPU threads and the shared RAM mapping.
pub struct VmRunner {
    handles: Vec<std::thread::JoinHandle<Result<()>>>,
    kvm: Kvm,
    vm: Vm,
    ram: SharedRam,
}

impl VmRunner {
    /// Bring up the VM, install page tables and register state, then start
    /// exactly `config.cores` vCPU threads, each pinned to a distinct host CPU.
    pub fn start(config: VmConfig, callback: std::sync::Arc<dyn HostCallback>) -> Result<Self> {
        let kvm = Kvm::open()?;
        let version = kvm.api_version()?;
        if version < 12 {
            return Err(Error::InvalidConfig(format!("KVM API version {version} < 12")));
        }
        // Fail before spawning threads: a late KVM_CREATE_VCPU error would
        // otherwise leave running vCPU threads using RAM/VM we then drop.
        let max_vcpus = kvm.check_extension_raw(KVM_CAP_MAX_VCPUS).unwrap_or(0);
        if max_vcpus > 0 && config.cores > max_vcpus as usize {
            return Err(Error::InvalidConfig(format!(
                "--cores {} exceeds KVM max {max_vcpus}",
                config.cores
            )));
        }
        let vm = kvm.create_vm(KVM_VM_X86_64)?;
        vm.setup_long_mode(config.tss_addr)?;

        let mut ram = SharedRam::new(config.ram_bytes, config.guest_phys)?;
        setup_page_tables(&mut ram, config.guest_phys, config.ram_bytes)?;
        vm.map_ram(0, &ram)?;

        let guest = GuestContext {
            ptr: ram.as_ptr(),
            len: ram.len(),
            guest_phys: ram.guest_phys(),
        };

        let online = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
        let mut handles = Vec::with_capacity(config.cores);
        for id in 0..config.cores {
            let vcpu = vm.create_vcpu(id as u32)?;
            let sregs = long_mode_sregs(config.guest_phys, config.entry, config.ram_bytes);
            vcpu.set_sregs(sregs)?;
            let mut regs = kvm_regs::default();
            regs.rip = config.entry;
            regs.rsp = (config.guest_phys + config.ram_bytes as u64 - STACK_SIZE) & !15;
            regs.rflags = 0x2;
            vcpu.set_regs(regs)?;

            let cb = callback.clone();
            let ctx = guest;
            handles.push(std::thread::Builder::new()
                .name(format!("phoenix-emu-vcpu-{id}"))
                .spawn(move || vcpu_loop(vcpu, id, online, cb, ctx))
                .map_err(|e| Error::Callback(e.to_string()))?);
        }
        Ok(Self { handles, kvm, vm, ram })
    }

    /// Wait for every vCPU thread and return the first error encountered.
    pub fn join(self) -> Result<()> {
        let mut first_err = None;
        for h in self.handles {
            match h.join() {
                Ok(Ok(())) => {}
                Ok(Err(e)) => {
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                }
                Err(_) => {
                    if first_err.is_none() {
                        first_err = Some(Error::Callback("vCPU thread panicked".into()));
                    }
                }
            }
        }
        drop(self.ram);
        drop(self.vm);
        drop(self.kvm);
        match first_err {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }
}

fn vcpu_loop(mut vcpu: Vcpu, id: usize, online: usize, cb: std::sync::Arc<dyn HostCallback>, ctx: GuestContext) -> Result<()> {
    // Pin this vCPU thread to a distinct host CPU via the verified CpuSet API.
    // `affinity_for` is the unit-tested helper used here as well.
    let set = affinity_for(id, online);
    if let Err(e) = sched_setaffinity(None, &set) {
        return Err(Error::Callback(format!("sched_setaffinity: {e}")));
    }
    loop {
        match vcpu.run()? {
            Exit::Io(io) => {
                let start = vcpu.run_ptr() as usize + io.data_offset as usize;
                let len = io.size as usize * io.count as usize;
                // Safety: `data_offset` is kernel-provided and points inside kvm_run.
                let data = unsafe { core::slice::from_raw_parts_mut(start as *mut u8, len) };
                let direction = if io.direction == 0 { IoDirection::In } else { IoDirection::Out };
                cb.on_io(io.port, direction, io.size, io.count, data, &ctx)?;
            }
            Exit::Mmio(mmio) => {
                let data_start = vcpu.run_ptr() as usize
                    + offset_of!(kvm_run, exit)
                    + offset_of!(kvm_run_mmio, data);
                // Safety: the union always contains at least the mmio payload.
                let data = unsafe {
                    core::slice::from_raw_parts_mut(data_start as *mut u8, mmio.len as usize)
                };
                cb.on_mmio(mmio.phys_addr, mmio.is_write != 0, data, &ctx)?;
            }
            Exit::Interrupted => continue,
            Exit::Hlt | Exit::Shutdown => return Ok(()),
            Exit::Unknown(v) => return Err(Error::Callback(format!("KVM_EXIT_UNKNOWN: {v}"))),
            Exit::Other(v) => return Err(Error::Callback(format!("unhandled KVM exit {v}"))),
        }
    }
}

/// Build 4-level x86-64 page tables inside guest RAM using 2 MiB pages.
///
/// Layout (offsets from `guest_phys`): PML4 @0x1000, PDPT @0x2000,
/// one PD per GiB of RAM @0x3000+.  The first ~2 MiB of guest RAM is
/// intentionally left free for guest boot code and data.
pub fn setup_page_tables(ram: &mut SharedRam, guest_phys: GuestVaddr, ram_bytes: usize) -> Result<()> {
    let base = ram.as_ptr();
    let pml4 = guest_phys + PML4_OFFSET;
    let pdpt = guest_phys + PDPT_OFFSET;
    let pd_base = guest_phys + PD_OFFSET;

    let write_u64 = |phys: u64, value: u64| {
        let off = (phys - guest_phys) as usize;
        // Safety: caller guarantees `ram` owns this range.
        unsafe { core::ptr::write_unaligned(base.add(off) as *mut u64, value.to_le()) }
    };

    write_u64(pml4, pdpt | PTE_P | PTE_RW);

    let num_pds = ((ram_bytes as u64 + (1024 * 1024 * 1024 - 1)) / (1024 * 1024 * 1024)) as usize;
    let reserved = PD_OFFSET + num_pds as u64 * PAGE;
    if reserved > ram_bytes as u64 {
        return Err(Error::InvalidConfig("RAM too small for page tables".into()));
    }
    for i in 0..num_pds {
        let pd = pd_base + i as u64 * PAGE;
        write_u64(pdpt + i as u64 * 8, pd | PTE_P | PTE_RW);
        for k in 0..512usize {
            let gpa = guest_phys + (i as u64 * 512 + k as u64) * 2 * 1024 * 1024;
            if gpa >= guest_phys + ram_bytes as u64 {
                break;
            }
            write_u64(pd + k as u64 * 8, gpa | PTE_P | PTE_RW | PTE_PS);
        }
    }
    Ok(())
}

/// Initial register state for 64-bit long mode.
///
/// Caveats (intentional scope limits, reported to the caller):
///  * GDT/IDT bases are zero with a one-entry code/data layout; KVM loads the
///    segment descriptors directly from `kvm_sregs`, so far jumps / `lgdt`
///    from guest code are not supported yet.
///  * `KVM_SET_CPUID2` is not issued; the guest sees KVM's default CPUID.
///  * No `KVM_CREATE_IRQCHIP` / in-kernel LAPIC, so no guest interrupts.
pub fn long_mode_sregs(guest_phys: GuestVaddr, _entry: GuestVaddr, _ram_bytes: usize) -> kvm_sregs {
    let code = kvm_segment {
        base: 0,
        limit: 0xffff_ffff,
        selector: 0x08,
        type_: 0xa, // execute/read, accessed
        present: 1,
        dpl: 0,
        db: 0,
        s: 1,
        l: 1, // 64-bit code
        g: 1,
        avl: 0,
        unusable: 0,
        padding: 0,
    };
    let data = kvm_segment {
        base: 0,
        limit: 0xffff_ffff,
        selector: 0x10,
        type_: 0x2, // read/write, accessed
        present: 1,
        dpl: 0,
        db: 1,
        s: 1,
        l: 0,
        g: 1,
        avl: 0,
        unusable: 0,
        padding: 0,
    };
    let unusable = kvm_segment { unusable: 1, ..Default::default() };
    kvm_sregs {
        cs: code,
        ds: data,
        es: data,
        fs: data,
        gs: data,
        ss: data,
        tr: unusable,
        ldt: unusable,
        gdt: kvm_dtable::default(),
        idt: kvm_dtable::default(),
        cr0: CR0_PE | CR0_MP | CR0_NE | CR0_PG,
        cr2: 0,
        cr3: guest_phys + PML4_OFFSET,
        // KVM rejects sregs with EFER.LME|CR0.PG but CR4.PAE clear (-EINVAL).
        cr4: CR4_PAE,
        cr8: 0,
        efer: EFER_SCE | EFER_LME | EFER_LMA,
        apic_base: 0,
        interrupt_bitmap: [0; 4],
    }
}

/// Compute the CPU affinity mask for vCPU `id` on `online` host CPUs.
///
/// Factored out so it can be unit-tested without touching thread affinity.
pub fn affinity_for(id: usize, online: usize) -> CpuSet {
    let mut set = CpuSet::new();
    let online = online.max(1);
    let cpu = id % online.min(CpuSet::MAX_CPU);
    if cpu < CpuSet::MAX_CPU {
        set.set(cpu);
    }
    set
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vm_config_validation() {
        assert!(VmConfig::new(0, 64).is_err());
        assert!(VmConfig::new(2, 0).is_err());
        let c = VmConfig::new(4, 64).unwrap();
        assert_eq!(c.cores, 4);
        assert_eq!(c.ram_bytes, 64 * 1024 * 1024);
    }

    #[test]
    fn vcpu_affinity_maps_each_vcpu() {
        let a = affinity_for(0, 4);
        let b = affinity_for(1, 4);
        let c = affinity_for(4, 4);
        assert!(a.is_set(0) && !a.is_set(1));
        assert!(b.is_set(1) && !b.is_set(0));
        assert!(c.is_set(0)); // wraps around
        assert_eq!(a.count(), 1);
    }

    #[test]
    fn long_mode_sregs_are_64bit() {
        let s = long_mode_sregs(0, 0x1000_0000, 64 * 1024 * 1024);
        assert_ne!(s.cs.l, 0);
        assert_eq!(s.cs.selector, 0x08);
        assert_ne!(s.efer & EFER_LME, 0);
        assert_ne!(s.cr0 & CR0_PG, 0);
        assert_ne!(s.cr4 & CR4_PAE, 0);
        assert_eq!(s.cr3, PML4_OFFSET);
    }

    #[test]
    fn page_tables_are_written_into_shared_ram() {
        let mut ram = match SharedRam::new(8 * 1024 * 1024, 0) {
            Ok(r) => r,
            Err(Error::Io(e)) if e == rustix::io::Errno::NOSYS => return,
            Err(e) => panic!("{e:?}"),
        };
        setup_page_tables(&mut ram, 0, 8 * 1024 * 1024).unwrap();
        // Safety: single-threaded test owns the mapping.
        let s = unsafe { ram.as_mut_slice() };
        let pml4 = u64::from_le_bytes(s[0x1000..0x1008].try_into().unwrap());
        let pdpt = u64::from_le_bytes(s[0x2000..0x2008].try_into().unwrap());
        let pd = u64::from_le_bytes(s[0x3000..0x3008].try_into().unwrap());
        assert_eq!(pml4 & !0xfff, PDPT_OFFSET);
        assert_eq!(pml4 & 0xfff, 3); // present | RW
        assert_eq!(pdpt & !0xfff, PD_OFFSET);
        assert_eq!(pdpt & 0xfff, 3);
        assert_eq!(pd & 0xfff, 0x83); // present | RW | 2 MiB huge page
    }
}
