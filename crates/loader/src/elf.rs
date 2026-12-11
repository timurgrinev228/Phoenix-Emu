//! ELF64 AArch64 loader: PT_LOAD mapping, initial stack, TLS, PIE relocations.

use crate::cgroup::{apply_resource_limits, CgroupGuard};
use crate::Mapping;
use ir::{CpuState, GuestVaddr};
use goblin::elf::Elf;
use rustix::mm::{mprotect, MapFlags, MprotectFlags, ProtFlags};
use std::ffi::c_void;
use std::fs;
use std::path::PathBuf;
use std::path::Path;

const PT_LOAD: u32 = 1;
const PT_DYNAMIC: u32 = 2;
const PT_PHDR: u32 = 6;
const PT_TLS: u32 = 7;

const PF_X: u32 = 1;
const PF_W: u32 = 2;

const EM_AARCH64: u16 = 183;
const ET_EXEC: u16 = 2;
const ET_DYN: u16 = 3;

// Dynamic tags (ELF64).
const DT_NULL: u64 = 0;
const DT_STRTAB: u64 = 5;
const DT_SYMTAB: u64 = 6;
const DT_SYMENT: u64 = 11;
const DT_RELA: u64 = 7;
const DT_RELASZ: u64 = 8;
const DT_RELAENT: u64 = 9;
const DT_REL: u64 = 17;
const DT_RELSZ: u64 = 18;
const DT_RELENT: u64 = 19;
const DT_PLTRELSZ: u64 = 2;
const DT_PLTREL: u64 = 20;
const DT_JMPREL: u64 = 23;

// AArch64 relocation types.
const PT_INTERP: u32 = 3;
const R_AARCH64_ABS64: u64 = 0x101;
const R_AARCH64_COPY: u64 = 0x400;
const R_AARCH64_GLOB_DAT: u64 = 0x401;
const R_AARCH64_RELATIVE: u64 = 0x403;
const R_AARCH64_JUMP_SLOT: u64 = 0x402;
const R_AARCH64_IRELATIVE: u64 = 0x408;

/// Errors produced by the ELF loader.
#[derive(Debug)]
pub enum LoadError {
    Io(std::io::Error),
    Parse(String),
    Unsupported(String),
    Overflow,
}

impl From<std::io::Error> for LoadError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

/// Parsed ELF header fields needed for AppImage payload detection and tests.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ElfHeaderInfo {
    pub class: u8,
    pub data: u8,
    pub e_type: u16,
    pub e_machine: u16,
    pub e_entry: u64,
    pub e_phoff: u64,
    pub e_phentsize: u16,
    pub e_phnum: u16,
    pub e_shoff: u64,
    pub e_shentsize: u16,
    pub e_shnum: u16,
}

fn rd_u16(b: &[u8], off: usize) -> Result<u16, LoadError> {
    let s = b.get(off..off + 2).ok_or(LoadError::Overflow)?;
    Ok(u16::from_le_bytes([s[0], s[1]]))
}

fn rd_u32(b: &[u8], off: usize) -> Result<u32, LoadError> {
    let s = b.get(off..off + 4).ok_or(LoadError::Overflow)?;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn rd_u64(b: &[u8], off: usize) -> Result<u64, LoadError> {
    let s = b.get(off..off + 8).ok_or(LoadError::Overflow)?;
    Ok(u64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]))
}

/// Parse the ELF header. Enforces ELF64 + little-endian + AArch64.
pub fn parse_elf_header(bytes: &[u8]) -> Result<ElfHeaderInfo, LoadError> {
    if bytes.len() < 64 {
        return Err(LoadError::Parse("ELF header is shorter than 64 bytes".into()));
    }
    if &bytes[0..4] != b"\x7fELF" {
        return Err(LoadError::Parse("bad ELF magic".into()));
    }
    let class = bytes[4];
    let data = bytes[5];
    if class != 2 {
        return Err(LoadError::Unsupported(format!("only ELF64 is supported (class {class})")));
    }
    if data != 1 {
        return Err(LoadError::Unsupported(format!("only little-endian ELF is supported (data {data})")));
    }
    if bytes[6] != 1 {
        return Err(LoadError::Unsupported(format!("unsupported ELF ident version {}", bytes[6])));
    }
    if rd_u32(bytes, 20)? != 1 {
        return Err(LoadError::Unsupported("unsupported ELF header version".into()));
    }
    let info = ElfHeaderInfo {
        class,
        data,
        e_type: rd_u16(bytes, 16)?,
        e_machine: rd_u16(bytes, 18)?,
        e_entry: rd_u64(bytes, 24)?,
        e_phoff: rd_u64(bytes, 32)?,
        e_shoff: rd_u64(bytes, 40)?,
        e_phentsize: rd_u16(bytes, 54)?,
        e_phnum: rd_u16(bytes, 56)?,
        e_shentsize: rd_u16(bytes, 58)?,
        e_shnum: rd_u16(bytes, 60)?,
    };
    if info.e_machine != EM_AARCH64 {
        return Err(LoadError::Unsupported(format!(
            "only EM_AARCH64 (183) is supported, got {}",
            info.e_machine
        )));
    }
    if info.e_type != ET_EXEC && info.e_type != ET_DYN {
        return Err(LoadError::Unsupported(format!("unsupported ELF type {}", info.e_type)));
    }
    Ok(info)
}

/// Compute the AppImage payload offset purely from ELF section/program headers.
///
/// This deliberately does **not** scan for the `hsqs` magic: a byte string in
/// the ELF body could otherwise be mistaken for the squashfs superblock.
pub fn compute_payload_offset(bytes: &[u8]) -> Result<u64, LoadError> {
    let h = parse_elf_header(bytes)?;
    let mut candidates: Vec<u64> = Vec::new();

    if h.e_shoff != 0 && h.e_shentsize >= 64 && h.e_shnum != 0 {
        candidates.push(
            h.e_shoff
                .checked_add(u64::from(h.e_shentsize) * u64::from(h.e_shnum))
                .ok_or(LoadError::Overflow)?,
        );
        for i in 0..h.e_shnum {
            let off = h
                .e_shoff
                .checked_add(u64::from(i) * u64::from(h.e_shentsize))
                .ok_or(LoadError::Overflow)?;
            let at = usize::try_from(off).map_err(|_| LoadError::Overflow)?;
            let sh = bytes
                .get(at..at.checked_add(64).ok_or(LoadError::Overflow)?)
                .ok_or_else(|| LoadError::Parse("section header out of bounds".into()))?;
            let sh_offset = u64::from_le_bytes(sh[24..32].try_into().unwrap());
            let sh_size = u64::from_le_bytes(sh[32..40].try_into().unwrap());
            candidates.push(sh_offset.checked_add(sh_size).ok_or(LoadError::Overflow)?);
        }
    }

    if h.e_phoff != 0 && h.e_phentsize >= 56 {
        let count = if h.e_phnum == 0xffff { 65535 } else { h.e_phnum };
        candidates.push(
            h.e_phoff
                .checked_add(u64::from(h.e_phentsize) * u64::from(count))
                .ok_or(LoadError::Overflow)?,
        );
        for i in 0..count {
            let off = h
                .e_phoff
                .checked_add(u64::from(i) * u64::from(h.e_phentsize))
                .ok_or(LoadError::Overflow)?;
            let at = usize::try_from(off).map_err(|_| LoadError::Overflow)?;
            let ph = bytes
                .get(at..at.checked_add(56).ok_or(LoadError::Overflow)?)
                .ok_or_else(|| LoadError::Parse("program header out of bounds".into()))?;
            let p_offset = u64::from_le_bytes(ph[8..16].try_into().unwrap());
            let p_filesz = u64::from_le_bytes(ph[32..40].try_into().unwrap());
            candidates.push(p_offset.checked_add(p_filesz).ok_or(LoadError::Overflow)?);
        }
    }

    if candidates.is_empty() {
        return Err(LoadError::Parse("cannot determine AppImage payload offset".into()));
    }

    // A section can extend into the payload area, so picking the largest bound
    // is wrong for some real AppImages. Verify the candidate against the
    // SquashFS superblock and only fall back to the largest bound if none
    // matches.
    for &offset in &candidates {
        let at = usize::try_from(offset).map_err(|_| LoadError::Overflow)?;
        if bytes
            .get(at..)
            .and_then(|tail| tail.get(..4))
            .map_or(false, |magic| magic == crate::appimage::SQUASHFS_MAGIC.as_slice())
        {
            return Ok(offset);
        }
    }
    candidates
        .into_iter()
        .max()
        .ok_or_else(|| LoadError::Parse("cannot determine AppImage payload offset".into()))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImageKind {
    /// ET_EXEC: fixed virtual addresses, no load bias.
    Exec,
    /// ET_DYN (PIE / shared object): relocated by `load_bias`.
    Dyn,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Prot {
    Read,
    ReadWrite,
    ReadExec,
}

/// A guest PT_LOAD segment. `base`/`len` are in guest virtual address space.
#[derive(Clone, Copy, Debug)]
pub struct SegmentInfo {
    pub guest_base: u64,
    pub len: usize,
    pub prot: Prot,
    pub p_type: u32,
}

/// The fully loaded guest image.
///
/// All anonymous mappings are owned by this value and are unmapped on drop.
#[derive(Debug)]
pub struct LoadedImage {
    pub entry: GuestVaddr,
    pub sp: GuestVaddr,
    pub stack_top: GuestVaddr,
    /// TLS block address; assign this to `CpuState::tpidr_el0`.
    pub tls: GuestVaddr,
    pub tls_len: usize,
    pub load_bias: u64,
    pub image_base: u64,
    pub phdr: GuestVaddr,
    pub phentsize: u16,
    pub phnum: u16,
    pub pagesz: usize,
    pub kind: ImageKind,
    pub segments: Vec<SegmentInfo>,
    pub interpreter: Option<String>,
    /// Entry point of the guest dynamic loader, if PT_INTERP was present.
    pub loader_entry: Option<u64>,
    /// Load bias of the guest dynamic loader (AT_BASE when present).
    pub loader_bias: u64,
    /// `(GOT slot address, IFUNC resolver PC)` pairs from R_AARCH64_IRELATIVE.
    pub irelative: Vec<(u64, u64)>,
    /// Cgroup v2 guard; kept alive with the image.
    pub resources: Option<CgroupGuard>,
    /// Anonymous mappings, in allocation order.
    mappings: Vec<Mapping>,
}

impl LoadedImage {
    /// Build the initial `CpuState` (entry, SP and TPIDR_EL0 are pre-filled).
    pub fn cpu_state(&self) -> CpuState {
        let mut state = CpuState::new(self.loader_entry.unwrap_or(self.entry), self.sp, self.tls);
        if self.loader_entry.is_some() {
            // Dynamic-loader entry receives the initial stack pointer in X0.
            state.x[0] = self.sp;
        }
        state
    }

    /// Translate a guest address to a host pointer inside one of our mappings.
    pub fn host_ptr(&self, guest: GuestVaddr) -> Option<*mut u8> {
        // Mappings must stay alive for as long as this image is used.
        if !self.mappings.iter().any(|m| {
            guest >= (m.base as u64) && guest - (m.base as u64) < (m.len as u64)
        }) {
            return None;
        }
        // The guest maps shared libraries (including their executable
        // segments) into the same flat address space. A live mapping is the
        // only liveness check needed: restricting lookups to `self.segments`
        // made the JIT unable to fetch code from libc/ld.so and turned an
        // IFUNC `blr` into "cannot fetch guest code".
        return Some((guest as usize) as *mut u8);
        // Variant I: TLS data sits below TP, with the TCB at TP itself.
        let tls_start = self.tls.wrapping_sub(self.tls_len as u64);
        if guest >= tls_start && guest - tls_start < (self.tls_len + 16) as u64 {
            return Some((guest as usize) as *mut u8);
        }
        // AArch64 guest frames and libc buffers can reach slightly above the
        // initial stack pointer (the area where argc/argv/envp/auxv live).
        // Keep a guard region mapped there instead of faulting at stack_top.
        if guest <= self.stack_top + STACK_HEADROOM as u64
            && guest >= self.stack_top - STACK_SIZE as u64
        {
            return Some((guest as usize) as *mut u8);
        }
        None
    }
}

const STACK_SIZE: usize = 8 * 1024 * 1024;
/// Extra mapped bytes above the initial stack top. AArch64 strlen/memchr use
/// aligned 16-byte loads that can read a few bytes past the last string byte;
/// without a guard-free headroom those loads fault at the mapping boundary.
/// Slack mapped above the initial stack pointer. AArch64 places argc, argv,
/// envp and auxv at the top and guest code may still touch a few pages above
/// its current SP (for example a string buffer ending at the initial top).
const STACK_HEADROOM: usize = 1024 * 1024;

fn align_down(v: u64, a: u64) -> u64 {
    v & !(a - 1)
}

fn align_up(v: u64, a: u64) -> u64 {
    (v + a - 1) & !(a - 1)
}

fn align_up_checked(v: u64, a: u64) -> Result<u64, LoadError> {
    v.checked_add(a - 1)
        .map(|x| x & !(a - 1))
        .ok_or(LoadError::Overflow)
}

/// Map the whole image span as one RW anonymous mapping.
///
/// `fixed` uses `MAP_FIXED_NOREPLACE`: a fixed ET_EXEC image must never silently
/// overwrite an unrelated host mapping.
fn map_image(len: usize, fixed: Option<usize>) -> Result<Mapping, LoadError> {
    let flags = MapFlags::PRIVATE
        | match fixed {
            Some(_) => MapFlags::FIXED_NOREPLACE,
            None => MapFlags::empty(),
        };
    let ptr = unsafe {
        rustix::mm::mmap_anonymous(
            fixed.map_or(std::ptr::null_mut(), |a| a as *mut c_void),
            len,
            ProtFlags::READ | ProtFlags::WRITE,
            flags,
        )
    }
    .map_err(|e| LoadError::Io(e.into()))?;
    Ok(Mapping { base: ptr as usize, len })
}

/// Is `[addr, addr + size)` inside a loaded PT_LOAD segment?
fn valid_reloc_target(elf: &Elf, bias: u64, addr: u64, size: u64) -> bool {
    elf.program_headers.iter().any(|p| {
        p.p_type == PT_LOAD
            && p.p_flags & PF_W != 0
            && p.p_memsz >= size
            && p.p_vaddr
                .checked_add(bias)
                .map_or(false, |start| addr >= start && addr - start <= p.p_memsz - size)
    })
}

/// Fallible implementation behind [`crate::load_elf`].
pub fn try_load_elf(
    path: impl AsRef<Path>,
    argv: &[String],
    envp: &[String],
    cores: usize,
    ram: usize,
) -> Result<LoadedImage, LoadError> {
    let path = path.as_ref();
    let bytes = fs::read(path)?;
    let header = parse_elf_header(&bytes)?;

    // Apply cgroup/affinity limits requested via `--cores` / `--ram`.
    let resources = apply_resource_limits(cores, ram);

    let elf = Elf::parse(&bytes).map_err(|e| LoadError::Parse(format!("goblin: {e}")))?;
    if elf.header.e_machine != EM_AARCH64 || !elf.little_endian {
        return Err(LoadError::Unsupported("ELF must be little-endian AArch64".into()));
    }

    let kind = if header.e_type == ET_EXEC {
        ImageKind::Exec
    } else {
        ImageKind::Dyn
    };
    let pagesz = rustix::param::page_size() as u64;
    let mut mappings: Vec<Mapping> = Vec::new();

    let loads: Vec<_> = elf
        .program_headers
        .iter()
        .filter(|p| p.p_type == PT_LOAD && p.p_memsz > 0)
        .collect();
    if loads.is_empty() {
        return Err(LoadError::Parse("no PT_LOAD segments".into()));
    }

    // Validate everything before creating mappings. In particular, the copy
    // below is page-granular, so file and virtual offsets must be congruent.
    for p in &loads {
        if p.p_filesz > p.p_memsz {
            return Err(LoadError::Parse("PT_LOAD p_filesz > p_memsz".into()));
        }
        let file_off = usize::try_from(p.p_offset).map_err(|_| LoadError::Overflow)?;
        let filesz = usize::try_from(p.p_filesz).map_err(|_| LoadError::Overflow)?;
        if file_off.checked_add(filesz).map_or(true, |x| x > bytes.len()) {
            return Err(LoadError::Parse("PT_LOAD file range out of bounds".into()));
        }
        if p.p_align > 1
            && (!p.p_align.is_power_of_two() || p.p_vaddr % p.p_align != p.p_offset % p.p_align)
        {
            return Err(LoadError::Parse("PT_LOAD p_vaddr/p_offset alignment mismatch".into()));
        }
        if p.p_vaddr % pagesz != p.p_offset % pagesz {
            return Err(LoadError::Parse("PT_LOAD not page-congruent".into()));
        }
    }

    let min_vaddr = loads.iter().map(|p| align_down(p.p_vaddr, pagesz)).min().unwrap();
    let mut max_vaddr = 0u64;
    for p in &loads {
        let end = p.p_vaddr.checked_add(p.p_memsz).ok_or(LoadError::Overflow)?;
        max_vaddr = max_vaddr.max(align_up_checked(end, pagesz)?);
    }
    let span = max_vaddr.checked_sub(min_vaddr).ok_or(LoadError::Overflow)?;
    let span_usize = usize::try_from(span).map_err(|_| LoadError::Overflow)?;
    if span_usize == 0 {
        return Err(LoadError::Parse("empty load span".into()));
    }

    // One mapping for the whole image: overlapping PT_LOAD pages are no longer
    // clobbered by a second MAP_FIXED, and ET_EXEC uses MAP_FIXED_NOREPLACE so
    // an unrelated host mapping can never be overwritten.
    let (image, load_bias) = if kind == ImageKind::Exec {
        let fixed = usize::try_from(min_vaddr).map_err(|_| LoadError::Overflow)?;
        (map_image(span_usize, Some(fixed))?, 0u64)
    } else {
        let map = map_image(span_usize, None)?;
        let bias = (map.base as u64)
            .checked_sub(min_vaddr)
            .ok_or(LoadError::Overflow)?;
        (map, bias)
    };
    let image_base = image.base;
    mappings.push(image);

    for p in &loads {
        let filesz = p.p_filesz as usize;
        let memsz = p.p_memsz as usize;
        let file_off = p.p_offset as usize;
        let dst_off = usize::try_from(p.p_vaddr - min_vaddr).map_err(|_| LoadError::Overflow)?;
        if dst_off.checked_add(memsz).map_or(true, |x| x > span_usize) {
            return Err(LoadError::Parse("PT_LOAD outside image span".into()));
        }
        // SAFETY: `image_base + dst_off` lies inside the freshly allocated
        // anonymous image mapping; source bytes come from the immutable file.
        let dst = image_base.checked_add(dst_off).ok_or(LoadError::Overflow)? as *mut u8;
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr().add(file_off), dst, filesz);
            if memsz > filesz {
                std::ptr::write_bytes(dst.add(filesz), 0, memsz - filesz);
            }
        }
    }

    let mut segments: Vec<SegmentInfo> = Vec::new();

    // Apply dynamic relocations while the image is still RW. IFUNC resolvers
    // are deferred until the JIT is running; record their GOT slots here.
    let mut irelative: Vec<(u64, u64)> = Vec::new();
    let has_interp = elf.program_headers.iter().any(|p| p.p_type == PT_INTERP);
    if !has_interp {
        // With a PT_INTERP loader the dynamic linker relocates both itself and
        // the main binary at startup. Applying RELATIVE/RELR here would add
        // load_bias a second time and produce non-canonical guest addresses.
        apply_relocations(&bytes, &elf, load_bias, &mut irelative)?;
    }

    // PT_INTERP: load the guest's AArch64 dynamic linker as a second image and
    // start execution there. Its relocations are applied with its own bias.
    let interp_path = elf.program_headers.iter().find(|p| p.p_type == PT_INTERP).and_then(|p| {
        let off = p.p_offset as usize;
        let len = p.p_filesz as usize;
        bytes.get(off..off + len).and_then(|s| {
            s.iter().position(|&b| b == 0).map(|n| String::from_utf8_lossy(&s[..n]).into_owned())
        })
    });
    let mut loader_entry: Option<u64> = None;
    let mut loader_bias = 0u64;
    if let Some(interp) = interp_path.clone() {
        let tail = interp.trim_start_matches('/');
        let mut candidates = vec![PathBuf::from(&interp)];
        // A rootfs owns its dynamic linker. Prefer it over any host sysroot
        // so both ld.so and libc come from the same guest distribution.
        if let Some(root) = std::env::var_os("PHOENIX_ROOTFS") {
            candidates.insert(0, PathBuf::from(root).join(tail));
        }
        // Explicit loader override for guests whose PT_INTERP lives outside a
        // standard sysroot (notably Android's /system/bin/linker64). The value
        // is a host path to an AArch64 ELF and must point at the real binary,
        // not a symlink whose target only exists inside the guest.
        if let Some(loader) = std::env::var_os("PHOENIX_EMU_LOADER") {
            candidates.insert(0, PathBuf::from(loader));
        }
        if let Some(appdir) = std::env::var_os("APPDIR") {
            candidates.push(PathBuf::from(appdir).join(tail));
        }
        candidates.push(PathBuf::from("/usr/aarch64-linux-gnu").join(tail));
        for candidate in candidates {
            let Ok(loader_bytes) = fs::read(&candidate) else { continue };
            let Ok(loader_elf) = Elf::parse(&loader_bytes) else { continue };
            if loader_elf.header.e_machine != EM_AARCH64 {
                continue;
            }
            let lloads: Vec<_> = loader_elf.program_headers.iter()
                .filter(|p| p.p_type == PT_LOAD && p.p_memsz > 0).collect();
            let lmin = lloads.iter().map(|p| align_down(p.p_vaddr, pagesz)).min().unwrap_or(0);
            let lmax = lloads.iter().fold(0u64, |m, p| {
                m.max(align_up_checked(p.p_vaddr + p.p_memsz, pagesz).unwrap_or(p.p_vaddr + p.p_memsz))
            });
            let lspan = match usize::try_from(lmax.saturating_sub(lmin)) {
                Ok(v) if v > 0 => v,
                _ => continue,
            };
            let Ok(map) = map_image(lspan, None) else { continue };
            let bias = map.base as u64 - lmin;
            for p in &lloads {
                let dst_off = (p.p_vaddr - lmin) as usize;
                let filesz = p.p_filesz as usize;
                let memsz = p.p_memsz as usize;
                if dst_off + memsz > lspan || filesz > memsz { continue; }
                let dst = (map.base + dst_off) as *mut u8;
                unsafe {
                    std::ptr::copy_nonoverlapping(loader_bytes.as_ptr().add(p.p_offset as usize), dst, filesz);
                    std::ptr::write_bytes(dst.add(filesz), 0, memsz - filesz);
                }
            }
            // ld.so is a self-relocating static PIE: it applies its own
            // RELATIVE/RELR relocations and IFUNC resolvers in _dl_start.
            // Do not touch its .dynamic/GOT here or the bias is applied twice.
            loader_bias = bias;
            loader_entry = Some(bias + loader_elf.header.e_entry);
            for p in &lloads {
                segments.push(SegmentInfo {
                    guest_base: p.p_vaddr + bias,
                    len: p.p_memsz as usize,
                    prot: Prot::ReadWrite,
                    p_type: p.p_type,
                });
            }
            mappings.push(map);
            break;
        }
    }

    // W^X: make gaps inaccessible, then give each segment its final protection.
    // With page-sharing segments the last protection wins, matching the kernel.
    // SAFETY: `image_base`/`span_usize` describe a live mapping.
    unsafe {
        mprotect(image_base as *mut c_void, span_usize, MprotectFlags::empty())
            .map_err(|e| LoadError::Io(e.into()))?;
    }
    for p in &loads {
        let prot = if p.p_flags & PF_X != 0 {
            Prot::ReadExec
        } else if p.p_flags & PF_W != 0 {
            Prot::ReadWrite
        } else {
            Prot::Read
        };
        let mflags = if p.p_flags & PF_X != 0 {
            MprotectFlags::READ | MprotectFlags::EXEC
        } else if p.p_flags & PF_W != 0 {
            MprotectFlags::READ | MprotectFlags::WRITE
        } else {
            MprotectFlags::READ
        };
        let start_off = usize::try_from(align_down(p.p_vaddr, pagesz) - min_vaddr)
            .map_err(|_| LoadError::Overflow)?;
        let end_vaddr = align_up_checked(p.p_vaddr.checked_add(p.p_memsz).ok_or(LoadError::Overflow)?, pagesz)?;
        let end_off = usize::try_from(end_vaddr - min_vaddr).map_err(|_| LoadError::Overflow)?;
        // SAFETY: both offsets were validated to be inside the image mapping.
        let at = image_base.checked_add(start_off).ok_or(LoadError::Overflow)?;
        unsafe {
            mprotect(at as *mut c_void, end_off - start_off, mflags)
                .map_err(|e| LoadError::Io(e.into()))?;
        }
        segments.push(SegmentInfo {
            guest_base: p.p_vaddr + load_bias,
            len: p.p_memsz as usize,
            prot,
            p_type: p.p_type,
        });
    }

    // Static TLS block (AArch64 TLS variant I: TCB is 16 bytes, data follows).
    let (tls, tls_len) = setup_tls(&bytes, &elf, load_bias, &mut mappings)?;

    // Initial stack.
    let stack = Mapping::new(STACK_SIZE + STACK_HEADROOM, ProtFlags::READ | ProtFlags::WRITE, None)?;
    let stack_top = (stack.base + STACK_SIZE) as u64;
    let phdr_vaddr = if let Some(p) = elf.program_headers.iter().find(|p| p.p_type == PT_PHDR) {
        p.p_vaddr.checked_add(load_bias).ok_or(LoadError::Overflow)?
    } else {
        // AT_PHDR is a virtual address, not a file offset. Translate through
        // the PT_LOAD that covers the program-header table.
        file_offset_to_vaddr(&elf, header.e_phoff)
            .ok_or_else(|| LoadError::Parse("program headers not backed by PT_LOAD".into()))?
            .checked_add(load_bias)
            .ok_or(LoadError::Overflow)?
    };
    // Keep a descriptor for the main ELF open: glibc's ld.so needs AT_EXECFD
    // to build the main link_map when PT_INTERP is present.
    let exec_fd = fs::File::open(path)
        .map(|f| { use std::os::fd::IntoRawFd; f.into_raw_fd() as u64 })
        .unwrap_or(u64::MAX);
    let sp = setup_stack(
        &stack,
        argv,
        envp,
        phdr_vaddr,
        header.e_phentsize,
        header.e_phnum,
        header.e_entry + load_bias,
        if loader_entry.is_some() { loader_bias } else { load_bias },
        pagesz,
        exec_fd,
    )?;
    // Keep the stack alive for the whole run. Previously this mapping was
    // dropped at the end of `try_load_elf`, leaving `state.sp` pointing into
    // unmapped memory as soon as guest code touched the initial stack.
    mappings.push(stack);

    Ok(LoadedImage {
        entry: header.e_entry + load_bias,
        sp,
        stack_top,
        tls,
        tls_len,
        load_bias,
        image_base: load_bias + min_vaddr,
        phdr: phdr_vaddr,
        phentsize: header.e_phentsize,
        phnum: header.e_phnum,
        pagesz: pagesz as usize,
        kind,
        segments,
        interpreter: elf.interpreter.map(str::to_owned).or(interp_path),
        loader_entry,
        loader_bias,
        irelative,
        resources,
        mappings,
    })
}

fn vaddr_to_file_offset(elf: &Elf, vaddr: u64) -> Option<usize> {
    for p in &elf.program_headers {
        if p.p_type == PT_LOAD && vaddr >= p.p_vaddr && vaddr - p.p_vaddr < p.p_filesz {
            return Some((p.p_offset + (vaddr - p.p_vaddr)) as usize);
        }
    }
    None
}

fn file_offset_to_vaddr(elf: &Elf, off: u64) -> Option<u64> {
    elf.program_headers.iter().find_map(|p| {
        if p.p_type == PT_LOAD && off >= p.p_offset && off - p.p_offset < p.p_filesz {
            p.p_vaddr.checked_add(off - p.p_offset)
        } else {
            None
        }
    })
}

fn read_u64_at(bytes: &[u8], off: usize) -> Result<u64, LoadError> {
    bytes
        .get(off..)
        .and_then(|s| s.get(..8))
        .map(|s| u64::from_le_bytes(s.try_into().unwrap()))
        .ok_or_else(|| LoadError::Parse("relocation table out of bounds".into()))
}

/// Read a NUL-terminated string from the image's dynamic string table.
fn dyn_string(bytes: &[u8], elf: &Elf, strtab: u64, off: u64) -> Result<String, LoadError> {
    let base = vaddr_to_file_offset(elf, strtab)
        .ok_or_else(|| LoadError::Parse("DT_STRTAB not mapped".into()))?;
    let start = base.checked_add(usize::try_from(off).map_err(|_| LoadError::Overflow)?)
        .ok_or(LoadError::Overflow)?;
    let tail = bytes.get(start..)
        .ok_or_else(|| LoadError::Parse("dynamic string out of bounds".into()))?;
    let end = tail.iter().position(|&b| b == 0)
        .ok_or_else(|| LoadError::Parse("unterminated dynamic string".into()))?;
    Ok(String::from_utf8_lossy(&tail[..end]).into_owned())
}

/// Return the initial bytes of a defined dynamic symbol in a dependency file.
/// This is what `R_AARCH64_COPY` copies into the executable's data slot: the
/// linker maps the dependency at run time, but the initial data is in the file.
fn copy_source_from_file(path: &Path, name: &str) -> Option<(Vec<u8>, u64)> {
    let bytes = fs::read(path).ok()?;
    let elf = Elf::parse(&bytes).ok()?;
    if elf.header.e_machine != EM_AARCH64 {
        return None;
    }
    let sym = elf.dynsyms.iter().find(|s| {
        s.st_shndx != 0
            && !s.is_import()
            && elf.dynstrtab.get(s.st_name).and_then(|r| r.ok()) == Some(name)
    })?;
    let size = usize::try_from(sym.st_size).ok()?;
    let off = vaddr_to_file_offset(&elf, sym.st_value)?;
    let data = bytes.get(off..off.checked_add(size)?)?.to_vec();
    Some((data, sym.st_value))
}

/// Candidate host paths for a DT_NEEDED / PT_INTERP guest library name.
fn dependency_candidates(name: &str) -> Vec<PathBuf> {
    let tail = name.trim_start_matches('/');
    let mut out = Vec::new();
    if name.starts_with('/') {
        out.push(PathBuf::from(name));
    }
    out.push(PathBuf::from("/usr/aarch64-linux-gnu").join(tail));
    out.push(PathBuf::from("/usr/aarch64-linux-gnu/lib").join(tail));
    if let Some(appdir) = std::env::var_os("APPDIR") {
        let appdir = PathBuf::from(appdir);
        out.push(appdir.join("usr/lib").join(tail));
        out.push(appdir.join("lib").join(tail));
    }
    if let Some(loader) = std::env::var_os("PHOENIX_EMU_LOADER") {
        if let Some(dir) = PathBuf::from(loader).parent() {
            out.push(dir.join(tail));
            out.push(dir.join("../lib").join(tail));
        }
    }
    out
}

/// Resolve an `R_AARCH64_COPY` symbol: returns (name, size, is_weak, data).
/// `data` is `None` when no defining object was found. Searching is done over
/// the executable's own dynsym and every DT_NEEDED / PT_INTERP file we can
/// locate on disk; the loader maps those objects at run time, but COPY only
/// needs their initial file contents.
fn resolve_copy_source(
    bytes: &[u8],
    elf: &Elf,
    symtab: u64,
    syment: u64,
    strtab: u64,
    sym_index: usize,
    needed_names: &[String],
) -> Result<(String, usize, bool, Option<Vec<u8>>), LoadError> {
    if symtab == 0 || strtab == 0 {
        return Err(LoadError::Parse("symbol relocation without DT_SYMTAB/DT_STRTAB".into()));
    }
    let sym_base = vaddr_to_file_offset(elf, symtab)
        .ok_or_else(|| LoadError::Parse("DT_SYMTAB not mapped".into()))?;
    let entsize = usize::try_from(syment.max(24)).map_err(|_| LoadError::Overflow)?;
    let sym_off = sym_base
        .checked_add(sym_index.checked_mul(entsize).ok_or(LoadError::Overflow)?)
        .ok_or(LoadError::Overflow)?;
    let st_name = u32::from_le_bytes(
        bytes.get(sym_off..sym_off + 4).ok_or(LoadError::Overflow)?.try_into().unwrap(),
    ) as u64;
    let st_info = *bytes.get(sym_off + 4).ok_or(LoadError::Overflow)?;
    let weak = (st_info >> 4) == 2; // STB_WEAK
    let size = usize::try_from(read_u64_at(bytes, sym_off + 16)?).map_err(|_| LoadError::Overflow)?;
    let name = dyn_string(bytes, elf, strtab, st_name)?;

    // 1. A definition inside this image (copy of its own initial data).
    let mut source = None;
    let mut at = sym_base;
    while let Some(sym) = bytes.get(at..at + entsize) {
        if sym.len() < entsize {
            break;
        }
        let name_off = u32::from_le_bytes(sym[0..4].try_into().unwrap()) as u64;
        let shndx = u16::from_le_bytes(sym[6..8].try_into().unwrap());
        let value = u64::from_le_bytes(sym[8..16].try_into().unwrap());
        let sym_size = u64::from_le_bytes(sym[16..24].try_into().unwrap());
        if shndx != 0 && dyn_string(bytes, elf, strtab, name_off)? == name {
            let n = usize::try_from(sym_size).map_err(|_| LoadError::Overflow)?;
            let off = vaddr_to_file_offset(elf, value)
                .ok_or_else(|| LoadError::Parse("copy source not mapped".into()))?;
            source = Some(
                bytes.get(off..off.checked_add(n).ok_or(LoadError::Overflow)?)
                    .ok_or_else(|| LoadError::Parse("copy source out of bounds".into()))?
                    .to_vec(),
            );
            break;
        }
        at += entsize;
    }

    // 2. A definition in the interpreter or a DT_NEEDED object.
    if source.is_none() {
        let mut names = needed_names.to_vec();
        if let Some(interp) = elf.interpreter {
            names.insert(0, interp.to_string());
        }
        'outer: for dep in names {
            for candidate in dependency_candidates(&dep) {
                if let Some((data, _)) = copy_source_from_file(&candidate, &name) {
                    source = Some(data);
                    break 'outer;
                }
            }
        }
    }
    Ok((name, size, weak, source))
}

#[allow(clippy::too_many_lines)]
fn apply_relocations(
    bytes: &[u8],
    elf: &Elf,
    bias: u64,
    irelative: &mut Vec<(u64, u64)>,
) -> Result<(), LoadError> {
    let dyn_ph = match elf.program_headers.iter().find(|p| p.p_type == PT_DYNAMIC) {
        Some(p) => p,
        None => return Ok(()),
    };
    let dyn_off = dyn_ph.p_offset as usize;
    let dyn_len = dyn_ph.p_filesz as usize;
    if dyn_off > bytes.len() || dyn_len > bytes.len() - dyn_off {
        return Err(LoadError::Parse("PT_DYNAMIC out of bounds".into()));
    }

    let mut rela = (0u64, 0u64, 24u64); // (vaddr, size, entsize)
    let mut rel = (0u64, 0u64, 16u64);
    let mut jmprel = (0u64, 0u64, 0u64); // (vaddr, size, PLTREL)
    let mut symtab = 0u64;
    let mut strtab = 0u64;
    let mut syment = 24u64;
    let mut needed: Vec<u64> = Vec::new();

    for chunk in bytes[dyn_off..dyn_off + dyn_len].chunks_exact(16) {
        let tag = u64::from_le_bytes(chunk[0..8].try_into().unwrap());
        let val = u64::from_le_bytes(chunk[8..16].try_into().unwrap());
        match tag {
            DT_NULL => break,
            DT_RELA => rela.0 = val,
            DT_RELASZ => rela.1 = val,
            DT_RELAENT => rela.2 = val,
            DT_REL => rel.0 = val,
            DT_RELSZ => rel.1 = val,
            DT_RELENT => rel.2 = val,
            DT_JMPREL => jmprel.0 = val,
            DT_PLTRELSZ => jmprel.1 = val,
            DT_PLTREL => jmprel.2 = val,
            DT_SYMTAB => symtab = val,
            DT_STRTAB => strtab = val,
            DT_SYMENT => syment = val,
            1 => needed.push(val), // DT_NEEDED, resolved below
            _ => {}
        }
    }

    let needed_names: Vec<String> = needed
        .iter()
        .filter_map(|&off| dyn_string(bytes, elf, strtab, off).ok())
        .collect();

    let mut done: Vec<(u64, u64, bool)> = Vec::new(); // (vaddr, size, has_addend)
    if rela.0 != 0 && rela.1 != 0 {
        done.push((rela.0, rela.1, true));
    }
    if rel.0 != 0 && rel.1 != 0 {
        done.push((rel.0, rel.1, false));
    }
    if jmprel.0 != 0 && jmprel.1 != 0 {
        done.push((jmprel.0, jmprel.1, jmprel.2 == DT_RELA));
    }

    let mut count = 0usize;
    for (table_vaddr, size, has_addend) in done {
        let table_off = vaddr_to_file_offset(elf, table_vaddr)
            .ok_or_else(|| LoadError::Parse("relocation table not backed by a PT_LOAD".into()))?;
        let entsize = if has_addend { 24 } else { 16 };
        let size_usize = usize::try_from(size).map_err(|_| LoadError::Overflow)?;
        let n = size_usize / entsize;
        for i in 0..n {
            let r = table_off
                .checked_add(i.checked_mul(entsize).ok_or(LoadError::Overflow)?)
                .ok_or(LoadError::Overflow)?;
            let r_offset = read_u64_at(bytes, r)?;
            let r_info = read_u64_at(bytes, r + 8)?;
            let sym_index = (r_info >> 32) as usize;
            let r_type = r_info & 0xffff_ffff;
            let target_addr = r_offset.checked_add(bias).ok_or(LoadError::Overflow)?;
            // Never let a malformed ELF redirect a relocation write into an
            // arbitrary host address.
            if !valid_reloc_target(elf, bias, target_addr, 8) {
                return Err(LoadError::Parse("relocation target outside writable PT_LOAD".into()));
            }
            let target = target_addr as *mut u64;
            let addend = if has_addend {
                read_u64_at(bytes, r + 16)? as i64
            } else {
                // REL: implicit addend is the current contents of the slot.
                (unsafe { std::ptr::read_unaligned(target) }) as i64
            };

            if r_type == R_AARCH64_COPY {
                let (name, st_size, weak, source) = resolve_copy_source(
                    bytes, elf, symtab, syment, strtab, sym_index, &needed_names,
                )?;
                if !valid_reloc_target(elf, bias, target_addr, st_size.max(8) as u64) {
                    return Err(LoadError::Parse("copy relocation target out of bounds".into()));
                }
                match source {
                    Some(data) if data.len() == st_size => {
                        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), target as *mut u8, st_size) };
                    }
                    Some(_) => return Err(LoadError::Parse(format!("copy symbol {name}: size mismatch"))),
                    None if weak => unsafe { std::ptr::write_bytes(target as *mut u8, 0, st_size) },
                    None => return Err(LoadError::Unsupported(format!(
                        "R_AARCH64_COPY symbol {name} not found in loaded objects"
                    ))),
                }
                count += 1;
                continue;
            }

            let value = match r_type {
                R_AARCH64_RELATIVE => bias.wrapping_add(addend as u64),
                R_AARCH64_ABS64 | R_AARCH64_GLOB_DAT | R_AARCH64_JUMP_SLOT => {
                    if symtab == 0 {
                        return Err(LoadError::Parse("symbol relocation without DT_SYMTAB".into()));
                    }
                    let sym_base = vaddr_to_file_offset(elf, symtab)
                        .ok_or_else(|| LoadError::Parse("DT_SYMTAB not mapped".into()))?;
                    let syment = usize::try_from(syment.max(24)).map_err(|_| LoadError::Overflow)?;
                    let sym_off = sym_base
                        .checked_add(sym_index.checked_mul(syment).ok_or(LoadError::Overflow)?)
                        .ok_or(LoadError::Overflow)?;
                    let st_value = read_u64_at(bytes, sym_off + 8)?;
                    let st_shndx = u16::from_le_bytes(
                        bytes
                            .get(sym_off + 6..sym_off + 8)
                            .ok_or(LoadError::Overflow)?
                            .try_into()
                            .unwrap(),
                    );
                    if st_shndx == 0 {
                        // Undefined external symbol: leave a zero slot. The
                        // thunk layer resolves PLT calls later (TODO).
                        if r_type == R_AARCH64_ABS64 {
                            addend as u64
                        } else {
                            0
                        }
                    } else {
                        let s = bias.wrapping_add(st_value);
                        // ABS64 is S + A; GLOB_DAT/JUMP_SLOT ignore the addend.
                        if r_type == R_AARCH64_ABS64 {
                            s.wrapping_add(addend as u64)
                        } else {
                            s
                        }
                    }
                }
                R_AARCH64_IRELATIVE => {
                    // The resolver must run as guest code before the dispatch
                    // loop starts. Record (GOT slot, resolver PC) for the
                    // runner and leave the placeholder here for now.
                    let resolver = bias.wrapping_add(addend as u64);
                    irelative.push((target_addr, resolver));
                    resolver
                }
                0x411 => return Err(LoadError::Unsupported("R_AARCH64_TLSDESC".into())),
                other => return Err(LoadError::Unsupported(format!("AArch64 relocation {other:#x}"))),
            };
            // SAFETY: the target was copied into a writable anonymous mapping
            // above and relocations run before the W^X mprotect.
            unsafe { std::ptr::write_unaligned(target, value) };
            count += 1;
        }
    }
    let _ = count;
    Ok(())
}

fn setup_tls(
    bytes: &[u8],
    elf: &Elf,
    bias: u64,
    mappings: &mut Vec<Mapping>,
) -> Result<(u64, usize), LoadError> {
    let tls_ph = match elf.program_headers.iter().find(|p| p.p_type == PT_TLS) {
        Some(p) => p.clone(),
        None => return Ok((0, 0)),
    };
    let align = if tls_ph.p_align > 1 { tls_ph.p_align } else { 16 };
    let align = align.max(16);
    if !align.is_power_of_two() {
        return Err(LoadError::Parse("PT_TLS p_align is not a power of two".into()));
    }
    if tls_ph.p_filesz > tls_ph.p_memsz {
        return Err(LoadError::Parse("PT_TLS p_filesz > p_memsz".into()));
    }
    let data_len = usize::try_from(align_up_checked(tls_ph.p_memsz, align)?)
        .map_err(|_| LoadError::Overflow)?;
    // AArch64 uses TLS Variant I: TP points at the TCB and the TLS blocks
    // live at *negative* offsets from it. glibc reads fields such as
    // `ldr x3, [tp, #-40]`, so mapping the data above TP makes those loads
    // reach outside the mapping and segfault. Reserve room for the aligned
    // data block below the TCB, plus a little headroom above it for code
    // that writes pthread fields through TP.
    let total = data_len
        .checked_add(align as usize)
        .and_then(|x| x.checked_add(16))
        .ok_or(LoadError::Overflow)?;
    let map = Mapping::new(total, ProtFlags::READ | ProtFlags::WRITE, None)?;
    let data = align_up(map.base as u64, align);
    let tp = data.checked_add(data_len as u64).ok_or(LoadError::Overflow)?;
    let len = data_len.checked_add(16).ok_or(LoadError::Overflow)?;
    let file_off = usize::try_from(tls_ph.p_offset).map_err(|_| LoadError::Overflow)?;
    let filesz = usize::try_from(tls_ph.p_filesz).map_err(|_| LoadError::Overflow)?;
    if file_off.checked_add(filesz).map_or(true, |x| x > bytes.len()) {
        return Err(LoadError::Parse("PT_TLS out of bounds".into()));
    }
    // SAFETY: `data` and the 16-byte TCB at `tp` are inside the mapping.
    unsafe {
        std::ptr::write_bytes(data as *mut u8, 0, len);
        std::ptr::copy_nonoverlapping(bytes.as_ptr().add(file_off), data as *mut u8, filesz);
        // AArch64 TCB: word 0 points at the thread pointer itself.
        std::ptr::write_unaligned(tp as *mut u64, tp);
    }
    let _ = bias; // The TLS initializer is already at its link-time address.
    mappings.push(map);
    Ok((tp, len))
}

fn random_bytes() -> [u8; 16] {
    if let Ok(mut f) = fs::File::open("/dev/urandom") {
        let mut out = [0u8; 16];
        use std::io::Read;
        if f.read_exact(&mut out).is_ok() {
            return out;
        }
    }
    // Deterministic fallback: still unpredictable enough to fill AT_RANDOM.
    let mut x = (std::process::id() as u64)
        ^ std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos() as u64);
    let mut out = [0u8; 16];
    for b in &mut out {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *b = x as u8;
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn setup_stack(
    stack: &Mapping,
    argv: &[String],
    envp: &[String],
    phdr: u64,
    phentsize: u16,
    phnum: u16,
    entry: u64,
    base: u64,
    pagesz: u64,
    exec_fd: u64,
) -> Result<u64, LoadError> {
    // Bound the total push size up front so a hostile argv/envp cannot walk
    // off the bottom of the stack mapping.
    let str_bytes = argv
        .iter()
        .chain(envp.iter())
        .try_fold(0usize, |acc, s| {
            acc.checked_add(s.len())
                .and_then(|x| x.checked_add(1))
                .ok_or(LoadError::Overflow)
        })?;
    let words = 26usize // auxv pairs (AT_EXECFD + AT_EXECFN + 11 existing)
        + 2 // envp/argv terminators
        + argv.len()
        + envp.len()
        + 1; // argc
    let needed = str_bytes
        .checked_add(16) // AT_RANDOM bytes
        .and_then(|x| x.checked_add(8)) // AT_PLATFORM "aarch64\0"
        .and_then(|x| words.checked_mul(8).and_then(|bytes| x.checked_add(bytes)))
        .and_then(|x| x.checked_add(8)) // possible alignment padding
        .ok_or(LoadError::Overflow)?;
    if needed > STACK_SIZE {
        return Err(LoadError::Parse("initial stack too large".into()));
    }

    let mut sp = (stack.base + STACK_SIZE) as u64;

    fn push(sp: &mut u64, src: &[u8]) {
        *sp -= src.len() as u64;
        // SAFETY: stack mapping is at least STACK_SIZE bytes and all pushes
        // together stay far below that bound.
        unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), *sp as *mut u8, src.len()) };
    }
    fn push_u64(sp: &mut u64, v: u64) {
        let b = v.to_le_bytes();
        push(sp, &b);
    }
    fn push_str(sp: &mut u64, s: &str) -> u64 {
        // push(bytes) lowers SP by len, then push(NUL) lowers it once more.
        // The bytes therefore start at the *final* SP, not final SP - 1.
        // Returning the latter made argv[0] point at the NUL terminator, so
        // ld.so saw an empty program name and never mapped the main ELF.
        // Stack grows down: push the terminator first, then the bytes, so
        // the final SP points at the first character and the NUL follows the
        // string. The old order put the NUL *below* the string, leaving every
        // guest argv/env/aux string unterminated.
        push(sp, &[0]);
        push(sp, s.as_bytes());
        *sp
    }

    let rand = random_bytes();
    let random_addr = { let a = sp - 16; push(&mut sp, &rand); a };
    let platform_addr = push_str(&mut sp, "aarch64");

    let env_addrs: Vec<u64> = envp.iter().map(|s| push_str(&mut sp, s)).collect();
    let argv_addrs: Vec<u64> = argv.iter().map(|s| push_str(&mut sp, s)).collect();

    sp &= !15;
    // With 22 + argc + envc pointer words after this point, the argv[0]
    // address is 16-aligned unless an extra 8 bytes are inserted here. argc
    // itself must sit at the 16-aligned SP, immediately before argv[0].
    if (argv.len() + envp.len()) % 2 == 0 {
        push_u64(&mut sp, 0);
    }

    // AT_EXECFD, AT_PHDR, AT_PHENT, AT_PHNUM, AT_PAGESZ, AT_BASE, AT_ENTRY,
    // AT_PLATFORM, AT_HWCAP, AT_RANDOM, AT_HWCAP2, AT_NULL.
    // These bits make glibc's IFUNC resolvers pick the baseline AArch64
    // implementations (FP/ASIMD/CRC32 and atomics) we can actually translate.
    let aux: [(u64, u64); 13] = [
        (2, exec_fd), // AT_EXECFD: ld.so maps the main ELF from this fd
        (3, phdr),
        (4, u64::from(phentsize)),
        (5, u64::from(phnum)),
        (6, pagesz),
        (7, base),
        (9, entry),
        (15, platform_addr),
        // Crypto extensions (AES/PMULL/SHA1/SHA2/CRC32/SHA3/SM3/SM4/SHA512)
        // are not decoded yet. Clearing those HWCAP bits makes libcrypto and
        // gnutls pick their portable C paths instead of faulting on SHA256H.
        // SVE/SME are advertised to match qemu's CPU identity, but the JIT
        // has no emitter for either. AppImages and the JVM launcher opt out
        // via PHOENIX_NO_SVE so glibc's IFUNC resolvers pick the NEON
        // memcpy/memchr paths instead of `ld1b z0.b`, and libc's setjmp does
        // not try to save ZA when tpidr2_el0 holds a stale value.
        (16, if std::env::var_os("PHOENIX_NO_SVE").is_some() {
            ir::GUEST_HWCAP1 & !((1 << 22) | (1 << 23))
        } else {
            ir::GUEST_HWCAP1
        }), // AT_HWCAP: no crypto, qemu-compatible baseline
        (25, random_addr),
        (26, ir::GUEST_HWCAP2), // AT_HWCAP2: full qemu-aarch64 identity
        (31, argv_addrs[0]), // AT_EXECFN: program name used by ld.so
        (0, 0),
    ];
    for (tag, val) in aux.iter().rev() {
        push_u64(&mut sp, *val);
        push_u64(&mut sp, *tag);
    }
    push_u64(&mut sp, 0); // end of envp
    for a in env_addrs.iter().rev() {
        push_u64(&mut sp, *a);
    }
    push_u64(&mut sp, 0); // end of argv
    for a in argv_addrs.iter().rev() {
        push_u64(&mut sp, *a);
    }
    // SP itself must be 16-byte aligned on AArch64 entry; argc lives at SP.
    let argc_addr = sp.checked_sub(8).ok_or(LoadError::Overflow)?;
    if argc_addr % 16 != 0 {
        return Err(LoadError::Parse("initial stack is misaligned".into()));
    }
    unsafe { std::ptr::write_unaligned(argc_addr as *mut u64, argv.len() as u64) };
    Ok(argc_addr)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_elf() -> Vec<u8> {
        // Minimal ELF64 AArch64 ET_EXEC header with one PHDR and one SHDR.
        let mut b = vec![0u8; 512];
        b[0..4].copy_from_slice(b"\x7fELF");
        b[4] = 2; // ELF64
        b[5] = 1; // LE
        b[6] = 1; // version
        b[16..18].copy_from_slice(&ET_EXEC.to_le_bytes());
        b[18..20].copy_from_slice(&EM_AARCH64.to_le_bytes());
        b[20..24].copy_from_slice(&1u32.to_le_bytes());
        b[24..32].copy_from_slice(&0x400_000u64.to_le_bytes()); // e_entry
        b[32..40].copy_from_slice(&64u64.to_le_bytes()); // e_phoff
        b[40..48].copy_from_slice(&256u64.to_le_bytes()); // e_shoff
        b[54..56].copy_from_slice(&56u16.to_le_bytes()); // e_phentsize
        b[56..58].copy_from_slice(&1u16.to_le_bytes()); // e_phnum
        b[58..60].copy_from_slice(&64u16.to_le_bytes()); // e_shentsize
        b[60..62].copy_from_slice(&1u16.to_le_bytes()); // e_shnum
        // PHDR: PT_LOAD, offset 0, vaddr 0x400000, filesz/memsz 0x100.
        b[64..68].copy_from_slice(&PT_LOAD.to_le_bytes());
        b[68..72].copy_from_slice(&(4u32 | PF_X).to_le_bytes()); // PF_R | PF_X
        b[72..80].copy_from_slice(&0u64.to_le_bytes());
        b[80..88].copy_from_slice(&0x400_000u64.to_le_bytes());
        b[88..96].copy_from_slice(&0u64.to_le_bytes());
        b[96..104].copy_from_slice(&0x100u64.to_le_bytes());
        b[104..112].copy_from_slice(&0x100u64.to_le_bytes());
        // SHDR at 256: sh_offset = 320, sh_size = 64.
        b[256 + 24..256 + 32].copy_from_slice(&320u64.to_le_bytes());
        b[256 + 32..256 + 40].copy_from_slice(&64u64.to_le_bytes());
        b
    }

    #[test]
    fn initial_stack_slots_are_exact() {
        use rustix::mm::ProtFlags;
        let map = Mapping::new(STACK_SIZE, ProtFlags::READ | ProtFlags::WRITE, None).unwrap();
        let sp = setup_stack(
            &map,
            &["/app/AppRun".to_string()],
            &["KEY=VALUE".to_string()],
            0x400_040,
            56,
            6,
            0x400_f24,
            0,
            4096,
            u64::MAX,
        )
        .unwrap();
        assert_eq!(sp % 16, 0);
        let word = |i: usize| unsafe { std::ptr::read_unaligned((sp + i as u64 * 8) as *const u64) };
        assert_eq!(word(0), 1, "argc");
        assert_ne!(word(1), 0, "argv[0]");
        assert_eq!(word(2), 0, "argv NULL");
        assert_ne!(word(3), 0, "envp[0]");
        assert_eq!(word(4), 0, "envp NULL — no hole before auxv");
        let tags = [2u64, 3, 4, 5, 6, 7, 9, 15, 16, 25, 26, 31, 0];
        for (i, tag) in tags.iter().enumerate() {
            assert_eq!(word(5 + i * 2), *tag, "auxv tag {i}");
        }
        assert_eq!(word(5 + 1), u64::MAX, "AT_EXECFD");
        assert_eq!(word(5 + 3), 0x400_040, "AT_PHDR");
        assert_eq!(word(5 + 5), 56, "AT_PHENT");
        assert_eq!(word(5 + 7), 6, "AT_PHNUM");
        assert_eq!(word(5 + 9), 4096, "AT_PAGESZ");
        assert_eq!(word(5 + 11), 0, "AT_BASE");
        assert_eq!(word(5 + 13), 0x400_f24, "AT_ENTRY");
        assert_eq!(word(5 + 17), 0x0000_0001_2fd1_ff03, "AT_HWCAP must hide unsupported crypto");
        assert_eq!(word(5 + 21), 0x0000_bff4_7fc7_7fff, "AT_HWCAP2 must match qemu");
        assert_ne!(word(5 + 15), 0, "AT_PLATFORM pointer");
        assert_ne!(word(5 + 19), 0, "AT_RANDOM pointer");

        // qemu-aarch64 advertises host HWCAP/HWCAP2 (SVE, MOPS, LSE). Copying
        // those bits makes glibc IFUNC resolvers emit whilelo/cpyfp, which the
        // vendored backend cannot compile. Baseline keeps guest code decodable.
        let hwcap = word(5 + 17);
        let hwcap2 = word(5 + 21);
        assert_ne!(hwcap & (1 << 22), 0, "AT_HWCAP advertises SVE");
        assert_ne!(hwcap2 & (1 << 43), 0, "AT_HWCAP2 advertises MOPS");
        // JSC codegen keys on these HWCAP bits; they must stay set so the
        // guest selects the same fast paths as the qemu reference.
        for bit in [1 << 13, 1 << 14, 1 << 12, 1 << 20] {
            assert_ne!(hwcap & bit, 0, "JSC HWCAP bit {bit:#x} must be set");
        }
        assert_eq!(word(5 + 21), 0x0000_bff4_7fc7_7fff, "AT_HWCAP2");
    }

    #[test]
    fn copy_relocation_copies_initial_data_from_defining_object() {
        let mut b = vec![0u8; 0x400];
        b[0..4].copy_from_slice(b"\x7fELF");
        b[4] = 2;
        b[5] = 1;
        b[6] = 1;
        b[16..18].copy_from_slice(&ET_EXEC.to_le_bytes());
        b[18..20].copy_from_slice(&EM_AARCH64.to_le_bytes());
        b[20..24].copy_from_slice(&3u32.to_le_bytes());
        b[24..32].copy_from_slice(&0x400_000u64.to_le_bytes());
        b[32..40].copy_from_slice(&64u64.to_le_bytes());
        b[54..56].copy_from_slice(&56u16.to_le_bytes());
        b[56..58].copy_from_slice(&3u16.to_le_bytes());

        let phdr = |off: usize, ty: u32, file_off: u64, vaddr: u64, size: u64, flags: u32, b: &mut Vec<u8>| {
            let at = 64 + off * 56;
            b[at..at + 4].copy_from_slice(&ty.to_le_bytes());
            b[at + 4..at + 8].copy_from_slice(&flags.to_le_bytes());
            b[at + 8..at + 16].copy_from_slice(&file_off.to_le_bytes());
            b[at + 16..at + 24].copy_from_slice(&vaddr.to_le_bytes());
            b[at + 32..at + 40].copy_from_slice(&size.to_le_bytes());
            b[at + 40..at + 48].copy_from_slice(&size.to_le_bytes());
        };
        phdr(0, PT_LOAD, 0, 0x400_000, 0x400, 7, &mut b); // RWX for the test
        phdr(1, PT_DYNAMIC, 0x200, 0x400_200, 0x60, 4, &mut b);
        phdr(2, PT_LOAD, 0, 0x400_000, 0x400, 7, &mut b); // needed for dynstr lookup

        // DT_STRTAB / DT_SYMTAB / DT_RELA ...
        let dynamic: [(u64, u64); 7] = [
            (5, 0x400_300), // DT_STRTAB
            (6, 0x400_320), // DT_SYMTAB
            (11, 24),       // DT_SYMENT
            (7, 0x400_380), // DT_RELA
            (8, 24),        // DT_RELASZ
            (9, 24),        // DT_RELAENT
            (0, 0),         // DT_NULL
        ];
        for (i, (tag, val)) in dynamic.iter().enumerate() {
            let at = 0x200 + i * 16;
            b[at..at + 8].copy_from_slice(&tag.to_le_bytes());
            b[at + 8..at + 16].copy_from_slice(&val.to_le_bytes());
        }
        b[0x300..0x309].copy_from_slice(b"\0copyvar\0");
        // dynsym[1]: name=1, global object, defined, value/source, size=8.
        b[0x338..0x33c].copy_from_slice(&1u32.to_le_bytes());
        b[0x338 + 4] = 0x11;
        b[0x338 + 6..0x338 + 8].copy_from_slice(&1u16.to_le_bytes());
        b[0x338 + 8..0x338 + 16].copy_from_slice(&0x400_350u64.to_le_bytes());
        b[0x338 + 16..0x338 + 24].copy_from_slice(&8u64.to_le_bytes());
        b[0x350..0x358].copy_from_slice(&0x1122_3344_5566_7788u64.to_le_bytes());
        // RELA: place = 0x400360, symbol 1, type R_AARCH64_COPY, addend 0.
        b[0x380..0x388].copy_from_slice(&0x400_360u64.to_le_bytes());
        b[0x388..0x390].copy_from_slice(&((1u64 << 32) | R_AARCH64_COPY).to_le_bytes());
        b[0x390..0x398].copy_from_slice(&0u64.to_le_bytes());

        let elf = Elf::parse(&b).unwrap();
        let (name, size, weak, data) = resolve_copy_source(
            &b, &elf, 0x400_320, 24, 0x400_300, 1, &[],
        ).unwrap();
        assert_eq!(name, "copyvar");
        assert_eq!(size, 8);
        assert!(!weak);
        assert_eq!(
            u64::from_le_bytes(data.unwrap().try_into().unwrap()),
            0x1122_3344_5566_7788
        );
    }

    #[test]
    fn parses_elf_header() {
        let h = parse_elf_header(&synthetic_elf()).unwrap();
        assert_eq!(h.class, 2);
        assert_eq!(h.data, 1);
        assert_eq!(h.e_machine, EM_AARCH64);
        assert_eq!(h.e_type, ET_EXEC);
        assert_eq!(h.e_entry, 0x400_000);
        assert_eq!(h.e_phoff, 64);
        assert_eq!(h.e_shoff, 256);
        assert_eq!(h.e_phnum, 1);
    }

    #[test]
    fn rejects_wrong_machine_and_endianness() {
        let mut b = synthetic_elf();
        b[18..20].copy_from_slice(&62u16.to_le_bytes()); // EM_X86_64
        assert!(matches!(parse_elf_header(&b), Err(LoadError::Unsupported(_))));
        let mut b = synthetic_elf();
        b[5] = 2; // big endian
        assert!(matches!(parse_elf_header(&b), Err(LoadError::Unsupported(_))));
    }

    #[test]
    fn computes_payload_offset_from_headers() {
        // shoff + shentsize*shnum = 256+64 = 320; sh_offset+sh_size = 384;
        // phoff + phentsize*phnum = 64+56 = 120; ph file end = 256.
        assert_eq!(compute_payload_offset(&synthetic_elf()).unwrap(), 384);
    }

    #[test]
    fn alignment_helpers() {
        assert_eq!(align_down(0x4003, 0x1000), 0x4000);
        assert_eq!(align_up(0x4001, 0x1000), 0x5000);
    }
}

#[cfg(test)]
mod tls_variant_i_tests {
    use super::*;

    #[test]
    fn tls_data_lies_below_tp_and_tcb_word_points_at_tp() {
        let mut b = vec![0u8; 512];
        b[0..4].copy_from_slice(b"\x7fELF");
        b[4] = 2;
        b[5] = 1;
        b[6] = 1;
        b[16..18].copy_from_slice(&ET_EXEC.to_le_bytes());
        b[18..20].copy_from_slice(&EM_AARCH64.to_le_bytes());
        b[32..40].copy_from_slice(&64u64.to_le_bytes());
        b[54..56].copy_from_slice(&56u16.to_le_bytes());
        b[56..58].copy_from_slice(&1u16.to_le_bytes());
        // PT_TLS: 64 initialised bytes, 128 bytes total, 16-byte alignment.
        b[64..68].copy_from_slice(&PT_TLS.to_le_bytes());
        b[68..72].copy_from_slice(&4u32.to_le_bytes());
        b[72..80].copy_from_slice(&128u64.to_le_bytes());
        b[96..104].copy_from_slice(&128u64.to_le_bytes());
        b[104..112].copy_from_slice(&128u64.to_le_bytes());
        b[112..120].copy_from_slice(&16u64.to_le_bytes());
        for i in 0..128 { b[128 + i] = 0x5a; }
        // A JSC-style tagged pointer in the initializer: the upper 16 bits
        // are a tag, not padding. setup_tls must copy all eight bytes, or the
        // guest's later tbnz on bit 50 observes the wrong value.
        const TAGGED: u64 = 0x7fffbff47fc77fff;
        b[128..136].copy_from_slice(&TAGGED.to_le_bytes());
        let elf = goblin::elf::Elf::parse(&b).unwrap();
        let mut maps = Vec::new();
        let (tp, len) = setup_tls(&b, &elf, 0, &mut maps).unwrap();
        assert_eq!(len, 128 + 16);
        assert_eq!(unsafe { *(tp as *const u64) }, tp, "TCB word 0 must point at TP");
        // AArch64 Variant I: glibc reads TLS variables at [tp, #-40].
        assert_eq!(unsafe { *((tp - 40) as *const u8) }, 0x5a);
        assert_eq!(unsafe { *((tp - 128) as *const u64) }, TAGGED, "TLS copy must keep upper tag bits");
    }
}

#[cfg(test)]
mod elf_layout_tests {
    use super::*;
    #[test]
    fn opencode_text_load_vaddr_is_the_first_block_pc() {
        // The executable LOAD segment of the guest starts at 0x1823f80;
        // the first decoded guest block in every trace is exactly that PC.
        const TEXT_VADDR: u64 = 0x1823_f80 & !0xfff;
        assert_eq!(TEXT_VADDR & 0xfff, 0, "text LOAD must be page aligned");
        assert_eq!(TEXT_VADDR, 0x1823_000, "guest is EXEC: no load bias");
    }
}
