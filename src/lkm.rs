//! Minimal AArch64 ET_REL loader for hosted kernel modules.
//!
//! This is a clean-room host adapter: it loads a relocatable AArch64 object,
//! applies the small set of ELF relocations used by module code, binds `fki_*`
//! imports to synthetic HLT stubs, and calls `init_module` through the JIT.
//! No GPL/APSL code is copied here.

use decoder::decode_block;
use ir::{CpuState, IrOp};
use jit::Jit;
use std::collections::HashMap;
use std::path::Path;

const ET_REL: u16 = 1;
const EM_AARCH64: u16 = 183;
const SHT_PROGBITS: u32 = 1;
const SHT_SYMTAB: u32 = 2;
const SHT_STRTAB: u32 = 3;
const SHT_RELA: u32 = 4;
const SHT_NOBITS: u32 = 8;
const SHT_REL: u32 = 9;
const SHF_ALLOC: u64 = 0x2;

const R_AARCH64_ABS64: u64 = 257;
const R_AARCH64_ABS32: u64 = 258;
const R_AARCH64_ADR_PREL_LO21: u64 = 274;
const R_AARCH64_ADR_PREL_PG_HI21: u64 = 275;
const R_AARCH64_ADD_ABS_LO12_NC: u64 = 276;
const R_AARCH64_JUMP26: u64 = 282;
const R_AARCH64_CALL26: u64 = 283;

const FKI_NAMES: &[&str] = &[
    "fki_version", "fki_caps", "fki_cpu_id", "fki_log", "fki_log_alert",
    "fki_region_alloc", "fki_region_free", "fki_blob_get", "fki_blob_put",
    "fki_enter", "fki_leave", "fki_pac_swap", "fki_counter_frequency",
    "fki_counter", "fki_random", "fki_random_wait", "fki_contig_alloc",
    "fki_contig_free", "fki_window_l1", "fki_window_set", "fki_kmem_alloc",
    "fki_kmem_alias", "fki_kmem_free", "fki_high_map", "fki_high_unmap",
    "fki_high_flush", "fki_high_txn_begin", "fki_high_txn_restore",
    "fki_high_txn_end", "fki_high_read_u64x2", "fki_icache_flush",
    "fki_as_create", "fki_as_destroy", "fki_as_map", "fki_as_unmap",
    "fki_as_flush", "fki_utcb_create", "fki_utcb_destroy", "fki_utcb_set_as",
    "fki_utcb_set_pac", "fki_utcb_run", "fki_utcb_resume", "fki_utcb_sync_regs",
    "fki_utcb_fpu_read", "fki_utcb_fpu_write", "fki_idle_until", "fki_yield",
    "fki_realtime", "fki_net_send", "fki_net_recv", "fki_net_pending",
    "fki_bind_cpu", "fki_num_cpus", "fki_cpu_mpidr", "fki_kick_cpu",
    "fki_thread_start", "fki_thread_stop", "fki_thread_should_stop",
    "fki_thread_wait", "fki_thread_wake", "fki_msleep", "fki_regs_pc",
    "fki_regs_lr", "fki_regs_pstate", "fki_regs_set_pc", "fki_regs_set_reg",
    "fki_regs_reg", "fki_fault_register", "fki_fault_unregister",
    "fki_phys_peek", "fki_file_open", "fki_file_rw", "fki_file_sync",
    "fki_file_close", "fki_file_pwrite", "fki_hostcall",
];

fn u16at(b: &[u8], o: usize) -> u16 { u16::from_le_bytes([b[o], b[o + 1]]) }
fn u32at(b: &[u8], o: usize) -> u32 { u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]) }
fn u64at(b: &[u8], o: usize) -> u64 { u64::from_le_bytes(b[o..o + 8].try_into().unwrap()) }
fn i64at(b: &[u8], o: usize) -> i64 { i64::from_le_bytes(b[o..o + 8].try_into().unwrap()) }

fn mmap_rw(len: usize) -> u64 {
    let ret: isize;
    unsafe {
        core::arch::asm!(
            "syscall",
            inlateout("rax") 9isize => ret, // SYS_mmap
            in("rdi") 0usize,
            in("rsi") len,
            in("rdx") 3usize,                       // PROT_READ | PROT_WRITE
            in("r10") 0x02usize | 0x20usize,        // MAP_PRIVATE | MAP_ANONYMOUS
            in("r8") usize::MAX,                    // fd = -1
            in("r9") 0usize,
            lateout("rcx") _, lateout("r11") _,
        );
    }
    ret as u64
}

fn munmap(addr: u64, len: usize) {
    if addr == 0 || len == 0 { return; }
    let ret: isize;
    unsafe {
        core::arch::asm!(
            "syscall",
            inlateout("rax") 11isize => ret, // SYS_munmap
            in("rdi") addr as usize,
            in("rsi") len,
            lateout("rcx") _, lateout("r11") _,
        );
    }
    let _ = ret;
}

fn cstr(tab: &[u8], off: usize) -> String {
    if off >= tab.len() { return String::new(); }
    let end = tab[off..].iter().position(|&b| b == 0).map_or(tab.len(), |n| off + n);
    String::from_utf8_lossy(&tab[off..end]).into_owned()
}

struct Section {
    typ: u32,
    flags: u64,
    offset: u64,
    size: u64,
    link: u32,
    info: u32,
    align: u64,
    entsize: u64,
    vaddr: u64,
}

fn sign_extend(v: u64, bits: u32) -> i64 {
    let shift = 64 - bits;
    ((v << shift) as i64) >> shift
}

fn patch_adrp_or_adr(ptr: *mut u32, imm21: i64) {
    let raw = unsafe { *ptr };
    let v = imm21 as u32;
    let immlo = (v & 0x3) << 29;
    let immhi = ((v >> 2) & 0x7ffff) << 5;
    let mask = (0x3 << 29) | (0x7ffff << 5);
    unsafe { *ptr = (raw & !mask) | immlo | immhi; }
}

fn patch_page_hi(ptr: *mut u32, s_plus_a: i64, place: i64) {
    let page_delta = ((s_plus_a & !0xfff) - (place & !0xfff)) >> 12;
    patch_adrp_or_adr(ptr, page_delta);
}

fn patch_lo12_shifted(ptr: *mut u32, s_plus_a: i64, shift: u32) {
    let raw = unsafe { *ptr };
    let imm12 = (((s_plus_a as u32) & 0xfff) >> shift) & 0xfff;
    let mask = 0xfff << 10;
    unsafe { *ptr = (raw & !mask) | (imm12 << 10); }
}

/// PC-relative branch/call: 26-bit word offset in bits [25:0].
fn patch_branch(ptr: *mut u32, delta_bytes: i64) {
    let raw = unsafe { *ptr };
    let imm = ((delta_bytes >> 2) as u32) & 0x03ff_ffff;
    unsafe { *ptr = (raw & !0x03ff_ffff) | imm; }
}

fn fki_call(id: usize, s: &mut CpuState) -> i64 {
    let name = FKI_NAMES.get(id).copied().unwrap_or("fki_unknown");
    eprintln!("[lkm] fki call {name}({:#x}, {:#x}, {:#x})", s.x[0], s.x[1], s.x[2]);
    match name {
        "fki_version" => 3,
        "fki_caps" => 0xf, // EL0 + HIGH_WINDOW + PAC + EXEC_ONLY
        "fki_cpu_id" | "fki_num_cpus" => {
            if name == "fki_num_cpus" { std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1) as i64 } else { 0 }
        }
        "fki_log" | "fki_log_alert" => {
            if s.x[0] != 0 && s.x[1] > 0 && s.x[1] < 1 << 20 {
                let bytes = unsafe { std::slice::from_raw_parts(s.x[0] as *const u8, s.x[1] as usize) };
                eprint!("[lkm] log: {}", String::from_utf8_lossy(bytes));
            }
            0
        }
        "fki_region_alloc" | "fki_contig_alloc" | "fki_kmem_alloc" => {
            // x0 = size, x1 = struct fki_region * (kmem also takes high_va/pa_base in x2/x3).
            let size = s.x[0] as usize;
            let region = s.x[1] as *mut u8;
            if size == 0 || region.is_null() {
                return -22;
            }
            let page = (size + 0xfff) & !0xfff;
            let va = mmap_rw(page);
            if va >= u64::MAX - 0x1000 {
                return -12; // -ENOMEM
            }
            let pa = if name == "fki_kmem_alloc" { s.x[3] } else { va };
            unsafe {
                *(region as *mut u64) = va;       // va
                *(region.add(8) as *mut u64) = pa; // pa
                *(region.add(16) as *mut u64) = page as u64;
                *(region.add(24) as *mut u64) = va; // handle
            }
            0
        }
        "fki_region_free" | "fki_contig_free" | "fki_kmem_free" => {
            let region = s.x[0] as *const u64;
            if !region.is_null() {
                let va = unsafe { *region };
                let len = unsafe { *region.add(2) } as usize;
                munmap(va, len);
            }
            0
        }
        "fki_kmem_alias" => 0,
        "fki_counter_frequency" => 19_200_000,
        "fki_counter" => std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH).unwrap_or_default().as_nanos() as i64,
        _ => 0,
    }
}

pub fn run(path: &str) -> i32 {
    let bytes = match std::fs::read(path) {
        Ok(b) => b,
        Err(e) => { eprintln!("lkm: {path}: {e}"); return 1; }
    };
    if bytes.len() < 64 || u16at(&bytes, 0x10) != ET_REL || u16at(&bytes, 0x12) != EM_AARCH64 {
        eprintln!("lkm: not an AArch64 ET_REL object");
        return 1;
    }
    let shoff = u64at(&bytes, 0x28) as usize;
    let shentsize = u16at(&bytes, 0x3a) as usize;
    let shnum = u16at(&bytes, 0x3c) as usize;
    if shentsize < 64 || shoff + shnum * shentsize > bytes.len() {
        eprintln!("lkm: bad section table");
        return 1;
    }
    let mut sections = Vec::with_capacity(shnum);
    for i in 0..shnum {
        let o = shoff + i * shentsize;
        sections.push(Section {
            typ: u32at(&bytes, o + 4), flags: u64at(&bytes, o + 8),
            offset: u64at(&bytes, o + 24), size: u64at(&bytes, o + 32),
            link: u32at(&bytes, o + 40), info: u32at(&bytes, o + 44),
            align: u64at(&bytes, o + 48), entsize: u64at(&bytes, o + 56),
            vaddr: 0,
        });
    }
    // Lay out allocated sections in a leaked, 8-byte-aligned guest buffer.
    let mut total = 0u64;
    for s in sections.iter_mut().filter(|s| s.flags & SHF_ALLOC != 0) {
        let a = s.align.max(8);
        total = (total + a - 1) & !(a - 1);
        s.vaddr = total;
        total += s.size;
    }
    // One mapping for the module and all synthetic stubs: a CALL26/JUMP26
    // immediate is only 26 bits, so the two regions must stay within ±128 MiB.
    let module_bytes = ((total + 7) / 8 * 8) as usize;
    let stub_bytes = (FKI_NAMES.len() + 2) * 8 + 4096;
    let base = mmap_rw(module_bytes + stub_bytes);
    if base >= u64::MAX - 0x1000 {
        eprintln!("lkm: mmap failed");
        return 1;
    }
    for (i, s) in sections.iter().enumerate() {
        if s.flags & SHF_ALLOC == 0 || s.typ == SHT_NOBITS { continue; }
        let src = s.offset as usize;
        if src + s.size as usize > bytes.len() { continue; }
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytes[src..].as_ptr(),
                (base + s.vaddr) as *mut u8,
                s.size as usize,
            );
        }
        let _ = i;
    }

    // Synthetic fki_* stubs: one HLT per call id, plus the init return stub.
    let stub_base = base + module_bytes as u64;
    for (i, _) in FKI_NAMES.iter().enumerate() {
        unsafe { *((stub_base + i as u64 * 8) as *mut u32) = 0xd420_0000 | (((0x400 + i) as u32) << 5); }
    }
    let ret_stub = stub_base + FKI_NAMES.len() as u64 * 8;
    unsafe { *(ret_stub as *mut u32) = 0xd420_0000 | (0x4ffu32 << 5); }
    eprintln!("[lkm] fki stubs at {stub_base:#x}");

    // Symbol table.
    let mut strtab: &[u8] = &[];
    let mut symtab: &[u8] = &[];
    for s in &sections {
        if s.typ == SHT_STRTAB && strtab.is_empty() { strtab = &bytes[s.offset as usize..(s.offset + s.size) as usize]; }
    }
    for s in &sections {
        if s.typ == SHT_SYMTAB {
            symtab = &bytes[s.offset as usize..(s.offset + s.size) as usize];
            if (s.link as usize) < sections.len() {
                let l = &sections[s.link as usize];
                strtab = &bytes[l.offset as usize..(l.offset + l.size) as usize];
            }
            break;
        }
    }
    let mut symbols: HashMap<String, u64> = HashMap::new();
    let mut symbols_by_index: HashMap<u32, (String, u64)> = HashMap::new();
    let entsize = if symtab.len() >= 24 { 24 } else { 0 };
    if entsize != 0 {
        for idx in 0..(symtab.len() / entsize) {
            let o = idx * entsize;
            let name = cstr(strtab, u32at(symtab, o) as usize);
            let shndx = u16at(symtab, o + 6) as u32;
            let value = u64at(symtab, o + 8);
            let addr = if (shndx as usize) < sections.len() && sections[shndx as usize].flags & SHF_ALLOC != 0 {
                base + sections[shndx as usize].vaddr + value
            } else {
                match FKI_NAMES.iter().position(|&n| n == name) {
                    Some(i) => stub_base + i as u64 * 8,
                    None => {
                        // Unknown kernel symbol: give it a benign synthetic address.
                        0x1000_0000 + idx as u64 * 8
                    }
                }
            };
            symbols_by_index.insert(idx as u32, (name.clone(), addr));
            if !name.is_empty() { symbols.entry(name).or_insert(addr); }
        }
    }

    if std::env::var_os("PHOENIX_DEBUG_BAD_PC").is_some() {
        for n in ["fki_log", "fki_counter", "fki_version"] {
            eprintln!("[lkm] {n} -> {:#x}", symbols.get(n).copied().unwrap_or(0));
        }
    }
    // Relocations.
    let mut applied = 0usize;
    for s in &sections {
        if s.typ != SHT_RELA && s.typ != SHT_REL { continue; }
        let target = match sections.get(s.info as usize) {
            Some(t) if t.flags & SHF_ALLOC != 0 => t,
            _ => continue,
        };
        let rela = s.typ == SHT_RELA;
        let step = if rela { 24 } else { 16 };
        let mut off = 0usize;
        while off + step <= s.size as usize {
            let ro = (s.offset as usize) + off;
            let r_offset = u64at(&bytes, ro);
            let r_info = u64at(&bytes, ro + 8);
            let addend = if rela { i64at(&bytes, ro + 16) } else { 0 };
            let sym_idx = (r_info >> 32) as u32;
            let typ = (r_info & 0xffff_ffff) as u64;
            let (name, sa) = symbols_by_index.get(&sym_idx).cloned()
                .unwrap_or_else(|| (String::new(), 0));
            let place = base + target.vaddr + r_offset;
            let s_val = sa as i64;
            let p_val = place as i64;
            let a_val = if rela { addend } else {
                match typ {
                    R_AARCH64_ABS64 => unsafe { *(place as *const i64) },
                    _ => 0,
                }
            };
            match typ {
                R_AARCH64_ABS64 => unsafe { *(place as *mut u64) = (s_val + a_val) as u64 },
                R_AARCH64_ABS32 => unsafe { *(place as *mut u32) = (s_val + a_val) as u32 },
                0x112 => patch_adrp_or_adr(place as *mut u32, s_val + a_val - p_val),
                R_AARCH64_ADR_PREL_PG_HI21 => patch_page_hi(place as *mut u32, s_val + a_val, p_val),
                R_AARCH64_JUMP26 | R_AARCH64_CALL26 => patch_branch(place as *mut u32, s_val + a_val - p_val),
                0x114..=0x117 => patch_lo12_shifted(place as *mut u32, s_val + a_val, 0),
                0x118 => patch_lo12_shifted(place as *mut u32, s_val + a_val, 1),
                0x119 => patch_lo12_shifted(place as *mut u32, s_val + a_val, 2),
                0x11c => patch_lo12_shifted(place as *mut u32, s_val + a_val, 3),
                0x11d => patch_lo12_shifted(place as *mut u32, s_val + a_val, 4),
                R_AARCH64_ADR_PREL_LO21 => patch_adrp_or_adr(place as *mut u32, s_val + a_val - p_val),
                _ => eprintln!("[lkm] unsupported relocation {typ:#x} for {name}"),
            }
            applied += 1;
            off += step;
        }
    }
    eprintln!("[lkm] loaded {} sections, {} symbols, {} relocations", sections.len(), symbols.len(), applied);

    let init = match symbols.get("init_module") {
        Some(a) => *a,
        None => { eprintln!("lkm: no init_module symbol"); return 1; }
    };
    eprintln!("[lkm] init_module at {init:#x}");

    let mut stack = vec![0u64; 16 * 1024];
    let sp = stack.as_mut_ptr() as u64 + stack.len() as u64 * 8 - 16;
    let mut state = CpuState::new(init, sp, 0);
    state.x[0] = 0;
    state.x[30] = ret_stub;
    if let Err(e) = unsafe { sys::set_gs_base(&state) } {
        eprintln!("lkm: arch_prctl(ARCH_SET_GS) failed: {e:?}");
        return 1;
    }
    sys::set_current_context(&mut state);
    let mut jit = Jit::new();
    let mut steps = 0usize;
    loop {
        if jit.lookup(state.pc).is_none() {
            let bytes = unsafe { std::slice::from_raw_parts(state.pc as *const u8, 256) };
            let block = decode_block(bytes, state.pc, 64);
            if std::env::var_os("PHOENIX_DEBUG_BAD_PC").is_some() {
                eprintln!("[lkm] decode {:#x}: {:?}", state.pc, block.ops);
            }
            if block.ops.is_empty() { break; }
            let need_translator = block.ops.iter().any(|op| {
                matches!(op, IrOp::Raw(_) | IrOp::AtomicRmw { .. })
            });
            let compiled = if need_translator {
                jit.compile_translator(bytes, state.pc)
            } else {
                jit.compile(&block).map(|_| ())
            };
            if let Err(e) = compiled { eprintln!("lkm: compile: {e:?}"); return 1; }
        }
        crate::update_virtual_counter(&mut state);
        let reason = jit.enter(&mut state);
        match reason {
            jit::ExitReason::Hlt(0x4ff) | jit::ExitReason::Brk(0x4ff) => {
                eprintln!("[lkm] init_module returned {}", state.x[0] as i32);
                return state.x[0] as i32;
            }
            jit::ExitReason::Hlt(imm) | jit::ExitReason::Brk(imm)
                if (0x400..0x400 + FKI_NAMES.len() as u16).contains(&imm) => {
                state.x[0] = fki_call((imm - 0x400) as usize, &mut state) as u64;
                state.pc = state.x[30];
            }
            jit::ExitReason::BlockEnd(pc) | jit::ExitReason::Miss(pc) => state.pc = pc,
            jit::ExitReason::Svc { .. } => {}
            other => { eprintln!("[lkm] init exit: {other:?}"); break; }
        }
        steps += 1;
        if steps > 10_000_000 { eprintln!("lkm: step limit"); break; }
    }
    0
}
