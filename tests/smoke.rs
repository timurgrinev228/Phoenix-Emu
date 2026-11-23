//! End-to-end check: a real AArch64 ELF must run through the JIT.

use std::process::Command;

fn minimal_exit_elf() -> Vec<u8> {
    let base = 0x400000u64;
    let code_off = 0x1000usize;
    let entry = base + code_off as u64;

    // movz x0, #42 ; movz x8, #__NR_exit(93) ; svc #0
    let code = [0xD2800540u32, 0xD2800BA8, 0xD4000001];

    let mut ehdr = vec![0u8; 64];
    ehdr[0..4].copy_from_slice(&[0x7f, b'E', b'L', b'F']);
    ehdr[4] = 2; // ELFCLASS64
    ehdr[5] = 1; // ELFDATA2LSB
    ehdr[6] = 1; // EV_CURRENT
    ehdr[16..18].copy_from_slice(&2u16.to_le_bytes()); // ET_EXEC
    ehdr[18..20].copy_from_slice(&183u16.to_le_bytes()); // EM_AARCH64
    ehdr[20..24].copy_from_slice(&1u32.to_le_bytes());
    ehdr[24..32].copy_from_slice(&entry.to_le_bytes());
    ehdr[32..40].copy_from_slice(&64u64.to_le_bytes()); // e_phoff
    ehdr[40..48].copy_from_slice(&0u64.to_le_bytes()); // e_shoff
    ehdr[52..54].copy_from_slice(&64u16.to_le_bytes());
    ehdr[54..56].copy_from_slice(&56u16.to_le_bytes());
    ehdr[56..58].copy_from_slice(&1u16.to_le_bytes()); // e_phnum

    let mut phdr = Vec::new();
    phdr.extend_from_slice(&1u32.to_le_bytes()); // PT_LOAD
    phdr.extend_from_slice(&5u32.to_le_bytes()); // PF_R | PF_X
    phdr.extend_from_slice(&0u64.to_le_bytes());
    phdr.extend_from_slice(&base.to_le_bytes());
    phdr.extend_from_slice(&base.to_le_bytes());
    let size = (code_off + code.len() * 4) as u64;
    phdr.extend_from_slice(&size.to_le_bytes());
    phdr.extend_from_slice(&size.to_le_bytes());
    phdr.extend_from_slice(&0x1000u64.to_le_bytes());

    let mut image = ehdr;
    image.extend_from_slice(&phdr);
    image.resize(code_off, 0);
    for word in code {
        image.extend_from_slice(&word.to_le_bytes());
    }
    image
}

#[test]
fn guest_exit_status_reaches_the_host() {
    let dir = std::env::temp_dir().join(format!("armrun-smoke-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let path = dir.join("exit42.elf");
    std::fs::write(&path, minimal_exit_elf()).expect("write ELF");

    let status = Command::new(env!("CARGO_BIN_EXE_armrun"))
        .arg(&path)
        .status()
        .expect("run armrun");

    assert_eq!(status.code(), Some(42), "guest exit(42) must reach the host");
    std::fs::remove_dir_all(&dir).ok();
}
