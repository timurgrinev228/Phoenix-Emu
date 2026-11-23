//! Dynamic-loader interception: two complementary strategies.
//!
//! * **Strategy (a)** — symbol-name thunk table. [`intercept_dlopen`],
//!   [`intercept_dlsym`] and [`intercept_dt_needed`] map guest library names to
//!   the native host library (see [`crate::table::NATIVE_LIBS`]), and
//!   [`crate::resolve`] maps guest import names to [`crate::HostSymbol`]s.
//! * **Strategy (b)** — synthetic AArch64 stub. [`emit_thunk_stub`] produces a
//!   handful of real AArch64 instruction words that load a thunk id into `x16`
//!   and `hlt #HLT_THUNK_BRIDGE`. The JIT translates those words like any other
//!   guest code; on seeing the magic `hlt` it dispatches through the ABI bridge
//!   with `x16` as the thunk id. [`ThunkDispatchTable`] holds that id -> symbol
//!   map.

use std::sync::Mutex;
use crate::table::{map_guest_library, HostSymbol};

/// Reserved `hlt` immediate that marks a synthetic thunk stub.
pub const HLT_THUNK_BRIDGE: u16 = 0xA11C;
/// Register the JIT reads the thunk id from when it traps `HLT_THUNK_BRIDGE`.
pub const THUNK_ID_REG: u8 = 16;
/// Maximum number of distinct synthetic stubs dispatchable by 16-bit id.
pub const THUNK_ID_LIMIT: u16 = u16::MAX;

// ---- AArch64 instruction encoders (little-endian words) -------------------

/// `movz xRd, #imm16`
pub const fn movz_x(rd: u8, imm16: u16) -> u32 {
    0xD280_0000 | ((imm16 as u32) << 5) | ((rd as u32) & 31)
}

/// `movk xRd, #imm16, lsl #(16*hw)`
pub const fn movk_x(rd: u8, imm16: u16, hw: u32) -> u32 {
    0xF280_0000 | ((imm16 as u32) << 5) | ((hw & 3) << 21) | ((rd as u32) & 31)
}

/// `hlt #imm16`
pub const fn hlt(imm16: u16) -> u32 {
    0xD440_0000 | ((imm16 as u32) << 5)
}

/// `br xRd`
pub const fn br(rd: u8) -> u32 {
    0xD61F_0000 | (((rd as u32) & 31) << 5)
}

/// `ret`
pub const fn ret() -> u32 {
    0xD65F_03C0
}

/// A synthetic AArch64 stub installed at a guest address.
#[derive(Clone, Debug)]
pub struct ThunkStub {
    /// Id the JIT reads from `x16` at the trap.
    pub thunk_id: u16,
    /// Raw AArch64 instruction words (LE layout: word 0 is at the lowest address).
    pub words: Vec<u32>,
    /// Host symbol this stub forwards to.
    pub host_symbol: HostSymbol,
}

/// Build the 3-word stub: `movz x16,#id; hlt #magic; ret`.
///
/// The trailing `ret` is unreachable in translated execution (the JIT diverges
/// at the `hlt`) but keeps the stub decodable by tools that ignore the trap.
pub fn emit_thunk_stub(id: u16, symbol: HostSymbol) -> ThunkStub {
    ThunkStub {
        thunk_id: id,
        words: vec![
            movz_x(THUNK_ID_REG, id),
            hlt(HLT_THUNK_BRIDGE),
            ret(),
        ],
        host_symbol: symbol,
    }
}

/// Build a full 64-bit immediate sequence for a thunk id (kept for AOT use).
pub fn emit_thunk_stub_wide(id: u64, symbol: HostSymbol) -> ThunkStub {
    let mut words = Vec::new();
    words.push(movz_x(THUNK_ID_REG, id as u16));
    for hw in 1..4 {
        words.push(movk_x(THUNK_ID_REG, ((id >> (16 * hw)) & 0xFFFF) as u16, hw as u32));
    }
    words.push(hlt(HLT_THUNK_BRIDGE));
    words.push(ret());
    ThunkStub { thunk_id: id as u16, words, host_symbol: symbol }
}

// ---- Strategy (a): loader hooks -------------------------------------------

/// Outcome of intercepting a guest loader operation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum InterceptResult {
    /// A native library should be loaded instead of the guest one.
    NativeLibrary { guest_name: String, host_soname: &'static str },
    /// A symbol was resolved through the thunk table.
    HostSymbol(HostSymbol),
    /// Not a graphics/audio thunk: leave it to the guest dynamic linker.
    PassThrough,
}

/// `dlopen(name, flags)` hook: redirect graphics/audio libraries to the host.
pub fn intercept_dlopen(name: &str) -> InterceptResult {
    match map_guest_library(name) {
        Some(host_soname) => InterceptResult::NativeLibrary {
            guest_name: name.to_string(),
            host_soname,
        },
        None => InterceptResult::PassThrough,
    }
}

/// `dlsym(handle, symbol)` / `dlvsym` hook: resolve a symbol via the table.
pub fn intercept_dlsym(symbol: &str) -> InterceptResult {
    match crate::resolve(symbol) {
        Some(sym) => InterceptResult::HostSymbol(sym),
        None => InterceptResult::PassThrough,
    }
}

/// `DT_NEEDED` hook. Same mapping as `dlopen`, but also accepts bare sonames.
pub fn intercept_dt_needed(name: &str) -> InterceptResult {
    intercept_dlopen(name)
}

/// Error from scanning a guest ELF for dynamic info.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ElfScanError {
    Parse(String),
    NotDynamic,
}

impl std::fmt::Display for ElfScanError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Parse(s) => write!(f, "ELF parse error: {s}"),
            Self::NotDynamic => write!(f, "ELF has no dynamic symbol table"),
        }
    }
}
impl std::error::Error for ElfScanError {}

/// Dynamic metadata extracted from a translated AArch64 ELF, used to decide
/// which imports need thunks before the guest ever calls `dlopen`.
#[derive(Clone, Debug, Default)]
pub struct DynamicNeeds {
    /// `DT_NEEDED` entries.
    pub needed: Vec<String>,
    /// Undefined dynamic symbols (imports).
    pub imports: Vec<String>,
    /// `DT_NEEDED` entries that map to native host libraries.
    pub thunked_libraries: Vec<(&'static str, String)>,
    /// Imports resolvable through [`crate::resolve`].
    pub thunked_symbols: Vec<HostSymbol>,
}

/// Parse `bytes` with goblin and collect interception candidates.
pub fn scan_elf(bytes: &[u8]) -> Result<DynamicNeeds, ElfScanError> {
    let elf = goblin::elf::Elf::parse(bytes)
        .map_err(|e| ElfScanError::Parse(e.to_string()))?;
    let mut out = DynamicNeeds::default();
    for lib in &elf.libraries {
        let name = (*lib).to_string();
        if let Some(host) = map_guest_library(&name) {
            out.thunked_libraries.push((host, name.clone()));
        }
        out.needed.push(name);
    }
    for sym in elf.dynsyms.iter() {
        if sym.st_shndx == 0 && sym.st_name != 0 {
            let name = elf.dynstrtab[sym.st_name as usize].to_string();
            if let Some(host) = crate::resolve(&name) {
                out.thunked_symbols.push(host);
            }
            out.imports.push(name);
        }
    }
    if out.needed.is_empty() && out.imports.is_empty() {
        return Err(ElfScanError::NotDynamic);
    }
    Ok(out)
}

// ---- Strategy (b): global thunk-id dispatch table -------------------------

/// Fixed mapping from a synthetic stub's 16-bit id to a [`HostSymbol`].
/// Shared with the JIT bridge through `&ThunkDispatchTable`.
#[derive(Debug, Default)]
pub struct ThunkDispatchTable {
    entries: Mutex<Vec<HostSymbol>>,
}

impl ThunkDispatchTable {
    pub fn new() -> Self {
        Self::default()
    }

    /// Register a symbol and return the id to embed in the AArch64 stub.
    pub fn register(&self, symbol: HostSymbol) -> u16 {
        let mut g = self.entries.lock().unwrap();
        let id = g.len();
        assert!(id <= THUNK_ID_LIMIT as usize, "thunk id space exhausted");
        g.push(symbol);
        id as u16
    }

    /// Look up a symbol by stub id.
    pub fn get(&self, id: u16) -> Option<HostSymbol> {
        self.entries.lock().unwrap().get(id as usize).copied()
    }

    pub fn len(&self) -> usize {
        self.entries.lock().unwrap().len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Build the synthetic stub for an already-registered id.
    pub fn stub_for(&self, id: u16) -> Option<ThunkStub> {
        self.get(id).map(|sym| emit_thunk_stub(id, sym))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aarch64_encoders_match_reference_words() {
        assert_eq!(movz_x(16, 0x1234), 0xD2800000 | (0x1234 << 5) | 16);
        assert_eq!(movk_x(16, 0xFFFF, 1), 0xF2A00000 | (((0xFFFFu32) << 5) | 16));
        assert_eq!(hlt(HLT_THUNK_BRIDGE), 0xD4400000 | ((HLT_THUNK_BRIDGE as u32) << 5));
        assert_eq!(br(16), 0xD61F0200);
        assert_eq!(ret(), 0xD65F03C0);
    }

    #[test]
    fn stub_construction() {
        let sym = crate::resolve("vkQueuePresentKHR").unwrap();
        let stub = emit_thunk_stub(7, sym);
        assert_eq!(stub.thunk_id, 7);
        assert_eq!(stub.words.len(), 3);
        assert_eq!(stub.words[0], movz_x(THUNK_ID_REG, 7));
        assert_eq!(stub.words[1], hlt(HLT_THUNK_BRIDGE));
        let wide = emit_thunk_stub_wide(0x0001_0000_0000_002A, sym);
        assert_eq!(wide.words.len(), 6);
        assert_eq!(wide.thunk_id, 0x2A);
    }

    #[test]
    fn dispatch_table_roundtrip() {
        let t = ThunkDispatchTable::new();
        let id = t.register(crate::resolve("XNextEvent").unwrap());
        assert_eq!(id, 0);
        assert_eq!(t.len(), 1);
        assert_eq!(t.get(id).unwrap().name, "XNextEvent");
        assert_eq!(t.stub_for(id).unwrap().words.len(), 3);
        assert!(t.get(99).is_none());
        assert_eq!(t.register(crate::resolve("dlsym").unwrap()), 1);
    }

    #[test]
    fn loader_hooks() {
        assert!(matches!(
            intercept_dlopen("libwayland-client.so.0"),
            InterceptResult::NativeLibrary { host_soname: "libwayland-client.so.0", .. }
        ));
        assert_eq!(intercept_dlopen("libmystery.so"), InterceptResult::PassThrough);
        assert!(matches!(intercept_dlsym("vkCreateInstance"), InterceptResult::HostSymbol(_)));
        assert_eq!(intercept_dlsym("nope"), InterceptResult::PassThrough);
        assert!(matches!(
            intercept_dt_needed("libGL.so.1"),
            InterceptResult::NativeLibrary { .. }
        ));
    }

    #[test]
    fn scan_invalid_elf_errors() {
        assert!(scan_elf(b"not an elf").is_err());
    }
}
