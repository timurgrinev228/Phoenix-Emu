//! Runtime host-library loading (no build-time C dependency).
//!
//! `libloading` is a pure-Rust crate: it resolves `dlopen`/`dlsym` through the
//! host dynamic loader **at runtime**. We load the host's own
//! `libvulkan.so.1`, `libEGL.so.1`, `libGL.so.1`, `libwayland-client.so.0`,
//! `libX11.so.6`, `libxcb.so.1` and `libpipewire-0.3.so.0` and look up symbols
//! in them. No C headers, no `cc`, no `-lvulkan`/`-lwayland-client` linker
//! flags, and no `#[link(name = "vulkan")]` declarations are used anywhere in
//! this crate. Graphics/audio therefore go straight into the native host
//! Wayland/X11 session — no VFIO, no GPU unbind, no `/dev/vfio`.

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::{Mutex, OnceLock};

use libloading::{Library, Symbol as LibSymbol};

use crate::table::HostSymbol;

#[derive(Debug)]
pub enum HostLoadError {
    Load { soname: String, detail: String },
    MissingSymbol { soname: String, symbol: String },
}

impl std::fmt::Display for HostLoadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Load { soname, detail } => write!(f, "dlopen({soname}) failed: {detail}"),
            Self::MissingSymbol { soname, symbol } => {
                write!(f, "dlsym({soname}, {symbol}) failed")
            }
        }
    }
}
impl std::error::Error for HostLoadError {}

/// Keeps loaded libraries alive for the process lifetime (dlsym pointers stay
/// valid). Keyed by SONAME so repeated thunk resolutions share one handle.
static LOADED: OnceLock<Mutex<HashMap<String, Library>>> = OnceLock::new();

fn loaded() -> &'static Mutex<HashMap<String, Library>> {
    LOADED.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Load (or reuse) a native host library by SONAME.
pub fn load_native_library(soname: &str) -> Result<(), HostLoadError> {
    let mut map = loaded().lock().unwrap();
    if map.contains_key(soname) {
        return Ok(());
    }
    // SAFETY: loading a well-known host SONAME only; no library initialization
    // side effects beyond what the host session already expects.
    let lib = unsafe { Library::new(soname) }
        .map_err(|e| HostLoadError::Load { soname: soname.to_string(), detail: e.to_string() })?;
    map.insert(soname.to_string(), lib);
    Ok(())
}

/// Look up a symbol address in an already-loaded native library.
pub fn native_symbol(soname: &str, symbol: &str) -> Result<usize, HostLoadError> {
    let map = loaded().lock().unwrap();
    let lib = map.get(soname).ok_or_else(|| HostLoadError::MissingSymbol {
        soname: soname.to_string(),
        symbol: symbol.to_string(),
    })?;
    // SAFETY: the symbol is only *called* after the ABI bridge has translated
    // arguments; `dlsym` itself is side-effect free.
    let sym: LibSymbol<*mut c_void> = unsafe { lib.get(symbol.as_bytes()) }
        .map_err(|_| HostLoadError::MissingSymbol {
            soname: soname.to_string(),
            symbol: symbol.to_string(),
        })?;
    Ok(*sym as usize)
}

/// Load the library and resolve a [`HostSymbol`] in one step.
pub fn resolve_host_address(sym: &HostSymbol) -> Result<usize, HostLoadError> {
    load_native_library(sym.host_library)?;
    native_symbol(sym.host_library, sym.host_name)
}

/// Best-effort filesystem probe using rustix (used by the main crate to decide
/// which native SONAME variant is installed before calling `dlopen`).
pub fn host_library_present(soname: &str) -> bool {
    const DIRS: [&str; 4] = [
        "/usr/lib",
        "/lib",
        "/usr/lib/x86_64-linux-gnu",
        "/lib/x86_64-linux-gnu",
    ];
    for dir in DIRS {
        let path = format!("{dir}/{soname}");
        if rustix::fs::stat(path.as_str()).is_ok() {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_library_present_checks_native_dirs() {
        // No assertion on a specific library being installed; just make sure
        // the rustix-based probe runs and handles a missing name gracefully.
        let _ = host_library_present("libphoenix-emu-definitely-not-here.so");
    }

    #[test]
    fn wayland_host_symbol_resolves_when_library_present() {
        let sym = crate::table::resolve("wl_display_connect").unwrap();
        if crate::host::host_library_present(sym.host_library) {
            let addr = crate::host::resolve_host_address(&sym);
            assert!(addr.is_ok() || addr.unwrap() != 0);
        }
    }

    #[test]
    fn missing_library_symbol_error() {
        // No load attempted here (the global map may be empty under parallel
        // tests); native_symbol must fail cleanly rather than panic.
        assert!(native_symbol("libphoenix-emu-not-loaded.so", "f").is_err());
    }
}
