//! Thunk table, host-symbol descriptors and dynamic-library name mapping.
//!
//! Graphics/audio are thunked **directly into the native host session**: we
//! load the host's own `libvulkan.so.1`, `libEGL.so.1`, `libGL.so.1`,
//! `libwayland-client.so.0`, `libX11.so.6`, `libxcb.so.1` and
//! `libpipewire-0.3.so.0` at runtime and call them on the host CPU. There is
//! **no VFIO, no GPU unbind, no `/dev/vfio`** here; virtio-gpu/Venus DMA-BUF
//! belongs to `phoenix-emu-kvm`.

use alloc::vec::Vec;
use crate::spec::{AbiType, ThunkSpec};

extern crate alloc;

/// Guest SONAME -> native host SONAME. The right-hand side is what we pass to
/// `dlopen` at runtime (`libloading`); it is never linked at build time.
pub const NATIVE_LIBS: &[(&str, &str)] = &[
    ("libvulkan.so.1", "libvulkan.so.1"),
    ("libvulkan.so", "libvulkan.so.1"),
    ("libEGL.so.1", "libEGL.so.1"),
    ("libEGL.so", "libEGL.so.1"),
    ("libGL.so.1", "libGL.so.1"),
    ("libGL.so", "libGL.so.1"),
    ("libwayland-client.so.0", "libwayland-client.so.0"),
    ("libwayland-client.so", "libwayland-client.so.0"),
    ("libX11.so.6", "libX11.so.6"),
    ("libX11.so", "libX11.so.6"),
    ("libxcb.so.1", "libxcb.so.1"),
    ("libxcb.so", "libxcb.so.1"),
    ("libpipewire-0.3.so.0", "libpipewire-0.3.so.0"),
    ("libpipewire-0.3.so", "libpipewire-0.3.so.0"),
];

/// Built-in thunk table. Kept as a `static` so `resolve()` is allocation-free.
pub static DEFAULT_THUNKS: &[ThunkSpec] = &crate::thunks! {
    "libc.so.6" => {
        "dlopen" (AbiType::Ptr, AbiType::I32) -> AbiType::Ptr;
        "dlsym" (AbiType::Ptr, AbiType::Ptr) -> AbiType::Ptr;
        "dlclose" (AbiType::Ptr) -> AbiType::I32;
        "dlvsym" (AbiType::Ptr, AbiType::Ptr, AbiType::Ptr) -> AbiType::Ptr;
    },
    "libvulkan.so.1" => {
        "vkCreateInstance" (AbiType::Ptr, AbiType::Ptr) -> AbiType::I32;
        "vkDestroyInstance" (AbiType::Ptr, AbiType::Ptr) -> AbiType::Void;
        "vkGetInstanceProcAddr" (AbiType::Ptr, AbiType::Ptr) -> AbiType::Ptr;
        "vkCreateDevice" (AbiType::Ptr, AbiType::Ptr, AbiType::Ptr, AbiType::Ptr) -> AbiType::I32;
        "vkGetDeviceProcAddr" (AbiType::Ptr, AbiType::Ptr) -> AbiType::Ptr;
        "vkEnumeratePhysicalDevices" (AbiType::Ptr, AbiType::Ptr, AbiType::Ptr) -> AbiType::I32;
        "vkGetPhysicalDeviceProperties" (AbiType::Ptr, AbiType::Ptr) -> AbiType::Void;
        "vkAcquireNextImageKHR" (AbiType::Ptr, AbiType::Ptr, AbiType::U64, AbiType::Ptr, AbiType::Ptr, AbiType::Ptr) -> AbiType::I32;
        "vkQueuePresentKHR" (AbiType::Ptr, AbiType::Ptr) -> AbiType::I32;
        "vkMapMemory" (AbiType::Ptr, AbiType::Ptr, AbiType::U64, AbiType::U64, AbiType::U32, AbiType::Ptr) -> AbiType::I32;
        "vkFlushMappedMemoryRanges" (AbiType::Ptr, AbiType::U32, AbiType::Ptr) -> AbiType::I32;
        "vkQueueSubmit" (AbiType::Ptr, AbiType::U32, AbiType::Ptr, AbiType::Ptr) -> AbiType::I32;
        "vkDebugUtilsMessengerCallbackEXT" [callback]
            (AbiType::I32, AbiType::I32, AbiType::Ptr, AbiType::Ptr) -> AbiType::I32;
        "vkAllocationFunction" [callback]
            (AbiType::Ptr, AbiType::U64, AbiType::U64, AbiType::I32) -> AbiType::Ptr;
    },
    "libwayland-client.so.0" => {
        "wl_display_connect" (AbiType::Ptr) -> AbiType::Ptr;
        "wl_display_disconnect" (AbiType::Ptr) -> AbiType::Void;
        "wl_display_dispatch" (AbiType::Ptr) -> AbiType::I32;
        "wl_display_roundtrip" (AbiType::Ptr) -> AbiType::I32;
        "wl_proxy_marshal_flags" (AbiType::Ptr, AbiType::U32, AbiType::Ptr, AbiType::Ptr, AbiType::U32) -> AbiType::Ptr;
        "wl_proxy_add_listener" (AbiType::Ptr, AbiType::Ptr, AbiType::Ptr) -> AbiType::I32;
        "wl_listener_notify" [callback] (AbiType::Ptr, AbiType::Ptr) -> AbiType::Void;
    },
    "libX11.so.6" => {
        "XOpenDisplay" (AbiType::Ptr) -> AbiType::Ptr;
        "XCloseDisplay" (AbiType::Ptr) -> AbiType::I32;
        "XNextEvent" (AbiType::Ptr, AbiType::Ptr) -> AbiType::I32;
        "XPending" (AbiType::Ptr) -> AbiType::I32;
        "XFlush" (AbiType::Ptr) -> AbiType::I32;
        "XEventHandler" [callback] (AbiType::Ptr, AbiType::Ptr, AbiType::Ptr) -> AbiType::I32;
    },
    "libxcb.so.1" => {
        "xcb_connect" (AbiType::Ptr, AbiType::Ptr) -> AbiType::Ptr;
        "xcb_disconnect" (AbiType::Ptr) -> AbiType::Void;
        "xcb_wait_for_event" (AbiType::Ptr) -> AbiType::Ptr;
        "xcb_poll_for_event" (AbiType::Ptr) -> AbiType::Ptr;
    },
    "libEGL.so.1" => {
        "eglGetDisplay" (AbiType::Ptr) -> AbiType::Ptr;
        "eglInitialize" (AbiType::Ptr, AbiType::Ptr, AbiType::Ptr) -> AbiType::I32;
        "eglCreateWindowSurface" (AbiType::Ptr, AbiType::Ptr, AbiType::Ptr, AbiType::Ptr) -> AbiType::Ptr;
        "eglSwapBuffers" (AbiType::Ptr, AbiType::Ptr) -> AbiType::I32;
    },
    "libGL.so.1" => {
        "glXGetProcAddress" (AbiType::Ptr) -> AbiType::Ptr;
        "glXSwapBuffers" (AbiType::Ptr, AbiType::Ptr) -> AbiType::Void;
        "glXCreateContext" (AbiType::Ptr, AbiType::Ptr, AbiType::Ptr, AbiType::I32) -> AbiType::Ptr;
    },
    "libpipewire-0.3.so.0" => {
        "pw_init" (AbiType::Ptr, AbiType::Ptr) -> AbiType::Void;
        "pw_thread_loop_new" (AbiType::Ptr, AbiType::Ptr) -> AbiType::Ptr;
        "pw_thread_loop_start" (AbiType::Ptr) -> AbiType::I32;
        "pw_core_connect" (AbiType::Ptr, AbiType::Ptr, AbiType::Ptr) -> AbiType::Ptr;
    },
};

fn basename(s: &str) -> &str {
    s.rsplit(['/', '\\']).next().unwrap_or(s)
}

/// Map a guest `dlopen`/`DT_NEEDED` library name to the native host SONAME.
///
/// Handles full paths, unversioned aliases and fully-versioned names such as
/// `libvulkan.so.1.3.280`. Returns `None` for anything not in the graphics /
/// audio / loader allow-list (those stay emulated by the guest syscall layer).
pub fn map_guest_library(name: &str) -> Option<&'static str> {
    let base = basename(name);
    for (guest, host) in NATIVE_LIBS {
        if base == *guest {
            return Some(*host);
        }
    }
    for (guest, host) in NATIVE_LIBS {
        if let Some(stem) = guest.strip_suffix(".so") {
            if base == stem {
                return Some(*host);
            }
            let mut prefix = String::from(stem);
            prefix.push_str(".so.");
            if base.starts_with(&prefix) {
                return Some(*host);
            }
        }
    }
    None
}

/// How a guest call reaches the host function.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ThunkStrategy {
    /// Guest import bound directly to the host symbol; the JIT emits the ABI bridge.
    Direct,
    /// Synthetic AArch64 `hlt` stub installed at a guest address; the JIT
    /// recognizes `hlt #magic` and dispatches through the ABI bridge.
    Stub { hlt_magic: u16 },
}

/// A resolved host function, as returned by [`resolve`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HostSymbol {
    /// Symbol name as seen by the guest.
    pub name: &'static str,
    /// Native library to load via `dlopen` (e.g. `libwayland-client.so.0`).
    pub host_library: &'static str,
    /// Symbol name to look up with `dlsym` (usually identical to `name`).
    pub host_name: &'static str,
    /// Declarative signature.
    pub spec: ThunkSpec,
    /// Chosen interception strategy.
    pub strategy: ThunkStrategy,
}

impl HostSymbol {
    pub fn from_spec(spec: &ThunkSpec) -> Self {
        Self {
            name: spec.name,
            host_library: spec.host_lib.unwrap_or("libc.so.6"),
            host_name: spec.name,
            spec: *spec,
            strategy: if spec.callback {
                ThunkStrategy::Stub { hlt_magic: crate::loader::HLT_THUNK_BRIDGE }
            } else {
                ThunkStrategy::Direct
            },
        }
    }
}

/// A [`HostSymbol`] whose address has been obtained from the runtime loader.
#[derive(Clone, Copy, Debug)]
pub struct ResolvedHostSymbol {
    pub symbol: HostSymbol,
    pub address: usize,
}

/// Mutable, runtime-extensible table of thunks.
#[derive(Clone, Debug)]
pub struct ThunkTable {
    specs: Vec<ThunkSpec>,
}

impl Default for ThunkTable {
    fn default() -> Self {
        Self::new()
    }
}

impl ThunkTable {
    pub fn new() -> Self {
        Self { specs: Vec::new() }
    }

    /// Table preloaded with all built-in graphics/audio thunks.
    pub fn with_defaults() -> Self {
        Self { specs: DEFAULT_THUNKS.to_vec() }
    }

    pub fn from_specs(specs: impl IntoIterator<Item = ThunkSpec>) -> Self {
        Self { specs: specs.into_iter().collect() }
    }

    pub fn register(&mut self, spec: ThunkSpec) {
        self.specs.push(spec);
    }

    pub fn lookup(&self, name: &str) -> Option<&ThunkSpec> {
        self.specs.iter().find(|s| s.name == name)
    }

    pub fn lookup_symbol(&self, name: &str) -> Option<HostSymbol> {
        self.lookup(name).map(HostSymbol::from_spec)
    }

    pub fn callbacks(&self) -> impl Iterator<Item = &ThunkSpec> {
        self.specs.iter().filter(|s| s.callback)
    }

    pub fn iter(&self) -> impl Iterator<Item = &ThunkSpec> {
        self.specs.iter()
    }

    pub fn len(&self) -> usize {
        self.specs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.specs.is_empty()
    }
}

/// Resolve a guest symbol name to its native host counterpart (built-in table).
///
/// Also accepts a versioned form with a `@GLIBC_...`/`@VERS_...` suffix.
pub fn resolve(name: &str) -> Option<HostSymbol> {
    let bare = name.split('@').next().unwrap_or(name);
    DEFAULT_THUNKS
        .iter()
        .find(|s| s.name == bare)
        .map(HostSymbol::from_spec)
}

/// Resolve within a specific table.
pub fn resolve_in(table: &ThunkTable, name: &str) -> Option<HostSymbol> {
    let bare = name.split('@').next().unwrap_or(name);
    table.lookup_symbol(bare)
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::string::ToString;

    #[test]
    fn maps_all_seven_graphics_audio_libraries() {
        for (guest, host) in NATIVE_LIBS {
            assert_eq!(map_guest_library(guest), Some(*host), "guest = {guest}");
        }
        let interesting = [
            "libvulkan.so.1",
            "libEGL.so.1",
            "libGL.so.1",
            "libwayland-client.so.0",
            "libX11.so.6",
            "libxcb.so.1",
            "libpipewire-0.3.so.0",
        ];
        for lib in interesting {
            assert!(NATIVE_LIBS.iter().any(|(g, _)| *g == lib));
            assert_eq!(map_guest_library(lib), Some(lib));
        }
    }

    #[test]
    fn symbol_name_matching_paths_aliases_versions() {
        assert_eq!(map_guest_library("/vendor/lib64/libvulkan.so.1"), Some("libvulkan.so.1"));
        assert_eq!(map_guest_library("libvulkan.so"), Some("libvulkan.so.1"));
        assert_eq!(map_guest_library("libvulkan.so.1.3.280"), Some("libvulkan.so.1"));
        assert_eq!(map_guest_library("libEGL.so"), Some("libEGL.so.1"));
        assert_eq!(map_guest_library("libpipewire-0.3.so"), Some("libpipewire-0.3.so.0"));
        assert_eq!(map_guest_library("libfoo.so.1"), None);
    }

    #[test]
    fn resolve_finds_symbols_and_callbacks() {
        let vk = resolve("vkCreateInstance").unwrap();
        assert_eq!(vk.host_library, "libvulkan.so.1");
        assert_eq!(vk.strategy, ThunkStrategy::Direct);
        assert_eq!(vk.spec.args.len(), 2);

        let cb = resolve("wl_listener_notify").unwrap();
        assert_eq!(cb.host_library, "libwayland-client.so.0");
        assert!(cb.spec.callback);
        assert!(matches!(cb.strategy, ThunkStrategy::Stub { .. }));

        let ver = resolve("XNextEvent@X11_7").unwrap();
        assert_eq!(ver.name, "XNextEvent");
        assert!(resolve("not_a_real_symbol").is_none());
    }

    #[test]
    fn thunk_table_lookup() {
        let mut t = ThunkTable::with_defaults();
        assert!(t.len() > 30);
        assert!(t.lookup_symbol("vkQueuePresentKHR").is_some());
        assert_eq!(t.callbacks().count(), 4);
        t.register(ThunkSpec::new("my_fn", &[], AbiType::Void, Some("libGL.so.1")));
        assert_eq!(t.lookup("my_fn").unwrap().host_lib, Some("libGL.so.1"));
        assert!(t.lookup_symbol("missing").is_none());
        let _ = "alloc".to_string(); // keep alloc import exercised
    }
}
