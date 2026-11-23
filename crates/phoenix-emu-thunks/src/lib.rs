//! Wayland/X11/Vulkan/PipeWire ABI thunks for the translated AArch64 guest.
//!
//! This crate is the user-mode graphics/audio bridge. It thunks graphics and
//! audio **directly into the native host session**: the host's own
//! `libvulkan.so.1`, `libEGL.so.1`, `libGL.so.1`, `libwayland-client.so.0`,
//! `libX11.so.6`, `libxcb.so.1` and `libpipewire-0.3.so.0` are loaded at runtime
//! with `libloading` (pure Rust, `dlopen` at runtime, no C build dependency).
//! There is **no VFIO, no GPU unbind and no `/dev/vfio`** here — virtio-gpu /
//! Venus DMA-BUF work belongs exclusively to `phoenix-emu-kvm`.
//!
//! # Layout
//!
//! * [`spec`] — [`ThunkSpec`] and the [`thunks!`] declaration macro.
//! * [`abi`] — AAPCS64 <-> System V AMD64 placement tables and conversions.
//! * [`table`] — [`ThunkTable`], [`HostSymbol`], [`resolve`], library mapping.
//! * [`loader`] — dynamic-loader interception (name table + synthetic AArch64 stubs).
//! * [`callback`] — reverse callbacks, [`GuestCall`], [`CodeSlot`], trampoline pool.
//! * [`host`] — runtime `dlopen`/`dlsym` via `libloading`.
//!
//! # ABI gaps (summary)
//!
//! See [`abi`] and [`callback`] for details. Short version: FP/SIMD registers
//! live in the companion [`abi::FpRegs`] buffer (`CpuState` has no `v` regs);
//! no sret/16-byte struct returns, no varargs (`al`/`x8`), no 128-bit NEON/HFA
//! transfers beyond 64 bits, no SysV stack args in reverse callbacks.

#![deny(unsafe_op_in_unsafe_fn)]

extern crate alloc;

pub mod abi;
pub mod callback;
pub mod host;
pub mod loader;
pub mod spec;
pub mod table;

// ---- stable public API -----------------------------------------------------

pub use callback::{
    kind_for_name, trampoline_addr, CallbackKind, CodeSlot, GuestCall, NullCodeSlot, POOL_SIZE,
    TrampolineDescriptor, TrampolineError, TrampolinePool, TrampolineReturn,
};
// set_current_fp is part of the FP-state bridge alongside set_current_context.
pub use callback::set_current_fp;
pub use spec::{AbiType, ThunkSpec};
pub use table::{
    map_guest_library, resolve, resolve_in, HostSymbol, ResolvedHostSymbol, ThunkStrategy,
    ThunkTable, DEFAULT_THUNKS, NATIVE_LIBS,
};

// Keep the `GuestCall` method signature visible at the crate root for callers
// that only import the root API:
//   pub trait GuestCall { fn call_guest(&self, pc: u64, ctx: *mut phoenix_emu_ir::CpuState); }

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn root_api_surface() {
        let _ = ThunkTable::with_defaults();
        assert!(resolve("XOpenDisplay").is_some());
        assert_eq!(map_guest_library("libX11.so.6"), Some("libX11.so.6"));
        let _: Option<&dyn GuestCall> = None;
    }
}
