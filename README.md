# Phoenix-Emu: Emulate ARM64 Programs on x86-64

**Phoenix-Emu** (`phoenix-emu`) runs 64-bit ARM (`AArch64`)
applications and games on x86-64 Linux. It is a fast user-mode counterpart to
[FEX-Emu](https://github.com/FEX-Emu/FEX) and `qemu-user`.

It is written entirely in **pure Rust** with no C/C++ build dependencies — no
LLVM, Capstone, dynarmic or Xbyak. Guest code is translated to x86-64 ahead of
time or on demand, with direct block chaining, lazy NZCV flags and native host
library thunking.

## Key features

- **Pure-Rust JIT and AOT engine.** `iced-x86` with the `code_asm` feature emits
  x86-64 code into W^X pages; direct block chaining, a software return stack,
  lazy NZCV and a versioned on-disk AOT cache (`blake3` + `rkyv`).
- **Native API thunking.** `thunks` bridges AAPCS64 to the SysV AMD64 ABI
  for Vulkan, EGL, GL, Wayland, X11 and PipeWire, including reverse callbacks,
  the ABI bridges are still under development; thunk calls currently warn and
  return through the guest LR rather than executing host graphics/audio code.
- **Type-2 AppImage support.** AArch64 AppImages are extracted with `backhand`
  (pure-Rust xz/zstd) into `~/.cache/phoenix-emu/appimage/` — no FUSE and no
  `squashfuse` binary needed.
- **Native-looking guest environment.** AArch64 `uname`, virtual `/proc`,
  realistic `AT_HWCAP`, guest `argv[0]`, and host filesystem passthrough.
- **IFUNC support.** `R_AARCH64_IRELATIVE` resolvers are executed as guest code
  through the JIT before `_start`, and their result is written back into the GOT.
  This mechanism is implemented. Dynamically linked startup now progresses
  through the guest loader, symbol relocation and versioned symbol lookup;
  the remaining gaps are in late libc startup and NEON coverage (see Current
  status).

## Prerequisites

- **Host CPU:** x86-64 (SSE4.2 or AVX2 recommended).
- **OS:** x86-64 Linux (tested on Arch/CachyOS and Debian).
- **Toolchain:** Rust 1.99+ (tested with 1.100.0). No C toolchain or LLVM needed.
- **Guest libraries:** for dynamically linked binaries, an AArch64 sysroot with
  `ld-linux-aarch64.so.1` and `libc.so.6` (for example `/usr/aarch64-linux-gnu`
  or an extracted ARM64 rootfs). Static binaries and most AppImages carry their
  own libraries.

## Quick start

```bash
git clone https://github.com/timurgrinev228/Phoenix-Emu.git
cd Phoenix-Emu
cargo build --release
cargo test --workspace
```

Run an ARM64 ELF or AppImage:

```bash
./target/release/phoenix-emu [--cores N] [--ram M] <target.AppImage | target_arm64_elf> [args...]
```

- `--cores N` — CPU affinity and `cpuset.cpus` via cgroups v2.
- `--ram M` — `memory.max` via cgroups v2.
- `--quiet` — suppress the detailed translator trace on stderr.
- `--` — pass everything after it to the guest verbatim, including flags.

Internal settings use the `PHOENIX_EMU_` environment prefix: `PHOENIX_EMU_LOADER`
selects an explicit guest dynamic linker, `PHOENIX_EMU_CACHE_DIR` overrides the
AOT cache directory, and `PHOENIX_EMU_GUEST_ARGV` / `PHOENIX_EMU_GUEST_ENVP` carry
the original guest command line and environment across exec emulation.

## Architecture

| Crate | Purpose |
| --- | --- |
| `ir` | Shared guest state (`CpuState`) and instruction IR (`IrOp`) with a fixed layout addressed through `GS`. |
| `decoder` | Hand-written 32-bit AArch64 decoder: integer, branches, memory, atomics, system registers and a NEON subset. |
| `jit` | x86-64 emitter (`iced-x86`), W^X code cache, lazy NZCV, block chaining and the disk AOT cache. |
| `loader` | `EM_AARCH64` ELF64 loader, `PT_INTERP`, IFUNC resolvers, auxv, TLS and AppImage extraction. |
| `sys` | AArch64-to-x86-64 syscall translation, virtual `/proc` and `uname`, signal delivery and the virtual KVM shim. |
| `thunks` | AAPCS64 ↔ SysV AMD64 bridges for Vulkan, EGL, GL, Wayland, X11 and PipeWire. |
| `kvm` | User-space virtual KVM backend and a virtio-gpu / Venus DMA-BUF presentation skeleton. |

## Current status

The project is under active development. Most applications do **not** yet run
to completion.

- Core JIT/AOT pipeline, W^X emitter, block chaining, lazy NZCV and the unit
  test suite are in place.
- IFUNC / `R_AARCH64_IRELATIVE` guest resolvers and virtual `/proc` + AArch64
  `uname` work.
- `PT_INTERP` dynamic loading now reaches well past the guest loader: main
  binary and shared objects are mapped, GNU-hash and versioned symbol lookup
  complete, TLS and IFUNC run, and execution enters shared-library code.
  Remaining failures are in late libc initialisation and vector code.
- Decoder and emitter cover integer, bitfield, atomic, system and a broad NEON
  subset, including population count, horizontal adds, pairwise min/max and
  byte/halfword immediate logic. Unsupported instructions exit loudly instead
  of being silently ignored.
- Host ABI thunks are only partially implemented; the graphics/audio bridge is
  not active yet.
- The user-space virtual KVM path (EL1, stage-1 MMU, GIC, virtio-gpu blob /
  Venus zero-copy) is a skeleton and is not working yet.

Run `cargo test --workspace` for the current verified baseline; the `exit(42)`
smoke test confirms end-to-end JIT execution on a minimal static guest.

## Credits

The only third-party code in this project is the AArch64 → x86-64 translation
core in `crates/translator`, vendored from **Stela** and licensed
**GPL-2.0-or-later**. Everything else — the user-mode runner, loader, JIT/AOT
pipeline, syscall/filesystem/signal layers, hardware modelling and the
virtual-KVM skeleton — is written from scratch for Phoenix-Emu.

See `CREDITS.md` and `third_party.md` for the full attribution and license
details.

## Roadmap

1. Finish dynamically linked AArch64 startup (`PT_INTERP`, relocation edge
   cases, TLSDESC) so ordinary binaries and dynamically linked AppImages run.
2. Complete the host graphics/audio thunks and NEON lowering.
3. Complete NEON coverage and the remaining libc startup instructions.
4. Build out the user-space virtual KVM shim, then virtio-gpu blob resources
   with DMA-BUF and explicit sync for zero-copy presentation.

## Acknowledgements

No source code was taken from FEX-Emu. Architectural ideas for the syscall,
filesystem and signal layers were studied from
[FEX-Emu](https://github.com/FEX-Emu/FEX) (MIT), in particular its `ThunkLibs`
interface policies, procfs/auxv handling and signal-delegation patterns. The
guest/CPU context layouts differ (FEX emulates x86 on ARM64; Phoenix-Emu does
the reverse), so these are reimplemented as clean Rust modules with our own
AArch64 guest state. The AMX model in the vendored translator derives from
Peter Cawley's work (MIT, 2022), as noted in its source headers.

## License

Phoenix-Emu itself is GPL-3.0-or-later; see `LICENSE`. The vendored translation
core in `crates/translator` comes from Stela and remains GPL-2.0-or-later; see
`third_party.md` and its crate manifest.
