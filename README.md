# Phoenix-Emu: Emulate ARM64 Programs on x86-64

**Phoenix-Emu** (`phoenix`) runs 64-bit ARM (`AArch64`)
applications and games on x86-64 Linux. It is a fast user-mode counterpart to
[FEX-Emu](https://github.com/FEX-Emu/FEX) and `qemu-user`.

![Phoenix running an AArch64 program](docs/screenshot.png)

It is written entirely in **pure Rust** with no C/C++ build dependencies — no
LLVM, Capstone, dynarmic or Xbyak. Guest code is translated to x86-64 ahead of
time or on demand, with direct block chaining, lazy NZCV flags and native host
library thunking.

## Key features

- **Pure-Rust JIT and AOT engine.** `iced-x86` with the `code_asm` feature emits
  x86-64 code into W^X pages; direct block chaining, a software return stack,
  lazy NZCV and a versioned on-disk AOT cache (`blake3` + `rkyv`).
- **Native API thunking.** `thunks` bridges AAPCS64 to the SysV AMD64 ABI
  for Vulkan, EGL, GL, Wayland, X11 and PipeWire, including reverse callbacks.
  Wayland is wired end to end: the guest connects to the host compositor
  through the real socket and sees host globals such as `wl_compositor v6`,
  `wl_shm v2` and `wl_seat v11`. The Vulkan/EGL/GL/PipeWire bridges are still
  under development and currently warn and return through the guest LR.
- **AArch64 rootfs overlay.** `--rootfs ~/phoenix` makes the guest see a real
  ARM64 userland: executables resolve inside the rootfs, ordinary data reads
  fall back to the host, and every guest write lands in the rootfs. `/proc`,
  `/sys`, `/dev` and hardware information stay host passthrough. Programs
  installed inside the rootfs (for example with its AArch64 `apt`) run through
  the JIT like native binaries.
- **AArch64 kernel modules.** `--lkm module.ko` (and automatic detection of
  `ET_REL` AArch64 objects) loads out-of-tree modules into guest memory,
  applies `ABS64/ABS32/ADRP/ADR/LO12/CALL26/JUMP26` relocations and services
  the 76 `fki_*` interfaces with real allocations.
- **Type-2 AppImage support.** AArch64 AppImages are extracted with `backhand`
  (pure-Rust xz/zstd) into `~/.cache/phoenix-emu/appimage/` — no FUSE and no
  `squashfuse` binary needed.
- **Native-looking guest environment.** AArch64 `uname`, virtual `/proc`,
  realistic `AT_HWCAP`, guest `argv[0]`, and host filesystem passthrough.
- **IFUNC support.** `R_AARCH64_IRELATIVE` resolvers are executed as guest code
  through the JIT before `_start`, and their result is written back into the GOT.


## Prerequisites

- **Host CPU:** x86-64 (SSE4.2 or AVX2 recommended).
- **OS:** x86-64 Linux (tested on Arch/CachyOS and Debian).
- **Toolchain:** Rust 1.99+ (tested with 1.100.0). No C toolchain or LLVM needed.
- **Rootfs setup tools:** `curl`, `tar`, `xz`, `dpkg-deb` and `python3`
  (used on the first run to prepare `~/phoenix`; no root required).
- **Guest libraries:** for dynamically linked binaries, an AArch64 rootfs with
  `ld-linux-aarch64.so.1` and `libc.so.6`. `scripts/bootstrap-rootfs.sh`
  creates one at `~/phoenix`; `--rootfs` can point at any other ARM64
  userland. Static binaries and most AppImages carry their own libraries.

## Quick start

```bash
git clone https://github.com/timurgrinev228/Phoenix-Emu.git
cd Phoenix-Emu
cargo install --path .   # builds and puts `phoenix` on PATH
phoenix --usage
phoenix /usr/bin/fastfetch
```

That is the whole setup. The first program run prepares the AArch64 userland
at `~/phoenix` by itself (Ubuntu arm64 base plus Debian arm64 `fish` and
`fastfetch`); no root, qemu or target execution is needed. Later runs reuse it.
Use `--rootfs DIR` to put the userland elsewhere or `$PHOENIX_ROOTFS` to change
the default.

To install `phoenix` on `PATH`, run `scripts/install.sh` (user-local) or
`scripts/install.sh --system`. `scripts/bootstrap-rootfs.sh --root DIR` creates
only a rootfs without installing the binary.

Or run any ARM64 ELF or AppImage:

```bash
phoenix [--cores N] [--ram M] [--rootfs DIR] <target.AppImage | target_arm64_elf> [args...]
phoenix --lkm module.ko
```

- `--rootfs DIR` — AArch64 userland overlay (default `~/phoenix`, prepared on
  first use). Guest executables and libraries come from it; writes go into it;
  reads fall back to the host tree.
- `--lkm FILE` — load an AArch64 `ET_REL` kernel module. AArch64 `.ko` files
  are also detected automatically.
- `--cores N` — CPU affinity and `cpuset.cpus` via cgroups v2.
- `--ram M` — `memory.max` via cgroups v2.
- `--usage` — show usage and examples.
- `--quiet` — suppress the detailed translator trace on stderr (default).
- `--trace` — enable the translator trace.
- `--` — pass everything after it to the guest verbatim, including flags.

Internal settings use the `PHOENIX_EMU_` environment prefix: `PHOENIX_EMU_LOADER`
selects an explicit guest dynamic linker, `PHOENIX_EMU_CACHE_DIR` overrides the
AOT cache directory, and `PHOENIX_EMU_GUEST_ARGV` / `PHOENIX_EMU_GUEST_ENVP` carry
the original guest command line and environment across exec emulation.
`PHOENIX_ROOTFS` is the environment form of `--rootfs`.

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

The project is under active development. Many applications do **not** yet run
to completion.

- Core JIT/AOT pipeline, W^X emitter, block chaining, lazy NZCV and the unit
  test suite are in place.
- IFUNC / `R_AARCH64_IRELATIVE` guest resolvers, virtual `/proc` and AArch64
  `uname`/`fastfetch` output work: host GPU order, DMI identity, kernel release,
  disks and dynamic memory all come from the host.
- `PT_INTERP` dynamic loading reaches the guest loader and maps shared objects
  from the rootfs. Rootfs library search and `ld.so.cache` handling are being
  finished; the current blocker for real ARM64 shells is a late-libc
  `malloc`/`sysmalloc` assertion inside guest glibc startup.
- `apt`/`dpkg` inside the rootfs are wired for root-like install semantics;
  full package installation through the JIT is still being validated.
- Decoder and emitter cover integer, bitfield, atomic, system and a broad NEON
  subset, including population count, horizontal adds, pairwise min/max,
  sign/zero widening (SXTL/UXTL), lane inserts and byte/halfword immediate
  logic. Unsupported instructions exit loudly instead of being silently ignored.
- Wayland thunks connect to the host compositor and expose host globals; the
  Vulkan/EGL/GL/PipeWire bridge is not active yet.
- The user-space virtual KVM path (EL1, stage-1 MMU, GIC, virtio-gpu blob /
  Venus zero-copy) is a skeleton and is not working yet.
- `--lkm` loads AArch64 `ET_REL` modules, runs `init_module`, applies
  relocations and services `fki_*` calls, including real allocators. A real
  `xnu.ko` still needs an arm64 build host and further kernel-facing work.

Run `cargo test --workspace` for the current verified baseline; the `exit(42)`
smoke test confirms end-to-end JIT execution on a minimal static guest.

## Credits

The only third-party code in this project is the AArch64 → x86-64 translation
core in `crates/translator`, vendored from **Stambha** (Garvit Surana's
fork of Stela) and licensed **GPL-2.0-or-later**. Everything else — the user-mode runner, loader, JIT/AOT
pipeline, syscall/filesystem/signal layers, hardware modelling and the
virtual-KVM skeleton — is written from scratch for Phoenix-Emu.

See `CREDITS.md` and `third_party.md` for the full attribution and license
details.

## Roadmap

1. Finish dynamically linked AArch64 startup (late libc `malloc`, TLSDESC) so
   ordinary binaries and dynamically linked AppImages run from the rootfs.
2. Validate `apt install`/`dpkg` end to end inside `~/phoenix`.
3. Complete the host graphics/audio thunks and NEON lowering.
4. Build out the user-space virtual KVM shim, then virtio-gpu blob resources
   with DMA-BUF and explicit sync for zero-copy presentation.
5. Load a real `xnu.ko` built on an arm64 host and finish the kernel-facing
   `fki_*` surface.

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
core in `crates/translator` comes from Stambha/Stela and remains
GPL-2.0-or-later; see
`third_party.md` and its crate manifest.
