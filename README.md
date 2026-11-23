# armrun

A user-mode AArch64 runtime for x86-64 Linux, written entirely in Rust. It
translates 64-bit ARM guest code to x86-64 ahead of time or on demand and runs
the result in the host process. The input is either an `aarch64` ELF executable
or a type-2 AppImage.

This is an early implementation. It builds, its unit tests pass, and the
individual subsystems are covered, but it is not yet a complete drop-in
replacement for a native ARM environment. The remaining gaps are listed below.

## What is in the tree

| Crate | Purpose |
| --- | --- |
| `armrun-ir` | Shared guest state (`CpuState`) and instruction IR (`IrOp`). No dependencies, fixed layout so the emitter can address spilled registers through `GS`. |
| `armrun-decoder` | Hand-written decoder for 32-bit AArch64 encodings: integer, branches, memory, atomics, system registers, barriers and a NEON subset. Unknown words degrade to `IrOp::Raw`. |
| `armrun-jit` | x86-64 emitter built on `iced-x86` with the `code_asm` feature. W^X code pages, lazy NZCV, software return stack, direct block chaining, and a versioned AOT cache backed by `blake3` and `rkyv`. |
| `armrun-loader` | ELF64 loader for `EM_AARCH64`, initial stack and auxv, TLS, cgroups v2 limits, and type-2 AppImage extraction through `backhand`. |
| `armrun-sys` | AArch64-to-x86-64 syscall dispatch, structure layout translation, signal delivery into guest handlers, exec interception and a KVM ioctl bridge. |
| `armrun-thunks` | ABI bridges between AAPCS64 and the host SysV AMD64 ABI for Vulkan, EGL, GL, Wayland, X11 and PipeWire, including reverse callbacks. |
| `armrun-kvm` | Raw `/dev/kvm` access, shared-memory vCPU setup, nested KVM forwarding and the virtio-gpu / Venus host-side skeleton. |

The root package ties these together: it loads the image, installs the signal
callbacks, points `GS` at the guest state, then compiles and executes blocks as
they are requested by the guest PC.

## Building

Tested with Rust 1.100.0. `cargo-msrv` is not available in this environment;
the installed `+stable` toolchain reports 1.99.1 and builds the workspace
cleanly, so the true MSRV may be lower. All dependencies are Rust crates; no C
toolchain, Capstone, dynarmic or LLVM is needed.

```sh
cargo build --release
cargo test --workspace
```

## Running

```sh
./target/release/armrun [--cores N] [--ram M] <target.AppImage | target_arm64_elf> [args...]
```

`--cores` applies CPU affinity and `cpuset.cpus` where cgroups v2 is available.
`--ram` writes `memory.max`. When cgroups are not delegated, affinity still
applies and the resource limits are skipped with a warning.

For an AppImage the payload is extracted into `~/.cache/armrun/appimage/` and
the guest executable is located from `AppRun` or `usr/bin`; no FUSE mount or
`squashfuse` binary is used.

## Current limitations

- The default `Raw` and NEON fallback handlers in the JIT are placeholders.
  An embedder must provide real interpreters through `set_raw_handler` and
  `set_neon_handler` for full instruction coverage.
- Full Venus command translation is not implemented. The virtio-gpu backend
  covers the DMA-BUF import and presentation path and classifies command
  families, but most opcodes remain TODO.
- Graphics and audio thunks rely on the host's own libraries being present at
  runtime; they are resolved with `dlopen` and are not linked at build time.
- AArch64 `KVM_CREATE_VM` is explicitly unsupported because KVM needs a matching
  host architecture. x86 KVM requests are passed through.
- Dynamic interpreters (`PT_INTERP`) are **not translated**. The opencode
  AppImage requests `/lib/ld-linux-aarch64.so.1`, but its AppDir does not ship
  an AArch64 loader and an x86-64 host cannot provide one. The runner now
  prints a loud warning for such guests; they fail at their first unresolved
  PLT call. IFUNC resolvers are executed as guest code and their results are
  written back to the GOT. TLS descriptor relocations remain unsupported.

## Preferred near-native path for Android

For Android workloads the cheaper route is to run Bionic/ART/SurfaceFlinger as
ordinary AArch64 processes under armrun, using the `binder_linux` kernel module
and `armrun-thunks` for graphics/binder ABI calls. That needs no EL1, software
MMU, GIC or KVM emulation. This path is **documented here but not implemented**;
the system-mode KVM work below is a separate, later stage.

## System-mode KVM emulation (skeleton)

For AArch64 system binaries such as `qemu-system-aarch64`, `open("/dev/kvm")`
is intercepted and all `KVM_*` ioctls are emulated in `armrun-sys/src/kvm.rs`.
`KVM_CREATE_VM`, `KVM_CREATE_VCPU`, `KVM_SET_USER_MEMORY_REGION`,
`KVM_GET/SET_REGS` and `KVM_RUN` are modeled with virtual descriptors and an
in-memory register file; `KVM_RUN` can currently only produce a synthesized
`KVM_EXIT_MMIO`. No AArch64 ioctl is forwarded to the x86-64 host device.

Still missing before a guest can boot: software stage-1 translation (VA → GPA
→ HVA with a JIT fast path), EL1 system-register handling (`VBAR_EL1`,
`ESR_EL1`, `ELR_EL1`, `SPSR_EL1`, `TTBR*`, `SCTLR_EL1`), SVC/ERET/WFI/PSCI in
the JIT loop, real MMIO exits to QEMU, and virtio-gpu BLOB/dmabuf export.
The existing x86 KVM driver remains available for x86 guests. This
environment does provide `/dev/dri` and a Wayland session, so those are not
the blocker — the missing translation layer is.

## Known TODO markers

About two dozen `TODO`/`FIXME` markers remain in the tree. They are all local
to the relevant modules rather than tracked elsewhere:

- `armrun-kvm/src/gpu.rs`: Venus opcode translation, command-buffer recording,
  modifier negotiation, Wayland registry binding, X11 DRI3 Present, and
  keyboard/pointer forwarding are classified but not implemented.
- `armrun-jit`: the default `Raw`/NEON fallback handlers are no-ops; the runner
  reports an unsupported opcode and exits instead of silently continuing.
- ELF loader: IFUNC and TLS descriptor relocations, dynamic `PT_INTERP`.
- Runner: graphics/audio thunk stubs are logged and skipped by returning
  through guest LR; no host ABI bridge is installed yet.

## License

GPL-2.0-or-later. See `LICENSE` and `NOTICE` if present in the repository.
