# Third-party components

This file records every piece of code in this repository that was not written
for Phoenix-Emu from scratch.

## Stambha — AArch64 → x86-64 translation core

- **Path:** `crates/translator/`
- **Upstream:** Stambha (a fork of Stela by Tyler Smith)
- **License:** GPL-2.0-or-later
- **Use:** the decoder/translator that lowers guest AArch64 instructions into
  the intermediate representation consumed by Phoenix-Emu's JIT.

This is the only vendored third-party code in the project. It was adapted for
this workspace (module layout, API wiring, target/host feature detection and
fixes), but its origin and GPL-2.0-or-later license are retained. The license
terms of the upstream project continue to apply to this directory, including
its crate manifest (`crates/translator/Cargo.toml`).

GPL-2.0-or-later text: <https://www.gnu.org/licenses/old-licenses/gpl-2.0.html>

## Derived upstream material inside the vendored translator

- **AMX model** (`crates/translator/src/amx/`): derived from work by
  Peter Cawley, 2022, MIT. The original attribution is preserved in the
  source headers of those files. This material is part of the Stela-derived
  translation core.

## Ideas studied, no code copied

- **FEX-Emu** (<https://github.com/FEX-Emu/FEX>, MIT): syscall, filesystem and
  signal-layer design patterns were studied. No FEX-Emu source code is used;
  the guest context layouts and implementations are independent.

## Rust crates from crates.io

Normal build/runtime dependencies (for example `serde` and `rustc_apfloat`)
are pulled from crates.io under their own licenses and are not vendored here.
Their exact versions are pinned in the workspace manifests and `Cargo.lock`.
