# Credits

Phoenix-Emu is an independent implementation. The only third-party code it
contains is the AArch64 → x86-64 translation core.

- **Stambha** — the AArch64 → x86-64 translation core vendored in
  `crates/translator/`, licensed **GPL-2.0-or-later**. Stambha is Garvit
  Surana's faster fork of Tyler Smith's Stela; this project reuses and adapts
  that translator. All of the surrounding code is written from scratch.

- **Stela** — the upstream translator Stambha is built on, by Tyler Smith
  (tylertms), GPL-2.0-or-later.

- **Peter Cawley** (2022, MIT) — original AMX model material retained inside
  the vendored translator (`crates/translator/src/amx/`), with its original
  attribution kept in the source headers.

- **FEX-Emu** (MIT) — architectural ideas for the syscall, filesystem and
  signal layers were studied; no source code was copied.

Everything else — the user-mode runner, ELF loader, JIT/AOT pipeline, W^X
emitter, syscall/filesystem/signal layers, host hardware passthrough, Spoof
logic and the virtual-KVM skeleton — is original code written for Phoenix-Emu.

Full attribution and license details are in `third_party.md`. Phoenix-Emu's
own license is GPL-3.0-or-later (`LICENSE`).
