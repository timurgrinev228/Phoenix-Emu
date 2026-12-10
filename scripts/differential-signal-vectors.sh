#!/usr/bin/env bash
# Compare Phoenix's rt_sigreturn vector restore with qemu-aarch64.
# A handler that clobbers V0-V31 must not change the interrupted code's NEON
# state: the kernel restores fpsimd_context on sigreturn.
set -euo pipefail
cd "$(dirname "$0")/.."
tmp="${TMPDIR:-/tmp}/phoenix-diff-sigvec-$$"
mkdir -p "$tmp"
trap 'rm -rf "$tmp"' EXIT
aarch64-linux-gnu-gcc -static -O0 -o "$tmp/signal_vectors" tests/differential/signal_vectors.c
qemu-aarch64 "$tmp/signal_vectors" > "$tmp/qemu.out"
./target/release/phoenix --quiet --rootfs "$HOME/phoenix" "$tmp/signal_vectors" > "$tmp/phoenix.out"
diff -u "$tmp/qemu.out" "$tmp/phoenix.out"
printf 'signal vectors: qemu and phoenix agree: %s' "$(cat "$tmp/qemu.out")"
