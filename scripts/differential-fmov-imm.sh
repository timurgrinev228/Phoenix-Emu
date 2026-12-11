#!/usr/bin/env bash
# Compare scalar FMOV immediate encodings (including nonzero imm8 low bits)
# with qemu.
set -euo pipefail
cd "$(dirname "$0")/.."
tmp="${TMPDIR:-/tmp}/phoenix-diff-fmov-imm-$$"
mkdir -p "$tmp"
trap 'rm -rf "$tmp"' EXIT
aarch64-linux-gnu-gcc -static -O2 -o "$tmp/fmov_imm" tests/differential/fmov_imm.c
qemu-aarch64 "$tmp/fmov_imm" > "$tmp/qemu.out"
./target/release/phoenix --quiet --rootfs "$HOME/phoenix" "$tmp/fmov_imm" \
    > "$tmp/phoenix.out" 2> "$tmp/phoenix.err"
diff -u "$tmp/qemu.out" "$tmp/phoenix.out"
printf 'fmov_imm: qemu and phoenix agree: %s' "$(cat "$tmp/qemu.out")"
