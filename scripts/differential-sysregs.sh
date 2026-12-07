#!/usr/bin/env bash
# Compare Phoenix's System-instruction service exits with qemu-aarch64.
set -euo pipefail
cd "$(dirname "$0")/.."
tmp="${TMPDIR:-/tmp}/phoenix-diff-sysregs-$$"
mkdir -p "$tmp"
trap 'rm -rf "$tmp"' EXIT
aarch64-linux-gnu-gcc -static -O2 -o "$tmp/sysregs" tests/differential/sysregs.c
qemu-aarch64 "$tmp/sysregs" > "$tmp/qemu.out"
./target/release/phoenix --quiet --rootfs "$HOME/phoenix" "$tmp/sysregs" > "$tmp/phoenix.out"
diff -u "$tmp/qemu.out" "$tmp/phoenix.out"
printf 'sysregs: qemu and phoenix agree: %s' "$(cat "$tmp/qemu.out")"
