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
# Phoenix advertises DC ZVA (BS=4) because Qt/glibc's fast paths use it;
# qemu-user reports BS=7. Normalize that one field for the comparison.
sed -E 's/dczid=[0-9a-f]+/dczid=<zva>/' "$tmp/qemu.out" > "$tmp/qemu.norm"
sed -E 's/dczid=[0-9a-f]+/dczid=<zva>/' "$tmp/phoenix.out" > "$tmp/phoenix.norm"
diff -u "$tmp/qemu.norm" "$tmp/phoenix.norm"
printf 'sysregs: qemu and phoenix agree: %s' "$(cat "$tmp/qemu.out")"
