#!/usr/bin/env bash
# Compare Phoenix's EL0 trap delivery (SIGILL at the trapping PC) with
# qemu-aarch64. Covers HotSpot's dcps1 deopt-on-return marker.
set -euo pipefail
cd "$(dirname "$0")/.."
tmp="${TMPDIR:-/tmp}/phoenix-diff-trap-$$"
mkdir -p "$tmp"
trap 'rm -rf "$tmp"' EXIT
aarch64-linux-gnu-gcc -static -O0 -o "$tmp/trap" tests/differential/trap.c
qemu-aarch64 "$tmp/trap" > "$tmp/qemu.out"
./target/release/phoenix --quiet --rootfs "$HOME/phoenix" "$tmp/trap" > "$tmp/phoenix.out"
diff -u "$tmp/qemu.out" "$tmp/phoenix.out"
printf 'trap: qemu and phoenix agree: %s' "$(cat "$tmp/qemu.out")"
