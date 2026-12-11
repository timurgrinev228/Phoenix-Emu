#!/usr/bin/env bash
# Compare PC-relative LDR (literal) forms with qemu.
set -euo pipefail
cd "$(dirname "$0")/.."
tmp="${TMPDIR:-/tmp}/phoenix-diff-literal-$$"
mkdir -p "$tmp"
trap 'rm -rf "$tmp"' EXIT
aarch64-linux-gnu-gcc -static -O2 -o "$tmp/literal" tests/differential/literal.c
qemu-aarch64 "$tmp/literal" > "$tmp/qemu.out"
./target/release/phoenix --quiet --rootfs "$HOME/phoenix" "$tmp/literal" \
    > "$tmp/phoenix.out" 2> "$tmp/phoenix.err"
diff -u "$tmp/qemu.out" "$tmp/phoenix.out"
printf 'literal: qemu and phoenix agree: %s' "$(cat "$tmp/qemu.out")"
