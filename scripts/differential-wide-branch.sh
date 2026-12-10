#!/usr/bin/env bash
# Compare a folded MOVZ/MOVK constant reaching a faulting successor with qemu.
set -euo pipefail
cd "$(dirname "$0")/.."
tmp="${TMPDIR:-/tmp}/phoenix-diff-wide-branch-$$"
mkdir -p "$tmp"
trap 'rm -rf "$tmp"' EXIT
aarch64-linux-gnu-gcc -static -O2 -o "$tmp/wide_branch" tests/differential/wide_branch.c
qemu-aarch64 "$tmp/wide_branch" > "$tmp/qemu.out"
./target/release/phoenix --quiet --rootfs "$HOME/phoenix" "$tmp/wide_branch" \
    > "$tmp/phoenix.out" 2> "$tmp/phoenix.err"
diff -u "$tmp/qemu.out" "$tmp/phoenix.out"
printf 'wide_branch: qemu and phoenix agree: %s' "$(cat "$tmp/qemu.out")"
