#!/usr/bin/env bash
# Build Phoenix and install it for the current user.
#
# Usage:
#   scripts/install.sh [--system] [--root DIR] [--skip-rootfs]
#
# --system installs /usr/local/bin/phoenix (asks for sudo). The default is
# ~/.local/bin/phoenix, which needs no privileges.
set -euo pipefail

ROOTFS="${PHOENIX_ROOTFS:-$HOME/phoenix}"
SYSTEM=0
SKIP_ROOTFS=0

while [ $# -gt 0 ]; do
    case "$1" in
        --system) SYSTEM=1; shift ;;
        --root) ROOTFS="$2"; shift 2 ;;
        --skip-rootfs) SKIP_ROOTFS=1; shift ;;
        -h|--help) sed -n '2,9p' "$0"; exit 0 ;;
        *) echo "unknown option: $1" >&2; exit 2 ;;
    esac
done

repo="$(cd "$(dirname "$0")/.." && pwd)"
cd "$repo"

if ! command -v cargo >/dev/null; then
    echo "install: cargo not found; install Rust first (https://rustup.rs)" >&2
    exit 1
fi

echo "install: building release binary"
cargo build --release

if [ "$SYSTEM" -eq 1 ]; then
    echo "install: installing /usr/local/bin/phoenix"
    sudo install -Dm755 target/release/phoenix /usr/local/bin/phoenix
    bin=/usr/local/bin/phoenix
else
    mkdir -p "$HOME/.local/bin"
    install -Dm755 target/release/phoenix "$HOME/.local/bin/phoenix"
    bin="$HOME/.local/bin/phoenix"
    case ":$PATH:" in
        *":$HOME/.local/bin:"*) ;;
        *) echo "install: add $HOME/.local/bin to PATH to run 'phoenix'" ;;
    esac
fi

if [ "$SKIP_ROOTFS" -eq 0 ] && [ ! -x "$ROOTFS/usr/bin/fastfetch" ]; then
    echo "install: no rootfs at $ROOTFS; bootstrapping one"
    "$repo/scripts/bootstrap-rootfs.sh" --root "$ROOTFS"
fi

echo
echo "install: done"
echo "  $bin --usage"
echo "  $bin /usr/bin/fastfetch"
