#!/usr/bin/env bash
# Build an AArch64 userland for Phoenix without root and without qemu.
#
# The rootfs is an Ubuntu arm64 base tree plus a few Debian arm64 packages
# unpacked on the host with dpkg-deb. Nothing is executed from the target
# during setup, so this works on any x86-64 Linux host.
#
# Usage:
#   scripts/bootstrap-rootfs.sh [--root DIR] [--force]
#
# The default target is $HOME/phoenix (or $PHOENIX_ROOTFS).
set -euo pipefail

ROOTFS="${PHOENIX_ROOTFS:-$HOME/phoenix}"
FORCE=0
UBUNTU_RELEASE="${UBUNTU_RELEASE:-24.04}"
DEBIAN_SUITE="${DEBIAN_SUITE:-trixie}"
DEBIAN_MIRROR="${DEBIAN_MIRROR:-http://deb.debian.org/debian}"

while [ $# -gt 0 ]; do
    case "$1" in
        --root) ROOTFS="$2"; shift 2 ;;
        --force) FORCE=1; shift ;;
        -h|--help)
            sed -n '2,11p' "$0"; exit 0 ;;
        *) echo "unknown option: $1" >&2; exit 2 ;;
    esac
done

for tool in curl tar xz dpkg-deb python3; do
    if ! command -v "$tool" >/dev/null; then
        echo "bootstrap-rootfs: missing required tool: $tool" >&2
        exit 1
    fi
done

if [ -e "$ROOTFS" ] && [ -n "$(ls -A "$ROOTFS" 2>/dev/null)" ]; then
    if [ "$FORCE" -ne 1 ]; then
        echo "bootstrap-rootfs: $ROOTFS already exists; pass --force to replace it" >&2
        exit 1
    fi
    echo "bootstrap-rootfs: removing existing $ROOTFS"
    rm -rf "$ROOTFS"
fi

work="$(mktemp -d "${TMPDIR:-/tmp}/phoenix-rootfs.XXXXXX")"
trap 'rm -rf "$work"' EXIT

echo "bootstrap-rootfs: fetching Ubuntu $UBUNTU_RELEASE arm64 base"
base_url="https://cdimage.ubuntu.com/ubuntu-base/releases/$UBUNTU_RELEASE/release/"
base_name="$(
    curl -fsSL "$base_url" \
        | grep -oE 'ubuntu-base-[0-9.]+-base-arm64\.tar\.gz' \
        | sort -uV \
        | tail -n 1
)"
if [ -z "$base_name" ]; then
    echo "bootstrap-rootfs: cannot find an arm64 base tarball at $base_url" >&2
    exit 1
fi
curl -fL --progress-bar -o "$work/base.tar.gz" "$base_url$base_name"

mkdir -p "$ROOTFS"
echo "bootstrap-rootfs: unpacking $base_name -> $ROOTFS"
tar -xzf "$work/base.tar.gz" -C "$ROOTFS" --no-same-owner

echo "bootstrap-rootfs: fetching Debian $DEBIAN_SUITE package index"
curl -fsSL -o "$work/Packages.xz" \
    "$DEBIAN_MIRROR/dists/$DEBIAN_SUITE/main/binary-arm64/Packages.xz"
xz -dc "$work/Packages.xz" > "$work/Packages"

# fish and fastfetch are the two guests the quick start runs. fish-common
# carries the fish function library; the pcre2/yyjson sonames are shared.
# The rest are the pieces apt and dpkg maintainer scripts expect but a bare
# Ubuntu base may not carry after a partial re-unpack: a POSIX shell to run
# preinst/postinst (`/bin/sh`), sed/grep for their version checks, tar for
# dpkg-deb extraction, and the compressors apt uses for package indexes.
packages="fish fish-common libpcre2-8-0 libpcre2-32-0 libyyjson0 fastfetch \
    base-files bash dash coreutils sed grep tar gzip xz-utils diffutils \
    debianutils ca-certificates"

python3 - "$work/Packages" "$packages" > "$work/paths" <<'PY'
import re
import sys

packages = sys.argv[2].split()
entries = open(sys.argv[1], encoding="utf-8", errors="replace").read().split("\n\n")
by_name = {}
for entry in entries:
    match = re.search(r"^Package: (.+)$", entry, re.M)
    if match:
        by_name[match.group(1)] = entry
for name in packages:
    entry = by_name.get(name)
    if entry is None:
        sys.exit(f"bootstrap-rootfs: package not in index: {name}")
    filename = re.search(r"^Filename: (.+)$", entry, re.M)
    if filename is None:
        sys.exit(f"bootstrap-rootfs: no Filename for {name}")
    print(filename.group(1))
PY

while IFS= read -r path; do
    deb="$work/$(basename "$path")"
    echo "bootstrap-rootfs: $path"
    curl -fsSL -o "$deb" "$DEBIAN_MIRROR/$path"
    dpkg-deb -x "$deb" "$ROOTFS"
done < "$work/paths"

# apt inside the guest needs a resolver even though bootstrap does not use it.
if [ -e /etc/resolv.conf ] && [ ! -s "$ROOTFS/etc/resolv.conf" ]; then
    cp /etc/resolv.conf "$ROOTFS/etc/resolv.conf" || true
fi

mkdir -p "$ROOTFS/home" "$ROOTFS/root" "$ROOTFS/tmp" "$ROOTFS/run"
chmod 1777 "$ROOTFS/tmp"

# dpkg maintainer scripts run through #!/bin/sh. Ubuntu base ships dash, but
# a partial/mixed unpack can leave the symlink missing and every preinst then
# dies with "ELF load failed: No such file or directory".
if [ ! -e "$ROOTFS/bin/sh" ] && [ ! -e "$ROOTFS/usr/bin/sh" ]; then
    ln -sf dash "$ROOTFS/usr/bin/sh"
fi

for exe in usr/bin/fish usr/bin/fastfetch; do
    if [ ! -x "$ROOTFS/$exe" ]; then
        echo "bootstrap-rootfs: $exe is missing after unpacking" >&2
        exit 1
    fi
done

echo
echo "bootstrap-rootfs: ready: $ROOTFS"
echo "  ./target/release/phoenix --rootfs $ROOTFS /usr/bin/fastfetch"
