#!/usr/bin/env bash
# SPDX-FileCopyrightText: (c) 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

# Install what the LLK tests written in Rust are built with, as this tree pins it (rust-version): the Rust
# toolchain, from Rust's own tarballs, and tt-lab's instruction encodings.
#
#   install_rust.sh [--dest DIR]
#
# DIR becomes the toolchain root (bin/rustc, lib/, and tt-lab/ for the encodings). The default is rust-toolchain/
# beside this script, where the test harness looks first; for any other directory, set LLK_RUST_ROOT to it.
# Nothing is written outside DIR, and no installer runs: three tarballs are unpacked (rustc, rust-src for the
# TRISC build of Rust's core library, rustfmt) and one file is fetched from tt-lab.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HOST="x86_64-unknown-linux-gnu"

TEMP_DIR=""
STAGING_DIR=""

cleanup() {
    [[ -n "$TEMP_DIR" && -d "$TEMP_DIR" ]] && rm -rf "$TEMP_DIR"
    [[ -n "$STAGING_DIR" && -d "$STAGING_DIR" ]] && rm -rf "$STAGING_DIR"
    return 0
}

usage() {
    echo "Usage: $0 [--dest DIR]"
    echo "  --dest DIR   Directory to install the toolchain into (default: $SCRIPT_DIR/rust-toolchain)."
}

fetch() { # URL FILE SHA256
    if ! curl -fsSL --retry 3 -o "$2" "$1"; then
        echo "ERROR: Failed to download $1" >&2
        exit 1
    fi
    if [[ "$(sha256sum -b "$2" | cut -d' ' -f1)" != "$3" ]]; then
        echo "ERROR: $1 does not have the SHA-256 rust-version pins" >&2
        exit 1
    fi
}

main() {
    local default_dest
    default_dest="$(realpath -m -s -- "$SCRIPT_DIR/rust-toolchain")"
    local dest="$default_dest"
    while [[ "$#" -gt 0 ]]; do
        case $1 in
            --dest)
                if [[ -z "${2:-}" ]]; then
                    echo "ERROR: --dest needs a directory" >&2
                    exit 1
                fi
                dest="$2"
                shift
                ;;
            --help) usage; exit 0 ;;
            *) echo "ERROR: Unknown option: $1" >&2; usage >&2; exit 1 ;;
        esac
        shift
    done
    # Absolute: the harness resolves LLK_RUST_ROOT against its own working directory, not this one.
    dest="$(realpath -m -s -- "$dest")"

    if [[ "$(uname -m)-$(uname -s)" != "x86_64-Linux" ]]; then
        echo "ERROR: rust-version pins the x86-64 Linux tarballs only; this host is $(uname -m) $(uname -s)" >&2
        exit 1
    fi

    # The destination is replaced as a whole, so it must be absent, empty, or an install of this script already.
    if [[ "$dest" != "$default_dest" && -e "$dest" && ! -f "$dest/rust.version" ]] &&
       [[ -n "$(ls -A "$dest" 2>/dev/null)" ]]; then
        echo "ERROR: '$dest' exists and is not an install of this script; refusing to replace it" >&2
        exit 1
    fi

    # shellcheck source=rust-version
    source "$SCRIPT_DIR/rust-version"
    local stamp="rust $rust_version, tt-lab $tt_lab_commit"
    if [[ -f "$dest/rust.version" && "$(cat "$dest/rust.version")" == "$stamp" ]]; then
        echo "Rust is already at the pinned version: $stamp"
        exit 0
    fi

    trap cleanup EXIT
    TEMP_DIR=$(mktemp -d)
    # Unpacked beside the destination and swapped in, so a failed install leaves the old one in place.
    mkdir -p "$(dirname "$dest")"
    STAGING_DIR=$(mktemp -d "$(dirname "$dest")/.rust-install.XXXXXX")

    echo "Fetching Rust $rust_version..."
    local dist="https://static.rust-lang.org/dist/$rust_dist"
    local name component sha
    # Tarball, the component directory inside it, its digest.
    while read -r name component sha; do
        fetch "$dist/$name.tar.xz" "$TEMP_DIR/$name.tar.xz" "$sha"
        tar -C "$STAGING_DIR" --strip-components=2 -xf "$TEMP_DIR/$name.tar.xz" "$name/$component"
        rm "$TEMP_DIR/$name.tar.xz"
    done <<EOF
rustc-$rust_version-$HOST rustc $rust_rustc_sha256
rust-src-$rust_version rust-src $rust_src_sha256
rustfmt-$rust_version-$HOST rustfmt-preview $rust_rustfmt_sha256
EOF
    if [[ ! -x "$STAGING_DIR/bin/rustc" || ! -d "$STAGING_DIR/lib/rustlib/src/rust/library/core" ]]; then
        echo "ERROR: The Rust tarballs did not unpack to bin/rustc and the library sources" >&2
        exit 1
    fi

    echo "Fetching tt-lab's isa.rs at $tt_lab_commit..."
    mkdir -p "$STAGING_DIR/tt-lab/src/fw"
    fetch "${tt_lab_repo/github.com/raw.githubusercontent.com}/$tt_lab_commit/src/fw/isa.rs" \
        "$STAGING_DIR/tt-lab/src/fw/isa.rs" "$tt_lab_isa_sha256"

    echo "$stamp" > "$STAGING_DIR/rust.version"
    rm -rf "$dest"
    mv "$STAGING_DIR" "$dest"
    # mktemp made it private; the toolchain is as readable as the checkout.
    chmod 755 "$dest"

    echo "Rust $rust_version installed to $dest"
    if [[ "$dest" != "$default_dest" ]]; then
        echo "Set LLK_RUST_ROOT=$dest for the test harness to use it."
    fi
}

main "$@"
