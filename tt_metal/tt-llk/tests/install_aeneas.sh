#!/usr/bin/env bash
# SPDX-FileCopyrightText: (c) 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

# Install Aeneas, which turns Rust into Lean, with everything it runs on, as this tree pins it (aeneas-version).
#
#   install_aeneas.sh [--dest DIR]
#
# DIR (default: aeneas-toolchain/ beside this script, ignored by git) gets:
#
#   aeneas/        a nightly release of Aeneas: the aeneas binary, the Charon it was built with (charon and
#                  charon-driver: Rust to LLBC, the form Aeneas reads), and backends/lean, Aeneas's Lean library,
#                  which every Lean file Aeneas writes imports, with Mathlib under it, both compiled
#   aeneas-src/    Aeneas's repository at that release's commit: documentation, tutorial, tests
#   rustup/ cargo/ rustup and the nightly Rust that Charon runs on (the release names it)
#   elan/          elan and the Lean that the Lean library names; or in $ELAN_HOME when that is set, or in an
#                  elan already at ~/.elan, which then gets that Lean beside the ones it has
#   mathlib-cache/ Mathlib's compiled files as downloaded
#   env.sh         to source in a shell that runs charon, aeneas or lake
#
# Nothing is built from source: the binaries are the projects' own releases, each checked against the SHA-256
# aeneas-version pins, and Mathlib comes from its build cache. About 14 GB (8 of them Mathlib, compiled and as
# downloaded, 3.5 the Lean toolchain, 1.5 the Rust one), and three minutes on a fast connection. Nothing is written
# outside DIR and the elan named above. A step that is already done is skipped, so the script can be run again
# after a failure or a change of pin.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

TEMP_DIR=""
cleanup() {
    [[ -n "$TEMP_DIR" && -d "$TEMP_DIR" ]] && rm -rf "$TEMP_DIR"
    return 0
}

usage() {
    echo "Usage: $0 [--dest DIR]"
    echo "  --dest DIR   Directory to install into (default: $SCRIPT_DIR/aeneas-toolchain)."
}

fetch() { # URL FILE SHA256
    if ! curl -fsSL --retry 3 -o "$2" "$1"; then
        echo "ERROR: Failed to download $1" >&2
        exit 1
    fi
    if [[ "$(sha256sum -b "$2" | cut -d' ' -f1)" != "$3" ]]; then
        echo "ERROR: $1 does not have the SHA-256 aeneas-version pins" >&2
        exit 1
    fi
}

main() {
    local dest
    dest="$(realpath -m -s -- "$SCRIPT_DIR/aeneas-toolchain")"
    while [[ "$#" -gt 0 ]]; do
        case $1 in
            --dest)
                if [[ -z "${2:-}" ]]; then
                    echo "ERROR: --dest needs a directory" >&2
                    exit 1
                fi
                dest="$(realpath -m -s -- "$2")"
                shift
                ;;
            --help) usage; exit 0 ;;
            *) echo "ERROR: Unknown option: $1" >&2; usage >&2; exit 1 ;;
        esac
        shift
    done

    if [[ "$(uname -m)-$(uname -s)" != "x86_64-Linux" ]]; then
        echo "ERROR: aeneas-version pins the x86-64 Linux releases only; this host is $(uname -m) $(uname -s)" >&2
        exit 1
    fi
    local tool
    for tool in curl git tar sha256sum; do
        command -v "$tool" > /dev/null || { echo "ERROR: $tool is needed" >&2; exit 1; }
    done

    # shellcheck source=aeneas-version
    source "$SCRIPT_DIR/aeneas-version"
    trap cleanup EXIT
    TEMP_DIR=$(mktemp -d)
    mkdir -p "$dest"

    # Aeneas's release. Replaced as a whole when the pin moves: the Lean library's compiled files go with it.
    local aeneas="$dest/aeneas"
    if [[ "$(cat "$aeneas/release" 2>/dev/null)" != "$aeneas_release" ]]; then
        echo "Fetching Aeneas $aeneas_release..."
        fetch "$aeneas_repo/releases/download/$aeneas_release/aeneas-linux-x86_64.tar.gz" \
            "$TEMP_DIR/aeneas.tar.gz" "$aeneas_sha256"
        rm -rf "$aeneas" "$aeneas.partial"
        mkdir "$aeneas.partial"
        tar -C "$aeneas.partial" -xzf "$TEMP_DIR/aeneas.tar.gz"
        rm "$TEMP_DIR/aeneas.tar.gz"
        echo "$aeneas_release" > "$aeneas.partial/release"
        mv "$aeneas.partial" "$aeneas"
    fi

    # Its sources, for what the release leaves out.
    local src="$dest/aeneas-src"
    if [[ "$(git -C "$src" rev-parse HEAD 2>/dev/null)" != "$aeneas_commit" ]]; then
        echo "Fetching Aeneas's sources at $aeneas_commit..."
        rm -rf "$src"
        git init -q "$src"
        git -C "$src" remote add origin "$aeneas_repo"
        git -C "$src" fetch -q --depth 1 origin "$aeneas_commit"
        git -C "$src" checkout -q FETCH_HEAD
    fi

    # The nightly Rust that Charon runs on. Charon starts its driver through rustup, so rustup stays.
    export RUSTUP_HOME="$dest/rustup" CARGO_HOME="$dest/cargo"
    local nightly
    nightly="$(sed -n 's/^channel *= *"\(.*\)"/\1/p' "$aeneas/rust-toolchain")"
    if [[ -z "$nightly" ]]; then
        echo "ERROR: $aeneas/rust-toolchain names no channel" >&2
        exit 1
    fi
    if [[ ! -x "$CARGO_HOME/bin/rustup" ]]; then
        echo "Fetching rustup $rustup_version..."
        fetch "https://static.rust-lang.org/rustup/archive/$rustup_version/x86_64-unknown-linux-gnu/rustup-init" \
            "$TEMP_DIR/rustup-init" "$rustup_sha256"
        chmod +x "$TEMP_DIR/rustup-init"
        "$TEMP_DIR/rustup-init" -q -y --no-modify-path --profile minimal --default-toolchain none
    fi
    # rustc-dev: the compiler's own libraries, which charon-driver is linked against. rust-src: Rust's core library,
    # for a crate built for a target Rust ships no core for. The riscv32 target: one Rust does ship a core for.
    if ! "$CARGO_HOME/bin/rustup" component list --toolchain "$nightly" --installed 2>/dev/null | grep -q '^rustc-dev'; then
        echo "Fetching Rust $nightly..."
        "$CARGO_HOME/bin/rustup" toolchain install "$nightly" --profile minimal \
            --component rustc-dev,llvm-tools,rust-src --target riscv32imac-unknown-none-elf
    fi

    # elan and the Lean of the Lean library.
    if [[ -z "${ELAN_HOME:-}" && -x "$HOME/.elan/bin/elan" ]]; then
        ELAN_HOME="$HOME/.elan"
    fi
    export ELAN_HOME="${ELAN_HOME:-$dest/elan}"
    if [[ ! -x "$ELAN_HOME/bin/elan" ]]; then
        echo "Fetching elan $elan_version into $ELAN_HOME..."
        fetch "https://github.com/leanprover/elan/releases/download/$elan_version/elan-x86_64-unknown-linux-gnu.tar.gz" \
            "$TEMP_DIR/elan.tar.gz" "$elan_sha256"
        tar -C "$TEMP_DIR" -xzf "$TEMP_DIR/elan.tar.gz"
        "$TEMP_DIR/elan-init" -y --no-modify-path --default-toolchain none
    fi
    local lean
    lean="$(cat "$aeneas/backends/lean/lean-toolchain")"
    if ! "$ELAN_HOME/bin/elan" toolchain list | grep -q -F "$lean"; then
        echo "Fetching Lean $lean..."
        "$ELAN_HOME/bin/elan" toolchain install "$lean"
    fi

    # Mathlib, which the Lean library is written on: its sources at the commit the library names, and its compiled
    # files from Mathlib's own cache. The library itself is in the release, compiled; the build checks that it is
    # the build of these sources and this Mathlib, and compiles what is not.
    export MATHLIB_CACHE_DIR="$dest/mathlib-cache"
    if [[ ! -f "$aeneas/backends/lean/.lake/built" ]]; then
        echo "Fetching Mathlib and checking the Lean library..."
        (
            cd "$aeneas/backends/lean"
            PATH="$ELAN_HOME/bin:$PATH"
            lake exe cache get
            lake build Aeneas AeneasMeta
        )
        touch "$aeneas/backends/lean/.lake/built"
    fi

    cat > "$dest/env.sh" <<EOF
# Written by install_aeneas.sh. Source it in a shell that runs charon, aeneas or lake:
#   charon and aeneas are in \$AENEAS_HOME/aeneas, and Charon finds its Rust through rustup;
#   a Lean project requires Aeneas's Lean library from \$AENEAS_HOME/aeneas/backends/lean.
# The rustup here has that one nightly and no default: outside such a shell, keep using your own Rust.
export AENEAS_HOME='$dest'
export RUSTUP_HOME='$RUSTUP_HOME'
export CARGO_HOME='$CARGO_HOME'
export ELAN_HOME='$ELAN_HOME'
export MATHLIB_CACHE_DIR='$MATHLIB_CACHE_DIR'
export PATH="\$AENEAS_HOME/aeneas:\$CARGO_HOME/bin:\$ELAN_HOME/bin:\$PATH"
EOF

    # shellcheck source=/dev/null
    source "$dest/env.sh"
    echo "Aeneas $aeneas_release installed to $dest"
    echo "  charon $(charon version), on Rust $(charon toolchain-version)"
    echo "  $(cd "$aeneas/backends/lean" && lean --version)"
    echo "Source $dest/env.sh to use it."
}

main "$@"
