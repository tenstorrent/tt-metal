#!/usr/bin/env bash
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

# Compiles the LLK tests written in Rust into something the LLK test harness's C++ build can take in.
#
# The harness builds every test with one riscv-tt-elf-g++ command per TRISC, from the test's .cpp file. A Rust test
# keeps a small .cpp of that name which hands the variant's configuration to the Rust code and includes the files
# this script writes: the Rust crate compiled to RISC-V assembly, one file per TRISC, wrapped as a C++ top-level
# asm block. So the harness needs no Rust toolchain and no change, but this script must run before pytest whenever
# the Rust sources change.
#
#   build.sh [<test crate root .rs> ...]      every test of rules.py, or the ones named
#   build.sh --check                          the Rust's formatting
#
# It needs two things, both public:
#
# - tt-lab (https://github.com/tenstorrent/tt-lab) at the commit rules.py names: its make.py runs the build
#   (rules.py), its src/fw/isa.rs is the kernels' instruction encodings, and its rustfmt.toml is the formatting. It
#   is looked for at TT_LAB_PATH, else at ~/tt-lab, else beside the tt-metal checkout.
# - Rust 1.100.1 as tt-lab's README installs it (rustc, rust-src and, for --check, rustfmt, unpacked from Rust's own
#   tarballs), at ~/rust-1.100.1 or RUST_PATH. No cargo: core is built from rust-src for the TRISC target
#   (riscv32im-tt-bh-trisc-none-elf.json).
#
# The build's files are in _out/ here; the .inc files are then copied to gen/ beside the crate roots.

set -euo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
tests_dir=$here/../../tests/sources/rust
tt_lab=${TT_LAB_PATH:-$HOME/tt-lab}
if [[ -z ${TT_LAB_PATH:-} && ! -d $tt_lab ]]; then
    tt_lab=$(cd "$here/../../../../.." && pwd)/tt-lab
fi
rust_path=${RUST_PATH:-$HOME/rust-1.100.1}

[[ -f $tt_lab/make.py && -f $tt_lab/src/fw/isa.rs ]] || {
    echo "build.sh: no tt-lab checkout at $tt_lab: git clone https://github.com/tenstorrent/tt-lab, or set TT_LAB_PATH" >&2
    exit 1
}
[[ -x $rust_path/bin/rustc && -d $rust_path/lib/rustlib/src/rust/library/core ]] || {
    echo "build.sh: no rustc and rust-src under $rust_path: see tt-lab's README (Build), or set RUST_PATH" >&2
    exit 1
}

targets=()
names=()
if [[ ${1:-} == --check ]]; then
    targets=(:check)
elif (($# == 0)); then
    targets=(:build)
else
    for crate in "$@"; do
        name=$(basename "$crate" .rs)
        names+=("$name")
        targets+=("_out/tests/${name}_unpack.inc" "_out/tests/${name}_math.inc" "_out/tests/${name}_pack.inc")
    done
fi

cd "$here"
python3 "$tt_lab/make.py" --env "TT_LAB_PATH=$tt_lab" --env "RUST_PATH=$rust_path" "${targets[@]}"

[[ ${targets[0]} == :check ]] && exit 0
if ((${#names[@]} == 0)); then
    incs=(_out/tests/*.inc)
else
    incs=()
    for name in "${names[@]}"; do
        incs+=("_out/tests/${name}_unpack.inc" "_out/tests/${name}_math.inc" "_out/tests/${name}_pack.inc")
    done
fi
mkdir -p "$tests_dir/gen"
for inc in "${incs[@]}"; do
    cmp -s "$inc" "$tests_dir/gen/$(basename "$inc")" || cp "$inc" "$tests_dir/gen/"
done
echo "build.sh: tests/sources/rust/gen/ is up to date"
