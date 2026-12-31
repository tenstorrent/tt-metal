#!/usr/bin/env bash
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

# The probe's whole route, from the Rust kernels to checked Lean statements about them:
#
#   make_probe.py   ../src/sfpu's abs and fmod, with the thread passed along      -> probe/src/sfpu.rs
#   charon          the probe crate as rustc compiles it (its MIR), as LLBC        -> _out/probe.llbc
#   aeneas          the LLBC as Lean definitions                                    -> lean/Probe/Code/{Types,Funs}.lean
#   make_fmod_proof.py  fmod's statements and proofs, from the translation and the words it issues when
#                   Lean evaluates it                                               -> lean/Probe/Properties/Fmod.lean
#   lake build      Lean checks the definitions and every statement about them     (lean/Probe/Properties/)
#
# Needs tests/install_aeneas.sh to have run (AENEAS_HOME names another place than tests/aeneas-toolchain), and
# ../build.sh once, for tt-lab's isa.rs in ../_out. What Lean prints is what it found wrong; nothing is all proved.

set -euo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
toolchain=${AENEAS_HOME:-$here/../../../tests/aeneas-toolchain}
[[ -f $toolchain/env.sh ]] || { echo "run.sh: no Aeneas at $toolchain: run tests/install_aeneas.sh" >&2; exit 1; }
[[ -f $here/../_out/tt_lab/isa.rs ]] || { echo "run.sh: no ../_out/tt_lab/isa.rs: run ../build.sh" >&2; exit 1; }
# shellcheck source=/dev/null
source "$toolchain/env.sh"

cd "$here"
python3 make_probe.py
mkdir -p _out
# The crate for a 32-bit RISC-V target Rust ships a core for: the probe has no inline assembly, so only the width of
# `usize` matters. `hw::raw` stays opaque: Lean gets its declarations, and lean/Probe/Code/*External.lean their
# meaning. `--sysroot default`: Aeneas has its own model of what the kernels use of core.
charon rustc --preset=aeneas --sysroot default --opaque crate::hw::raw --dest-file _out/probe.llbc -- \
    --edition=2024 --target riscv32imac-unknown-none-elf -C panic=abort --crate-type lib --crate-name probe \
    --out-dir _out/charon probe/src/lib.rs
aeneas -backend lean -dest lean -subdir /Probe/Code -split-files -emit-json -no-progress-bar _out/probe.llbc \
    > _out/aeneas.log 2>&1 || { cat _out/aeneas.log; exit 1; }
grep -E "\[(Error|Warn)" _out/aeneas.log | sort | uniq -c || true
cp "$toolchain/aeneas/backends/lean/lean-toolchain" lean/lean-toolchain
cd lean
# The translation first, so that Lean can evaluate it: the words it issues become the numbers in fmod's statements.
lake build Probe.Code.Funs
lake env lean Words.lean > ../_out/fmod_words.txt
python3 ../make_fmod_proof.py ../_out/fmod_words.txt
lake build
lake env lean Axioms.lean
