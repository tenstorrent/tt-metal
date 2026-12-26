#!/usr/bin/env bash
# SPDX-FileCopyrightText: (c) 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
# Quasar LLK perf gate, compile half: runs the PR's code, so it has no secrets and no simulator.
#
#   run_llk_perf_quasar_gate.sh <base sha> <head sha> <out dir>
#
# Builds the Quasar perf ELFs of both commits in one worktree path and keeps only the files a
# simulation reads (quasar_gate_artefacts.py pack): <out dir>/{base,head}/. The simulation runs
# outside tt-metal. TT_METAL_SIMULATOR names a Quasar ttsim library: the build then takes the
# ttsim code paths, so the ELFs match a --run-simulator run.
#
# Optional: LLK_PERF_GATE_WORK (work dir), LLK_PERF_GATE_JOBS (pytest workers).
set -euo pipefail

USAGE="usage: run_llk_perf_quasar_gate.sh <base sha> <head sha> <out dir>"
LLK="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
W="${LLK_PERF_GATE_WORK:-${RUNNER_TEMP:-/tmp}/llk-perf-quasar-gate}"
JOBS="${LLK_PERF_GATE_JOBS:-$(nproc)}"
mkdir -p "$W/rt"

export RUNNER_TEMP="$W/rt"
ART="$RUNNER_TEMP/tt-llk-build"
export CHIP_ARCH=quasar
export TT_LLK_DISABLE_ASSERTS=1
export TT_METAL_DISABLE_SFPLOADMACRO=1
export TT_METAL_QUASAR_NOC_API_VERSION=1
export TT_METAL_SLOW_DISPATCH_MODE=1
export PRE_COMMIT_HOME="$W/pre-commit"

SEL=(-m perf -o "python_files=perf_*.py" -o log_cli=false -q -p no:cacheprovider)

log() { echo "[$(date -u +%H:%M:%S)] $*"; }

compile() {
    local base=${1:?$USAGE} head=${2:?$USAGE}
    : "${TT_METAL_SIMULATOR:?set TT_METAL_SIMULATOR to a Quasar ttsim library}"
    local out
    out="$(mkdir -p "${3:?$USAGE}" && cd "$3" && pwd)"
    local src="$W/src"
    for side in base head; do
        local sha=$base
        [[ $side == head ]] && sha=$head
        log "compile $side $sha"
        if [[ -d "$src" ]]; then
            mv "$src/tt_metal/tt-llk/tests/sfpi" "$W/sfpi" 2>/dev/null || true
            git -C "$LLK" worktree remove --force "$src"
        fi
        git -C "$LLK" worktree add -q --detach "$src" "$sha"
        mv "$W/sfpi" "$src/tt_metal/tt-llk/tests/sfpi" 2>/dev/null || true
        (cd "$src/tt_metal/tt-llk/tests" && ./setup_testing_env.sh >/dev/null)
        rm -rf "$ART"
        (cd "$src/tt_metal/tt-llk/tests/python_tests" &&
            pytest --compile-producer --run-simulator -n "$JOBS" "${SEL[@]}" quasar >"$out/$side.compile.log" 2>&1) || {
            tail -50 "$out/$side.compile.log"
            exit 1
        }
        local objcopy=("$src"/tt_metal/tt-llk/tests/sfpi/compiler/bin/riscv*-objcopy)
        python3 "$LLK/perf/quasar_gate_artefacts.py" pack "$ART" "$out/$side" --objcopy "${objcopy[0]}"
    done
    git -C "$LLK" worktree remove --force "$src"
}

compile "$@"
