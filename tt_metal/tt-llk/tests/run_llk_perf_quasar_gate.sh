#!/usr/bin/env bash
# SPDX-FileCopyrightText: (c) 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
# Quasar LLK perf gate, in two halves that never share a machine:
#
#   run_llk_perf_quasar_gate.sh compile <base sha> <head sha> <out dir>
#     Untrusted half (runs the PR's code). Builds the Quasar perf ELFs of both commits in one
#     worktree path and keeps only the files the simulation reads (quasar_gate_artefacts.py pack):
#     <out dir>/{base,head}/.
#
#   run_llk_perf_quasar_gate.sh simulate <harness> <elf dir> <changed files> <out dir>
#     Trusted half, never the PR's code. Checks the ELFs, selects the tests whose ELFs differ,
#     simulates them on both sides and compares. <harness> is the tt_metal/tt-llk dir of the base
#     commit's checkout; it runs from a copy, so it can stay read-only. The gate's own tools come
#     from this script's checkout. TT_METAL_SIMULATOR names the simulator library. Writes
#     <out dir>/verdict (pass, fail or skipped), report.md and selection.json.
#
# Optional: LLK_PERF_GATE_WORK (work dir), LLK_PERF_GATE_JOBS (pytest workers),
# LLK_PERF_GATE_THRESHOLD (fraction), LLK_PERF_GATE_MIN_CYCLES.
set -euo pipefail

USAGE="usage: run_llk_perf_quasar_gate.sh compile <base> <head> <out> | simulate <harness> <elf dir> <changed files> <out>"
MODE="${1:?$USAGE}"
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
export PYTHONPATH="$LLK/perf${PYTHONPATH:+:$PYTHONPATH}"

SEL=(-m perf -o "python_files=perf_*.py" -o log_cli=false -q -p no:cacheprovider)
PY_TESTS="tt_metal/tt-llk/tests/python_tests/"

log() { echo "[$(date -u +%H:%M:%S)] $*"; }

compile() {
    local base=${1:?$USAGE} head=${2:?$USAGE}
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
            pytest --compile-producer -n "$JOBS" "${SEL[@]}" quasar >"$out/$side.compile.log" 2>&1) || {
            tail -50 "$out/$side.compile.log"
            exit 1
        }
        local objcopy=("$src"/tt_metal/tt-llk/tests/sfpi/compiler/bin/riscv*-objcopy)
        python3 "$LLK/perf/quasar_gate_artefacts.py" pack "$ART" "$out/$side" --objcopy "${objcopy[0]}"
    done
    git -C "$LLK" worktree remove --force "$src"
}

# Simulate the ids in $2 with the ELFs in $3. Writes the perf CSVs to $OUT/$1/.
simulate_side() {
    local side=$1 ids=$2 elfs=$3
    mkdir -p "$OUT/$side"
    [[ -s "$ids" ]] || return 0
    log "simulate $side: $(wc -l <"$ids") ids"
    rm -rf "$ART" "$H/perf_data"
    cp -a "$elfs" "$ART"
    local -a ids_args
    mapfile -t ids_args <"$ids"
    # --forked: the simulator keeps state between the tests of one process.
    (cd "$H/tests/python_tests" &&
        pytest --run-simulator --compile-consumer --forked -n "$JOBS" "${SEL[@]}" \
            --junitxml="$OUT/$side.run.xml" "${ids_args[@]}" >"$OUT/$side.run.log" 2>&1) || true
    cp -rL "$H/perf_data/latest/." "$OUT/$side/"
}

simulate() {
    local harness=${1:?$USAGE} elfs=${2:?$USAGE} changed=${3:?$USAGE}
    OUT="$(mkdir -p "${4:?$USAGE}" && cd "$4" && pwd)"
    : "${TT_METAL_SIMULATOR:?set TT_METAL_SIMULATOR to the simulator library}"
    export TT_METAL_SIMULATOR_HOME="${TT_METAL_SIMULATOR_HOME:-$(dirname "$TT_METAL_SIMULATOR")}"

    # This half runs only the base commit's Python. A PR that changes it is simulated after merge.
    if grep -q "^$PY_TESTS" "$changed"; then
        echo "Not simulated: the PR changes the Quasar perf test code (${PY_TESTS})." >"$OUT/report.md"
        echo skipped >"$OUT/verdict"
        return
    fi
    python3 "$LLK/perf/quasar_gate_artefacts.py" check "$elfs/base" "$elfs/head"

    H="$W/llk"
    rm -rf "$H"
    cp -a "$harness/." "$H"

    log "map test ids to variants"
    rm -rf "$ART"
    (cd "$H/tests/python_tests" &&
        LLK_PERF_GATE_VARIANT_MAP="$OUT/variants" \
            pytest -p quasar_gate_variant_map --compile-producer --check-variant-collapse -n "$JOBS" "${SEL[@]}" quasar \
            >"$OUT/map.log" 2>&1) || true
    python3 "$LLK/perf/quasar_gate_select.py" \
        --base-map "$OUT/variants" --head-map "$OUT/variants" \
        --base-artefacts "$elfs/base" --head-artefacts "$elfs/head" --changed "$changed" \
        --out-both "$OUT/simulate.ids" --out-head-only "$OUT/new.ids" --summary "$OUT/selection.json"

    simulate_side base "$OUT/simulate.ids" "$elfs/base"
    simulate_side head "$OUT/simulate.ids" "$elfs/head"

    if [[ ! -s "$OUT/simulate.ids" ]]; then
        echo "No Quasar perf test changes its ELFs." >"$OUT/report.md"
        echo pass >"$OUT/verdict"
        return
    fi

    # A test that fails on head and not on base fails the gate: it no longer measures anything.
    python3 - "$OUT/head.run.xml" "$OUT/base.run.xml" "$OUT/failures.md" <<'EOF'
import os, sys, xml.etree.ElementTree as ET
def failed(p):
    if not os.path.exists(p):
        return set()
    return {f"{c.get('classname')}::{c.get('name')}" for c in ET.parse(p).getroot().iter("testcase")
            if c.find("failure") is not None or c.find("error") is not None}
head, base = failed(sys.argv[1]), failed(sys.argv[2])
with open(sys.argv[3], "w") as f:
    f.writelines(f"- fails on head only: `{t}`\n" for t in sorted(head - base))
    f.writelines(f"- fails on base and head: `{t}`\n" for t in sorted(head & base))
EOF

    local cmp=0
    python3 "$LLK/perf/regression_compare.py" \
        --current "$OUT/head/**/*.csv" --baseline "$OUT/base/**/*.csv" \
        --threshold "${LLK_PERF_GATE_THRESHOLD:-0.01}" --min-cycles "${LLK_PERF_GATE_MIN_CYCLES:-30}" --arch quasar \
        --baseline-label "base" --current-label "PR" \
        --report "$OUT/report.md" >"$OUT/compare.log" 2>&1 || cmp=$?

    local verdict=fail
    if [[ $cmp -eq 0 ]] && ! grep -q "head only" "$OUT/failures.md"; then verdict=pass; fi
    echo "$verdict" >"$OUT/verdict"
    cat "$OUT/failures.md" >>"$OUT/report.md"
    log "verdict $verdict"
}

case "$MODE" in
    compile) compile "${@:2}" ;;
    simulate) simulate "${@:2}" ;;
    *)
        echo "$USAGE" >&2
        exit 2
        ;;
esac
