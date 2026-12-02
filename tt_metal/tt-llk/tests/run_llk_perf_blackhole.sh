#!/usr/bin/env bash
# SPDX-FileCopyrightText: (c) 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
# Blackhole LLK perf runner, shared by the 5 bh matrix groups in
# tests/pipeline_reorg/llk_perf_tests.yaml (the group index is passed in).
#
# Usage: SPEED_OF_LIGHT=<true|false> run_llk_perf_blackhole.sh <group> <n_groups>
# Optional: LLK_PERF_PHASE=all|compile|run, LLK_PERF_COMPILE_WORKERS, LLK_PERF_DEBUG_SYMBOLS,
# LLK_PERF_EXITFIRST, LLK_PERF_REPORT_TAG (JUnit name suffix). Defaults keep today's commands.
set -euo pipefail

GROUP="${1:?usage: run_llk_perf_blackhole.sh <group> <n_groups>}"
N_GROUPS="${2:?usage: run_llk_perf_blackhole.sh <group> <n_groups>}"
SPEED_OF_LIGHT="${SPEED_OF_LIGHT:-true}"
export TT_LLK_DISABLE_ASSERTS="${TT_LLK_DISABLE_ASSERTS:-1}"

case "$SPEED_OF_LIGHT" in
  true)
    SPEED_OF_LIGHT_ARGS=(--speed-of-light)
    ;;
  false)
    SPEED_OF_LIGHT_ARGS=()
    ;;
  *)
    echo "SPEED_OF_LIGHT must be 'true' or 'false', got '$SPEED_OF_LIGHT'" >&2
    exit 2
    ;;
esac

PHASE="${LLK_PERF_PHASE:-all}"
case "$PHASE" in
  all|compile|run) ;;
  *)
    echo "LLK_PERF_PHASE must be 'all', 'compile' or 'run', got '$PHASE'" >&2
    exit 2
    ;;
esac
COMPILE_WORKERS="${LLK_PERF_COMPILE_WORKERS:-10}"

case "${LLK_PERF_DEBUG_SYMBOLS:-true}" in
  true) DEBUG_SYMBOL_ARGS=() ;;
  false) DEBUG_SYMBOL_ARGS=(--no-debug-symbols) ;;
  *)
    echo "LLK_PERF_DEBUG_SYMBOLS must be 'true' or 'false', got '$LLK_PERF_DEBUG_SYMBOLS'" >&2
    exit 2
    ;;
esac

case "${LLK_PERF_EXITFIRST:-true}" in
  true) EXITFIRST_ARGS=(-x) ;;
  false) EXITFIRST_ARGS=() ;;
  *)
    echo "LLK_PERF_EXITFIRST must be 'true' or 'false', got '$LLK_PERF_EXITFIRST'" >&2
    exit 2
    ;;
esac

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/python_tests"
mkdir -p perf_data

PYTEST_COMPILE_EXTRA="-q --override-ini=log_cli=false"
PYTEST_RUN_EXTRA="-q --override-ini=log_cli=false"
PYTEST_MARK_EXPR="perf and not accuracy"
if [[ "${PIPELINE:-}" != nightly && "${PIPELINE:-}" != baseline ]]; then
  PYTEST_MARK_EXPR+=" and not nightly"
fi

# PMC TRIAL: a fixed sample of tests at 5 code positions
NODES="$PWD/pmc_trial_nodes.txt"
col() { pytest --collect-only -q -m "$PYTEST_MARK_EXPR" -p no:cacheprovider "$1" 2>/dev/null | grep "::" || true; }
{
  col perf_math_matmul.py | awk 'NR%40==1 && c<40 {print; c++}'
  col perf_matmul.py | awk 'NR%25==1 && c<30 {print; c++}'
  col perf_reduce.py | awk 'NR%8==1 && c<30 {print; c++}'
  col perf_eltwise_unary_datacopy.py | awk 'NR%50==1 && c<8 {print; c++}'
  col perf_pack.py | awk 'NR%40==1 && c<8 {print; c++}'
  col perf_eltwise_binary_sfpu.py | awk 'NR%50==1 && c<8 {print; c++}'
} > "$NODES"
echo "PMC trial nodes: $(wc -l < "$NODES")"; cut -d: -f1 "$NODES" | sort | uniq -c
mapfile -t TRIAL_FILES < <(cut -d: -f1 "$NODES" | sort -u)
export LLK_CODE_SHIFTS="0 4 20 36 52" LLK_WINDOW_HASH=1
PMC_ARGS=(--perf-riscv-pmc=MEM_INS_BUF_WRITE,0x00030000)
REPORT="pytest-report-blackhole-${GROUP}${LLK_PERF_REPORT_TAG:-}"
COMPILE_XML="${REPORT}-compile.xml"
RUN_XML="${REPORT}-run.xml"

if [[ "$PHASE" != run ]]; then
  pytest $PYTEST_COMPILE_EXTRA "${SPEED_OF_LIGHT_ARGS[@]}" "${DEBUG_SYMBOL_ARGS[@]}" --compile-producer -n "$COMPILE_WORKERS" -m "$PYTEST_MARK_EXPR" --timeout=60 \
    --perf-splits "$N_GROUPS" --perf-group "$GROUP" \
    --junitxml="$COMPILE_XML" --node-list="$NODES" "${PMC_ARGS[@]}" "${TRIAL_FILES[@]}"
fi
[[ "$PHASE" == compile ]] && exit 0

pytest $PYTEST_RUN_EXTRA "${SPEED_OF_LIGHT_ARGS[@]}" "${DEBUG_SYMBOL_ARGS[@]}" --compile-consumer --dist loadgroup -n 15 "${EXITFIRST_ARGS[@]}" -m "$PYTEST_MARK_EXPR" --timeout=60 \
  --perf-splits "$N_GROUPS" --perf-group "$GROUP" \
  --junitxml="$RUN_XML" --node-list="$NODES" "${PMC_ARGS[@]}" "${TRIAL_FILES[@]}"
if [[ -f "$COMPILE_XML" ]]; then
  junitparser merge "$COMPILE_XML" "$RUN_XML" "${REPORT}.xml"
else
  cp "$RUN_XML" "${REPORT}.xml"
fi

# One short launch per check of the harness counters; the merge gate legs have no time for it.
if [[ "$GROUP" == 1 && "$PHASE" != compile && "${PIPELINE:-}" != merge_baseline ]]; then
  pytest $PYTEST_RUN_EXTRA --perf-riscv-pmc=EX_INST_RET --perf-noc-counters=ALL --perf-router-counters=ALL --timeout=300 \
    --junitxml="${REPORT}-counters-run.xml" test_riscv_pmc_count.py test_tile_counters_count.py
fi
