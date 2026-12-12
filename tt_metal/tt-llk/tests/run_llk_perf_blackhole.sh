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

REPORT="pytest-report-blackhole-${GROUP}${LLK_PERF_REPORT_TAG:-}"
COMPILE_XML="${REPORT}-compile.xml"
RUN_XML="${REPORT}-run.xml"

# LAYOUT TRIAL: a fixed sample of tests, built and measured once per layout seed (same work for every seed).
NODES="$PWD/layout_trial_nodes.txt"
col() { pytest --collect-only -q -m "perf and not accuracy" -p no:cacheprovider "$1" 2>/dev/null | grep "::" || true; }
{
  col perf_math_matmul.py | awk 'NR%30==1 && c<12 {print; c++}'
  col perf_reduce.py | awk 'NR%10==1 && c<8 {print; c++}'
  col perf_eltwise_unary_datacopy.py | awk 'NR%40==1 && c<4 {print; c++}'
  col perf_pack.py | awk 'NR%80==1 && c<4 {print; c++}'
  col perf_eltwise_binary_sfpu.py | awk 'NR%80==1 && c<4 {print; c++}'
} > "$NODES"
echo "Layout trial nodes: $(wc -l < "$NODES")"; cut -d: -f1 "$NODES" | sort | uniq -c
mapfile -t TRIAL_FILES < <(cut -d: -f1 "$NODES" | sort -u)
export LLK_WINDOW_HASH=1 PERF_KEEP_RUNS=100
export LLK_PERF_RUN_TYPES="L1_TO_L1,MATH_ISOLATE"
i=0
# Each group runs every test for its own slice of the seeds (group g: seeds g, g+N, ...), with the control at both ends.
MY_SEEDS=""
for s in $(seq 1 64); do
  if (( (s - 1) % N_GROUPS == GROUP - 1 )); then MY_SEEDS+=" $s"; fi
done
FIRST="${MY_SEEDS# }"; FIRST="${FIRST%% *}"
for seed in ${LLK_LAYOUT_SEEDS:-zero$MY_SEEDS $FIRST zero}; do
  i=$((i + 1))
  export LLK_LAYOUT_SEED="$seed" PERF_RUN_TAG="seed-${seed}-${i}"
  echo "=== layout seed $seed (#$i) $(date -u +%H:%M:%S)"
  timeout -k 60 1800 pytest $PYTEST_COMPILE_EXTRA --compile-producer -n "$COMPILE_WORKERS" -m "perf and not accuracy" --timeout=60 \
    --junitxml="$COMPILE_XML" --node-list="$NODES" "${TRIAL_FILES[@]}" || true
  timeout -k 60 1800 pytest $PYTEST_RUN_EXTRA --compile-consumer --dist loadgroup -n 15 -m "perf and not accuracy" --timeout=60 \
    --junitxml="$RUN_XML" --node-list="$NODES" "${TRIAL_FILES[@]}" || true
done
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
