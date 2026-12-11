#!/usr/bin/env bash
# SPDX-FileCopyrightText: (c) 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
# Layout-randomization trial: measure the tests in a node list once per layout seed.
# "zero" builds the pad hooks with 0-byte pads (the control); an integer seed draws random pads
# at every LLK_LAYOUT_PAD hook and a random code shift per thread. The work is the same for every seed.
#
set -euo pipefail

NODE_LIST="${LLK_PERF_NODE_LIST:?LLK_PERF_NODE_LIST must name the file of test node ids}"
NODE_LIST="$(realpath "$NODE_LIST")"
export TT_LLK_DISABLE_ASSERTS="${TT_LLK_DISABLE_ASSERTS:-1}"
export LLK_PERF_RUN_TYPES="${LLK_PERF_RUN_TYPES:-L1_TO_L1}"
SEEDS="${LLK_LAYOUT_SEEDS:-zero $(seq -s ' ' 1 16)}"
STEP_TIMEOUT="${LLK_LAYOUT_STEP_TIMEOUT:-1800}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/python_tests"
mkdir -p perf_data

TEMP_ROOT="${RUNNER_TEMP:-$(mktemp -d)}"
mapfile -t FILES < <(cut -d: -f1 "$NODE_LIST" | sort -u)
PYTEST_EXTRA=(-q --override-ini=log_cli=false -m "perf and not accuracy" --timeout=120 --node-list="$NODE_LIST")
export LLK_WINDOW_HASH=1
STATUS=0
for seed in $SEEDS; do
  export LLK_LAYOUT_SEED="$seed"
  export PERF_RUN_TAG="seed-$seed"
  export LLK_OBJ_CACHE="$TEMP_ROOT/layoutrand-objects-$seed"
  export RUNNER_TEMP="$TEMP_ROOT/layoutrand-$seed"
  mkdir -p "$LLK_OBJ_CACHE" "$RUNNER_TEMP"
  echo "=== layout seed $seed ($(date -u +%H:%M:%S))"
  timeout -k 60 "$STEP_TIMEOUT" pytest "${PYTEST_EXTRA[@]}" --compile-producer -n 10 \
    --junitxml="pytest-report-layoutrand-$seed-compile.xml" "${FILES[@]}" || STATUS=1
  timeout -k 60 "$STEP_TIMEOUT" pytest "${PYTEST_EXTRA[@]}" --compile-consumer --dist loadgroup -n 15 \
    --junitxml="pytest-report-layoutrand-$seed-run.xml" "${FILES[@]}" || STATUS=1
done
exit "$STATUS"
