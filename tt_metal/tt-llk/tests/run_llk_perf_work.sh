#!/usr/bin/env bash
# SPDX-FileCopyrightText: (c) 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
# Count on ttsim the instructions that the listed Wormhole perf tests execute, on this tree and on a base commit.
# Usage: run_llk_perf_work.sh <base sha> <node list> <out dir>
set -euo pipefail

BASE_SHA="${1:?usage: run_llk_perf_work.sh <base sha> <node list> <out dir>}"
NODES="$(realpath "${2:?usage: run_llk_perf_work.sh <base sha> <node list> <out dir>}")"
OUT="$(realpath -m "${3:?usage: run_llk_perf_work.sh <base sha> <node list> <out dir>}")"
LLK="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO="$(git -C "$LLK" rev-parse --show-toplevel)"
JOBS="${LLK_WORK_JOBS:-$(nproc)}"
if [[ ! -s "$NODES" ]]; then
  echo "The node list is empty; nothing to count."
  exit 0
fi
mkdir -p "$OUT/sim"
mapfile -t FILES < <(cut -d: -f1 "$NODES" | sort -u)

# ttsim reports a clock, not a count: the patch makes it report the count that TTSIM_WALL_CLOCK_MODE selects.
git -c advice.detachedHead=false clone -q --depth 1 --branch "$(cat "$REPO/tt_metal/ttsim-version")" https://github.com/tenstorrent/ttsim "$OUT/ttsim"
git -C "$OUT/ttsim" apply "$LLK/tests/ttsim-work-count.patch"
(cd "$OUT/ttsim" && ./make.py src/_out/release_wh/libttsim.so)
cp "$OUT/ttsim/src/_out/release_wh/libttsim.so" "$OUT/sim/libttsim.so"
cp "$REPO/tt_metal/soc_descriptors/wormhole_b0_80_arch.yaml" "$OUT/sim/soc_descriptor.yaml"
export TT_METAL_SIMULATOR_HOME="$OUT/sim" TT_METAL_SIMULATOR="$OUT/sim/libttsim.so"
export TT_METAL_SLOW_DISPATCH_MODE=1 TT_METAL_DISABLE_SFPLOADMACRO=1 CHIP_ARCH=wormhole
export TT_LLK_DISABLE_ASSERTS=1 LLK_PERF_RUN_TYPES=L1_TO_L1

BASE="$OUT/base"
mkdir -p "$BASE"
git -C "$REPO" fetch -q --depth 1 origin "$BASE_SHA"
git -C "$REPO" archive FETCH_HEAD tt_metal/tt-llk tt_metal/hw tt_metal/hostdevcommon tt_metal/sfpi-version \
  ttnn/cpp/ttnn/operations/experimental | tar -x -C "$BASE"
ln -s "$LLK/tests/sfpi" "$BASE/tt_metal/tt-llk/tests/sfpi"

count() {
  local args=(-q --override-ini=log_cli=false --run-simulator -m "perf and not accuracy" -n "$JOBS" --node-list="$NODES")
  cd "$2/tests/python_tests"
  export RUNNER_TEMP="$OUT/tmp-$1"
  pytest "${args[@]}" --timeout=60 --compile-producer "${FILES[@]}" || true
  # A test that the simulator aborts on takes its worker with it; the test then has no count.
  for mode in 1 2; do
    TTSIM_WALL_CLOCK_MODE=$mode PERF_RUN_TAG="work$mode" pytest "${args[@]}" --timeout=120 --compile-consumer \
      --max-worker-restart=100000 --junitxml="$OUT/work.junit-$1-$mode.xml" "${FILES[@]}" || true
  done
}

count head "$LLK"
# A base without the count mode gives no rows, and the gate then keeps its verdict.
if grep -q TTSIM_WALL_CLOCK_MODE "$BASE/tt_metal/tt-llk/tests/python_tests/helpers/perf/core.py" \
  && cmp -s "$LLK/tests/sfpi-version" "$BASE/tt_metal/tt-llk/tests/sfpi-version"; then
  count base "$BASE/tt_metal/tt-llk"
fi

python3 "$LLK/perf/placement_check.py" work --baseline "$BASE/tt_metal/tt-llk/perf_data/runs/work*/**/*.windowhash" \
  --current "$LLK/perf_data/runs/work*/**/*.windowhash" --out "$OUT/work.json"
