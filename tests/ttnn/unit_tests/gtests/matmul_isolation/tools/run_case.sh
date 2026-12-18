#!/bin/bash
# Usage: CASES=<cases.jsonl> OUT=<dir> TEST=<gtest name> run_case.sh <index>
# Needs TT_METAL_SIMULATOR pointing at a Blackhole libttsim.so.
set -u
: "${TT_METAL_SIMULATOR:?set TT_METAL_SIMULATOR}"
REPO=$(cd "$(dirname "$0")/../../../../../.." && pwd)
mkdir -p "$OUT"
cd "$REPO"
export TT_METAL_SLOW_DISPATCH_MODE=1 TT_METAL_DISABLE_SFPLOADMACRO=1 LD_LIBRARY_PATH=$REPO/build_Release/lib TT_METAL_HOME=$REPO
start=$(date +%s)
TT_MATMUL_ISOLATE_CASES=$CASES TT_MATMUL_ISOLATE_INDEX=$1 timeout "${TMO:-900}" ./build_Release/test/ttnn/unit_tests_ttnn \
    --gtest_filter="MatmulKernelIsolation.$TEST" > "$OUT/$1.log" 2>&1
echo "$1 rc=$? t=$(( $(date +%s) - start ))s" >> "$OUT/results.txt"
