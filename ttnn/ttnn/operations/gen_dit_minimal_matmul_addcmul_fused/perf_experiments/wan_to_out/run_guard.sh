#!/bin/bash
# Usage: KNOBS="NAME=VAL;..." run.sh <tag> <-k expr>   (one profiled run of the LOOSE perf probe)
set -u
TT=/localdev/avelickov/2026_12_03/0039_avelickov_gen-dit-minimal-matmul-addcmul-fused/clones/gen_dit_minimal_matmul_addcmul_fused_run1/tt-metal
D=$TT/ttnn/ttnn/operations/gen_dit_minimal_matmul_addcmul_fused/perf_experiments/wan_to_out
tag=$1; shift
cd $TT
log=$D/logs/$tag.log
# IDS="M16384_K5120_N2560 M37824_K5120_N2560": run those LOOSE cases (node ids) instead of the whole file
F=tests/ttnn/unit_tests/operations/gen_dit_minimal_matmul_addcmul_fused/test_gen_dit_minimal_matmul_addcmul_fused_guard_perf.py
T="$F"
if [ -n "${IDS:-}" ]; then T=""; for i in $IDS; do T="$T $F::test_guard_perf[$i]"; done; fi
GEN_DIT_MINIMAL_MATMUL_ADDCMUL_FUSED_KNOBS="${KNOBS:-}" scripts/run_safe_pytest.sh --profile --no-py-zones \
  $T "$@" -s > $log 2>&1
rc=$?
cp generated/profiler/.logs/profile_log_device.csv $D/logs/$tag.device.csv 2>/dev/null
echo "exit=$rc knobs='${KNOBS:-}'"
grep -E "^GUARDCASE|PASSED|FAILED|SAFE_PYTEST_RESULT|TT_FATAL|hang" $log | head -10
csv=$(grep -o "PROFILER CSV: .*" $log | cut -d' ' -f3)
[ -n "$csv" ] && python3 $D/../residual_whole_block/parse_csv.py $csv
[ "${ZONES:-1}" = 1 ] && python3 $D/../r2_breakdown/zones.py $D/logs/$tag.device.csv
