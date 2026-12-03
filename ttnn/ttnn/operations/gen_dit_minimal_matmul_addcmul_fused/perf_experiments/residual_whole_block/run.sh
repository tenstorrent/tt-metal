#!/bin/bash
# Usage: RWB_KNOBS=... RWB_ORDER=op,var run.sh <tag> <-k expr>
# One profiled pytest run; prints the RWB plan lines and each generic-op device time (call order).
set -u
TT=/localdev/avelickov/2026_12_03/0039_avelickov_gen-dit-minimal-matmul-addcmul-fused/clones/gen_dit_minimal_matmul_addcmul_fused_run1/tt-metal
D=$TT/ttnn/ttnn/operations/gen_dit_minimal_matmul_addcmul_fused/perf_experiments/residual_whole_block
tag=$1; shift
cd $TT
log=$D/logs/$tag.log
scripts/run_safe_pytest.sh --profile --no-py-zones $D/test_rwb.py "$@" > $log 2>&1
rc=$?
cp generated/profiler/.logs/profile_log_device.csv $D/logs/$tag.device.csv 2>/dev/null
echo "exit=$rc knobs='${RWB_KNOBS:-}' order='${RWB_ORDER:-op,var}'"
grep -E "^RWB |PASSED|FAILED|Error|error:|SAFE_PYTEST_RESULT|AssertionError|TT_FATAL|hang" $log | grep -v "^E   " | head -20
csv=$(grep -o "PROFILER CSV: .*" $log | cut -d' ' -f3)
[ -n "$csv" ] && python3 $D/parse_csv.py $csv
python3 $D/zones.py $D/logs/$tag.device.csv
