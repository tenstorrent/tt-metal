#!/bin/bash
# Usage: [EILK_ORDER=op,var] [EILK_KNOBS=...] [PROFILE=1] run.sh <tag> <pytest args (-k expr)>
# One pytest session of test_eilk.py; prints the plan / PCC lines, each generic-op device time (call order) and,
# with one op per run (EILK_ORDER=var or op), the per-zone stats.
set -u
TT=/localdev/avelickov/2026_12_03/0039_avelickov_gen-dit-minimal-matmul-addcmul-fused/clones/gen_dit_minimal_matmul_addcmul_fused_run1/tt-metal
D=$TT/ttnn/ttnn/operations/gen_dit_minimal_matmul_addcmul_fused/perf_experiments/epilogue_in_last_kblock
tag=$1; shift
cd $TT
log=$D/logs/$tag.log
prof="--profile --no-py-zones"
[ "${PROFILE:-1}" = 0 ] && prof=""
[ "${DEV:-0}" = 1 ] && prof="--dev"
scripts/run_safe_pytest.sh $prof --run-all --import-mode=prepend $D/test_eilk.py "$@" > $log 2>&1
rc=$?
echo "exit=$rc order='${EILK_ORDER:-op,var}' knobs='${EILK_KNOBS:-}'"
grep -E "^EILK |PASSED|FAILED|error:|SAFE_PYTEST_RESULT|AssertionError|TT_FATAL|hang|triage" $log | grep -v "^E   " | head -60
if [ -n "$prof" ]; then
  cp generated/profiler/.logs/profile_log_device.csv $D/logs/$tag.device.csv 2>/dev/null
  csv=$(grep -o "PROFILER CSV: .*" $log | cut -d' ' -f3)
  [ -n "$csv" ] && python3 $D/../residual_whole_block/parse_csv.py $csv
  [ "${ZONES:-0}" = 1 ] && python3 $D/../r2_breakdown/zones.py $D/logs/$tag.device.csv
fi
