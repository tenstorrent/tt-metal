#!/usr/bin/env bash
# ab.sh <tag>   with DM_CASE / DM_VARIANTS / DM_STOCK / DM_EXTRAS / BENCH_FORM / BENCH_LAUNCHES in the environment
# (see test_dm_ab.py). One profiled process; prints one line per block (stock and each variant, run order):
# median DEVICE KERNEL DURATION of launches 2..N, per-RISC spans, ratio to stock and to the first variant.
cd /localdev/pmilojevic/campaign/bh-lb-18/slots/chip2 || exit 1
source python_env/bin/activate
export TT_METAL_HOME=$PWD PYTHONPATH=$PWD
unset TT_METAL_SIMULATOR TT_METAL_PROFILER_DIR
HERE=ttnn/ttnn/operations/g6_to_layout/perf_experiments/p3_coordinator
L=$HERE/logs
mkdir -p $L
tag=$1
log=$L/$tag.log
export BENCH_FORM=${BENCH_FORM:-ab} BENCH_LAUNCHES=${BENCH_LAUNCHES:-6}
for attempt in 1 2 3; do
  TRACY_NO_WEB_SERVER=1 scripts/run_safe_pytest.sh --profile --no-py-zones --no-precompile \
    $HERE/test_p3_ab.py --import-mode=prepend > $log 2>&1
  csv=$(grep -aoE 'SAFE_PYTEST: PROFILER CSV: \S+' $log | tail -1 | awk '{print $4}')
  res=$(grep -aoE 'SAFE_PYTEST_RESULT: \S+' $log | tail -1)
  [ -n "$csv" ] && [ -f "$csv" ] || { echo "attempt $attempt: no CSV ($res)"; grep -aE "FAILED|Error|bit_mismatch" $log | head -5; [ "$res" = "SAFE_PYTEST_RESULT: PASS" ] && continue; break; }
  cp "$csv" $L/$tag.csv
  python3 $HERE/../bf8b_dm_decode/summarize.py $log $L/$tag.csv && break
done
