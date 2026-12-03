#!/usr/bin/env bash
# run.sh <pattern> <case>  -> logs/<pattern>_<case>.{log,med}
cd /localdev/pmilojevic/campaign/bh-qb-15/slots/chip2 || exit 1
source python_env/bin/activate
H=ttnn/ttnn/operations/g6_to_layout/perf_experiments/r7_noc_split
p=$1; c=$2; log=$H/logs/${p}_${c}.log
for attempt in 1 2; do
  R7_SPLIT=$p BENCH_CASES=$c TRACY_NO_WEB_SERVER=1 ${EXTRA_ENV} \
    scripts/run_safe_pytest.sh --profile --no-py-zones tests/ttnn/unit_tests/operations/g6_to_layout/probes/test_r7_noc_split_shim.py::test_r7 > $log 2>&1
  csv=$(grep -aoE 'SAFE_PYTEST: PROFILER CSV: \S+' $log | tail -1 | awk '{print $4}')
  [ -n "$csv" ] && [ -f "$csv" ] && break
done
ok=$(grep -ac '^BENCH_OK' $log)
med=$(python3 generated/meta/g6_to_layout/bench/median.py "$csv" 2>&1 | tail -1)
echo "$p $c ok=$ok $med" | tee $H/logs/${p}_${c}.med
