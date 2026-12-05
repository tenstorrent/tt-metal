#!/bin/bash
# usage: run_one.sh <case> <baseline|candidate> [extra env assignments...]
# Runs bench_dub.py under the profiler and prints the median of launches 2..12 + zone table summary.
cd /localdev/pmilojevic/campaign/bh-qb-15/slots/chip3
source python_env/bin/activate
export TT_METAL_HOME=/localdev/pmilojevic/campaign/bh-qb-15/slots/chip3
case=$1; var=$2; shift 2
D=ttnn/ttnn/operations/g6_ones/perf_experiments/dev_unit_balance
for attempt in 1 2 3; do
  out=$(env "$@" BENCH_CASES=$case DUB_VARIANT=$var TRACY_NO_WEB_SERVER=1 scripts/run_safe_pytest.sh --profile --no-py-zones $D/bench_dub.py::test_bench 2>&1)
  csv=$(echo "$out" | grep 'SAFE_PYTEST: PROFILER CSV:' | awk '{print $NF}' | tail -1)
  echo "$out" | grep -E "^BENCH_(OK|DUB)|SAFE_PYTEST_RESULT" | head -3
  if [ -n "$csv" ] && [ -f "$csv" ]; then
    python3 generated/meta/g6_ones/bench/bench_median.py "$csv" 12 first
    python3 .claude/skills/tooling/scripts/zone_table.py --programs 6 generated/profiler/.logs/profile_log_device.csv 2>&1 | tail -25 > $D/last_zone_${case}_${var}.txt
    cp generated/profiler/.logs/profile_log_device.csv $D/last_dev_${case}_${var}.csv 2>/dev/null
    exit 0
  fi
  echo "no csv, retry $attempt"; echo "$out" | grep -i "PROFILER" | tail -3
done
