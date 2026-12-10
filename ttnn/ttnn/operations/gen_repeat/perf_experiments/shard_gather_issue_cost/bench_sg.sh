#!/bin/bash
# usage: bench_sg.sh CASE IMPL [ENV=VAL ...]: bench_sg.py (bench_cases.py + cells s1..s4) under the profiler; median line.
# Retries a tracy-capture crash up to 3 times.
cd /localdev/pmilojevic/campaign/bh-qb-15/slots/chip0
case=$1; impl=$2; shift 2
for t in 1 2 3; do
  log=/tmp/gr2/sg_${case}_${impl}_$(date +%s%N).log
  env BENCH_CASES=$case BENCH_IMPL=$impl TRACY_NO_WEB_SERVER=1 "$@" scripts/run_safe_pytest.sh --profile --no-py-zones \
    ttnn/ttnn/operations/gen_repeat/perf_experiments/shard_gather_issue_cost/bench_sg.py::test_bench_direct > $log 2>&1
  csv=$(grep "SAFE_PYTEST: PROFILER CSV" $log | awk '{print $NF}')
  if [ -n "$csv" ]; then
    grep -h "BENCH_OK" $log | head -1
    python3 generated/meta/gen_repeat/bench/bench_median.py $csv && exit 0
  fi
done
echo "FAILED 3x ($log)"
