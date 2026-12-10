#!/bin/bash
# Usage: run_bench.sh <label> <stat|spread|cand> [mode] [riscs]   (from the tt-metal root)
set -u
D=ttnn/ttnn/operations/gen_repeat/perf_experiments/stationary_direct_write
B=generated/meta/gen_repeat/bench
CASES=${CASES:-r2,r3,r13,r14,r15,r16,r17}
case $2 in
  stat)   BENCH_CASES=$CASES BENCH_IMPL=gen scripts/run_safe_pytest.sh --profile --no-py-zones $B/bench_cases.py::test_bench_direct -s > $D/logs/$1.log 2>&1 ;;
  spread) BENCH_CASES=$CASES BENCH_IMPL=gen BENCH_KNOBS=SHARD_STATIONARY=0 scripts/run_safe_pytest.sh --profile --no-py-zones $B/bench_cases.py::test_bench_direct -s > $D/logs/$1.log 2>&1 ;;
  real)   BENCH_CASES=$CASES DIRECT_IMPL=$3 scripts/run_safe_pytest.sh --profile --no-py-zones $D/test_stationary_direct.py -k test_perf -s > $D/logs/$1.log 2>&1 ;;
  cand)   BENCH_CASES=$CASES DIRECT_MODE=$3 DIRECT_RISCS=$4 ${5:+DIRECT_W=$5} ${6:+DIRECT_NOC=$6} scripts/run_safe_pytest.sh --profile --no-py-zones $D/test_stationary_direct.py -k test_perf -s > $D/logs/$1.log 2>&1 ;;
esac
grep -c "BENCH_OK" $D/logs/$1.log | sed "s/^/$1 BENCH_OK count: /"
CSV=$(grep -o "PROFILER CSV: .*" $D/logs/$1.log | awk '{print $3}')
python3 $B/bench_median.py $CSV | sed "s/^/$1 /"
