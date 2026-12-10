#!/bin/bash
# usage: run.sh <label> <case> [ENV=VAL ...]   (SR_MODE=base|n|b|n_eb|split, SR_NOC, SR_MAXK, BENCH_KNOBS=...)
cd /localdev/pmilojevic/campaign/bh-qb-15/slots/chip0
D=ttnn/ttnn/operations/gen_repeat/perf_experiments/single_risc_small_core
label=$1; case=$2; shift 2
log=$D/logs/${label}_${case}.log
env BENCH_CASES=$case BENCH_IMPL=gen TRACY_NO_WEB_SERVER=1 "$@" scripts/run_safe_pytest.sh --profile --no-py-zones $D/bench_sr.py::test_bench_direct -s > $log 2>&1
csv=$(grep "SAFE_PYTEST: PROFILER CSV" $log | awk '{print $NF}')
ok=$(grep -c "^BENCH_OK" $log)
echo "$label $case ok=$ok $(grep -h '^SR_INSTALL' $log | head -1) $(python3 generated/meta/gen_repeat/bench/bench_median.py $csv 2>&1 | tail -1)"
[ "$ok" = 0 ] && grep -h "Error\|error:\|FAILED\|assert" $log | head -8
