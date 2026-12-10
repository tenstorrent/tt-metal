#!/bin/bash
# usage: bench.sh CASE IMPL [ENV=VAL ...]: one profiled bench run of bench_noc.py, prints BENCH_OK / EXP_ lines + median
cd /localdev/pmilojevic/campaign/bh-qb-15/slots/chip0
case=$1; impl=$2; shift 2
D=ttnn/ttnn/operations/gen_repeat/perf_experiments/sharded_out_ingress_split
mkdir -p $D/logs
log=$D/logs/${case}_${impl}_$(date +%s%N).log; echo "$@" > $log.args
env BENCH_CASES=$case BENCH_IMPL=$impl TRACY_NO_WEB_SERVER=1 "$@" scripts/run_safe_pytest.sh --profile --no-py-zones $D/bench_noc.py::test_bench_direct > $log 2>&1
csv=$(grep "SAFE_PYTEST: PROFILER CSV" $log | awk '{print $NF}')
grep -h "BENCH_OK\|SAFE_PYTEST_RESULT\|EXP_MODEL\|EXP_GROUPS\|EXP_DYN\|Error\|FAILED" $log | head -6
python3 generated/meta/gen_repeat/bench/bench_median.py $csv
