#!/bin/bash
# usage: run.sh CASE PLACE [READER_NOC] [WRITER_NOC]; prints placement, BENCH_OK and the median line
cd /localdev/pmilojevic/campaign/bh-qb-15/slots/chip0
D=ttnn/ttnn/operations/gen_repeat/perf_experiments/dram_aware_placement
case=$1; place=$2; rn=${3:-1}; wn=${4:-0}
log=$D/logs/${case}_${place//:/_}_r${rn}w${wn}_$(date +%s%N).log
env PLACE_CASES=$case PLACE=$place READER_NOC=$rn WRITER_NOC=$wn TRACY_NO_WEB_SERVER=1 scripts/run_safe_pytest.sh --profile --no-py-zones $D/test_place.py > $log 2>&1
csv=$(grep "SAFE_PYTEST: PROFILER CSV" $log | awk '{print $NF}')
grep -h "BENCH_PLACE" $log | sed 's/pages=.*//' | head -1
grep -h "BENCH_OK\|SAFE_PYTEST_RESULT\|Error\|FAILED" $log | head -3
python3 generated/meta/gen_repeat/bench/bench_median.py $csv | sed "s/^/$place r$rn w$wn /"
