#!/usr/bin/env bash
# usage: b.sh <case> <tag>   (env DNG_MODE, DNG_SPLIT, BENCH_LAUNCHES pass through)
cd /localdev/pmilojevic/campaign/bh-qb-15/slots/chip1; source python_env/bin/activate 2>/dev/null
export TT_METAL_HOME=$PWD PYTHONPATH=$PWD TRACY_NO_WEB_SERVER=1
E=ttnn/ttnn/operations/g6_embedding/perf_experiments/dual_noc_gather
L=$E/logs; mkdir -p $L
c=$1; t=$2
BENCH_CASES=$c timeout 900 scripts/run_safe_pytest.sh --profile --no-py-zones --import-mode=prepend $E/bench_dng.py::test_bench > $L/${c}_$t.log 2>&1
rc=$?
csv=$(grep -a 'PROFILER CSV' $L/${c}_$t.log | awk '{print $NF}')
echo "$c $t mode=${DNG_MODE:-0} rc=$rc ok=$(grep -ac ^BENCH_OK $L/${c}_$t.log) inst=$(grep -ac DNG_INSTALL $L/${c}_$t.log) $(python3 generated/meta/g6_embedding/bench/bench_median.py $csv 2>/dev/null | tail -1)" | tee -a $L/summary.txt
