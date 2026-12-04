#!/usr/bin/env bash
# usage: NA_VARIANT=<v> b.sh <case> <tag>
cd /localdev/pmilojevic/campaign/bh-qb-15/slots/chip1; source python_env/bin/activate 2>/dev/null
export TT_METAL_HOME=$PWD PYTHONPATH=$PWD TRACY_NO_WEB_SERVER=1
E=ttnn/ttnn/operations/g6_embedding/perf_experiments/noc_assignment
L=$E/logs; mkdir -p $L
c=$1; t=$2
BENCH_CASES=$c timeout 900 scripts/run_safe_pytest.sh --profile --no-py-zones --import-mode=prepend $E/bench_na.py::test_bench > $L/${c}_$t.log 2>&1
rc=$?
csv=$(grep -a 'PROFILER CSV' $L/${c}_$t.log | awk '{print $NF}')
echo "$c $t v=${NA_VARIANT:-base} rc=$rc ok=$(grep -ac ^BENCH_OK $L/${c}_$t.log) inst=$(grep -a -m1 NA_INSTALL $L/${c}_$t.log) $(python3 generated/meta/g6_embedding/bench/bench_median.py $csv 2>/dev/null | tail -1)" | tee -a $L/summary.txt
