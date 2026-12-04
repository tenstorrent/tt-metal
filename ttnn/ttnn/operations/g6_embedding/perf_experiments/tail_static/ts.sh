#!/usr/bin/env bash
# usage: ts.sh <case> <tag>   (env TS_VARIANT, TS_ORDER, TS_TAIL_W, TS_TAIL_SPLIT, BENCH_IMPL passed through)
cd /localdev/pmilojevic/campaign/bh-qb-15/slots/chip1; source python_env/bin/activate 2>/dev/null
export TT_METAL_HOME=$PWD PYTHONPATH=$PWD TRACY_NO_WEB_SERVER=1
D=ttnn/ttnn/operations/g6_embedding/perf_experiments/tail_static
L=$D/logs; mkdir -p $L
c=$1; t=$2
BENCH_CASES=$c timeout 900 scripts/run_safe_pytest.sh --profile --no-py-zones --import-mode=prepend $D/bench_ts.py::test_bench > $L/${c}_$t.log 2>&1
csv=$(grep -a 'PROFILER CSV' $L/${c}_$t.log | awk '{print $NF}')
echo "$c $t ok=$(grep -ac ^BENCH_OK $L/${c}_$t.log) $(grep -a SAFE_PYTEST_RESULT $L/${c}_$t.log | tail -1) $(grep -a -m1 -o 'max_load=[0-9.]*' $L/${c}_$t.log) $( [ -n "$csv" ] && python3 generated/meta/g6_embedding/bench/bench_median.py $csv | tail -1)" | tee -a $L/summary.txt
