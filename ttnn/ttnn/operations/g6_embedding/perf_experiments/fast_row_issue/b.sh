#!/usr/bin/env bash
# usage: b.sh <case> <variant> [tag]   -> median DEVICE KERNEL DURATION of the case under reader variant
cd /localdev/pmilojevic/campaign/bh-qb-15/slots/chip1; source python_env/bin/activate 2>/dev/null
export TT_METAL_HOME=$PWD PYTHONPATH=$PWD TRACY_NO_WEB_SERVER=1
D=ttnn/ttnn/operations/g6_embedding/perf_experiments/fast_row_issue
L=$D/logs; mkdir -p $L
c=$1; v=$2; t=${3:-r}
G=generated/meta/g6_embedding/fast_row_issue; mkdir -p $G; cp $D/fri_bench.py $G/fri_bench.py
FRI_DIR=${FRI_DIR:-$PWD/$D} FRI_VARIANT=$v BENCH_CASES=$c timeout 900 scripts/run_safe_pytest.sh --profile --no-py-zones $G/fri_bench.py::test_bench > $L/${c}_v${v}_$t.log 2>&1
rc=$?
csv=$(grep -a 'PROFILER CSV' $L/${c}_v${v}_$t.log | awk '{print $NF}')
echo "$c v$v $t rc=$rc ok=$(grep -ac ^BENCH_OK $L/${c}_v${v}_$t.log) $(python3 generated/meta/g6_embedding/bench/bench_median.py $csv 2>/dev/null | tail -1)" | tee -a $L/summary.txt
