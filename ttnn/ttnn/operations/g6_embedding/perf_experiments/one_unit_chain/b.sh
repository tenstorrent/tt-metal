#!/usr/bin/env bash
# usage: b.sh <case> <impl:new|var|stock> <tag>   (env BENCH_OP_SET passed through)
cd /localdev/pmilojevic/campaign/bh-qb-15/slots/chip1; source python_env/bin/activate 2>/dev/null
export TT_METAL_HOME=$PWD PYTHONPATH=$PWD TRACY_NO_WEB_SERVER=1
D=ttnn/ttnn/operations/g6_embedding/perf_experiments/one_unit_chain
L=$D/logs; mkdir -p $L
c=$1; impl=$2; t=$3
mkdir -p generated/meta/g6_embedding/one_unit_chain; cp $D/bench_ouc.py generated/meta/g6_embedding/one_unit_chain/bench_ouc.py
OUC_DIR=$PWD/$D BENCH_IMPL=$impl BENCH_CASES=$c timeout 900 scripts/run_safe_pytest.sh --profile --no-py-zones generated/meta/g6_embedding/one_unit_chain/bench_ouc.py::test_bench > $L/${c}_${impl}_$t.log 2>&1
csv=$(grep -a 'PROFILER CSV' $L/${c}_${impl}_$t.log | awk '{print $NF}')
echo "$c $impl $t ok=$(grep -ac ^BENCH_OK $L/${c}_${impl}_$t.log) $(python3 generated/meta/g6_embedding/bench/bench_median.py $csv | tail -1)" | tee -a $L/summary.txt
dev=$(dirname $(dirname $(dirname $csv)))/.logs/profile_log_device.csv
cp $dev $L/${c}_${impl}_$t.device.csv 2>/dev/null
