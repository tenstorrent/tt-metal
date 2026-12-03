#!/usr/bin/env bash
# usage: tb.sh <case> <tag>   (env TB_VARIANT, TB_CLAIMS, TB_G, G6_EMBEDDING_ZONES passed through)
cd /localdev/pmilojevic/campaign/bh-qb-15/slots/chip1; source python_env/bin/activate 2>/dev/null
export TT_METAL_HOME=$PWD PYTHONPATH=$PWD TRACY_NO_WEB_SERVER=1
D=ttnn/ttnn/operations/g6_embedding/perf_experiments/tail_balance
L=$D/logs; mkdir -p $L
c=$1; t=$2
BENCH_CASES=$c timeout 900 scripts/run_safe_pytest.sh --profile --no-py-zones --import-mode=prepend $D/bench_tb.py::test_bench > $L/${c}_$t.log 2>&1
csv=$(grep -a 'PROFILER CSV' $L/${c}_$t.log | awk '{print $NF}')
dev=$(dirname $(dirname $(dirname $csv)))/.logs/profile_log_device.csv
cp $dev $L/${c}_$t.device.csv 2>/dev/null
echo "$c $t ok=$(grep -ac ^BENCH_OK $L/${c}_$t.log) $(grep -a -m1 ^TB_PLAN $L/${c}_$t.log) $(python3 generated/meta/g6_embedding/bench/bench_median.py $csv | tail -1)" | tee -a $L/summary.txt
