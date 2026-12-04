#!/usr/bin/env bash
# usage: b.sh <case> <tag>  (env BENCH_IMPL / BENCH_OP_SET passed through)
cd /localdev/pmilojevic/campaign/bh-qb-15/slots/chip1; source python_env/bin/activate 2>/dev/null
export TT_METAL_HOME=$PWD PYTHONPATH=$PWD TRACY_NO_WEB_SERVER=1
L=ttnn/ttnn/operations/g6_embedding/perf_experiments/chunk_rule/logs; mkdir -p $L
c=$1; t=$2
mkdir -p generated/meta/g6_embedding/chunk_rule; cp ttnn/ttnn/operations/g6_embedding/perf_experiments/chunk_rule/bench_chunk.py generated/meta/g6_embedding/chunk_rule/bench_chunk.py; export CHUNK_DIR=$PWD/ttnn/ttnn/operations/g6_embedding/perf_experiments/chunk_rule
BENCH_CASES=$c timeout 900 scripts/run_safe_pytest.sh --profile --no-py-zones generated/meta/g6_embedding/chunk_rule/bench_chunk.py::test_bench > $L/${c}_$t.log 2>&1
csv=$(grep -a 'PROFILER CSV' $L/${c}_$t.log | awk '{print $NF}')
echo "$c $t ok=$(grep -ac ^BENCH_OK $L/${c}_$t.log) $(grep -a ^BENCH_PLAN $L/${c}_$t.log | head -1) $(python3 generated/meta/g6_embedding/bench/bench_median.py $csv | tail -1)" | tee -a $L/summary.txt
