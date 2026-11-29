#!/usr/bin/env bash
# sweep.sh <tag> <ids comma list> : one process, every production id, 12 launches -> results/sweep_<tag>.json
set -u
R=/localdev/pmilojevic/campaign/bh-qb-15/slots/chip0
cd $R
source python_env/bin/activate >/dev/null 2>&1
export TT_METAL_HOME=$PWD PYTHONPATH=$PWD
D=ttnn/ttnn/operations/g6_slice/perf_experiments/block_pipeline/results
B=generated/meta/g6_slice/bench
tag=$1; ids=$2
side=new; [ "${SIDE:-new}" = stock ] && side=stock
export BENCH_OP_MODULE=ttnn.operations.g6_slice.perf_experiments.block_pipeline.${VARIANT:-exp}.g6_slice
cases=$(echo $ids | tr ',' '\n' | sed 's/^/p/' | paste -sd,)
L=$D/sweep_${tag}.log
for attempt in 1 2 3; do
BENCH_PROD_IDS=$ids BENCH_CASES=$cases BENCH_SIDE=$side TRACY_NO_WEB_SERVER=1 timeout 590 \
  scripts/run_safe_pytest.sh --run-all --profile --no-py-zones $B/bench_cases.py::test_bench > $L 2>&1
csv=$(grep -a "SAFE_PYTEST: PROFILER CSV:" $L | tail -1 | sed "s/.*PROFILER CSV: //")
[ -n "$csv" ] && break
done
[ -n "$csv" ] && cp "$csv" $D/sweep_${tag}.csv && python3 $B/p1/sweep_parse.py $L $D/sweep_${tag}.csv $D/sweep_${tag}.json
grep -a -E "[0-9]+ (passed|failed)" $L | tail -1
