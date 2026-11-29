#!/usr/bin/env bash
# sweep.sh <tag> <side> [ids]: one process, every id, 12 launches each -> results/<tag>_<side>.json
# side=new times the private copy exp/ (knobs: TOL_LEAN_MAX_PAGES, TOL_TRID_GROUP pass through the env);
# side=stock times stock ttnn.slice.
set -u
cd /localdev/pmilojevic/campaign/bh-qb-15/slots/chip0
source python_env/bin/activate >/dev/null 2>&1
export TT_METAL_HOME=$PWD PYTHONPATH=$PWD
D=ttnn/ttnn/operations/g6_slice/perf_experiments/trid_overlap_lean/results
P=generated/meta/g6_slice/bench/p1
TARGETS=958,925,1325,1895,1968,1157,959,1063,1352,1162
tag=$1; side=$2; ids=${3:-$TARGETS}
[ "$side" = new ] && export BENCH_OP_MODULE=ttnn.operations.g6_slice.perf_experiments.trid_overlap_lean.exp.g6_slice
cases=$(echo $ids | tr ',' '\n' | sed 's/^/p/' | paste -sd,)
L=$D/${tag}_${side}.log
csv=""
for attempt in 1 2; do
BENCH_PROD_IDS=$ids BENCH_CASES=$cases BENCH_SIDE=$side TRACY_NO_WEB_SERVER=1 timeout 900 \
  scripts/run_safe_pytest.sh --run-all --profile --no-py-zones generated/meta/g6_slice/bench/bench_cases.py::test_bench > $L 2>&1
csv=$(grep -a "SAFE_PYTEST: PROFILER CSV:" $L | tail -1 | sed "s/.*PROFILER CSV: //")
[ -n "$csv" ] && break
done
[ -n "$csv" ] && cp "$csv" $D/${tag}_${side}.csv && python3 $P/sweep_parse.py $L $D/${tag}_${side}.csv $D/${tag}_${side}.json
grep -a -E "[0-9]+ (passed|failed)" $L | tail -1
