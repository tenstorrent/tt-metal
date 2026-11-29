#!/usr/bin/env bash
# sweep.sh <tag> <side> <ids> : one process, 12 launches per id, through the exp copy (side new) or stock.
# Env G6X_POLICY (per-core NoC policy) and G6_SLICE_DEFINES (G6X_NOREAD / G6X_NOWRITE ablation) pass through.
set -u
ROOT=/localdev/pmilojevic/campaign/bh-qb-15/slots/chip0
cd $ROOT
source python_env/bin/activate >/dev/null 2>&1
export TT_METAL_HOME=$PWD PYTHONPATH=$PWD
W=ttnn/ttnn/operations/g6_slice/perf_experiments/write_noc_balance
P=generated/meta/g6_slice/bench/p1
tag=$1; side=$2; ids=$3
cases=$(echo $ids | tr ',' '\n' | sed 's/^/p/' | paste -sd,)
L=$W/results/sweep_${tag}_${side}.log
csv=""
for attempt in 1 2; do
BENCH_OP_MODULE=${BENCH_OP_MODULE:-ttnn.operations.g6_slice.perf_experiments.write_noc_balance.exp.g6_slice} \
BENCH_PROD_IDS=$ids BENCH_CASES=$cases BENCH_SIDE=$side TRACY_NO_WEB_SERVER=1 timeout 900 \
  scripts/run_safe_pytest.sh --run-all --profile --no-py-zones generated/meta/g6_slice/bench/bench_cases.py::test_bench > $L 2>&1
csv=$(grep -a "SAFE_PYTEST: PROFILER CSV:" $L | tail -1 | sed "s/.*PROFILER CSV: //")
[ -n "$csv" ] && break
done
[ -n "$csv" ] && cp "$csv" $W/results/sweep_${tag}_${side}.csv && python3 $P/sweep_parse.py $L $W/results/sweep_${tag}_${side}.csv $W/results/sweep_${tag}_${side}.json
grep -a -E "[0-9]+ (passed|failed)" $L | tail -1
grep -a -c "BENCH_OK" $L
python3 - $W/results/sweep_${tag}_${side}.json <<'PY'
import json,sys
d=json.load(open(sys.argv[1]))
print(" ".join(f"{k}:{v['median']:.0f}{'' if v['ok'] else '!BAD'}" for k,v in d.items()))
PY
