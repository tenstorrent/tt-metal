#!/usr/bin/env bash
# sweep.sh <tag> <side: new|stock|op> <ids> : one process, every id, 12 launches -> results/<tag>.json
#   side new  = this experiment's copy (exp/), knobs via env G6X_GROUP (unset = baseline kernels, 0 = auto,
#               g = pages per trid group) and G6X_LEAN_MAX (default 8; 0 = G2 cells on two-kernel).
#   side op   = the real working-tree op;  side stock = ttnn.slice.
set -u
cd /localdev/pmilojevic/campaign/bh-qb-15/slots/chip0
source python_env/bin/activate >/dev/null 2>&1
export TT_METAL_HOME=$PWD PYTHONPATH=$PWD
D=ttnn/ttnn/operations/g6_slice/perf_experiments/trid_overlap_rw/results
P=generated/meta/g6_slice/bench/p1
tag=$1; side=$2; ids=$3
if [ "$side" = new ]; then export BENCH_OP_MODULE=ttnn.operations.g6_slice.perf_experiments.trid_overlap_rw.exp.g6_slice; fi
[ "$side" = op ] && side=new
cases=$(echo $ids | tr ',' '\n' | sed 's/^/p/' | paste -sd,)
L=$D/${tag}.log
csv=""
for attempt in 1 2; do
BENCH_PROD_IDS=$ids BENCH_CASES=$cases BENCH_SIDE=$side TRACY_NO_WEB_SERVER=1 timeout 1500 \
  scripts/run_safe_pytest.sh --run-all --profile --no-py-zones generated/meta/g6_slice/bench/bench_cases.py::test_bench > $L 2>&1
csv=$(grep -a "SAFE_PYTEST: PROFILER CSV:" $L | tail -1 | sed "s/.*PROFILER CSV: //")
[ -n "$csv" ] && break
done
[ -n "$csv" ] && cp "$csv" $D/${tag}.csv && python3 $P/sweep_parse.py $L $D/${tag}.csv $D/${tag}.json
echo "$tag ok=$(grep -ac '^BENCH_OK' $L) module=$(grep -ac '^BENCH_OP_MODULE' $L)"; grep -a -E "[0-9]+ (passed|failed)" $L | tail -1
python3 - $D/${tag}.json <<'PY'
import json,sys; d=json.load(open(sys.argv[1])); print(" ".join(f"{k}={v['median']:.0f}" for k,v in d.items()))
PY
