#!/usr/bin/env bash
# g1_chain run.sh <tag> <side> <ids> : one process, 12 launches per id -> results/<tag>_<side>.json
# side=new times the private copy g1exp (env knobs G1_* pass through), side=op times the real op, side=stock ttnn.slice.
set -u
cd /localdev/pmilojevic/campaign/bh-qb-15/slots/chip0
source python_env/bin/activate >/dev/null 2>&1
E=ttnn/ttnn/operations/g6_slice/perf_experiments/g1_chain
P=generated/meta/g6_slice/bench/p1
export TT_METAL_HOME=$PWD PYTHONPATH=$PWD:$PWD/$E
tag=$1; side=$2; ids=$3
cases=$(echo $ids | tr ',' '\n' | sed 's/^/p/' | paste -sd,)
L=$E/results/${tag}_${side}.log
mod=""; bside=$side
if [ $side = new ]; then mod=g1exp.g6_slice; fi
if [ $side = op ]; then bside=new; fi
csv=""
for attempt in 1 2; do
BENCH_OP_MODULE=$mod BENCH_PROD_IDS=$ids BENCH_CASES=$cases BENCH_SIDE=$bside TRACY_NO_WEB_SERVER=1 timeout 900 \
  scripts/run_safe_pytest.sh --run-all --profile --no-py-zones generated/meta/g6_slice/bench/bench_cases.py::test_bench > $L 2>&1
csv=$(grep -a "SAFE_PYTEST: PROFILER CSV:" $L | tail -1 | sed "s/.*PROFILER CSV: //")
[ -n "$csv" ] && break
done
[ -n "$csv" ] && cp "$(dirname $csv)/profile_log_device.csv" $E/results/${tag}_${side}.device.csv; [ -n "$csv" ] && cp "$csv" $E/results/${tag}_${side}.csv && python3 $P/sweep_parse.py $L $E/results/${tag}_${side}.csv $E/results/${tag}_${side}.json
grep -a -c "^BENCH_OK" $L | sed 's/^/BENCH_OK count /'
grep -a -E "[0-9]+ (passed|failed)" $L | tail -1
python3 -c "
import json;d=json.load(open('$E/results/${tag}_${side}.json'))
print(' '.join(f'{k[1:]}={v[\"median\"]:.0f}' for k,v in d.items()))"
