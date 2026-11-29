#!/usr/bin/env bash
# run.sh <tag> <case>... : time the experiment copy (exp/) on PRODUCTION case ids (env knobs pass through).
# tag "stock" -> BENCH_SIDE=stock. Prints one median line per case.
set -u
R=/localdev/pmilojevic/campaign/bh-qb-15/slots/chip0
cd $R
source python_env/bin/activate >/dev/null 2>&1
export TT_METAL_HOME=$PWD PYTHONPATH=$PWD
D=ttnn/ttnn/operations/g6_slice/perf_experiments/block_pipeline/results
B=generated/meta/g6_slice/bench
tag=$1; shift
side=new; [ "$tag" = stock ] && side=stock
export BENCH_OP_MODULE=ttnn.operations.g6_slice.perf_experiments.block_pipeline.${VARIANT:-exp}.g6_slice
for c in "$@"; do
  for attempt in 1 2 3; do
    L=$D/${tag}_${c}.log
    BENCH_CASES=$c BENCH_SIDE=$side TRACY_NO_WEB_SERVER=1 timeout 1500 \
      scripts/run_safe_pytest.sh --profile --no-py-zones $B/bench_cases.py::test_bench > $L 2>&1
    rc=$?
    csv=$(grep -a "SAFE_PYTEST: PROFILER CSV:" $L | tail -1 | sed "s/.*PROFILER CSV: //")
    if [ -n "$csv" ] && [ -f "$csv" ]; then cp "$csv" $D/${tag}_${c}.csv; break; fi
    echo "$c rc=$rc no csv (attempt $attempt)"; grep -a "FAILED\|Error" $L | head -3
  done
  ok=$(grep -ac "^BENCH_OK" $L)
  echo -n "$tag $c ok=$ok "; python3 $B/median.py $D/${tag}_${c}.csv 2>&1 | sed 's/.*: op=/op=/'
done
