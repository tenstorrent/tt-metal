#!/usr/bin/env bash
# usage: run.sh <outdir> <case>...   env: G6C_KDIR, G6C_HOST, G6T_DEFINES, G6T_ONEPKT, G6C_SWAP, IMPL(new|stock)
# Same loop as generated/meta/g6_copy/perf1/run.sh. The bench runs from a copy of bench_trim.py in
# generated/meta/g6_copy/scaffold_trim/ (pytest cannot collect it inside the ttnn package tree).
cd /localdev/pmilojevic/campaign/bh-qb-15/slots/chip2
source python_env/bin/activate
export TT_METAL_HOME=$PWD PYTHONPATH=$PWD
unset TT_METAL_SIMULATOR TT_METAL_PROFILER_DIR
E=ttnn/ttnn/operations/g6_copy/perf_experiments/scaffold_trim
O=$(realpath -m "$1"); shift; IMPL=${IMPL:-new}; mkdir -p $O
for c in "$@"; do
  for attempt in 1 2 3; do
    BENCH_IMPL=$IMPL BENCH_CASES=$c TRACY_NO_WEB_SERVER=1 scripts/run_safe_pytest.sh --profile --no-py-zones generated/meta/g6_copy/scaffold_trim/bench_trim.py::test_bench > $O/${IMPL}_$c.log 2>&1
    grep -q "PROFILER CSV" $O/${IMPL}_$c.log && break
  done
  python3 generated/meta/g6_copy/r01_repro/med.py $O/${IMPL}_$c.log
done
