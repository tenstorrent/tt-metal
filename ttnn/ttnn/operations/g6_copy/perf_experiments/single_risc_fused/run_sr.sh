#!/usr/bin/env bash
# usage: G6SR_VARIANT=... run_sr.sh <outdir> <tag> <case>...   (one profiled process per case)
D=/localdev/pmilojevic/campaign/bh-qb-15/slots/chip2/ttnn/ttnn/operations/g6_copy/perf_experiments/single_risc_fused
O=$(realpath -m "$1")
cd /localdev/pmilojevic/campaign/bh-qb-15/slots/chip2
source python_env/bin/activate
export TT_METAL_HOME=$PWD PYTHONPATH=$PWD
unset TT_METAL_SIMULATOR TT_METAL_PROFILER_DIR
TAG=$2; shift 2; mkdir -p $O
for c in "$@"; do
  for attempt in 1 2 3; do
    BENCH_IMPL=new BENCH_CASES=$c TRACY_NO_WEB_SERVER=1 scripts/run_safe_pytest.sh --profile --no-py-zones generated/meta/g6_copy/single_risc_fused/bench_sr.py::test_bench > $O/${TAG}_$c.log 2>&1
    grep -q "PROFILER CSV" $O/${TAG}_$c.log && break
  done

  python3 $D/med_sr.py $O/${TAG}_$c.log
done
