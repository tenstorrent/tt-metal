#!/bin/bash
# run.sh <tag> <case> <variants> : one bench process (all variants of one case), profiled; appends medians to logs/results.txt
set -u
ROOT=/localdev/pmilojevic/campaign/bh-lb-18/slots/chip1
E=$ROOT/ttnn/ttnn/operations/gen_to_memory_config/perf_experiments/owner_walk_lean
cd $ROOT
export TT_METAL_HOME=$ROOT PYTHONPATH=$ROOT
source python_env/bin/activate
tag=$1; case=$2; variants=$3
L=$E/logs/${tag}_${case}.log
BENCH_CASE=$case BENCH_VARIANTS=$variants TRACY_NO_WEB_SERVER=1 scripts/run_safe_pytest.sh --profile --no-py-zones $E/bench_owner_walk.py --import-mode=prepend > $L 2>&1
echo "EXIT $?" >> $L
csv=$(grep -a 'PROFILER CSV' $L | awk '{print $NF}' | tail -1)
python3 $E/summarize.py "$L" "$csv" "$tag" | tee -a $E/logs/results.txt
