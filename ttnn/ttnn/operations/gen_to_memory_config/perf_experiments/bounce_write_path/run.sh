#!/bin/bash
# run.sh <tag> <case> <variants> : one bench process (variants of one case), profiled; appends medians to logs/results.txt
set -u
ROOT=/localdev/pmilojevic/campaign/bh-qb-15/slots/chip3
E=$ROOT/ttnn/ttnn/operations/gen_to_memory_config/perf_experiments/bounce_write_path
cd $ROOT
export TT_METAL_HOME=$ROOT PYTHONPATH=$ROOT
source python_env/bin/activate
tag=$1; case=$2; variants=$3
L=$E/logs/${tag}_${case}.log
BENCH_CASE=$case BENCH_VARIANTS=$variants BENCH_LAUNCHES=${BENCH_LAUNCHES:-12} TRACY_NO_WEB_SERVER=1 scripts/run_safe_pytest.sh --run-all --profile --no-py-zones $E/bench_bw.py --import-mode=prepend > $L 2>&1
echo "EXIT $?" >> $L
csv=$(grep -a 'PROFILER CSV' $L | awk '{print $NF}' | tail -1)
grep -a -E "^FAILED|BENCH_POISON|error:" $L | cut -c1-250 | head -20
python3 $E/summarize.py "$L" "$csv" "$tag" "$variants" | tee -a $E/logs/results.txt
