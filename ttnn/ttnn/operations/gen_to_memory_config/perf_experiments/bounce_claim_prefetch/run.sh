#!/bin/bash
# run.sh <tag> <case> <real|exp> [DEFINE,DEFINE] : one bench process (12 launches, profiled); median of launches 2..12
set -u
ROOT=/localdev/pmilojevic/campaign/bh-qb-15/slots/chip3
cd $ROOT
export TT_METAL_HOME=$ROOT PYTHONPATH=$ROOT
source python_env/bin/activate
E=ttnn/ttnn/operations/gen_to_memory_config/perf_experiments/bounce_claim_prefetch
tag=$1; case=$2; kern=$3; defs=${4:-}
L=$E/logs/${tag}_${case}_${kern}_$(echo "${defs:-none}" | tr "," "+")
BCP_KERNELS=$kern BCP_DEFINES=$defs BENCH_CASES=$case TRACY_NO_WEB_SERVER=1 scripts/run_safe_pytest.sh --profile --no-py-zones $E/bench_bcp.py --import-mode=prepend > $L.log 2>&1
rc=$?
echo "EXIT $rc" >> $L.log
csv=$(grep -a 'PROFILER CSV' $L.log | awk '{print $NF}' | tail -1)
ok=$(grep -ac '^BENCH_OK' $L.log)
med=$(python3 $E/bench_median.py "$csv" 2>/dev/null)
echo "$tag $case $kern defs=${defs:-none} rc=$rc OK=$ok $med" | tee -a $E/results.txt
