#!/bin/bash
# run.sh <tag> <case> <impl> [knobs] : one bench run (12 launches, median of 2..12); log + device csv under logs/<tag>/
set -u
ROOT=/localdev/pmilojevic/campaign/bh-lb-18/slots/chip1
E=$ROOT/ttnn/ttnn/operations/gen_to_memory_config/perf_experiments/pull_bank_balance
cd $ROOT
export TT_METAL_HOME=$ROOT PYTHONPATH=$ROOT
source python_env/bin/activate
tag=$1; case=$2; impl=$3; knobs=${4:-}
D=$E/logs/$tag; mkdir -p $D
L=$D/${case}_${impl}
BENCH_KNOBS=$knobs BENCH_IMPL=$impl BENCH_CASES=$case TRACY_NO_WEB_SERVER=1 scripts/run_safe_pytest.sh --profile --no-py-zones $E/bench_pbb.py::test_bench --import-mode=prepend > $L.log 2>&1
echo "EXIT $?" >> $L.log
cp generated/profiler/.logs/profile_log_device.csv $L.device.csv 2>/dev/null
csv=$(grep -a 'PROFILER CSV' $L.log | awk '{print $NF}' | tail -1)
ok=$(grep -ac '^BENCH_OK' $L.log)
med=$(python3 .claude/skills/tooling/scripts/ops_csv.py summary "$csv" --skip-first 1 2>/dev/null | awk '$1 ~ /^[0-9]+$/ && $1 >= 10 {print "launches="$1, "median="$5, "min="$6, "max="$7}')
echo "$tag $case $impl knobs=$knobs OK=$ok $med" | tee -a $E/results.txt
