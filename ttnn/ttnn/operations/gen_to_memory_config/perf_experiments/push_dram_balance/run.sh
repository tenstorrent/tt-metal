#!/bin/bash
# run.sh <tag> <case> <impl: variant|new|stock> [knobs] : one bench run (12 launches, profiled); appends a line to results.txt
set -u
cd /localdev/pmilojevic/campaign/bh-lb-18/slots/chip1
export TT_METAL_HOME=$PWD PYTHONPATH=$PWD
source python_env/bin/activate
E=ttnn/ttnn/operations/gen_to_memory_config/perf_experiments/push_dram_balance
tag=$1; case=$2; impl=$3; knobs=${4:-}
D=$E/logs/$tag; mkdir -p $D
L=$D/${case}_${impl}_$(echo "$knobs" | tr ",=" "__")
BENCH_KNOBS=$knobs BENCH_IMPL=$impl BENCH_CASES=$case TRACY_NO_WEB_SERVER=1 scripts/run_safe_pytest.sh --profile --no-py-zones $E/bench_variants.py::test_bench --import-mode=prepend > $L.log 2>&1
rc=$?
echo "EXIT $rc" >> $L.log
cp generated/profiler/.logs/profile_log_device.csv ${L}_device.csv 2>/dev/null
csv=$(grep -a 'PROFILER CSV' $L.log | awk '{print $NF}' | tail -1)
ok=$(grep -ac '^BENCH_OK' $L.log)
med=$(python3 $E/median.py "$csv" 2>/dev/null)
echo "$tag $case $impl knobs=$knobs rc=$rc OK=$ok $med" | tee -a $E/results.txt
