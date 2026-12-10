#!/bin/bash
# run.sh <tag> <case> <impl> [knobs] : one bench run (12 launches, median of 2..12) of the fanin_reshard experiment.
# GRID=11,9 (env) sets TT_METAL_CORE_GRID_OVERRIDE_TODEPRECATE for the run (12x10 worker grid); default keeps the
# slot's override (10,9 -> 11x10). Log + device csv under logs/<tag>/, one summary line appended to results.txt.
set -u
ROOT=/localdev/pmilojevic/campaign/bh-qb-15/slots/chip3
X=$ROOT/ttnn/ttnn/operations/gen_to_memory_config/perf_experiments/fanin_reshard
cd $ROOT
export TT_METAL_HOME=$ROOT PYTHONPATH=$ROOT
source python_env/bin/activate
export BENCH_GRID=${GRID:-}
tag=$1; case=$2; impl=$3; knobs=${4:-}
D=$X/logs/$tag; mkdir -p $D
L=$D/${case}_${impl}
BENCH_KNOBS=$knobs BENCH_IMPL=$impl BENCH_CASES=$case TT_METAL_DEVICE_PROFILER=1 TT_METAL_PROFILER_DIR=$D/prof_${case}_${impl} scripts/run_safe_pytest.sh $X/bench_fi.py::test_bench --import-mode=prepend > $L.log 2>&1
rc=$?
echo "EXIT $rc" >> $L.log
cp $D/prof_${case}_${impl}/.logs/profile_log_device.csv $L.device.csv 2>/dev/null && rm -rf $D/prof_${case}_${impl}
ok=$(grep -ac '^BENCH_OK' $L.log)
grid=$(grep -a '^BENCH_DEVICE' $L.log | head -1 | sed 's/.*worker_grid=//')
med=$(python3 $X/tools/devmedian.py $L.device.csv 12 2>&1 | tail -1)
echo "$tag $case $impl grid=$grid knobs=$knobs OK=$ok rc=$rc $med" | tee -a $X/results.txt
