#!/bin/bash
# run.sh <tag> <case> <impl> [knobs] : one bench run (12 launches, median of 2..12) of the reshard_l1_route experiment.
# Log under logs/<tag>/, one summary line appended to results.txt.
set -u
ROOT=/localdev/pmilojevic/campaign/bh-lb-18/slots/chip1
X=$ROOT/ttnn/ttnn/operations/gen_to_memory_config/perf_experiments/reshard_l1_route
cd $ROOT
export TT_METAL_HOME=$PWD PYTHONPATH=$PWD
source python_env/bin/activate
tag=$1; case=$2; impl=$3; knobs=${4:-}
D=$X/logs/$tag; mkdir -p $D
L=$D/${case}_${impl}
BENCH_KNOBS=$knobs BENCH_IMPL=$impl BENCH_CASES=$case TRACY_NO_WEB_SERVER=1 scripts/run_safe_pytest.sh --profile --no-py-zones $X/bench_rl.py::test_bench --import-mode=prepend > $L.log 2>&1
rc=$?
echo "EXIT $rc" >> $L.log
csv=$(grep -a 'PROFILER CSV' $L.log | awk '{print $NF}' | tail -1)
ok=$(grep -ac '^BENCH_OK' $L.log)
# The median is the first decimal field of the summary row (a device-only report leaves the cores column empty,
# which shifts positional fields); min and max follow it.
med=$(python3 .claude/skills/tooling/scripts/ops_csv.py summary "$csv" --skip-first 1 2>/dev/null | python3 -c '
import sys
for l in sys.stdin:
    f = l.split()
    if f and f[0].isdigit() and int(f[0]) >= 10:
        k = next(i for i, v in enumerate(f) if "." in v)
        print("launches=" + f[0], "median=" + f[k], "min=" + f[k + 1], "max=" + f[k + 2])
')
echo "$tag $case $impl knobs=$knobs OK=$ok rc=$rc $med" | tee -a $X/results.txt
