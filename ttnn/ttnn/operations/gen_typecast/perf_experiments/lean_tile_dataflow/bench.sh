#!/bin/bash
# usage: bench.sh <tag> <cases,comma> <variants,comma>   -> logs/<tag>.log + per-variant medians (launches 2..N)
cd /localdev/pmilojevic/campaign/bh-qb-15/slots/chip1; source python_env/bin/activate 2>/dev/null; export TT_METAL_HOME=$PWD
D=ttnn/ttnn/operations/gen_typecast/perf_experiments/lean_tile_dataflow
mkdir -p $D/logs; log=$D/logs/$1.log
LTD_CASES=$2 LTD_VARIANTS=$3 TRACY_NO_WEB_SERVER=1 scripts/run_safe_pytest.sh --profile --no-py-zones $D/bench_ltd.py::test_bench --import-mode=prepend > $log 2>&1
rc=$?
grep "^LTD_RESULT" $log
csv=$(grep -o '/[^ ]*ops_perf_results_[^ ]*\.csv' $log | tail -1)
echo "rc=$rc csv=$csv"
[ -n "$csv" ] && python3 $D/report.py $csv $2 $3 ${LTD_LAUNCHES:-12}
[ -n "$csv" ] && python3 $D/timeline.py $csv $(dirname $csv)/profile_log_device.csv $2 $3 ${LTD_LAUNCHES:-12} | grep -E "==|BRISC-K|NCRISC-K|TRISC_0" > $D/logs/$1.timeline
