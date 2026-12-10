#!/bin/bash
# usage: zrun.sh <variant> <nodeid json> <ablation|full>: one profiled call with zones; summary -> results/zones/
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../../../../../.." && pwd)
V=$1; N=$2; A=$3
mkdir -p $HERE/results/zones; O=$HERE/results/zones/$(basename $N .json)_${V}_$A
cd "$ROOT"; source python_env/bin/activate
export MRS_A_SHARED=$V CCL_PERF_NODEIDS=$N TT_MRS_ZONES=1
unset TT_MRS_ABLATE CCL_PERF_QUICK
[ "$A" != "full" ] && export TT_MRS_ABLATE=$A
rm -f generated/profiler/.logs/profile_log_device.csv; export TT_METAL_PROFILER_DISABLE_DUMP_TO_FILES=0
scripts/run_safe_pytest.sh --no-precompile "$HERE/perf_ash.py::test_once" -s --import-mode=prepend > $O.log 2>&1
grep -E "passed|failed|SAFE_PYTEST_RESULT" $O.log | tail -2
python3 $HERE/zones_a.py > $O.txt; cat $O.txt
