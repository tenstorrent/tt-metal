#!/bin/bash
# usage: prof.sh <label> <variant> [MRS_OV]   one profiled call with zones; CSV copied to results/prof_<label>.csv
cd "$(dirname "$0")/../../../../../.."
E=ttnn/ttnn/operations/matmul_reduce_scatter/perf_experiments/end_chip_feed
source python_env/bin/activate
export MRS_VARIANT=$2 MRS_OV="${3:-}" TT_MRS_ZONES=1 TT_METAL_PROFILER_DISABLE_DUMP_TO_FILES=0 TT_METAL_PROFILER_MID_RUN_DUMP=0 TT_METAL_PROFILER_CPP_POST_PROCESS=0
export CCL_PERF_NODEIDS=$PWD/ttnn/ttnn/operations/matmul_reduce_scatter/perf/p2/focus_nodeids.json
scripts/run_safe_pytest.sh --profile --no-py-zones --no-precompile $E/perf_entry_ecf.py::test_once -s --import-mode=prepend > $E/results/prof_$1.log 2>&1
cp generated/profiler/.logs/profile_log_device.csv $E/results/prof_$1.csv
grep -E "passed|failed|SAFE_PYTEST_RESULT" $E/results/prof_$1.log | tail -2
