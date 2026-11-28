#!/bin/bash
# usage: env AGRN_...=.. tz.sh <label>  traced zone profile of the copy agrn_sr (AGRN_EXP_OP=base: live op) on the target
cd "$(dirname "$0")/../../../../../../.."
source python_env/bin/activate
E=ttnn/ttnn/operations/all_gather_rms_norm/perf_experiments/stats_round_v2
T=tests/ttnn/unit_tests/operations/all_gather_rms_norm/perf_experiments/stats_round_v2
export TT_METAL_PROFILER_DIR=$PWD/$E/prof/$1; rm -rf $TT_METAL_PROFILER_DIR; mkdir -p $TT_METAL_PROFILER_DIR $E/results
TT_METAL_DEVICE_PROFILER=1 AGRN_PROFILE_ZONES=1 timeout 900 scripts/run_safe_pytest.sh --no-precompile $T/trace_zones.py > $E/results/tz_$1.log 2>&1
grep "SAFE_PYTEST_RESULT\|passed\|failed\|Error" $E/results/tz_$1.log | tail -3
python $E/tools/tz.py $TT_METAL_PROFILER_DIR/.logs/profile_log_device.csv > $E/results/tz_$1.txt 2>&1
python $E/tools/tl.py $TT_METAL_PROFILER_DIR/.logs/profile_log_device.csv ${TL_CALLS:-3} > $E/results/tl_$1.txt 2>&1; grep ALL $E/results/tl_$1.txt
