#!/bin/bash
# usage: [AGRN_EXP_OP=base] [AGRN_LSR_*=..] zp.sh <label>   zone profile of the target (LN 640x32 dest16), op copy agrn_lsr
cd "$(dirname "$0")/../../../../../.."
source python_env/bin/activate
E=ttnn/ttnn/operations/all_gather_rms_norm/perf_experiments/local_stats_records
export TT_METAL_PROFILER_DIR=$PWD/$E/prof/$1; rm -rf $TT_METAL_PROFILER_DIR
AGRN_PROFILE_ZONES=1 timeout 590 scripts/run_safe_pytest.sh --profile --no-precompile tests/ttnn/unit_tests/operations/all_gather_rms_norm/perf_experiments/local_stats_records/probe_lsr.py -k test_perf_probe_ln_dest16 > $E/zones/zp_$1.log 2>&1
grep "SAFE_PYTEST_RESULT" $E/zones/zp_$1.log | tail -1
python $E/../coordinator_round2_p2/zt2.py $TT_METAL_PROFILER_DIR/.logs/profile_log_device.csv > $E/zones/zones_$1.txt 2>&1
