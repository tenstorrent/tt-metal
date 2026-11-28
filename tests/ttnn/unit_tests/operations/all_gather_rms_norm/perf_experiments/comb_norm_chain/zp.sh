#!/bin/bash
# usage: env [AGRN_EXP_OP=base] [AGRN_CNC=..] zp.sh <label>   zone profile of the op copy agrn_cnc on the target (LN 640x32 dest16)
cd "$(dirname "$0")/../../../../../../.."
source python_env/bin/activate
T=tests/ttnn/unit_tests/operations/all_gather_rms_norm/perf_experiments/comb_norm_chain
E=ttnn/ttnn/operations/all_gather_rms_norm/perf_experiments/comb_norm_chain
mkdir -p $E/zones
export TT_METAL_PROFILER_DIR=$PWD/$E/prof/$1; rm -rf $TT_METAL_PROFILER_DIR
AGRN_PROFILE_ZONES=1 scripts/run_safe_pytest.sh --profile --no-precompile $T/probe_cnc.py -k test_perf_probe_ln_dest16 > /tmp/zp_cnc_$1.log 2>&1
grep "SAFE_PYTEST_RESULT" /tmp/zp_cnc_$1.log | tail -1
python ttnn/ttnn/operations/all_gather_rms_norm/perf_experiments/coordinator_round2_p2/zt2.py $TT_METAL_PROFILER_DIR/.logs/profile_log_device.csv > $E/zones/zones_$1.txt 2>&1
