#!/bin/bash
# usage: env AGRN_...=.. zp.sh <label>   zone profile of the op copy agrn_tv2 on the target (LN 640x32 dest16)
cd "$(dirname "$0")/../../../../../.."
source python_env/bin/activate
T=tests/ttnn/unit_tests/operations/all_gather_rms_norm/perf_experiments/tail_v2
E=ttnn/ttnn/operations/all_gather_rms_norm/perf_experiments/tail_v2
mkdir -p $E/zones
export TT_METAL_PROFILER_DIR=$PWD/$E/prof/$1; rm -rf $TT_METAL_PROFILER_DIR
AGRN_PROFILE_ZONES=1 timeout 900 scripts/run_safe_pytest.sh --profile --no-precompile $T/probe_tv2.py -k test_perf_probe_ln_dest16 > $E/zones/$1.log 2>&1
grep "SAFE_PYTEST_RESULT" $E/zones/$1.log | tail -1
for i in 1 2 3 4 5 6; do [ -f $TT_METAL_PROFILER_DIR/.logs/profile_log_device.csv ] && break; sleep 10; done
python ttnn/ttnn/operations/all_gather_rms_norm/perf_experiments/coordinator_round2_p2/zt2.py $TT_METAL_PROFILER_DIR/.logs/profile_log_device.csv > $E/zones/$1.txt 2>&1
grep -E "===|ps_|pr_push0|pr_wait_all|wr_stage |wr_own|wr_wait_out|pr_own|pr_direct" $E/zones/$1.txt
python $E/zports.py $TT_METAL_PROFILER_DIR/.logs/profile_log_device.csv > $E/zones/$1.ports.txt 2>&1
