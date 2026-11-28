#!/bin/bash
# usage: env AGRN_...=.. zp.sh <label>   zone profile of the op copy agrn_far on the target (LN 640x32 dest16)
cd "$(dirname "$0")/../../../../../../.."
source python_env/bin/activate
T=tests/ttnn/unit_tests/operations/all_gather_rms_norm/perf_experiments/bulk_far_direct
O=ttnn/ttnn/operations/all_gather_rms_norm/perf_experiments/bulk_far_direct/zones
mkdir -p $O
export TT_METAL_PROFILER_DIR=$PWD/ttnn/ttnn/operations/all_gather_rms_norm/perf_experiments/bulk_far_direct/prof/$1; rm -rf $TT_METAL_PROFILER_DIR
AGRN_PROFILE_ZONES=1 timeout 900 scripts/run_safe_pytest.sh --profile --no-precompile $T/probe_far.py -k test_perf_probe_ln_dest16 > /tmp/zp_bfd_$1.log 2>&1
grep "SAFE_PYTEST_RESULT" /tmp/zp_bfd_$1.log | tail -1
python tests/ttnn/unit_tests/operations/all_gather_rms_norm/zone_timeline.py $TT_METAL_PROFILER_DIR/.logs/profile_log_device.csv > $O/zones_$1.txt 2>&1
