#!/bin/bash
# usage: CHIP=1 zrun.sh case variant  -> kernel ns + zone table (one test per profile session)
cd /localdev/ipotkonjak/opgen-conv/sessions/2026_11_26/1602_ipotkonjak_conv2d-eval/clones/conv2d_nhwc_run1/tt-metal
export TT_METAL_PROFILER_DIR=/tmp/b2d_prof_$CHIP; rm -rf $TT_METAL_PROFILER_DIR
B2D_CASES=$1 B2D_VARIANTS=$2 ttnn/ttnn/operations/conv2d_nhwc/perf_experiments/block2d/run.sh --profile | grep -E "^ns|FAIL|PASSED" | sed "s/.*summary/summary/" | cut -c1-200
source python_env/bin/activate
python3 ttnn/ttnn/operations/conv2d_nhwc/perf_experiments/_r2_tools/zones.py $(ls -t $TT_METAL_PROFILER_DIR/reports/*/profile_log_device.csv $TT_METAL_PROFILER_DIR/.logs/profile_log_device.csv 2>/dev/null | head -1) | grep -v -- "-FW\|KERNEL"
