#!/bin/bash
# usage: VARIANTS="base,op:BN=8" CASES=conv2d-017 run.sh   (ZONES=1: zone table of the last test)
cd /localdev/ipotkonjak/opgen-conv/sessions/2026_11_26/1602_ipotkonjak_conv2d-eval/clones/conv2d_nhwc_run1/tt-metal
source python_env/bin/activate
export CHIP=${CHIP:-3} TT_CONV2D_NHWC_LOG_PLAN=1 TT_METAL_PROFILER_DIR=/tmp/wp_prof
rm -rf /tmp/wp_prof
E=ttnn/ttnn/operations/conv2d_nhwc/perf_experiments/weight_pipeline
out=$(scripts/run_safe_pytest.sh --run-all --profile "$@" -s $E/test_wp.py 2>&1)
echo "$out" > /tmp/wp_last.log
echo "$out" | grep -E "FAILED|HANG|SAFE_PYTEST_RESULT| passed| failed|triage|Error" | grep -v DEBUG | cut -c1-300 | tail -8
python3 $E/parse_log.py /tmp/wp_last.log
[ -n "$ZONES" ] && python3 $E/../_r2_tools/zones.py $(ls -t /tmp/wp_prof/.logs/profile_log_device.csv 2>/dev/null | head -1) | grep -v -- "-FW"
true
