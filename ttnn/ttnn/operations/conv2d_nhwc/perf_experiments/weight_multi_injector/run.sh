#!/bin/bash
# usage: VARIANTS=base,g4 CASES=conv2d-017 run.sh   (ZONES=1: also print the zone table of the last test)
cd /localdev/ipotkonjak/opgen-conv/sessions/2026_11_26/1602_ipotkonjak_conv2d-eval/clones/conv2d_nhwc_run1/tt-metal
source python_env/bin/activate
export CHIP=2 TT_CONV2D_NHWC_LOG_PLAN=1 TT_METAL_PROFILER_DIR=/tmp/wmi_prof
rm -rf /tmp/wmi_prof
out=$(scripts/run_safe_pytest.sh --profile --run-all "$@" -s ttnn/ttnn/operations/conv2d_nhwc/perf_experiments/weight_multi_injector/test_wmi.py 2>&1)
echo "$out" > /tmp/wmi_last.log
echo "$out" | grep -E "FAILED|HANG|SAFE_PYTEST_RESULT|passed|failed|triage" | grep -v DEBUG | cut -c1-300 | tail -5
python3 $(dirname "$0")/parse_log.py /tmp/wmi_last.log
[ -n "$ZONES" ] && python3 ttnn/ttnn/operations/conv2d_nhwc/perf_experiments/_r2_tools/zones.py $(ls -t /tmp/wmi_prof/reports/*/profile_log_device.csv /tmp/wmi_prof/.logs/profile_log_device.csv 2>/dev/null | head -1) | grep -v -- "-FW"
true
