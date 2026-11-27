#!/bin/bash
# usage: VARIANTS=base,op CASES=conv2d-009 run.sh   (ZONES=1: also print the zone table of the last test)
cd /localdev/ipotkonjak/opgen-conv/sessions/2026_11_26/1602_ipotkonjak_conv2d-eval/clones/conv2d_nhwc_run1/tt-metal
source python_env/bin/activate
export CHIP=1 TT_CONV2D_NHWC_LOG_PLAN=1 TT_METAL_PROFILER_DIR=/tmp/wb_prof
rm -rf /tmp/wb_prof
out=$(scripts/run_safe_pytest.sh --run-all "$@" -s ttnn/ttnn/operations/conv2d_nhwc/perf_experiments/weight_bcast_startup/test_wb.py 2>&1)
echo "$out" > /tmp/wb_last.log
echo "$out" | grep -E "FAILED|HANG|SAFE_PYTEST_RESULT|passed|failed|triage" | grep -v DEBUG | cut -c1-300 | tail -5
python3 $(dirname "$0")/parse_log.py /tmp/wb_last.log
[ -n "$ZONES" ] && python3 /tmp/conv_perf/zones.py $(ls -t /tmp/wb_prof/reports/*/profile_log_device.csv /tmp/wb_prof/.logs/profile_log_device.csv 2>/dev/null | head -1) | grep -v -- "-FW"
true
