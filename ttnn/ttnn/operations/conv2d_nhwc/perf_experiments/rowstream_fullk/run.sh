#!/bin/bash
# usage: VARIANTS=base,op CASES=conv2d-008 run.sh [--profile]   (ZONES=1: zone table)
cd /localdev/ipotkonjak/opgen-conv/sessions/2026_11_26/1602_ipotkonjak_conv2d-eval/clones/conv2d_nhwc_run1/tt-metal
source python_env/bin/activate
export CHIP=2 TT_CONV2D_NHWC_LOG_PLAN=1 TT_METAL_PROFILER_DIR=/tmp/rs_prof
rm -rf /tmp/rs_prof
out=$(scripts/run_safe_pytest.sh --run-all "$@" -s ttnn/ttnn/operations/conv2d_nhwc/perf_experiments/rowstream_fullk/test_rs.py 2>&1)
echo "$out" > /tmp/rs_last.log
echo "$out" | grep -E "FAILED|HANG|SAFE_PYTEST_RESULT|passed|failed|triage|rowstream" | grep -v DEBUG | cut -c1-300 | tail -8
python3 $(dirname "$0")/parse_log.py /tmp/rs_last.log
[ -n "$ZONES" ] && python3 /localdev/ipotkonjak/opgen-conv/sessions/2026_11_26/1602_ipotkonjak_conv2d-eval/clones/conv2d_nhwc_run1/tt-metal/ttnn/ttnn/operations/conv2d_nhwc/perf_experiments/_r2_tools/zones.py $(ls -t /tmp/rs_prof/reports/*/profile_log_device.csv /tmp/rs_prof/.logs/profile_log_device.csv 2>/dev/null | head -1) | grep -v -- "-FW"
true
