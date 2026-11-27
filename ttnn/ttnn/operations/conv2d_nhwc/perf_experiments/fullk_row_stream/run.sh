#!/bin/bash
# usage: VARIANTS=base,op CASES=conv2d-009 run.sh [--profile]   (ZONES=1: also print the zone table)
# Private profiler dir: the repo's generated/profiler is shared with sibling agents on other chips.
cd /localdev/ipotkonjak/opgen-conv/sessions/2026_11_26/1602_ipotkonjak_conv2d-eval/clones/conv2d_nhwc_run1/tt-metal
source python_env/bin/activate
export CHIP=2 TT_CONV2D_NHWC_LOG_PLAN=1 TT_METAL_PROFILER_DIR=/tmp/fullk_prof
rm -rf /tmp/fullk_prof
out=$(scripts/run_safe_pytest.sh --run-all "$@" -s ttnn/ttnn/operations/conv2d_nhwc/perf_experiments/fullk_row_stream/test_fullk.py 2>&1)
echo "$out" > /tmp/fullk_last.log
echo "$out" | grep -E "conv2d_nhwc plan|FULLK_METRICS|passed|failed|Error|error:|SAFE_PYTEST_RESULT|PASSED|FAILED|SKIPPED" | grep -v -E "DEBUG|ccache" | cut -c1-400 | tail -40
csv=$(ls -t /tmp/fullk_prof/reports/*/ops_perf_results*.csv 2>/dev/null | head -1)
[ -n "$csv" ] && python3 -c "
import csv
for x in csv.DictReader(open('$csv')): print('OP', x['OP CODE'], x['CORE COUNT'], 'kernel_ns', x['DEVICE KERNEL DURATION [ns]'])
"
[ -n "$ZONES" ] && python3 /tmp/conv_perf/zones.py $(ls -t /tmp/fullk_prof/reports/*/profile_log_device.csv /tmp/fullk_prof/.logs/profile_log_device.csv 2>/dev/null | head -1) | grep -v -- "-FW"
