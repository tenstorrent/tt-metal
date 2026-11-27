#!/bin/bash
# usage: TFW=0|1 CASES=conv2d-009,... run.sh [--profile] [--dev]
cd /localdev/ipotkonjak/opgen-conv/sessions/2026_11_26/1602_ipotkonjak_conv2d-eval/clones/conv2d_nhwc_run1/tt-metal
source python_env/bin/activate
export CHIP=${CHIP:-3} TT_CONV2D_NHWC_LOG_PLAN=1
out=$(scripts/run_safe_pytest.sh --run-all "$@" -s ttnn/ttnn/operations/conv2d_nhwc/perf_experiments/tilize_from_window/test_tfw.py 2>&1)
echo "$out" > /tmp/tfw_last.log
echo "$out" | grep -E "conv2d_nhwc plan|TFW_METRICS|passed|failed|Error|error:|CheckOutput|SAFE_PYTEST|triage" | grep -v DEBUG | cut -c1-400 | tail -40
csv=$(echo "$out" | sed -n 's/.*PROFILER CSV: //p' | tail -1)
[ -n "$csv" ] && python3 -c "
import csv
for x in csv.DictReader(open('$csv')): print('OP', x['OP CODE'], x['CORE COUNT'], 'kernel_ns', x['DEVICE KERNEL DURATION [ns]'])
"
