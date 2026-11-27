#!/bin/bash
# usage: [REAL=1] CASES=conv2d-009,... run.sh [--profile] [--dev]   (ZONES=1: zone table; DUMP=<dir>: save outputs)
# REAL=1 -> HEAD op (baseline); default -> the port in ./op. Private profiler dir (generated/profiler is shared).
cd /localdev/ipotkonjak/opgen-conv/sessions/2026_11_26/1602_ipotkonjak_conv2d-eval/clones/conv2d_nhwc_run1/tt-metal
source python_env/bin/activate
export CHIP=${CHIP:-3} TT_CONV2D_NHWC_LOG_PLAN=1 TT_METAL_PROFILER_DIR=/tmp/uiw2_prof
rm -rf /tmp/uiw2_prof; mkdir -p /tmp/uiw2_prof
out=$(scripts/run_safe_pytest.sh --run-all "$@" -s ttnn/ttnn/operations/conv2d_nhwc/perf_experiments/untilize_into_window_v2/test_uiw.py 2>&1)
echo "$out" > /tmp/uiw2_last.log
echo "$out" | grep -E "conv2d_nhwc plan|tilize_from_window|UIW_METRICS|passed|failed|Error|error:|SAFE_PYTEST_RESULT|triage" | grep -v -E "DEBUG|ccache" | cut -c1-400 | tail -40
csv=$(ls -t /tmp/uiw2_prof/reports/*/ops_perf_results*.csv 2>/dev/null | head -1)
[ -n "$csv" ] && python3 -c "
import csv
for x in csv.DictReader(open('$csv')):
    if 'eneric' in x['OP CODE']: print('OP', x['OP CODE'], x['CORE COUNT'], 'kernel_ns', x['DEVICE KERNEL DURATION [ns]'])
"
# Fallback: the tracy ops CSV sometimes drops ops across per-test device sessions; the device-side report keeps them.
[ -f /tmp/uiw2_prof/.logs/cpp_device_perf_report.csv ] && python3 -c "
import csv
for x in csv.DictReader(open('/tmp/uiw2_prof/.logs/cpp_device_perf_report.csv')): print('DEV', x['GLOBAL CALL COUNT'], x['CORE COUNT'], 'kernel_ns', x['DEVICE KERNEL DURATION [ns]'])
"
[ -n "$ZONES" ] && python3 /tmp/conv_perf/zones.py $(ls -t /tmp/uiw2_prof/reports/*/profile_log_device.csv /tmp/uiw2_prof/.logs/profile_log_device.csv 2>/dev/null | head -1) | grep -v -- "-FW"
true
