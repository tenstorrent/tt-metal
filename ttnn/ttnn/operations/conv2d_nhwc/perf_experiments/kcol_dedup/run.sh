#!/bin/bash
# usage: [REAL=1] [KCOL=n] CASES=conv2d-008,... run.sh [--profile] [--dev]   (ZONES=1: zone table; DUMP=<dir>: save outputs)
# REAL=1 -> HEAD op (baseline); default -> the port in ./op. Private profiler dir.
cd /localdev/ipotkonjak/opgen-conv/sessions/2026_11_26/1602_ipotkonjak_conv2d-eval/clones/conv2d_nhwc_run1/tt-metal
source python_env/bin/activate
export CHIP=${CHIP:-1} TT_CONV2D_NHWC_LOG_PLAN=1 TT_METAL_PROFILER_DIR=/tmp/kcol_prof
rm -rf /tmp/kcol_prof; mkdir -p /tmp/kcol_prof
out=$(scripts/run_safe_pytest.sh --run-all "$@" -s ttnn/ttnn/operations/conv2d_nhwc/perf_experiments/kcol_dedup/test_kcol.py 2>&1)
echo "$out" > /tmp/kcol_last.log
echo "$out" | grep -E "conv2d_nhwc plan|KCOL_METRICS|passed|failed|Error|error:|SAFE_PYTEST_RESULT|triage" | grep -v -E "DEBUG|ccache" | cut -c1-500 | tail -40
csv=$(ls -t /tmp/kcol_prof/reports/*/ops_perf_results*.csv 2>/dev/null | head -1)
[ -n "$csv" ] && python3 -c "
import csv
for x in csv.DictReader(open('$csv')):
    if 'eneric' in x['OP CODE']: print('OP', x['OP CODE'], x['CORE COUNT'], 'kernel_ns', x['DEVICE KERNEL DURATION [ns]'])
"
[ -f /tmp/kcol_prof/.logs/cpp_device_perf_report.csv ] && python3 -c "
import csv
for x in csv.DictReader(open('/tmp/kcol_prof/.logs/cpp_device_perf_report.csv')): print('DEV', x['GLOBAL CALL COUNT'], x['CORE COUNT'], 'kernel_ns', x['DEVICE KERNEL DURATION [ns]'])
"
[ -n "$ZONES" ] && python3 /localdev/ipotkonjak/opgen-conv/sessions/2026_11_26/1602_ipotkonjak_conv2d-eval/clones/conv2d_nhwc_run1/tt-metal/ttnn/ttnn/operations/conv2d_nhwc/perf_experiments/_r2_tools/zones.py $(ls -t /tmp/kcol_prof/reports/*/profile_log_device.csv /tmp/kcol_prof/.logs/profile_log_device.csv 2>/dev/null | head -1) | grep -v -- "-FW"
true
