#!/bin/bash
# usage: FR_VARIANT=<kernels subdir or empty=HEAD copy> [FR_DUMP=/tmp/x] [ZONES=1] measure.sh case_id [...]
# One fresh profiled session; prints DEVICE KERNEL DURATION [ns] per conv in case order (+ zones of last case).
cd /localdev/ipotkonjak/opgen-conv/sessions/2026_11_26/1602_ipotkonjak_conv2d-eval/clones/conv2d_nhwc_run1/tt-metal
source python_env/bin/activate
export CHIP=${CHIP:-3}
export TT_METAL_PROFILER_DIR=/tmp/fr_prof
rm -rf /tmp/fr_prof; mkdir -p /tmp/fr_prof
E=ttnn/ttnn/operations/conv2d_nhwc/perf_experiments/fill_reads
ids=""; for c in "$@"; do ids="$ids $E/test_fr.py::test_fr[$c]"; done
out=$(scripts/run_safe_pytest.sh --run-all --profile $ids --import-mode=prepend 2>&1)
echo "$out" > /tmp/fr_last.log
echo "$out" | grep -E " passed| failed|HANG|hang detected|Error|error:|conv2d_nhwc plan|AssertionError|pcc" | grep -v -E "DEBUG|ccache" | cut -c1-300 | tail -12
csv=$(ls -t /tmp/fr_prof/reports/*/ops_perf_results*.csv 2>/dev/null | head -1)
[ -n "$csv" ] && python3 -c "
import csv
for x in csv.DictReader(open('$csv')):
    if 'eneric' in x['OP CODE']: print('variant=${FR_VARIANT:-head} kernel_ns', x['DEVICE KERNEL DURATION [ns]'], 'cores', x['CORE COUNT'])
"
[ -z "$csv" ] && [ -f /tmp/fr_prof/.logs/cpp_device_perf_report.csv ] && python3 -c "
import csv
for x in csv.DictReader(open('/tmp/fr_prof/.logs/cpp_device_perf_report.csv')): print('variant=${FR_VARIANT:-head} DEV kernel_ns', x['DEVICE KERNEL DURATION [ns]'], 'cores', x['CORE COUNT'])
"
[ -n "$ZONES" ] && python3 /tmp/conv_perf/zones.py /tmp/fr_prof/.logs/profile_log_device.csv | grep -v -- "-FW"
true
