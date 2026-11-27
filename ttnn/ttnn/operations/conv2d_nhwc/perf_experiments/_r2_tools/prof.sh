#!/bin/bash
# usage: prof.sh case_id [more ids]  -> prints device kernel ns per op + zone table
cd /localdev/ipotkonjak/opgen-conv/sessions/2026_11_26/1602_ipotkonjak_conv2d-eval/clones/conv2d_nhwc_run1/tt-metal
source python_env/bin/activate
export CONV2D_NHWC_PERF_PROBE=1
ids=""; for c in "$@"; do ids="$ids tests/ttnn/unit_tests/operations/conv2d_nhwc/test_conv2d_nhwc_perf_guard.py::test_perf_probe[$c]"; done
out=$(scripts/run_safe_pytest.sh --profile $ids 2>&1)
echo "$out" | grep -E "passed|failed|Error|error:" | grep -v DEBUG | tail -3
csv=$(echo "$out" | sed -n 's/.*PROFILER CSV: //p' | tail -1)
python3 -c "
import csv
for x in csv.DictReader(open('$csv')): print('OP', x['OP CODE'], x['CORE COUNT'], 'kernel_ns', x['DEVICE KERNEL DURATION [ns]'])
"
[ -n "$ZONES" ] && python3 /tmp/conv_perf/zones.py
