#!/bin/bash
# usage: FA_VARIANT=base|cand [FA_DEFINES=FA_POS=k] [ZONES=1] measure.sh case_id [case_id ...]
# One fresh profiled session; prints DEVICE KERNEL DURATION [ns] of each conv (GenericOp) in case order.
cd /localdev/ipotkonjak/opgen-conv/sessions/2026_11_26/1602_ipotkonjak_conv2d-eval/clones/conv2d_nhwc_run1/tt-metal
source python_env/bin/activate
export CHIP=${CHIP:-1}
T=ttnn/ttnn/operations/conv2d_nhwc/perf_experiments/fill_ahead/test_fill_ahead.py
ids=""; for c in "$@"; do ids="$ids $T::test_fill_ahead[$c]"; done
out=$(scripts/run_safe_pytest.sh --profile $ids --import-mode=prepend 2>&1)
echo "$out" | grep -E " passed| failed|HANG|hang detected" | grep -v DEBUG | tail -2
csv=$(echo "$out" | sed -n 's/.*PROFILER CSV: //p' | tail -1)
python3 -c "
import csv
for x in csv.DictReader(open('$csv')):
    if 'Generic' in x['OP CODE'] or 'generic' in x['OP CODE'].lower():
        print('variant=${FA_VARIANT:-cand} defs=${FA_DEFINES:-} kernel_ns', x['DEVICE KERNEL DURATION [ns]'], 'cores', x['CORE COUNT'])
"
python3 /localdev/ipotkonjak/opgen-conv/sessions/2026_11_26/1602_ipotkonjak_conv2d-eval/clones/conv2d_nhwc_run1/tt-metal/ttnn/ttnn/operations/conv2d_nhwc/perf_experiments/fill_ahead/zones_core.py - 0 | tail -1
[ -n "$ZONES" ] && python3 /tmp/conv_perf/zones.py
