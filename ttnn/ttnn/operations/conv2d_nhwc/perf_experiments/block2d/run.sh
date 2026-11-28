#!/bin/bash
# usage: CHIP=1 B2D_CASES=conv2d-017 B2D_VARIANTS=baseline,mm ./run.sh [--profile] [extra pytest args]
# prints one line per test: test id + DEVICE KERNEL DURATION [ns] (CSV rows are in test order)
cd /localdev/ipotkonjak/opgen-conv/sessions/2026_11_26/1602_ipotkonjak_conv2d-eval/clones/conv2d_nhwc_run1/tt-metal
source python_env/bin/activate
D=ttnn/ttnn/operations/conv2d_nhwc/perf_experiments/block2d
out=$(scripts/run_safe_pytest.sh --run-all "$@" $D/test_block2d.py -v 2>&1)
echo "$out" | grep -E "PASSED|FAILED|Error|error:|passed|failed|B2D_METRICS" | grep -v DEBUG | tail -40
csv=$(echo "$out" | sed -n 's/.*PROFILER CSV: //p' | tail -1)
[ -n "$csv" ] && python3 - "$csv" <<'PY'
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1])))
for x in rows: print('ns', x['DEVICE KERNEL DURATION [ns]'], 'brisc', x['DEVICE BRISC KERNEL DURATION [ns]'], 'ncrisc', x['DEVICE NCRISC KERNEL DURATION [ns]'], 'trisc1', x['DEVICE TRISC1 KERNEL DURATION [ns]'])
PY
