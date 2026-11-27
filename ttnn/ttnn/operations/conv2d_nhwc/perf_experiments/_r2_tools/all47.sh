#!/bin/bash
# all47.sh <label>: profile every golden case once, write /tmp/conv_perf/<label>.tsv (case_id \t ns)
cd /localdev/ipotkonjak/opgen-conv/sessions/2026_11_26/1602_ipotkonjak_conv2d-eval/clones/conv2d_nhwc_run1/tt-metal
source python_env/bin/activate
export CONV2D_NHWC_PERF_PROBE=1
ids=$(python3 -c "
from eval.golden_tests.conv2d_nhwc.feature_spec import LOOSE_CASES
print(' '.join(sorted(c['extras']['case_id'] for c in LOOSE_CASES)))")
args=""; for c in $ids; do args="$args tests/ttnn/unit_tests/operations/conv2d_nhwc/test_conv2d_nhwc_perf_guard.py::test_perf_probe[$c]"; done
out=$(scripts/run_safe_pytest.sh --profile --run-all $args 2>&1)
echo "$out" | grep -E "^=+ .*(passed|failed)" | tail -1
csv=$(echo "$out" | sed -n 's/.*PROFILER CSV: //p' | tail -1)
python3 - "$csv" "$1" $ids <<'PY'
import csv, sys
rows=[r for r in csv.DictReader(open(sys.argv[1])) if r['OP CODE']=='GenericOpDeviceOperation']
ids=sys.argv[3:]
print('rows',len(rows),'ids',len(ids))
with open(f'/tmp/conv_perf/{sys.argv[2]}.tsv','w') as f:
    for i,r in zip(ids,rows): f.write(f"{i}\t{r['DEVICE KERNEL DURATION [ns]']}\n")
PY
