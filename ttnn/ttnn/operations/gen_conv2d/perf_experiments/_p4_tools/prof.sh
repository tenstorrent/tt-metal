#!/bin/bash
# usage: prof.sh <case_id> [more case ids...]  -> prints DEVICE KERNEL DURATION per op
cd /localdev/ipotkonjak/gen-conv2d/tt-metal
source python_env/bin/activate
export GEN_CONV2D_PERF_PROBE=1
ids=""; for c in "$@"; do ids="$ids ${PROBE:-tests/ttnn/unit_tests/operations/gen_conv2d/test_gen_conv2d_perf_guard.py::test_perf_probe}[$c]"; done
scripts/run_safe_pytest.sh --profile --run-all $ids > /tmp/p4_prof_$$.log 2>&1
grep -E "SAFE_PYTEST_RESULT|FAILED|Error" /tmp/p4_prof_$$.log | head -5
f=$(grep "PROFILER CSV" /tmp/p4_prof_$$.log | awk '{print $NF}')
python3 - "$f" "$@" <<'PY'
import pandas as pd, sys
d = pd.read_csv(sys.argv[1]); d = d[d['OP CODE'].str.contains('Generic')]
for cid, ns in zip(sys.argv[2:], d['DEVICE KERNEL DURATION [ns]']):
    print(cid, ns)
PY
