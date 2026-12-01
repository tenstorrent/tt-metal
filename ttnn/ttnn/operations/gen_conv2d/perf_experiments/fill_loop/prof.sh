#!/bin/bash
# usage: prof.sh <case>:<variant> ...  (variant base|cand) -> DEVICE KERNEL DURATION per op, in order.
# FILL_LOOP_DEF=A,B passes -DFL_A -DFL_B to the cand kernels.
cd /localdev/ipotkonjak/gen-conv2d/tt-metal
source python_env/bin/activate
export GEN_CONV2D_PERF_PROBE=1
T=tests/ttnn/unit_tests/operations/gen_conv2d/probes/fill_loop/test_fill_loop.py::test_perf
ids=""; for c in "$@"; do ids="$ids $T[case_id=${c%%:*}-variant=${c##*:}]"; done
log=/tmp/fill_loop_prof_$$.log
scripts/run_safe_pytest.sh --profile --run-all $ids > $log 2>&1
grep -E "SAFE_PYTEST_RESULT|FAILED|Error" $log | head -5
f=$(grep "PROFILER CSV" $log | awk '{print $NF}')
python3 - "$f" "$@" <<'PY'
import pandas as pd, sys
d = pd.read_csv(sys.argv[1]); d = d[d['OP CODE'].str.contains('Generic')]
for cid, ns in zip(sys.argv[2:], d['DEVICE KERNEL DURATION [ns]']):
    print(cid, ns)
PY
echo "DEVLOG $(dirname $f)/profile_log_device.csv"
