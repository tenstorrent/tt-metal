#!/bin/bash
# usage: [OD_HEAD=1] [OD_VARIANT=...] [TEST=test_od|test_bitexact] [NOPROF=1] run.sh <case_id>...
cd /localdev/ipotkonjak/gen-conv2d/tt-metal
source python_env/bin/activate
export TT_GEN_CONV2D_LOG_PLAN=1
T=${TEST:-test_od}
ids=""; for c in "$@"; do ids="$ids tests/ttnn/unit_tests/operations/gen_conv2d/probes/out_drain/test_od.py::$T[$c]"; done
log=/tmp/od_$$.log
if [ -n "$NOPROF" ]; then scripts/run_safe_pytest.sh --run-all $ids > $log 2>&1; else scripts/run_safe_pytest.sh --profile --run-all $ids > $log 2>&1; fi
grep -E "SAFE_PYTEST_RESULT|FAILED|Error|passed|failed" $log | head -8
grep -E "OD_BITEXACT|pcc" $log | head -10
grep -E "gen_conv2d plan:|rowstream=" $log | cut -c1-300 | head -4
if [ -z "$NOPROF" ]; then
f=$(grep "PROFILER CSV" $log | awk '{print $NF}')
python3 - "$f" "$@" <<'PY'
import pandas as pd, sys
d = pd.read_csv(sys.argv[1]); d = d[d['OP CODE'].str.contains('Generic')]
for cid, ns in zip(sys.argv[2:], d['DEVICE KERNEL DURATION [ns]']):
    print(cid, ns)
PY
fi
grep -o "perf summary (device=0): count=[0-9]*, min=[0-9]*ns, avg=[0-9.]*ns, max=[0-9]*ns" $log
echo "log $log"
