#!/bin/bash
# usage: [BU_HEAD=1] [BU_SHAPE=bh,bw] [BU_RS=0|1] run.sh <case_id>...  -> device kernel ns + PCC per case
cd /localdev/ipotkonjak/gen-conv2d/tt-metal
source python_env/bin/activate
export TT_GEN_CONV2D_LOG_PLAN=1
ids=""; for c in "$@"; do ids="$ids tests/ttnn/unit_tests/operations/gen_conv2d/probes/big_units/test_bu.py::test_bu[$c]"; done
log=/tmp/bu_$$.log
scripts/run_safe_pytest.sh --profile --run-all $ids > $log 2>&1
grep -E "SAFE_PYTEST_RESULT|FAILED|Error|passed|failed" $log | head -5
grep -E "gen_conv2d plan:|gen_conv2d rowstream=" $log | sed 's/Plan(//' | cut -c1-400
grep -o "BU_METRICS.*" $log | grep -oE "pcc=[0-9.]+|rms=[0-9.e-]+" | paste -sd' '
f=$(grep "PROFILER CSV" $log | awk '{print $NF}')
python3 - "$f" "$@" <<'PY'
import pandas as pd, sys
d = pd.read_csv(sys.argv[1]); d = d[d['OP CODE'].str.contains('Generic')]
for cid, ns in zip(sys.argv[2:], d['DEVICE KERNEL DURATION [ns]']):
    print(cid, ns)
PY
echo "log $log"
