#!/bin/bash
# usage: [CT=1] [CT_RS=1] run.sh <case_id>...  -> profiled run of the centre_tap copy; prints device kernel ns,
# output hash and metrics per case. Zones: generated/profiler/.logs/profile_log_device.csv (copied to $ZOUT if set).
cd /localdev/ipotkonjak/gen-conv2d/tt-metal
source python_env/bin/activate
ids=""; for c in "$@"; do ids="$ids tests/ttnn/unit_tests/operations/gen_conv2d/probes/centre_tap/test_ct.py::test_ct[$c]"; done
log=/tmp/ct_prof_$$.log
scripts/run_safe_pytest.sh --profile --run-all $ids -s > $log 2>&1
grep -E "SAFE_PYTEST_RESULT|FAILED|Error|centre_tap|rowstream=" $log | head -12
grep -E "CT_HASH|CT_METRICS" $log | sed 's/, median.*//'
f=$(grep "PROFILER CSV" $log | awk '{print $NF}')
[ -n "$ZOUT" ] && cp generated/profiler/.logs/profile_log_device.csv "$ZOUT"
python3 - "$f" "$@" <<'PY'
import pandas as pd, sys
d = pd.read_csv(sys.argv[1]); d = d[d['OP CODE'].str.contains('Generic')]
print("NS", list(zip(sys.argv[2:], d['DEVICE KERNEL DURATION [ns]'])), "all generic:", list(d['DEVICE KERNEL DURATION [ns]']))
PY
