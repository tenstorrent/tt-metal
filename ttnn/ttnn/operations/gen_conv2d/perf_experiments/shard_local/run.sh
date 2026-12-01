#!/bin/bash
# usage: [SL_HEAD=1] [SL_ORDER=w] [SL_SHAPE=bh,bw] [SL_ASSIGN=bal [SL_NCORES=n|shards]] [SL_RS=0|1] run.sh <case_id>...
# profiled golden-runner run of the shard_local descriptor copy; prints DEVICE KERNEL DURATION [ns] + metrics
cd /localdev/ipotkonjak/gen-conv2d/tt-metal
source python_env/bin/activate
ids=""; for c in "$@"; do ids="$ids tests/ttnn/unit_tests/operations/gen_conv2d/probes/shard_local/test_sl.py::test_sl[$c]"; done
log=/tmp/sl_prof_$$.log
TT_GEN_CONV2D_LOG_PLAN=1 scripts/run_safe_pytest.sh --profile --run-all $ids -s > $log 2>&1
grep -E "SAFE_PYTEST_RESULT|FAILED|Error|SL_METRICS|gen_conv2d plan:|rowstream=" $log | grep -v "^SAFE_PYTEST: pytest" | sed 's/Plan(regime=.window., //' | head -40
f=$(grep "PROFILER CSV" $log | awk '{print $NF}')
python3 - "$f" "$@" <<'PY'
import pandas as pd, sys
d = pd.read_csv(sys.argv[1]); d = d[d['OP CODE'].str.contains('Generic')]
for cid, ns in zip(sys.argv[2:], d['DEVICE KERNEL DURATION [ns]']):
    print("NS", cid, ns)
PY
echo "log $log dev $(dirname $f)/profile_log_device.csv"
[ -n "$ZONES" ] && python3 ttnn/ttnn/operations/gen_conv2d/perf_experiments/_p4_tools/zones.py $(dirname $f)/profile_log_device.csv | head -${ZONES}
