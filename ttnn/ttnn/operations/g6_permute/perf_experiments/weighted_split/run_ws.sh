#!/usr/bin/env bash
# run_ws.sh <shape_id> <alpha_id> [tag]: one profiled fresh process for one case, then the per-core summary.
# DEVICE KERNEL DURATION is read from Metal's in-process "Device kernel duration perf summary" line (tracy's
# ops-CSV post-processing asserts on this test); per-core finish from the raw profile_log_device.csv.
set -u
ROOT=/localdev/pmilojevic/campaign/bh-qb-15/slots/chip1
cd "$ROOT"
source python_env/bin/activate
EXP=ttnn/ttnn/operations/g6_permute/perf_experiments/weighted_split
LOG=$EXP/logs/$1_$2${3:+_$3}.log
TRACY_NO_WEB_SERVER=1 timeout 900 scripts/run_safe_pytest.sh --profile --no-py-zones \
    "$EXP/test_weighted_split.py::test_ws[$1-$2]" -s > "$LOG" 2>&1
cp generated/profiler/.logs/profile_log_device.csv "${LOG%.log}.device.csv"
grep -a " passed\| failed\|AssertionError: assert\|Device kernel duration perf summary" "$LOG" | cut -c1-200 | tail -3
python3 $EXP/percore.py "$LOG" "${LOG%.log}.device.csv"
