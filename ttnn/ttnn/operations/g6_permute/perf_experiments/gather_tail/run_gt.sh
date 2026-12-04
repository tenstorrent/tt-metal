#!/usr/bin/env bash
# run_gt.sh <tag> <variants> <shapes> [launches]: one profiled process over the combos, then gt_parse.py.
set -u
ROOT=/localdev/pmilojevic/campaign/bh-qb-15/slots/chip1
cd "$ROOT"
source python_env/bin/activate
EXP=ttnn/ttnn/operations/g6_permute/perf_experiments/gather_tail
LOG=$EXP/logs/$1.log
export GT_VARIANTS=$2 GT_SHAPES=$3 GT_LAUNCHES=${4:-1}
for attempt in 1 2; do
    TRACY_NO_WEB_SERVER=1 timeout 1200 scripts/run_safe_pytest.sh --run-all --profile --no-py-zones "$EXP/test_gather_tail.py" -s > "$LOG" 2>&1
    grep -q 'SAFE_PYTEST: PROFILER CSV' "$LOG" && break
    echo "retry ($attempt) no CSV"
done
grep -a "SAFE_PYTEST_RESULT\| passed\| failed" "$LOG" | tail -2
python3 $EXP/gt_parse.py "$LOG"
