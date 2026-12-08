#!/usr/bin/env bash
# Usage: run_case.sh <tag> <case> <variants-csv>   (from the tt-metal root)
# One profiled pytest run; prints per-test k + median device kernel ns (launches 2..12).
set -u
TAG=$1; CASE=$2; VARS=$3
E=ttnn/ttnn/operations/g6_tilize_with_zero_padding/perf_experiments/split_read_size
LOG=$E/logs/${TAG}_${CASE}.log
SR_CASES=$CASE SR_VARIANTS=$VARS TRACY_NO_WEB_SERVER=1 scripts/run_safe_pytest.sh --profile --no-py-zones \
    $E/test_split_read_size.py > "$LOG" 2>&1
RC=$?
CSV=$(grep -o "OPs csv generated at: .*\.csv" "$LOG" | tail -1 | sed 's/OPs csv generated at: //')
echo "== $TAG $CASE rc=$RC csv=$CSV"
grep -E "^SRS|SRS case|FAILED|Error|SAFE_PYTEST_RESULT" "$LOG" | sed 's/.*SRS/SRS/' | head -30
if [ -n "$CSV" ]; then
    cp "$CSV" "$E/logs/${TAG}_${CASE}.csv"
    python3 $E/med.py "$E/logs/${TAG}_${CASE}.csv" "$LOG"
fi
