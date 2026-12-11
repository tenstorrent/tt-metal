#!/bin/bash
# Run a pytest selection on the device with streamed output; if it is still running after HANG_S seconds, run
# tt-triage on the live hang (report in $OUT/triage.txt), then interrupt it. Usage: run_with_triage.sh HANG_S PYTEST_ARGS...
HANG_S=$1
shift
OUT=${OUT:-/tmp/claude-1211405208/s/348109671745/scratchpad/triage}
mkdir -p "$OUT"
export PYTHONUNBUFFERED=1
pytest "$@" -v -s 2>&1 | grep --line-buffered -vE 'DEBUG|UMD|^\s*$|Deprecat|Config\{' | stdbuf -oL cut -c1-1500 &
PIPE=$!
PY=""
for i in $(seq 1 "$HANG_S"); do
    sleep 1
    [ -z "$PY" ] && PY=$(pgrep -n -u "$(id -u)" -f "^[^ ]*python[^ ]* [^ ]*bin/pytest" || true)
    kill -0 $PIPE 2>/dev/null || { wait $PIPE; echo "RUN_WITH_TRIAGE: finished"; exit 0; }
    (( i % 30 == 0 )) && echo "RUN_WITH_TRIAGE: still running at ${i}s"
done
echo "RUN_WITH_TRIAGE: no finish after ${HANG_S}s - triage (pid ${PY})"
python tools/tt-triage.py --llm-output --disable-progress > "$OUT/triage.txt" 2>&1
echo "RUN_WITH_TRIAGE: triage exit $?, $(wc -l < "$OUT/triage.txt") lines in $OUT/triage.txt"
grep -iE "error|hang|waypoint|callstack|not done|stuck|kernel" "$OUT/triage.txt" | head -60
[ -n "$PY" ] && kill -INT "$PY"
sleep 15
[ -n "$PY" ] && kill -9 "$PY" 2>/dev/null
echo "RUN_WITH_TRIAGE: stopped"
