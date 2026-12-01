#!/bin/bash
# t1086 finish step (the waiting hand-off's on_pass_cmd; model-free, from the project root, safe to run twice).
# Once post1086.done says the VBench scores are in the table, it writes the done hand-off (handoff-template.json with
# the table's VBench lines) to $TTP_RESULT, sends the result note and the receipt of obligation o364.
# Exit 0: hand-off written. Any other exit: nothing written, the task wakes for a look (finish1086.py says why).
set -u
P=/home/smarton/fasth3/tt-metal
D=$P/tt-project/t1086
case "${TTP_RESULT:-}" in
  "$P"/tt-project/state/runs/*/result.json) ;;
  *) echo "finish1086: TTP_RESULT '${TTP_RESULT:-}' is not a result.json under the project's run folder"; exit 2 ;;
esac
"$P/python_env/bin/python" -I "$D/finish1086.py" > "$TTP_RESULT.part" || { rc=$?; rm -f "$TTP_RESULT.part"; exit $rc; }
mv "$TTP_RESULT.part" "$TTP_RESULT"
if [ ! -e "$D/finish1086.noted" ]; then
  V=$("$P/python_env/bin/python" -I -c 'import json,sys; print(json.load(open(sys.argv[1]))["metrics"]["vbench"])' "$TTP_RESULT" 2> /dev/null)
  ttp note "result: task #1086 VBench on the 15 counted clips (means of 3 clips a cell, same seeds; in at $(TZ=America/Los_Angeles date '+%H:%M PST')): ${V:0:900}. Table: /home/smarton/fasth3/private/streaming/shimmer-dense/TABLE.txt section 7" > /dev/null 2>&1 || true
  ttp obligation receipt o364 "task #1086: /home/smarton/fasth3/private/streaming/shimmer-dense/TABLE.txt (15 clips timed and measured, the split, the per-request env, the proposal, VBench), pairs/ (ddds left, dddd right) and clips/ beside it; the answer is the task's hand-off message" > /dev/null 2>&1 || true
  date > "$D/finish1086.noted"
fi
echo "finish1086: done hand-off written to $TTP_RESULT"
