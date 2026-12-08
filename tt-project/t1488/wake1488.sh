#!/bin/bash
# Task 1488's wait, model-free and read-only: exit 0 when there is work for a worker, 1 while there is none.
# Work: the chain driver is gone with no result, the device chain on head bd5a77207f8c ended with a pair that is not byte-identical (or missing), or the
# chain is done and the Flash port is on origin/ltx-rt (the landing can start).
R=/home/smarton/fasth3/data/t1488/RESULT.txt
ROOT=/home/smarton/fasth3/tt-metal
WAIT="t1488: waits on its device chain (head bd5a77207f8c) and on the Flash port on origin/ltx-rt"
done_() { [ "$(tail -1 "$R" 2>/dev/null)" = "CHAIN1488 DONE" ] && grep -q "^CHAIN (head bd5a77207f8c" "$R"; }
if ! done_; then
  pid=$(cat "$ROOT/tt-project/t1488/chain1488.pid" 2>/dev/null)
  if [ -n "$pid" ] && tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null | grep -q "chain1488.sh "; then echo "$WAIT"; exit 1; fi
  done_ || { echo "t1488: the chain driver is gone with no result: relaunch it (the same command adopts its jobs)"; exit 0; }
fi
grep -q "TOTAL ON vs LB1474: 3 clips in both, frames and audio byte-identical in 3" "$R" \
    && grep -q "TOTAL OFF vs D1474: 3 clips in both, frames and audio byte-identical in 3" "$R" \
    && grep -q "TOTAL HEAD vs BASE: 2 clips in both, frames and audio byte-identical in 2" "$R" \
    || { echo "t1488: the chain ended, its pairs need a read"; exit 0; }
git -C "$ROOT" cat-file -e origin/ltx-rt:models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3_flash.py 2>/dev/null \
    && { echo "t1488: the Flash port is on origin/ltx-rt, the landing can start"; exit 0; }
echo "$WAIT"; exit 1
