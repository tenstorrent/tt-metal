#!/bin/bash
# Task 1498's wait, model-free and read-only: exit 0 when there is work for a worker, 1 while there is none.
# Work: the chain (chain1498.sh) wrote its result, or its driver is gone with no result.
R=/home/smarton/fasth3/data/t1498/RESULT.txt
ROOT=/home/smarton/fasth3/tt-metal
WAIT="t1498: waits on its device chain (blx04 broker job of job1498.sh, base, arm, base blocks)"
done_() { [ "$(tail -1 "$R" 2>/dev/null)" = "CHAIN1498 DONE" ]; }
done_ && { echo "t1498: the chain ended, its rows need a read"; exit 0; }
pid=$(cat "$ROOT/tt-project/t1498/chain1498.pid" 2>/dev/null)
if [ -n "$pid" ] && tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null | grep -q "chain1498.sh "; then echo "$WAIT"; exit 1; fi
done_ && { echo "t1498: the chain ended, its rows need a read"; exit 0; }
echo "t1498: the chain driver is gone with no result: relaunch it (the same command adopts its jobs)"; exit 0
