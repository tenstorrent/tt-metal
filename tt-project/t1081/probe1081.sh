#!/bin/bash
# t1081: the wait check of the hand-off (read-only). Exit 0 once the chain has ended or a job of it failed, 1 while it runs.
D=/home/smarton/fasth3/tt-metal/tt-project
# only the lines since the last relaunch count (the first chain ended at lofi's input check, by our own switch)
since() { awk '/^relaunch /{b=""; next} {b=b $0 "\n"} END{printf "%s", b}' $D/t1081/chain1081.results 2>/dev/null; }
if since | grep -qE 'chain stops|not resumed|input check failed|no job started|job cap|still held'; then
  echo "t1081 chain: a job failed: $(since | grep -E 'chain stops|not resumed|input check failed|no job started|job cap|still held' | tail -1)"; exit 0
fi
[ ! -e $D/t1081/chain1081.safety_stop ] || { echo "t1081 chain: safety stop"; exit 0; }
echo "t1081 waits on chain1081 (blx04 broker jobs, then scoring): $(tail -1 $D/t1081/chain1081.results 2>/dev/null)"
exec $D/harness/bin/ttp detach --check ${1:-$D/state/runs/3931/chain1081.rc}
