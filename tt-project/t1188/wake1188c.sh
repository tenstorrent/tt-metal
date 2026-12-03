#!/bin/bash
# t1188: the retry_when of the wait after run 4419. Same test as wake1188b.sh, but the waiting line is constant:
# wake1188b.sh printed the forward count, and the daemon's wake gate woke run 4419 at 00:08 PST 12-03 only because
# "its probe's answer changed". Read-only, model-free.
# Exit 0 (wake): after1188 of run 4394 has ended, whatever its outcome (0 post ran; 3 the reference did not end
# clean; 4 its 8 h ran out; 5 post1188.py failed). Exit 1: still waiting.
T=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp
R=/home/smarton/fasth3/tt-metal/tt-project/state/runs/4394
"$T" detach --check "$R/after1188.rc" > /dev/null 2>&1; rc=$?
case $rc in
  0|4) echo "t1188: after1188 ended (check rc $rc): $(tail -1 "$R/after1188.log" 2>/dev/null | cut -c1-120)"; exit 0;;
  1) echo "t1188: waiting on the CPU reference and after1188 of run 4394 (progress: tt-project/state/runs/4394/ref1188.log)"; exit 1;;
  *) echo "t1188: ttp detach --check gave rc $rc"; exit "$rc";;
esac
