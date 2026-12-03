#!/bin/bash
# t1188: the retry_when of the wait after run 4394 (the reference resumed by resume1188.sh). Read-only, model-free.
# Exit 0 (wake): after1188 of run 4394 has ended, whatever its outcome (0 post ran; 3 the reference did not end
# clean; 4 its 8 h ran out; 5 post1188.py failed). Exit 1: still waiting. A floor stop no longer wakes: the resume
# driver starts the reference again by itself.
T=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp
R=/home/smarton/fasth3/tt-metal/tt-project/state/runs/4394
O=/home/smarton/fasth3/data/t1188/ref/ex4-s44-f22
# A reference still not started 5 h after the driver's launch (22:20 PST 12-02, epoch 1796278800) also wakes: the
# host never showed 240 GB, a model decides what then.
if ! grep -aq 'resume1188 .* start [0-9]' "$R/ref1188.log" 2>/dev/null && [ "$(date +%s)" -ge $(( 1796278800 + 5 * 3600 )) ]; then
  echo "t1188: 5 h without 240 GB of host memory, the reference has not resumed (now $(awk '/^MemAvailable/ {print int($2/1048576)}' /proc/meminfo) GB)"; exit 0
fi
"$T" detach --check "$R/after1188.rc" > /dev/null 2>&1; rc=$?
case $rc in
  0|4) echo "t1188: after1188 ended (check rc $rc): $(tail -1 "$R/after1188.log" 2>/dev/null | cut -c1-120)"; exit 0;;
  1) echo "t1188: waiting on the CPU reference ($(ls "$O" 2>/dev/null | grep -c '^fwd-[0-9]*\.npy$') of 49 forwards kept; $(tail -1 "$R/ref1188.log" 2>/dev/null | cut -c1-100))"; exit 1;;
  *) echo "t1188: ttp detach --check gave rc $rc"; exit "$rc";;
esac
