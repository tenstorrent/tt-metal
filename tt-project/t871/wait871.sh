#!/bin/bash
# wait871.sh: t871's retry_when probe (read-only, model-free): exit 0 once the exabox run t871-all-* ended (or its
# driver is gone, or its submit failed), 1 while it is queued or runs, 255 while the exabox connection is down.
# One status call a probe.
R=/home/smarton/fasth3/tt-metal; D=$R/tt-project/state/runs/3256
[ -e $D/sub871d.rc ] || { echo "t871: the submit has not returned yet (exabox lock or sync)"; exit 1; }
run=$(grep -oE "t871-all-[0-9]{4}T[0-9]{6}" $D/sub871d.log | head -1)
[ -n "$run" ] || { echo "t871: the submit returned without a run name: look at $D/sub871d.log"; exit 0; }
out=$($R/tt-project/exabox/submit.sh status $run 2>&1); rc=$?
last=$(echo "$out" | grep -E '^queue:|^chain:' | tail -2 | tr '\n' ' ' | cut -c1-220)
case $rc in
  0) echo "t871: run $run is over: $(echo "$out" | tail -1 | cut -c1-160)"; exit 0;;
  1) echo "t871: waiting on exabox run $run: $last"; exit 1;;
  255) echo "t871: exabox connection down, run $run not asked"; exit 255;;
  *) echo "t871: status of $run gave rc $rc: $(echo "$out" | tail -1 | cut -c1-160)"; exit 1;;
esac
