#!/bin/bash
# t1188: the retry_when of the wait after run 4370. Read-only, model-free.
# Exit 0 (wake): the after-wait script has ended, whatever its outcome; or the twin chain ended with a failure; or the
# memory floor stopped the reference. Exit 1: still waiting.
T=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp
R=/home/smarton/fasth3/tt-metal/tt-project/state/runs/4370
D=/home/smarton/fasth3/tt-metal/tt-project/t1188
if [ -e "$D/twin.done" ] && [ "$(cat "$D/twin.done")" != 0 ]; then echo "t1188: the twin chain ended with exit $(cat "$D/twin.done")"; exit 0; fi
if [ -e "$D/floor.stopped" ]; then echo "t1188: the memory floor stopped the reference"; exit 0; fi
"$T" detach --check "$R/after1188.rc" > /dev/null 2>&1; rc=$?
case $rc in
  0|4) echo "t1188: after1188 ended (check rc $rc)"; exit 0;;
  1) echo "t1188: waiting on the CPU reference and the twin ($(grep -a 'forward [0-9]*/49 recorded' "$R/ref1188.log" 2>/dev/null | tail -1 | sed -n 's/.*\(forward [0-9]*\/49\).*/\1/p'); twin: $(tail -1 "$D/twin.log" 2>/dev/null | cut -c1-80))"; exit 1;;
  *) echo "t1188: ttp detach --check gave rc $rc"; exit "$rc";;
esac
