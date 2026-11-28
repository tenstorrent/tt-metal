#!/bin/bash
# t821 wait probe (read-only): exit 0 once the exabox 10 s VBench driver and the device chain ended, or at 17:45 PST
# 11-27 whatever is in (o100's result is due 18:00 PST); else exit 1 naming the wait.
P=/home/smarton/fasth3/tt-metal/tt-project; R=$P/state/runs/3213
[ "$(date +%s)" -ge "$(date -d '2026-11-27 17:45 PST' +%s)" ] && { echo "t821: 17:45 PST reached"; exit 0; }
for f in $R/vb243x821.rc $P/t821/chain821.done; do
  [ -e $f ] || { echo "t821: waits for $(basename $f)"; exit 1; }
done
echo "t821: the exabox scoring and the device chain ended"; exit 0
