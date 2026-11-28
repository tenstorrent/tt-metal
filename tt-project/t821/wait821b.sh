#!/bin/bash
# t821 wait (run 3274): exit 0 once all 20 motion_smoothness logs of the 10 s clips have their VB line, or the three
# local scoring drivers have all ended, or at 21:00 PST 11-27 whatever is in. Read-only.
R=/home/smarton/fasth3/data/t821/vb; D=/home/smarton/fasth3/tt-metal/tt-project/state/runs
n=$(grep -ls '^VB ' $R/motion/*.log 2>/dev/null | wc -l)
if [ "$n" -ge 20 ]; then echo "t821: 10 s motion scores in ($n of 20)"; exit 0; fi
if [ -e $D/3213/vb243loc.rc ] && [ -e $D/3274/vb243m2.rc ] && [ -e $D/3274/vb243m3.rc ]; then
  echo "t821: the three scoring drivers ended with $n of 20 motion scores"; exit 0
fi
if [ "$(date +%s)" -ge 1795842000 ]; then echo "t821: 21:00 PST reached with $n of 20 motion scores"; exit 0; fi
echo "t821: waits for the 10 s motion scores on blx04 ($n of 20)"; exit 1
