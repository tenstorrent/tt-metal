#!/bin/bash
# chains1434.sh: task #1434's two blx04 jobs on the task head 9ef37adb150f, one model load each (the two cells are
# two weights files), the hedgehog prompt as text alone, seed 44, 1344x768, at defaults (no low-res key):
#   hh  file v1t, 10 s, 4 forwards: the cell the head takes out of LOWRES_DEFAULTS; a warm-up clip, then the kept one.
#   oe  old Eros (q7a), 6 s, 4 forwards: the cell the table keeps (first 2 forwards at latent 32x56).
# Both take their place in the line at once (the broker runs one at a time, first in, first out); run1434.sh's
# guard keeps the second from opening the device after a failed test of the first. all.done is written last.
D=$(cd "$(dirname "$0")" && pwd)
rm -f $D/all.done
# The line gate of the 12-07 04:30 PST update (submit once FastH3 has fewer than 6 jobs waiting) is gone since
# 09:25 PST: the line held 9-12 FastH3 jobs from 04:30 to 09:17 PST (line.log) and never opened. The two jobs join
# the back of the first-in-first-out line, behind every row queued before them.
bash $D/chain1434.sh hh hh hht-10-f4-lr-s44-w,hht-10-f4-lr-s44 - 2 & a=$!
sleep 45
bash $D/chain1434.sh oe oe oet-6-f4-lr-s44 - 2 & b=$!
wait $a $b
echo "hh=$(cat $D/hh.done 2>/dev/null) oe=$(cat $D/oe.done 2>/dev/null)" > $D/all.done
