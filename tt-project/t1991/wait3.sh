#!/bin/bash
# exit 0 when a CPU motion row of st6 or fl15 (fl10p4 landed 14:49 PST) is complete (fl6 is withdrawn)
R=/home/smarton/fasth3/tt-metal
o=$(python3 $R/tt-project/t1971/cpurows1971.py st6 fl15 2>&1 | grep -E "motion_smoothness.*(pass|MISS)")
echo "cpu motion rows: ${o:-none yet}" | cut -c1-200
[ -n "$o" ] && exit 0
exit 1
