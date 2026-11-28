#!/bin/bash
# t914 wait probe (read-only): 0 once the overlap-32 rows have their VBench lines (both seed-0 rechecks and the five
# 6 s clips) or the scoring job vb914fa ended.
V=/home/smarton/fasth3/data/t914/vb
n=$(grep -ls '^VB ' $V/default_eros10_s0.recheck.log $V/o32_eros10_s0.recheck.log $V/o32_eros6_s[0-4].fast.log 2>/dev/null | wc -l)
echo "t914 waits on VBench scoring: $n of 7 overlap-32 logs scored"
[ "$n" -ge 7 ] && exit 0
exec /home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp detach --check /home/smarton/fasth3/tt-metal/tt-project/state/runs/3504/vb914fa.rc
