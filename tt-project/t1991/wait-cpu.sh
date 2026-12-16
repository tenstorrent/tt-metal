#!/bin/bash
# exit 0 when a CPU motion row of fl10p4, st6 or fl15 is complete, j3 has rows, or 12:45 PST has passed
R=/home/smarton/fasth3/tt-metal
o=$(python3 $R/tt-project/t1971/cpurows1971.py fl10p4 st6 fl15 2>&1 | grep -E "motion_smoothness.*(pass|MISS)")
echo "cpu motion rows: ${o:-none yet}" | cut -c1-300
[ -n "$o" ] && exit 0
[ -e /home/smarton/fasth3/data/t1991/out/j3/rows.jsonl ] && { echo "j3 rows present"; exit 0; }
[ "$(date +%s)" -ge 1797453900 ] && { echo "12:45 PST passed"; exit 0; }
exit 1
