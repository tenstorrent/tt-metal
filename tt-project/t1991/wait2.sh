#!/bin/bash
# exit 0 when a CPU motion row of fl10p4, st6 or fl15 is complete, or the fl6 job (j4) has rows, or its chain ended
R=/home/smarton/fasth3/tt-metal
o=$(python3 $R/tt-project/t1971/cpurows1971.py fl10p4 st6 fl15 2>&1 | grep -E "motion_smoothness.*(pass|MISS)")
echo "cpu motion rows: ${o:-none yet}" | cut -c1-200
[ -n "$o" ] && exit 0
[ -e /home/smarton/fasth3/data/t1991/out/j4/rows.jsonl ] && { echo "j4 rows present"; exit 0; }
[ -e /home/smarton/fasth3/data/t1991/c6.done ] && { echo "c6 chain ended"; exit 0; }
exit 1
