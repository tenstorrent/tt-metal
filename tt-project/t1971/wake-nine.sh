#!/bin/bash
# wake-nine.sh <epoch>: the wait of task 1971 on its detached reads. Read-only. Exit 0 once the rows of seeds
# 45-50 of fl5p4, st5p4, st10p4 and tx10p4 exist and the device scoring list has ended, or the epoch has passed.
D=/home/smarton/fasth3/data/t1971
R=/home/smarton/fasth3/tt-metal/tt-project/state/runs/8042
ok=1
for c in fl5p4n st5p4n st10p4n tx10p4n; do [ -s $D/read/$c/rows-$c.jsonl ] || ok=0; done
[ -e $R/t1971-dev-nine.rc ] || ok=0
[ "$(date +%s)" -ge "${1:-0}" ] && [ -n "${1:-}" ] && ok=1
if [ $ok = 1 ]; then echo "t1971: the reads of jobs 147 and 154 and the device scoring list have ended, or the time is up"; exit 0; fi
echo "t1971: waiting on the reads of jobs 147 and 154 (seeds 45-50) and the device scoring list"; exit 1
