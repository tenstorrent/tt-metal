#!/bin/bash
# after1321.sh <chain rc file>: waits for the device chain of task #1321 to end (its ttp detach .rc file), then runs
# the CPU batch (cpu1321.sh), the page specs, the three seed pages and the index. CPU only, one process at a time
# through fasth3-cpu. Gives up waiting after 90 minutes (exit 75).
set -eo pipefail
RC=${1:?chain rc file}
P=/home/smarton/fasth3/tt-metal; T=$P/tt-project/t1321; cd $P
OUT=/home/smarton/fasth3/private/lx-frame0-pin; PIC=/home/smarton/fasth3/data/t1321/frames/ex4-first.png
PY="tt-project/harness/bin/fasth3-cpu python_env/bin/python -I -B"
n=0
while [ ! -s "$RC" ]; do
    n=$((n + 1)); [ $n -le 180 ] || { echo "AFTER1321 the chain has not ended after 90 minutes"; exit 75; }
    sleep 30
done
echo "AFTER1321 chain ended rc=$(cat $RC) at $(TZ=America/Los_Angeles date '+%H:%M PST')"
tail -4 $T/v13.results 2>/dev/null | cut -c1-300 || true
ttp note "task 1321: device chain ended (rc $(cat $RC | tr -d '\n')); CPU exports, rows and pages of the seeds that have frames start now" || true
$T/cpu1321.sh
python3 -I -B $T/mkpage1321.py specs
for s in 44 42 43; do
    [ -e $T/PAGE3-s$s.json ] || continue
    $PY $T/lx1321.py page $OUT/page3/s$s $PIC $T/PAGE3-s$s.json
done
for f in tables3.txt decide3.txt check-perframe3.txt same-s44.txt rows3.jsonl; do
    [ -e $T/$f ] && { cp $T/$f $OUT/$f.tmp; mv $OUT/$f.tmp $OUT/$f; }
done
python3 -I -B $T/mkpage1321.py index
ttp note "task 1321: CPU batch done (exports, rows, tables, decisions, pages under $OUT/page3); the read and the answer are next" || true
echo "AFTER1321 done at $(TZ=America/Los_Angeles date '+%H:%M PST')"
