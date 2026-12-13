#!/usr/bin/env bash
# task 1736, project host: what follows job d, in the order asked. Rule tables first (no VBench until all are in), then
# the first+last job e, then VBench. Run detached; marker lines AFTER1736_<STEP> rc=. A run again resumes (each step adopts).
set -u
P=/home/smarton/fasth3/tt-metal/tt-project; T=$P/t1736; D=/home/smarton/fasth3/data/flash-sol; R=${1:?run folder of job1736d and pic1736d1}
LOOK=/home/smarton/fasth3/private/flash-sol; PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
FL=ex4s-n243-f6-e
say() { echo "$(TZ=America/Los_Angeles date '+%H:%M:%S PST') after1736: $*"; }
cd /home/smarton/fasth3/tt-metal || exit 2
i=0; until [ -s "$R/job1736d.rc" ] || [ $i -ge 30 ]; do sleep 30; i=$((i + 1)); done
say "AFTER1736_JOB_D rc=$(cat "$R/job1736d.rc" 2> /dev/null || echo none)"
bash $T/fetch1736.sh stock sol6t10 sol6lofi > $D/post/after-fetch-d.out 2>&1; say "AFTER1736_FETCH_D rc=$?"
python3 -I $T/rows1736.py > $D/post/after-rows-d.txt 2>&1; say "AFTER1736_SECONDS_D rc=$?"
# one rows job at a time on the lane box: the first-forward-dense chain (pic1736d1) goes first
i=0; until grep -q "PIC1736_RULE rc=\|PIC1736_ROWS rc=[1-9]" "$R/pic1736d1.log" 2> /dev/null || [ -s "$R/pic1736d1.rc" ] || [ $i -ge 90 ]; do sleep 30; i=$((i + 1)); done
say "AFTER1736_PIC_D: $(grep -m1 'PIC1736_RULE' "$R/pic1736d1.log" | cut -c1-220)"
for a in sol6t10 sol6lofi; do PIC1736_NOVB=1 bash $T/pic1736.sh $a > $D/post/after-pic-$a.out 2>&1; say "AFTER1736_PIC_$a rc=$?: $(grep -m1 'PIC1736_RULE' $D/post/after-pic-$a.out | cut -c1-220)"; done
rc=75; for try in 1 2; do
  bash $T/send1736.sh e 570 stock=w$FL-s44-r3,$FL-s42,$FL-s43 sol6=w$FL-s44-r3,$FL-s42,$FL-s43 > $D/post/after-job-e-$try.out 2>&1; rc=$?
  [ $rc -eq 75 ] || break
done; say "AFTER1736_JOB_E rc=$rc"
if [ $rc -eq 0 ]; then
  bash $T/fetch1736.sh stock sol6 > $D/post/after-fetch-e.out 2>&1; say "AFTER1736_FETCH_E rc=$?"
  python3 -I $T/rows1736.py > $D/post/after-rows-e.txt 2>&1
  PIC1736_NOVB=1 bash $T/pic1736.sh sol6 $FL > $D/post/after-pic-sol6-fl.out 2>&1; say "AFTER1736_PIC_FL rc=$?: $(grep -m1 'PIC1736_RULE' $D/post/after-pic-sol6-fl.out | cut -c1-220)"
  for s in 42 43; do $P/harness/bin/fasth3-cpu bash $T/pairfl1736.sh sol6 $FL $s "Sol on all 6 forwards, tau 1.25" pair-A-stock-vs-S-sol-all-6-first-last-s$s > $D/post/after-pair-$s.out 2>&1; say "pair first+last s$s rc=$?"; done
fi
python3 -I $T/look1736.py > $D/post/after-look.out 2>&1; say "AFTER1736_LOOK rc=$?: $(tail -n 1 $D/post/after-look.out | cut -c1-160)"
for l in D T L; do f=$(ls $LOOK/clips/$l-*-text-s42.mp4 2> /dev/null | head -n 1); [ -n "$f" ] || continue
  $P/harness/bin/fasth3-cpu $PY -I $T/where1736.py "$(basename "$f" -text-s42.mp4)" > $D/post/after-where-$l.out 2>&1; say "where $l rc=$?"; done
$P/harness/bin/fasth3-cpu $PY -I $T/where1736.py S-sol-all-6 first-last > $D/post/after-where-S-fl.out 2>&1; say "where S first+last rc=$?"
say "AFTER1736_TABLES_END"
for a in sol6t10 sol6lofi; do bash $T/pic1736.sh $a > $D/post/after-vb-$a.out 2>&1; say "AFTER1736_VB_$a rc=$?: $(grep -m1 'PIC1736_VB' $D/post/after-vb-$a.out | cut -c1-160)"; done
[ $rc -ne 0 ] || { bash $T/pic1736.sh sol6 $FL > $D/post/after-vb-sol6-fl.out 2>&1; say "AFTER1736_VB_FL rc=$?: $(grep -m1 'PIC1736_VB' $D/post/after-vb-sol6-fl.out | cut -c1-160)"; }
say "AFTER1736_END rc=0"
