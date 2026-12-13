#!/usr/bin/env bash
# task 1736, project host: the order of the 00:05 PST update (message id 5143). FIRST the first+last job e (stock and
# the author's setting, seeds 42 and 43 from the same noise; seed 44 is in job b) and its rule table on seeds 44, 42,
# 43; then the tau 1.0 text table; VBench lists run beside (fasth3-score only). Run detached; markers FL1736_<STEP>.
# A run again resumes: job e's clips are kept on the box (a re-sent job renders only missing clips), the rows jobs adopt.
set -u
P=/home/smarton/fasth3/tt-metal/tt-project; T=$P/t1736; D=/home/smarton/fasth3/data/flash-sol
LOOK=/home/smarton/fasth3/private/flash-sol; PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
FL=ex4s-n243-f6-e
say() { echo "$(TZ=America/Los_Angeles date '+%H:%M:%S PST') fl1736: $*"; }
cd /home/smarton/fasth3/tt-metal || exit 2
rc=75; for try in 1 2 3; do
  bash $T/send1736.sh e 570 stock=w$FL-s44-r3,$FL-s42,$FL-s43 sol6=w$FL-s44-r3,$FL-s42,$FL-s43 > $D/post/fl-job-e-$try.out 2>&1; rc=$?
  [ $rc -eq 75 ] || break
done; say "FL1736_JOB_E rc=$rc"
[ $rc -eq 0 ] || { say "FL1736_TABLE_FL rc=$rc: no job e, no table"; say "FL1736_END rc=$rc"; exit $rc; }
bash $T/fetch1736.sh stock sol6 > $D/post/fl-fetch-e.out 2>&1; say "FL1736_FETCH_E rc=$?"
python3 -I $T/rows1736.py > $D/post/after-rows-e.txt 2>&1; say "FL1736_SECONDS_E rc=$?"
PIC1736_NOVB=1 bash $T/pic1736.sh sol6 $FL > $D/post/fl-pic-sol6-fl.out 2>&1; r=$?
say "FL1736_TABLE_FL rc=$r: $(grep -m1 'PIC1736_RULE' $D/post/fl-pic-sol6-fl.out | cut -c1-220)"
L=$D/post/vb/vb-list-fl1736-sol6-$FL.txt; vb=
if [ -s "$L" ]; then ( $P/harness/bin/fasth3-score --list "$L" > $D/post/fl-vb-sol6-fl.out 2>&1; say "FL1736_VB_FL rc=$?" ) & vb=$!; fi
for s in 42 43; do $P/harness/bin/fasth3-cpu bash $T/pairfl1736.sh sol6 $FL $s "Sol on all 6 forwards, tau 1.25" pair-A-stock-vs-S-sol-all-6-first-last-s$s > $D/post/fl-pair-$s.out 2>&1; say "pair first+last s$s rc=$?"; done
python3 -I $T/look1736.py > $D/post/fl-look.out 2>&1; say "FL1736_LOOK rc=$?: $(tail -n 1 $D/post/fl-look.out | cut -c1-160)"
$P/harness/bin/fasth3-cpu $PY -I $T/where1736.py S-sol-all-6 first-last > $D/post/fl-where-S-fl.out 2>&1; say "where S first+last rc=$?"
say "FL1736_FL_END"
PIC1736_NOVB=1 bash $T/pic1736.sh sol6t10 > $D/post/fl-pic-sol6t10.out 2>&1; say "FL1736_TABLE_T10 rc=$?: $(grep -m1 'PIC1736_RULE' $D/post/fl-pic-sol6t10.out | cut -c1-220)"
python3 -I $T/look1736.py > $D/post/fl-look2.out 2>&1
for l in D T; do f=$(ls $LOOK/clips/$l-*-text-s42.mp4 2> /dev/null | head -n 1); [ -n "$f" ] || continue
  $P/harness/bin/fasth3-cpu $PY -I $T/where1736.py "$(basename "$f" -text-s42.mp4)" > $D/post/fl-where-$l.out 2>&1; say "where $l rc=$?"; done
say "FL1736_TABLES_END"
[ -z "$vb" ] || wait "$vb"
L=$D/post/vb/vb-list-fl1736-sol6t10.txt
[ ! -s "$L" ] || { $P/harness/bin/fasth3-score --list "$L" > $D/post/fl-vb-sol6t10.out 2>&1; say "FL1736_VB_T10 rc=$?"; }
say "FL1736_END rc=0"
