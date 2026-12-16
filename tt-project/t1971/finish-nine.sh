#!/bin/bash
# finish-nine.sh: the mechanical reads of the nine-seed cells of task 1971, once the readers of jobs 147 (j14)
# and 154 (j16) and the device scoring list have ended. Writes one digest, read/digest-nine.txt; judges no look.
# Safe to rerun. Run from the project root: bash tt-project/t1971/finish-nine.sh
D=/home/smarton/fasth3/data/t1971
T=/home/smarton/fasth3/tt-metal/tt-project/t1971
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
G=$D/read/digest-nine.txt
{
echo "digest-nine $(TZ=America/Los_Angeles date '+%H:%M:%S PST')"
for c in fl6 fl5p4 st5p4 st10p4 tx10p4; do
  n=${c}n; j=j14; [ $c = fl5p4 ] && j=j16
  echo "== $c: rows of seeds 45-50 $([ -s $D/read/$n/rows-$n.jsonl ] && echo present || echo MISSING); VB lines $(grep -l '^VB ' $D/score/$j-$n-*.log 2>/dev/null | wc -l) of 12, device backend $(grep -l '"backend": "device"' $D/score/$j-$n-*.log 2>/dev/null | wc -l)"
  [ -s $D/read/$n/rows-$n.jsonl ] || continue
  $PY $T/judge1971.py $n > $D/read/$n/judge-$n.txt 2>&1
  $PY $T/nine1971.py $c 2>&1 | cut -c1-400
  $PY $T/overbar1971.py $c $n 2>&1 | cut -c1-400
  grep -n "consistency\|smoothness\|dynamic\|imaging\|loudness\|clipping\|^MISSES" $D/read/$n/judge-$n.txt | cut -c1-420
done
for j in j14 j16; do
  $PY $T/secs1971.py $D/out/$j/clips.jsonl > $D/read/secs-$j.txt 2>&1; echo "== seconds $j"; cut -c1-300 $D/read/secs-$j.txt | head -n 30
done
echo "== CPU rescore rows"; $PY $T/cpurows1971.py 2>&1 | cut -c1-330
} > $G.new 2>&1
mv $G.new $G
wc -l $G
