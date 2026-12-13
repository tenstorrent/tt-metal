#!/bin/bash
# post1739.sh: waits for refl1739.sh (run 6952) to end, then on the project host's CPUs through fasth3-cpu:
# line C of Flash text by the rule's own reference (this task's HyperFlow 8 text clip of the same seed), the own
# still area of the Flash stock and arm clips at seeds 45-47, ROWS.txt again and judge1739.py > JUDGE.txt.
# No device, no box. Ends with chainF/POST_DONE.
set -u
R=/home/smarton/fasth3/tt-metal; P=$R/tt-project; D=/home/smarton/fasth3/data/t1739; M=$D/measures; E=$D/enc
PY=$R/python_env/bin/python; CPU=$P/harness/bin/fasth3-cpu; B=$P/t990/bgstab.py
now() { TZ=America/Los_Angeles date '+%H:%M:%S PST'; }
RC=$P/state/runs/6952/refl1739.rc
n=0; while [ ! -e $RC ]; do n=$((n+1)); [ $n -gt 400 ] && break; sleep 30; done
exec >> $D/chainF/post.log 2>&1
echo "$(now) post1739 starts (refl rc $(cat $RC 2>/dev/null))"
: > $M/bg-flt.pairs
for s in 45 46 47; do
  ref=$E/t1739hf-served-hmos-n243-f8-t-s$s.mp4; arm=$E/t1739fl-served-mos-n243-f6-t-s$s.mp4
  [ -s $ref ] && [ -s $arm ] && echo "flt-s$s $ref $arm" >> $M/bg-flt.pairs
done
if [ -s $M/bg-flt.pairs ] && [ ! -s $M/bg-flt.jsonl ]; then
  $CPU $PY $B --pairs $M/bg-flt.pairs --out $M/bg-flt.tmp --viz $D/bgviz > $M/bg-flt.log 2>&1 && mv $M/bg-flt.tmp $M/bg-flt.jsonl
  echo "$(now) bgstab pairs flt rc $?"
fi
for a in fl fa; do
  for s in 45 46 47; do
    c=$E/t1739$a-served-mos-n243-f6-t-s$s.mp4; [ -s $c ] || continue
    o=$M/bg-one-$a-t-s$s; [ -s $o.jsonl ] && continue
    $CPU $PY $B --one $c --out $o.jsonl --viz $D/bgviz > $o.log 2>&1; echo "$(now) bgstab one $a s$s rc $?"
  done
done
python3 -I $P/t1739/table1739.py > $M/ROWS.txt 2>&1
$PY -I $P/t1739/judge1739.py > $D/JUDGE.txt 2> $D/JUDGE.err; echo "$(now) judge rc $?"
now > $D/chainF/POST_DONE
