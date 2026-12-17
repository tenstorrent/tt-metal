#!/bin/bash
# t2080 step C, ON blx04: pull the rows of the d26 decodes (small files) and write rowsC.txt from what is done.
set -u
C=/home/smarton/fasth3/data/t2080/c
rsync -a --timeout=120 -e "ssh -o BatchMode=yes -o ConnectTimeout=60" --include='*/' --include='rows.txt' --include='rows.json' \
  --include='y.npz' --include='progress.jsonl' --include='DONE' --exclude='*' yyz2-d26u08:/home/smarton/fasth3-t2080/out/ $C/out/ || echo "pull failed rc=$?" >&2
: > $C/rowsC.txt.tmp
for v in s0 s1 s2 u; do
  if [ -e $C/out/$v/DONE ]; then cat $C/out/$v/rows.txt >> $C/rowsC.txt.tmp; else echo "$v: not done ($(tail -n 1 $C/out/$v/progress.jsonl 2>/dev/null | cut -c1-160))" >> $C/rowsC.txt.tmp; fi
done
mv $C/rowsC.txt.tmp $C/rowsC.txt
grep -v "per frame" $C/rowsC.txt
