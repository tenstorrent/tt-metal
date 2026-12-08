#!/bin/bash
# READY1482
# post1482.sh <label>: colour rows (sat1449.py) of every clip and extra decode of that label that has none yet.
# CPU only; the chain runs it through harness/bin/fasth3-cpu after each job. Rows go to
# /home/smarton/fasth3/data/t1482/rows/dev-<label>.{txt,jsonl}.
set -o pipefail
LABEL=${1:?label}; D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1482; O=$R/out/$LABEL
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
mkdir -p $R/rows
for y in $O/*.yuv; do
  [ -e "$y" ] || continue
  grep -qF "\"$y\"" $R/rows/dev-$LABEL.jsonl 2>/dev/null && continue
  case $y in *-ex2*) pic=$R/frames/ex2-first.png ;; *) pic=$R/frames/ex4-first.png ;; esac
  SAT_JSONL=$R/rows/dev-$LABEL.jsonl $PY -I $D/sat1449.py $pic $y >> $R/rows/dev-$LABEL.txt 2>&1 || echo "post1482: $y failed" >> $R/rows/dev-$LABEL.txt
done
echo "post1482 $LABEL: $(grep -c . $R/rows/dev-$LABEL.jsonl 2>/dev/null) rows"
