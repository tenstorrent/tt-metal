#!/bin/bash
# boxread1760.sh <key> <pic> <label A> [<label B>]: runs ON yyz2-d30u08 (started detached by post1760.sh inside its
# shared hold of the box): task 1756's boxread1756.sh with the labels as arguments and read1760.py (pier windows, the
# 100-140 luma mean, the luma fit). Picture and sound-quality rows of each label that has none yet, then, with two
# labels, the sheets and the background-stability pairs of A (left) against B. Ends by writing read/done-<key>.
KEY=${1:?key}; PIC=${2:?pic}; A=${3:?label}; B=${4:-}; T=/mnt/raid/smarton/fasth3-d30u08; Q=$T/t1756
PY="nice -n 19 $T/venv/bin/python -I $Q/read1760.py"; TOOLS=$Q/tree-3dba04a274bc/models/tt_dit/tests/models/ltx/tools
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
mkdir -p $Q/read $Q/cwd; cd $Q/cwd || exit 1
exec 9> $Q/read/boxread-$KEY.lock; flock -n 9 || { echo "boxread $KEY: already running"; exit 0; }
rm -f $Q/read/done-$KEY; rc=0
for L in $A $B; do
  [ -s $Q/read/pic-$L.jsonl ] && [ -d $Q/read/stills-$L ] && [ "$(cat $Q/read/pic-$L.jsonl | wc -l)" -ge "$(ls $Q/out/$L/clips | grep -c '\.mp4$')" ] && continue
  $PY clips $TOOLS $Q/out/$L $Q/in-$PIC/first.jpg $Q/in-$PIC/last.jpg $PIC $Q/read/pic-$L.jsonl $Q/read/stills-$L > $Q/read/pic-$L.log 2>&1 || rc=1
done
if [ -n "$B" ]; then
  $PY sheet $Q/read/stills-$A $Q/read/stills-$B $Q/read/sheets-$KEY > $Q/read/sheet-$KEY.log 2>&1 || rc=1
  $PY bg $TOOLS $Q/out/$A $Q/out/$B $Q/read/bg-$KEY.jsonl > $Q/read/bg-$KEY.log 2>&1 || rc=1
fi
echo "rc=$rc rows $(cat $Q/read/pic-$A.jsonl 2> /dev/null | wc -l) $([ -n "$B" ] && cat $Q/read/pic-$B.jsonl 2> /dev/null | wc -l) bg $(cat $Q/read/bg-$KEY.jsonl 2> /dev/null | wc -l) $(date '+%H:%M:%S %Z')" > $Q/read/done-$KEY
