#!/bin/bash
# boxread1756.sh <man|woman>: runs ON yyz2-d30u08 (started detached by post1756.sh inside its shared hold of the box, so
# a dropped route does not end it): picture and sound-quality rows of the picture's two labels at nice 19 with the box
# venv (python -I), the seed-44 sheets and the background-stability pairs. Ends by writing read/done-<pic>.
PIC=${1:?man|woman}; T=/mnt/raid/smarton/fasth3-d30u08; Q=$T/t1756
PY="nice -n 19 $T/venv/bin/python -I $Q/read1756.py"; TOOLS=$Q/tree-3dba04a274bc/models/tt_dit/tests/models/ltx/tools
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
mkdir -p $Q/read $Q/cwd; cd $Q/cwd || exit 1
exec 9> $Q/read/boxread-$PIC.lock; flock -n 9 || { echo "boxread $PIC: already running"; exit 0; }
rm -f $Q/read/done-$PIC; rc=0
for L in v1t card; do
  $PY clips $TOOLS $Q/out/$PIC-$L $Q/in-$PIC/first.jpg $Q/in-$PIC/last.jpg $PIC $Q/read/pic-$PIC-$L.jsonl $Q/read/stills-$PIC-$L > $Q/read/pic-$PIC-$L.log 2>&1 || rc=1
done
$PY sheet $Q/read/stills-$PIC-v1t $Q/read/stills-$PIC-card $Q/read/sheets-$PIC > $Q/read/sheet-$PIC.log 2>&1 || rc=1
$PY bg $TOOLS $Q/out/$PIC-v1t $Q/out/$PIC-card $Q/read/bg-$PIC.jsonl > $Q/read/bg-$PIC.log 2>&1 || rc=1
echo "rc=$rc rows $(cat $Q/read/pic-$PIC-v1t.jsonl 2> /dev/null | wc -l) $(cat $Q/read/pic-$PIC-card.jsonl 2> /dev/null | wc -l) bg $(cat $Q/read/bg-$PIC.jsonl 2> /dev/null | wc -l) $(date '+%H:%M:%S %Z')" > $Q/read/done-$PIC
