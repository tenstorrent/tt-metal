#!/bin/bash
# boxread1785.sh <lx|hf>: runs ON yyz2-d30u08 (CPU only, nice 19, 4 threads; started by post1785.sh inside a shared CPU
# hold of the box): the picture, raw-frame (R3) and sound rows of the cell's two processes with read1785.py, the
# reference clip's stills and sound (lx), and the subject sheet. Ends by writing read/done-<model>.
M=${1:?lx or hf}; T=/mnt/raid/smarton/fasth3-d30u08; Q=$T/t1785; W=$T/tree-b5fe2096ada7; FR=$T/in/frames
PY="nice -n 19 $T/venv/bin/python -I $T/in/t1785/read1785.py"; TOOLS=$W/models/tt_dit/tests/models/ltx/tools
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
case $M in
  lx) A=lx-vid; TITLE="LightX2V, first + last hedgehog pictures: twin against the cell with a video clip as reference" ;;
  hf) A=hf-va; TITLE="HyperFlow, first + last hedgehog pictures: twin against the cell with voice A as reference" ;;
  *) echo "lx or hf"; exit 2 ;;
esac
[ "$(hostname -s)" = bh-glx-803-d30u08 ] || { echo "not yyz2-d30u08"; exit 2; }
mkdir -p $Q/read $Q/cwd; cd $Q/cwd || exit 1
exec 8> $Q/read/boxread-$M.lock; flock -n 8 || { echo "boxread $M: already running"; exit 0; }
rm -f $Q/read/done-$M; rc=0
for L in $A-ref $A-fl; do
  [ -e $Q/out/$L/done ] || { echo "$L: not done"; rc=1; continue; }
  $PY clips $TOOLS $Q/out/$L $FR/ex4-first.png $FR/ex4-last.png $Q/read/pic-$L.jsonl $Q/read/stills-$L > $Q/read/pic-$L.log 2>&1 || rc=1
done
REF=-
if [ $M = lx ]; then
  $PY refvid $T/t1761da/out/lx-v3-ref/clips/va-s42.mp4 18 73 $Q/read/ref > $Q/read/ref.log 2>&1 || rc=1; REF=$Q/read/ref
fi
$PY sheet "$TITLE" $FR/ex4-first.png $FR/ex4-last.png $REF $Q/read/stills-$A-fl $Q/read/stills-$A-ref $Q/read/sheet-$M.jpg > $Q/read/sheet-$M.log 2>&1 || rc=1
echo "rc=$rc rows $(cat $Q/read/pic-$A-ref.jsonl 2> /dev/null | wc -l) $(cat $Q/read/pic-$A-fl.jsonl 2> /dev/null | wc -l) $(date '+%H:%M:%S %Z')" > $Q/read/done-$M
cat $Q/read/done-$M; [ $rc = 0 ] || tail -n 6 $Q/read/pic-$A-ref.log $Q/read/pic-$A-fl.log $Q/read/sheet-$M.log 2> /dev/null | cut -c1-300
exit $rc
