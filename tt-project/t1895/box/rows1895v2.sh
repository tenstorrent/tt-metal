#!/bin/bash
# rows1895v2.sh SCENE [SCENE ...]: task 1895's flicker F and pulse P rows by the corrected rule (RULE-v2.json,
# acc1895v2.py) on yyz2-d30u08's host CPUs (no device, no model). Per scene and seed: the lossless frames of the
# dense twin (d5) and of the arm (d0) and the mp4 each job delivered. Writes t1895/rows-v2/<scene>-s<seed>.json
# and .txt. rows1895.sh (first rule, acc1895.py, RULE.json) stays as it is and writes t1895/rows/. Start at nice 19.
T=/mnt/raid/smarton/fasth3-d30u08; K=$T/t1895; PY="$T/venv/bin/python -I"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
mkdir -p $K/rows-v2
echo "RULE-v2 sha256 $(sha256sum $K/RULE-v2.json | cut -c1-64) tool $(sha256sum $K/acc1895v2.py | cut -c1-64)"
for sc in "$@"; do
  O=$K/out/t1895$sc-served
  for s in 45 46; do
    d=t1895$sc-served-${sc}s-n243-f6-e-s$s-d5; a=t1895$sc-served-${sc}s-n243-f6-e-s$s-d0
    for f in $O/frames/$d.yuv $O/frames/$a.yuv $O/$d.mp4 $O/$a.mp4; do [ -s $f ] || { echo "ROWS1895V2 $sc-s$s PENDING: no ${f#$K/}"; continue 2; }; done
    $PY $K/acc1895v2.py pair $sc-s$s $O/frames/$d.yuv $O/frames/$a.yuv $O/$d.mp4 $O/$a.mp4 $K/rows-v2/$sc-s$s.json $K/RULE-v2.json > $K/rows-v2/$sc-s$s.txt 2>&1 || echo "ROWS1895V2 $sc-s$s FAILED rc $?"
    cat $K/rows-v2/$sc-s$s.txt
  done
done
echo "ROWS1895V2-DONE $(date -u +%FT%TZ) load $(cut -d' ' -f1 /proc/loadavg)"
