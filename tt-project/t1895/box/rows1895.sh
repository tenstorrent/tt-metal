#!/bin/bash
# rows1895.sh SCENE [SCENE ...]: task 1895's flicker and pulse rows on yyz2-d30u08's host CPUs (no device, no model).
# Per scene and seed: acc1895.py pair on the lossless frames of the dense twin (d5) and the arm (d0) and on the
# mp4 each job delivered, against the frozen RULE.json. Writes t1895/rows/<scene>-s<seed>.json and rows.log.
# Also the pair's identity lines (same start noise, different frames). Start at nice 19.
T=/mnt/raid/smarton/fasth3-d30u08; K=$T/t1895; PY="$T/venv/bin/python -I"
mkdir -p $K/rows
for sc in "$@"; do
  O=$K/out/t1895$sc-served
  for s in 45 46; do
    d=t1895$sc-served-${sc}s-n243-f6-e-s$s-d5; a=t1895$sc-served-${sc}s-n243-f6-e-s$s-d0
    for f in $O/frames/$d.yuv $O/frames/$a.yuv $O/$d.mp4 $O/$a.mp4 $O/$d.json $O/$a.json; do [ -s $f ] || { echo "ROWS1895 $sc-s$s PENDING: no ${f#$K/}"; continue 2; }; done
    echo "IDENT1895 $sc-s$s noise D $(grep -o '"noise_sha256": *"[0-9a-f]*"' $O/$d.json | grep -o '[0-9a-f]\{64\}' | head -n 1) A $(grep -o '"noise_sha256": *"[0-9a-f]*"' $O/$a.json | grep -o '[0-9a-f]\{64\}' | head -n 1) frames D $(grep -o '"frames_sha256": *"[0-9a-f]*"' $O/$d.json | grep -o '[0-9a-f]\{64\}' | head -n 1) A $(grep -o '"frames_sha256": *"[0-9a-f]*"' $O/$a.json | grep -o '[0-9a-f]\{64\}' | head -n 1)"
    sha256sum $O/$d.mp4 $O/$a.mp4
    $PY $K/acc1895.py pair $sc-s$s $O/frames/$d.yuv $O/frames/$a.yuv $O/$d.mp4 $O/$a.mp4 $K/rows/$sc-s$s.json $K/RULE.json || echo "ROWS1895 $sc-s$s FAILED rc $?"
  done
done
echo "ROWS1895-DONE $(date -u +%FT%TZ) load $(cut -d' ' -f1 /proc/loadavg)"
