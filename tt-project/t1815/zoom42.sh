#!/bin/bash
# t1815: the two windows of the seed-42 first + last pair at native size with shift numbers (zoom42.py),
# made on the host CPUs of yyz2-d30u08 at nice 19 under one hold of the cpu-only lock; the jpg comes back on stdout.
R=/home/smarton/fasth3/tt-metal; T=/mnt/raid/smarton/fasth3-d30u08; X=$T/t1815; E=$X/enc23/t1815-served-ex4s-n243-f4-e
D=/home/smarton/fasth3/data/flash-4step-twothirds
[ "$(date +%s)" -lt "$(date -d '2026-12-13 20:35 PST' +%s)" ] || { echo "ZOOM42 past 20:35 PST: not started"; exit 7; }
cd $R && ttp lock --cpu --timeout 600 yyz2-d30u08 -- ssh -o BatchMode=yes -o ConnectTimeout=20 yyz2-d30u08 \
  "[ -e $T/READY ] && [ ! -e $T/HOLD ] || exit 75; timeout 180 nice -n 19 ionice -c3 $T/venv/bin/python -I - $E-s42-d3-crf23.mp4 $E-s42-d3-r-crf23.mp4" \
  < $R/tt-project/t1815/zoom42.py > $D/pairs/zoom-firstlast-s42.jpg.tmp 2> $D/post/zoom42.err; rc=$?
[ $rc = 0 ] && mv $D/pairs/zoom-firstlast-s42.jpg.tmp $D/pairs/zoom-firstlast-s42.jpg
echo "ZOOM42 DONE rc=$rc"; exit $rc
