#!/bin/bash
# t1815: where in the clip the window flicker of the seed-42 first + last arm sits (per 24-frame block) and whether the
# window's content moves (mean |frame - frame 24|): flicker on a still window or motion through it. Host CPUs of
# yyz2-d30u08 at nice 19, one hold of the cpu-only lock; read on the crf-23 copies the flicker row uses.
R=/home/smarton/fasth3/tt-metal; T=/mnt/raid/smarton/fasth3-d30u08; X=$T/t1815; E=$X/enc23/t1815-served-ex4s-n243-f4-e
D=/home/smarton/fasth3/data/flash-4step-twothirds
[ "$(date +%s)" -lt "$(date -d '2026-12-13 20:35 PST' +%s)" ] || { echo "FL42 past 20:35 PST: not started"; exit 7; }
cd $R && ttp lock --cpu --timeout 900 yyz2-d30u08 -- ssh -o BatchMode=yes -o ConnectTimeout=20 yyz2-d30u08 \
  "[ -e $T/READY ] && [ ! -e $T/HOLD ] || exit 75; timeout 300 nice -n 19 ionice -c3 $T/venv/bin/python -I - twin42 $E-s42-d3-crf23.mp4 arm42 $E-s42-d3-r-crf23.mp4 twin43 $E-s43-d3-crf23.mp4 arm43 $E-s43-d3-r-crf23.mp4" \
  < $R/tt-project/t1815/fl42.py > $D/rows-box/fl42.txt 2> $D/post/fl42.err; rc=$?
echo "FL42 DONE rc=$rc"; exit $rc
