#!/bin/bash
# Task 1488, CPU only: waits for chain1488d.sh's result file (the 15 s spread arm ld15, blx04 job of label flashld15),
# then computes the picture rows of the two dense arms without the floor, LD15 (rung 113664) against OFF15 (rung
# 120320), with qual1488.sh (one fasth3-cpu process at a time). Rule addendum 2's spread per line is the absolute
# difference of the two arms' three-seed means; the reader takes it from the table. Exit 3: the arm kept no timed clip.
#   ttp detach post1488d --idle-ok "waits on the blx04 broker job of chain1488d, then CPU picture rows" -- bash tt-project/t1488/post1488d.sh
set -u
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1488
until [ "$(tail -1 $R/RESULT15S.txt 2>/dev/null)" = "CHAIN1488D DONE" ]; do sleep 30; done
cat $R/RESULT15S.txt; cat $R/out/flashld15/load.txt 2>/dev/null
n=$(ls $R/out/flashld15/flashld15-ex4s-n362-f6-e-s*.mp4 2>/dev/null | wc -l)
echo "post1488d: $n timed clips of flashld15 $(TZ=America/Los_Angeles date '+%H:%M PST')"
[ "$n" -ge 1 ] || exit 3
QUAL_ONLY='ex4s-n362-f6-e-*' bash $D/qual1488.sh flashld15 flashoff15 n362
