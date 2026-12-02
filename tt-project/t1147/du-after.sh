#!/bin/bash
# t1147: the closing du of the whole data folder (the one allowed at the end). One walk: bytes per first-level
# folder and the total, so the check's figure (du -sxBG = total rounded up to G) and a per-task table come from it.
T=/home/smarton/fasth3/tt-metal/tt-project/t1147
date +%s > $T/du-after.start
timeout 600 du -x -B1 -d1 /home/smarton/fasth3/data > $T/du-after.raw 2> $T/du-after.err; rc=$?
echo "rc=$rc end=$(date +%s)" >> $T/du-after.raw
tail -2 $T/du-after.raw | head -1 | awk '{printf "%dG\t%s\n", int(($1 + 2^30 - 1) / 2^30), $2}' > $T/du-after.txt
exit $rc
