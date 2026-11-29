#!/bin/bash
# t1022 wait probe (read only): exit 0 once arm A's check is on disk, or the post job ended; else 1.
#   probe1022.sh [A|S]   A (default): <out>/A.ready; S: <out>/score.S.rc
O=/home/smarton/fasth3/data/t1022/out/4dd5215c522c-first2; RUN=/home/smarton/fasth3/tt-metal/tt-project/state/runs/3673
D=$(cd "$(dirname "$0")" && pwd)
f=$O/A.ready; [ "${1:-A}" = S ] && f=$O/score.S.rc
if [ -e "$f" ] || [ -e $RUN/post1022.rc ]; then echo "t1022: ${1:-A} is on disk (or the post job ended: $(cat $RUN/post1022.rc 2>/dev/null))"; exit 0; fi
echo "t1022: waits for $f; chain: $(tail -1 "$D/chain1022first2.log" 2>/dev/null | cut -c1-160)"; exit 1
