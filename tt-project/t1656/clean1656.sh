#!/bin/sh
# Task 1656 clean-up of lane yyz2-d30u08 (run it under `ttp lock yyz2-d30u08`, no device job):
# fetch the mp4 of the cheap-check clips to blx04, then remove this task's two folders on the lane
# (<lane folder>/t1656 through undo1656.sh, and the rows folder /mnt/raid/smarton/fasth3-t1656).
# Nothing is removed unless at least 15 mp4 arrived. Only FastH3's own t1656 files; no reset, no sudo.
set -eu
B=yyz2-d30u08; T=/mnt/raid/smarton/fasth3-d30u08; D=/home/smarton/fasth3/data/t1656/vid
mkdir -p "$D"
timeout 900 rsync -a --prune-empty-dirs --include='*/' --include='*.mp4' --exclude='*' \
  -e 'ssh -o BatchMode=yes -o ConnectTimeout=20' "$B:$T/t1656/out/" "$D/"
n=$(find "$D" -name '*.mp4' -size +100k | wc -l)
echo "fetched $n mp4 to $D"
[ "$n" -ge 15 ] || { echo "fewer than 15 mp4 fetched: nothing removed"; exit 3; }
"$(dirname "$0")/undo1656.sh" "$B"
ssh -o BatchMode=yes -o ConnectTimeout=20 "$B" "cd /mnt/raid/smarton && nice -n 19 ionice -c3 rm -rf fasth3-t1656 && echo 'removed /mnt/raid/smarton/fasth3-t1656'; ls -d fasth3-d30u08/t1656 fasth3-t1656 2>&1 | head -3; df -h /mnt/raid | tail -1"
echo "CLEAN1656 DONE"
