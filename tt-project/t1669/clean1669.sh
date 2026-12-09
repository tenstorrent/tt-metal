#!/bin/sh
# Task 1669 clean-up of lane yyz2-d30u08 (run it under `ttp lock yyz2-d30u08`, no device job):
# fetch the mp4 of the cheap-check clips to blx04, then remove this task's two folders on the lane
# (<lane folder>/t1669 through undo1669.sh, and the rows folder /mnt/raid/smarton/fasth3-t1669).
# Nothing is removed unless at least 6 mp4 arrived (the three seeds of both arms). The factored to_qkv leaf this
# task built in the lane's weight cache goes too: nothing landed (the ledger entry's undo). Only FastH3's own t1669 files; no reset, no sudo.
set -eu
B=yyz2-d30u08; T=/mnt/raid/smarton/fasth3-d30u08; D=/home/smarton/fasth3/data/t1669/vid
mkdir -p "$D"
timeout 900 rsync -a --prune-empty-dirs --include='*/' --include='*.mp4' --exclude='*' \
  -e 'ssh -o BatchMode=yes -o ConnectTimeout=20' "$B:$T/t1669/out/" "$D/"
n=$(find "$D" -name '*.mp4' -size +100k | wc -l)
echo "fetched $n mp4 to $D"
[ "$n" -ge 6 ] || { echo "fewer than 6 mp4 fetched: nothing removed"; exit 3; }
for a in fl1669a-base fl1669a-qkv; do
  [ "$(find "$D/$a" -maxdepth 1 -name '*.mp4' -size +100k | wc -l)" -ge 3 ] || { echo "fewer than 3 mp4 of $a: nothing removed"; exit 3; }
done
"$(dirname "$0")/undo1669.sh" "$B"
ssh -o BatchMode=yes -o ConnectTimeout=20 "$B" "cd $T && nice -n 19 find cache/dit -maxdepth 3 -name '*_factored_204a9518' -exec rm -rf {} + && echo 'removed the factored leaf'"
ssh -o BatchMode=yes -o ConnectTimeout=20 "$B" "cd /mnt/raid/smarton && nice -n 19 ionice -c3 rm -rf fasth3-t1669 && echo 'removed /mnt/raid/smarton/fasth3-t1669'; ls -d fasth3-d30u08/t1669 fasth3-t1669 2>&1 | head -3; df -h /mnt/raid | tail -1"
echo "CLEAN1669 DONE"
