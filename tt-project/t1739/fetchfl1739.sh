#!/bin/bash
# task 1739 (copy of t1736/fetch1736.sh): fetch the exported mp4s (and records) of the named arms from the lane folder; read only on the box.
# usage: fetchfl1739.sh <arm> [<arm> ...]     e.g. fetchfl1739.sh stock sol6
set -u
D=/home/smarton/fasth3/data/t1739/flash
T=/mnt/raid/smarton/fasth3-d35u02
rc=0
for arm in "$@"; do
  lab=fl1739-$arm
  mkdir -p "$D/out/$lab"
  timeout 280 rsync -a --bwlimit=20000 -e "ssh -o BatchMode=yes -o ConnectTimeout=12" \
    --include="$lab-*.mp4" --include="$lab-*.json" --include="sol1736.jsonl" --exclude="*" \
    "yyz2-d35u02:$T/out/$lab/" "$D/out/$lab/" || rc=1
  echo "FETCH1739 $lab rc=$rc $(ls "$D/out/$lab" | grep -c '\.mp4$') mp4"
done
exit $rc
