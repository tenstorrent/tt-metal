#!/bin/bash
# fetch1760.sh <label> ...: brings the clips (mp4, no warm-up clip) of the named labels back from yyz2-d30u08 under
# one cpu-only hold of the box lock (files only, no device). Prints CLIPS END.
set -uo pipefail
D=/home/smarton/fasth3/data/voice-cardfile; BOX=yyz2-d30u08; Q=/mnt/raid/smarton/fasth3-d30u08/t1756
if [ "${1:-}" != --held ]; then exec ttp lock --cpu --timeout 1500 $BOX -- "$0" --held "$@"; fi
shift; R=0
for L in "$@"; do
  mkdir -p $D/out/$L/clips
  rsync -a --partial --timeout=120 -e "ssh -o BatchMode=yes -o ConnectTimeout=12" --exclude 'w*' --include '*.mp4' --exclude '*' $BOX:$Q/out/$L/clips/ $D/out/$L/clips/ || R=$?
  echo "fetch $L: $(ls $D/out/$L/clips | grep -c mp4) clips rc $R $(date -u +%H:%M:%S) UTC"
done
echo "CLIPS END $* rc=$R"
exit $R
