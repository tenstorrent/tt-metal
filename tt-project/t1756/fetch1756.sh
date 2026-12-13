#!/bin/bash
# fetch1756.sh <man|woman> [clips]: with no second word, everything after a picture's device job but the clips
# (post1756.sh: rows read on the box, small files and sound arrays back, speaker measure). With `clips`: the mp4 files,
# one shared (cpu) hold of the lane host per label, each try again after a dropped route (about 120 KiB/s).
PIC=${1:?man or woman}; SUB=$2; D=/home/smarton/fasth3/data/voice-cardfile; BOX=yyz2-d30u08; T=/mnt/raid/smarton/fasth3-d30u08
[ -z "$SUB" ] && exec bash /home/smarton/fasth3/tt-metal/tt-project/t1756/post1756.sh $PIC
[ "$SUB" = clips ] || { echo "second word: clips or none"; exit 2; }
rc=0
for L in $PIC-v1t $PIC-card; do
  mkdir -p $D/out/$L/clips; ok=1
  for i in 1 2 3 4 5 6; do
    ttp lock --cpu --timeout 1500 $BOX -- rsync -a --partial --timeout=120 --exclude '*-part-*' -e "ssh -o BatchMode=yes -o ConnectTimeout=12" $BOX:$T/t1756/out/$L/clips/ $D/out/$L/clips/ && { ok=0; break; }
    sleep 20
  done
  [ $ok = 0 ] || rc=1
  echo "fetch1756: $L $(ls $D/out/$L/clips | grep -c '\.mp4$') clips here, rc $rc $(date '+%H:%M:%S %Z')"
done
echo "CLIPS END $PIC rc=$rc"
exit $rc
