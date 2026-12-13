#!/bin/bash
# post1756.sh <man|woman>: after a picture's device job. One shared (cpu) hold of the lane host: the picture and
# sound-quality rows are read on the box (boxread1756.sh, detached there) while the small files and the sound arrays
# come back (the link runs at about 120 KiB/s and drops now and then: every remote step retries). Then, with no hold,
# the speaker measure on yyz2-c31u02 (spk1756.sh). The clips come by fetch1756.sh <pic> clips.
# Run as: ttp detach --step none --idle-ok "cpu read on the lane host, slow link" t1756post-<pic> -- bash post1756.sh <pic>
PIC=${1:?man|woman}; P=/home/smarton/fasth3/tt-metal/tt-project; BOX=yyz2-d30u08
T=/mnt/raid/smarton/fasth3-d30u08; Q=$T/t1756; D=/home/smarton/fasth3/data/voice-cardfile
S="ssh -o BatchMode=yes -o ConnectTimeout=12"
try() { local i; for i in 1 2 3 4 5 6 7 8; do "$@" && return 0; sleep 15; done; return 1; }
if [ "$2" = --held ]; then
  mkdir -p $D/out $D/read; rc=0
  try rsync -a --timeout=60 -e "$S" $P/t1756/read1756.py $P/t1756/boxread1756.sh $BOX:$Q/ || { echo "post $PIC: script copy failed"; exit 1; }
  started=
  for i in 1 2 3 4 5 6; do
    started=$(timeout 40 $S $BOX "mkdir -p $Q/read; setsid nohup bash $Q/boxread1756.sh $PIC > $Q/read/boxread-$PIC.log 2>&1 < /dev/null & echo started" 2> /dev/null | grep -c started)
    [ "$started" = 1 ] && break; sleep 15
  done
  echo "post $PIC: box read started=$started $(date '+%H:%M:%S %Z')"
  for L in $PIC-v1t $PIC-card; do
    mkdir -p $D/out/$L/wav
    try rsync -a --timeout=120 -e "$S" --exclude '*-part-*' --max-size=8m --exclude '*.mp4' --exclude '*.wav' --exclude 'wav/' --exclude 'clips/' $BOX:$Q/out/$L/ $D/out/$L/ || rc=1
    try rsync -a --timeout=120 -e "$S" --exclude '*-part-*' $BOX:$Q/out/$L/wav/ $D/out/$L/wav/ || rc=1
    echo "post $PIC: $L rows $(cat $D/out/$L/results.jsonl 2> /dev/null | wc -l) sound arrays $(ls $D/out/$L/wav | grep -c '\.npy$') rc $rc $(date '+%H:%M:%S %Z')"
  done
  end=$(($(date +%s) + 780)); fin=
  while [ $(date +%s) -lt $end ]; do
    fin=$(timeout 25 $S $BOX "cat $Q/read/done-$PIC" 2> /dev/null | grep -m 1 'rc=')
    [ -n "$fin" ] && break; sleep 20
  done
  try rsync -a --timeout=120 -e "$S" --exclude 'stills-*' --exclude '*.lock' $BOX:$Q/read/ $D/read/ || rc=1
  echo "READ END $PIC ${fin:-not finished in the hold} copy rc=$rc $(date '+%H:%M:%S %Z')"
  exit $rc
fi
ttp lock --cpu --timeout 1500 $BOX -- bash $P/t1756/post1756.sh $PIC --held; rc=$?
for i in 1 2 3; do bash $P/t1756/spk1756.sh $PIC && break; sleep 30; done
echo "POST END $PIC hold rc=$rc $(date '+%H:%M:%S %Z')"
exit $rc
