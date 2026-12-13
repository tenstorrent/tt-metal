#!/bin/bash
# post1760.sh <key> <pic> <label A> [<label B>]: task 1756's post1756.sh with the labels as arguments. One shared (cpu)
# hold of the lane host: the rows are read on the box (boxread1760.sh, detached there) while the small files and the
# sound arrays come back; then, with no hold, the speaker measure on yyz2-c31u02 (spk1760.sh) of the labels that
# have none yet.
# Run as: ttp detach --step none --idle-ok "cpu read on the lane host, slow link" t1760post-<key> -- tt-project/t1760/post1760.sh <key> <pic> <A> [<B>]
P=/home/smarton/fasth3/tt-metal/tt-project; BOX=yyz2-d30u08
T=/mnt/raid/smarton/fasth3-d30u08; Q=$T/t1756; D=/home/smarton/fasth3/data/voice-cardfile
S="ssh -o BatchMode=yes -o ConnectTimeout=12"
try() { local i; for i in 1 2 3 4 5 6 7 8; do "$@" && return 0; sleep 15; done; return 1; }
if [ "$1" = --held ]; then
  shift; KEY=$1; PIC=$2; A=$3; B=${4:-}
  mkdir -p $D/out $D/read; rc=0
  try rsync -a --timeout=60 -e "$S" $P/t1760/read1760.py $P/t1760/boxread1760.sh $BOX:$Q/ || { echo "post $KEY: script copy failed"; exit 1; }
  started=
  for i in 1 2 3 4 5 6; do
    started=$(timeout 40 $S $BOX "mkdir -p $Q/read; setsid nohup $Q/boxread1760.sh $KEY $PIC $A $B > $Q/read/boxread-$KEY.log 2>&1 < /dev/null & echo started" 2> /dev/null | grep -c started)
    [ "$started" = 1 ] && break; sleep 15
  done
  echo "post $KEY: box read started=$started $(date '+%H:%M:%S %Z')"
  for L in $A $B; do
    mkdir -p $D/out/$L/wav
    try rsync -a --timeout=120 -e "$S" --exclude '*-part-*' --max-size=8m --exclude '*.mp4' --exclude '*.wav' --exclude 'wav/' --exclude 'clips/' $BOX:$Q/out/$L/ $D/out/$L/ || rc=1
    try rsync -a --timeout=120 -e "$S" --exclude '*-part-*' $BOX:$Q/out/$L/wav/ $D/out/$L/wav/ || rc=1
    echo "post $KEY: $L rows $(cat $D/out/$L/results.jsonl 2> /dev/null | wc -l) sound arrays $(ls $D/out/$L/wav | grep -c '\.npy$') rc $rc $(date '+%H:%M:%S %Z')"
  done
  end=$(($(date +%s) + 780)); fin=
  while [ $(date +%s) -lt $end ]; do
    fin=$(timeout 25 $S $BOX "cat $Q/read/done-$KEY" 2> /dev/null | grep -m 1 'rc=')
    [ -n "$fin" ] && break; sleep 20
  done
  try rsync -a --timeout=120 -e "$S" --exclude 'stills-*' --exclude '*.lock' $BOX:$Q/read/ $D/read/ || rc=1
  echo "READ END $KEY ${fin:-not finished in the hold} copy rc=$rc $(date '+%H:%M:%S %Z')"
  exit $rc
fi
KEY=${1:?key}; PIC=${2:?pic}; A=${3:?label}; B=${4:-}
ttp lock --cpu --timeout 1500 $BOX -- $P/t1760/post1760.sh --held "$@"; rc=$?
N=; for L in $A $B; do [ -s $D/out/$L/measures.jsonl ] || N="$N $L"; done
[ -z "$N" ] || for i in 1 2 3; do $P/t1760/spk1760.sh $N && break; sleep 30; done
echo "POST END $KEY hold rc=$rc $(date '+%H:%M:%S %Z')"
exit $rc
