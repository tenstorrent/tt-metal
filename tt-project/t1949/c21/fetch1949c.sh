#!/bin/bash
# Task 1949: bring the rows, logs and clips of the yyz2-c21u08 chain's jobs to blx04 and make the tables (CPU only,
# no device, no job): bash tt-project/t1949/c21/fetch1949c.sh [<chain name, r1>]
# Reads /mnt/raid/smarton/fasth3-c21u08/t1949/{out,jobs} and the lane's quiet/rows.log; writes only under
# /home/smarton/fasth3/data/t1949/c21 (out/, jobs/, quiet-rows.log, comb4/, comb8f/, rows/). Tables per job pair: rows/q4a
# (plain + split on, one job), rows/q4b (split on + split off, one job), rows/comb4 (plain of q4a beside both voice arms of
# q4b); q8a, q8b and comb8f the same at 8 forwards. Every table carries its jobs' QUIET rows.
set -uo pipefail
NAME=${1:-r1}
BOX=yyz2-c21u08; L=/mnt/raid/smarton/fasth3-c21u08; Q=$L/t1949; D=/home/smarton/fasth3/data/t1949/c21
HERE=$(cd "$(dirname "$0")" && pwd)
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20"
mkdir -p $D/out $D/jobs $D/rows || exit 2
rsync -a -e "$SSH" --exclude '*.py' --exclude 'stop' $BOX:$Q/out/ $D/out/ || { echo "fetch: no route or no out folder"; exit 1; }
rsync -a -e "$SSH" $BOX:$Q/jobs/ $D/jobs/ || exit 1
$SSH $BOX "grep -a 't1949\|1949' $L/quiet/rows.log | tail -n 20" > $D/quiet-rows.log.new 2> /dev/null
[ -s $D/quiet-rows.log.new ] && mv $D/quiet-rows.log.new $D/quiet-rows.log   # an empty read keeps the rows already here
last() { ls -d $D/out/$NAME-$1[0-9] 2> /dev/null | sort -V | tail -n 1; }   # the last send of a step
# job pairs: order 6525's served recipe (q4a, q4b: 4 forwards) and the 8-forward repeat (q8a, q8b)
for pair in "q4a q4b comb4" "q8a q8b comb8f"; do
  set -- $pair; A=$(last $1); B=$(last $2); C=$3
  echo "fetch: $1 ${A:-none}, $2 ${B:-none}"
  for j in "$A" "$B"; do
    [ -n "$j" ] || continue
    t=$(basename $j); t=${t#$NAME-}; t=${t%%[0-9]}
    python3 $HERE/../time1949.py $j $D/rows/$t $D/quiet-rows.log > $D/rows/$t.log 2>&1 || echo "fetch: table $t failed: $(tail -n 2 $D/rows/$t.log | cut -c1-200)"
  done
  if [ -n "$A" ] && [ -n "$B" ]; then
    rm -rf $D/$C; mkdir -p $D/$C
    ln -s $A/plain $D/$C/plain; ln -s $B/voice $D/$C/voice; ln -s $B/voice8 $D/$C/voice8
    python3 $HERE/../time1949.py $D/$C $D/rows/$C $D/quiet-rows.log > $D/rows/$C.log 2>&1 || echo "fetch: table $C failed: $(tail -n 2 $D/rows/$C.log | cut -c1-200)"
  fi
done
echo "fetch: clips $(ls $D/out/*/*/*.mp4 2> /dev/null | wc -l)"
ls $D/rows/*/time.md 2> /dev/null
echo FETCH_DONE
