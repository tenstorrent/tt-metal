#!/bin/bash
# Task 1949: bring the rows, logs and clips of the yyz2-c21u08 chain's jobs to blx04 and make the tables (CPU only,
# no device, no job): bash tt-project/t1949/c21/fetch1949c.sh [<chain name, r1>]
# Reads /mnt/raid/smarton/fasth3-c21u08/t1949/{out,jobs} and the lane's quiet/rows.log; writes only under
# /home/smarton/fasth3/data/t1949/c21 (out/, jobs/, quiet-rows.log, comb/, rows/). Tables: rows/qa (plain + split on, one job),
# rows/qb (split off + split on, one job), rows/comb (plain of qa beside both voice arms of qb: the job pair).
set -uo pipefail
NAME=${1:-r1}
BOX=yyz2-c21u08; L=/mnt/raid/smarton/fasth3-c21u08; Q=$L/t1949; D=/home/smarton/fasth3/data/t1949/c21
HERE=$(cd "$(dirname "$0")" && pwd)
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20"
mkdir -p $D/out $D/jobs $D/rows || exit 2
rsync -a -e "$SSH" --exclude '*.py' --exclude 'stop' $BOX:$Q/out/ $D/out/ || { echo "fetch: no route or no out folder"; exit 1; }
rsync -a -e "$SSH" $BOX:$Q/jobs/ $D/jobs/ || exit 1
$SSH $BOX "grep -a 't1949\|1949' $L/quiet/rows.log | tail -n 20" > $D/quiet-rows.log 2> /dev/null
last() { ls -d $D/out/$NAME-$1[0-9]* 2> /dev/null | sort -V | tail -n 1; }   # the last send of a step
A=$(last qa); B=$(last qb)
echo "fetch: qa ${A:-none}, qb ${B:-none}; clips $(ls $D/out/*/*/*.mp4 2> /dev/null | wc -l)"
for j in "$A" "$B"; do
  [ -n "$j" ] || continue
  t=$(basename $j); t=${t#$NAME-}; t=${t%%[0-9]*}
  python3 $HERE/../time1949.py $j $D/rows/$t > $D/rows/$t.log 2>&1 || echo "fetch: table $t failed: $(tail -n 2 $D/rows/$t.log | cut -c1-200)"
done
if [ -n "$A" ] && [ -n "$B" ]; then
  rm -rf $D/comb; mkdir -p $D/comb
  ln -s $A/plain $D/comb/plain; ln -s $B/voice $D/comb/voice; ln -s $B/voice8 $D/comb/voice8
  python3 $HERE/../time1949.py $D/comb $D/rows/comb > $D/rows/comb.log 2>&1 || echo "fetch: table comb failed: $(tail -n 2 $D/rows/comb.log | cut -c1-200)"
fi
ls $D/rows/*/time.md 2> /dev/null
echo FETCH_DONE
