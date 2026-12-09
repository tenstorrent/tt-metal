#!/bin/bash
# canvaschain1633.sh: update step 2 of task 1633. For each of the two other first + last canvases of rung 77824 one
# device job (proof1633.sh: on = the landing head, off = MINIMAX_H3_AGMM_MODE=accurate, seed 44, one canvas a job),
# then the fetch of that pair and its picture rows (qual1633.sh, through fasth3-cpu). Run detached; it takes the
# lane lock itself. A canvas is in the landing only if no line of the rule file misses in its QUAL file.
set -u
H=$(cd "$(dirname "$0")" && pwd); D=/home/smarton/fasth3/data/t1633
say() { echo "$(TZ=America/Toronto date '+%H:%M:%S EST') $*"; }
for b in yyz2-d30u08 yyz2-c21u08; do
  rsync -a -e "ssh -o BatchMode=yes -o ConnectTimeout=15" $H/drive_flash1633.py $b:/mnt/raid/smarton/fasth3-${b#yyz2-}/t1633/ \
    || { say "driver rsync to $b failed"; exit 6; }
done
rcs=0
for cv in c:1536x672 d:768x1344; do
  t=${cv%%:*}; c=c${cv#*:}; on=fl1633$t; off=fl1633${t}o
  plan=wex4s-n243-f6-e-s44-$c,ex4s-n243-f6-e-s44-$c
  bash $H/proof1633.sh $t 285 $on $plan t1633-land.env 285 $off $plan t1633-landoff.env; rc=$?
  say "CANVAS $c job rc=$rc"
  [ $rc = 0 ] || { rcs=1; continue; }
  box=$(cat $D/BOX-proof-$t)
  for l in $on $off; do
    T1633_BOX=$box T1633_SEEDS=44 T1633_CANVAS=$c bash $H/fetch1633.sh $l $l > $D/chain/canvas-fetch-$l.log 2>&1 \
      || { say "fetch $l failed"; rcs=1; }
  done
  T1633_SEEDS=44 T1633_CANVAS=$c bash $H/qual1633.sh $on $off > $D/chain/canvas-qual-$c.log 2>&1
  say "CANVAS $c qual rc=$? -> $D/post/QUAL-$on-vs-$off-$c.txt"
done
say "CANVAS_END rc=$rcs"; exit $rcs
