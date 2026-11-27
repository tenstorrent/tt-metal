#!/bin/bash
# t790 scoring driver (CPU only, no device): runs post790.sh (VBench one clip after another through
# harness/bin/fasth3-score, sheets, audio levels, summary) each time the device chain <plan name> has finished a unit,
# and once more after the chain ends. Scoring no longer sits between device jobs: chain790c waited 4 h inside
# post790.sh on VBench the blx04 scoring cap had paused, so the next chain never submitted (run 3111).
N=${1:?plan name}; D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t790; S=$R/chain
M=$S/score.done; rm -f $M; trap 'echo $? > $M' EXIT
seen=none; end=$(( $(date +%s) + 36000 ))
while :; do
  fin=0; [ -e $S/$N.done ] && fin=1
  now=$(ls $R/out/*/done.r5 2>/dev/null | tr '\n' ' ')
  if [ "$now" != "$seen" ] || [ $fin = 1 ]; then
    seen=$now; bash $D/post790.sh >> $S/score.post.log 2>&1 < /dev/null
  fi
  [ $fin = 1 ] && exit 0
  [ $(date +%s) -lt $end ] || exit 9
  sleep 60
done
