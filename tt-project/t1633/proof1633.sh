#!/bin/bash
# proof1633.sh [<tag letter, l> <processes as for chain1633.sh _job>...]: the landing proof of task 1633 on the exact
# landing head (tree staged by stageland1633.sh). One device job of two processes, at most 570 s together, on the
# lane free first; the lock is taken here (detached), never by a waiting worker. Default: process 1 at the head's
# defaults renders the seed-44 first + last clip and the seed-44 text clip; process 2 with the off value
# (MINIMAX_H3_AGMM_MODE=accurate) renders the first + last clip. check1633land.py then compares the frames hashes.
set -u
P=/home/smarton/fasth3/tt-metal/tt-project; H=$(cd "$(dirname "$0")" && pwd); D=/home/smarton/fasth3/data/t1633
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"; W=tree-${T1633_HEAD:-4b4bad81c4ce}
E=wex4s-n243-f6-e-s44,ex4s-n243-f6-e-s44; TX=wmos-n243-f6-t-s44,mos-n243-f6-t-s44
say() { echo "$(TZ=America/Toronto date '+%H:%M:%S EST') $*"; }
letter=${1:-l}; [ $# -gt 0 ] && shift
[ $# -ge 4 ] || set -- 300 fl1633l $E,$TX t1633-land.env 200 fl1633lo $E t1633-landoff.env
labels=; a=("$@"); for ((i = 1; i < ${#a[@]}; i += 4)); do labels="$labels ${a[$i]}"; done
mkdir -p $D/chain; rc=75
for try in $(seq 120); do
  box=
  for b in ${T1633_BOXES:-yyz2-d30u08}; do
    $P/harness/bin/ttp lock --probe $b > /dev/null 2>&1 && $SSH $b "test -e /mnt/raid/smarton/fasth3-${b#yyz2-}/$W/COMMIT" && { box=$b; break; }
  done
  [ -n "$box" ] || { sleep 20; continue; }
  tag=$letter$try-$(date +%H%M%S)
  $P/harness/bin/ttp occupancy $box --step test > $D/chain/$tag.occ 2>&1 || { sleep 20; continue; }
  T1633_BOX=$box $P/harness/bin/ttp lock $box -- env T1633_BOX=$box $H/chain1633.sh _job $tag "$@" > $D/chain/$tag.log 2>&1; rc=$?
  say "job $tag on $box rc=$rc: $(grep -a . $D/chain/$tag.log | tail -n 1 | cut -c1-220)"
  [ $rc = 75 ] || break
  sleep 20
done
[ $rc = 0 ] || { say "PROOF_END rc=$rc (no clip check)"; exit $rc; }
echo $box > $D/BOX-proof-$letter
for l in $labels; do T1633_BOX=$box bash $H/fetch1633.sh $l > $D/chain/proof-fetch-$l.log 2>&1 || say "fetch $l failed"; done
say "PROOF_END rc=0 box $box labels$labels"
