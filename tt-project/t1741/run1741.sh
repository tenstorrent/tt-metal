#!/bin/bash
# FastH3 task 1741, blx04 side: the three pairs of plans1741.txt in order (a, b, c) on one lane box, each by
# chain1741.sh (one job at a time under the lane lock, 570 s a job, the lock free between jobs) until its plan is
# done. Pair c (Mystic) is sent with `build`: its transformer leaf is written by the first sends when it is missing.
#   run1741.sh <yyz2-d30u08 | yyz2-d35u02> [pairs, e.g. "b c"]
# A pair whose chain ends 7 (not done after 4 jobs) or 75 (box busy) is called again, 5 calls at most; any other end
# (0 done, 6 a job failed, 8 the twin differs) closes that pair and the next one starts. One line a pair in
# data/t1741/chain/pairs.rc: <pair> <label> <rc> <calls> <time PST>.
set -u
P=/home/smarton/fasth3/tt-metal/tt-project; D=/home/smarton/fasth3/data/t1741
BOX=${1:?box}; ONLY=${2:-a b c}
export T1741_BUSY_TRIES=8
mkdir -p $D/chain
while read -r pair label plan <&3; do
  [ -n "${plan:-}" ] || continue
  case " $ONLY " in *" $pair "*) ;; *) continue ;; esac
  bld=; [ "$pair" = c ] && bld=build
  n=0; rc=7
  while [ $n -lt 5 ]; do
    n=$((n + 1))
    $P/t1741/chain1741.sh $BOX $label $plan $bld < /dev/null; rc=$?
    [ $rc = 7 ] || [ $rc = 75 ] || break
  done
  echo "RUN1741 pair $pair label $label rc=$rc after $n chain call(s)"
  echo "$pair $label $rc $n $(TZ=America/Los_Angeles date '+%F %H:%M PST')" >> $D/chain/pairs.rc
done 3< $P/t1741/plans1741.txt
echo "RUN1741 END"
