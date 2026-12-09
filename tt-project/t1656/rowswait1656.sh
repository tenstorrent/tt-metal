#!/bin/bash
# Task 1656: the picture rows of one pair as soon as a chain stage's clips are on blx04, ahead of the chain's own `pic`.
#   rowswait1656.sh <stage> <arm label> <base label> <case> "<seeds>" <rc file of the chain>
# Waits (a check every 20 s, at most 60 min) for post/SEC-<stage>.txt and the frames of every seed of both labels, then
# runs rows1656.sh for the pair. Ends with 3 when the chain ended without them, 4 on the time limit.
set -u
H=$(cd "$(dirname "$0")" && pwd)
ST=${1:?stage}; ARM=${2:?arm label}; BASE=${3:?base label}; CS=${4:?case}; SEEDS=${5:?seeds}; RC=${6:?rc file of the chain}
D=${T1656_ROOT:-/home/smarton/fasth3/data/t1656}
have() {
  local s l
  [ -s $D/post/SEC-$ST.txt ] || return 1
  for s in $SEEDS; do for l in $ARM $BASE; do [ -s $D/out/$l/frames/$l-$CS-s$s.yuv ] || return 1; done; done
}
END=$(($(date +%s) + 3600))
until have; do
  [ -e "$RC" ] && { sleep 5; have && break; echo "rowswait1656: the chain ended without the clips of $ARM and $BASE"; exit 3; }
  [ "$(date +%s)" -lt $END ] || { echo "rowswait1656: no clips of $ARM and $BASE after 60 min"; exit 4; }
  sleep 20
done
echo "rowswait1656: $(date '+%H:%M:%S %Z') the clips are here: rows of $ARM against $BASE, seeds $SEEDS"
T1656_SEEDS="$SEEDS" exec "$H/rows1656.sh" "$ARM" "$BASE" "$CS"
