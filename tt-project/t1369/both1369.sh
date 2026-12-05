#!/usr/bin/env bash
# both1369.sh: task #1369's 5-seed job as two chains started together, one broker job each (off and arm A of one
# sampler from one model load, RULE-HOLD.txt part 0): a = the Euler block (2e off, 2a hold full), b = the LCM block
# (2p off, 2l hold full; serving's two-pass request runs LCM). Seeds 42, 43, 49, 44, 50, one warm-up clip an arm.
# Launch: T1369_CAP=4 ttp detach chain1369 --idle-ok "waits on the blx04 broker" -- bash both1369.sh
# both1369.sh ten: the 10-seed job, the five seeds 45, 46, 47, 48, 51 added the same way (chains c and d).
set -u
D=$(cd "$(dirname "$0")" && pwd)
plan() {  # <off arm> <A arm> <seeds...>: off block then A block, each behind its warm-up clip
  local off=$1 a=$2 p= s; shift 2
  for arm in $off $a; do p="$p,ex4s-10-f8-$arm-s$1-w"; for s in "$@"; do p="$p,ex4s-10-f8-$arm-s$s"; done; done
  echo "${p#,}"
}
if [ "${1:-}" = ten ]; then SEEDS="45 46 47 48 51"; NA=c; NB=d; else SEEDS="42 43 49 44 50"; NA=a; NB=b; fi
WHAT="on seeds $(echo $SEEDS | tr ' ' ',') from the same noise: the head drop D per seed with and without the hold in the full-size forwards (RULE-HOLD R1) and the late-motion row R7"
T1369_NEWG="Euler block, off (2e) and A (2a) $WHAT" bash $D/chain1369.sh $NA v1t "$(plan 2e 2a $SEEDS)" - 2 &
A=$!
sleep 45  # the Euler job is in the line first
T1369_NEWG="LCM block (serving's sampler), off (2p) and A (2l) $WHAT" bash $D/chain1369.sh $NB v1t "$(plan 2p 2l $SEEDS)" - 2 &
B=$!
wait $A; ra=$?; wait $B; rb=$?
echo "both1369 ${1:-five}: chain $NA rc $ra ($(cat $D/$NA.done 2>/dev/null)), chain $NB rc $rb ($(cat $D/$NB.done 2>/dev/null))"
