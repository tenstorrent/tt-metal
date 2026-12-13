#!/bin/bash
# Task 1717 cut-3 pair chain: one two-arm job on blx04's broker (before = ltx-rt 2e1ce1686eb7, after = 347da6f53d63),
# in the line with the other FastH3 chains and behind this task's padded-length job (step pb1). A job cut short
# (exit 7: a user job took the device, or time ran out) is followed by a job with only the arms that did not finish
# (an arm's clips depend on the clips before them, so an arm is sent again whole); at most 3 jobs.
# Launch: ttp detach chain1717c --idle-ok "waits on the blx04 broker" -- bash /home/smarton/fasth3/data/t1717/job/chain1717c.sh [step]
set -o pipefail
D=/home/smarton/fasth3/data/t1717/job; Q=/home/smarton/fasth3/data/t1717; STEP=${1:-c3}
PLAN=anc-s42,a5-s42,a8-s42,a5-s42,a65-s42; ALL="before:2e1ce1686eb7 after:347da6f53d63"
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
M=$Q/chain-$STEP.done; rm -f "$M"; CHAIN_STATE=$Q/chain-$STEP.state; CHAIN_LOG=$Q/chain.log; CHAIN_SSH=
CHAIN_BOX=blx04; CHAIN_TASK=1717
CHAIN_SUBMIT_WAIT=60; CHAIN_SUBMIT_TRIES=150
A=$Q/chain-$STEP.arms; touch $A  # one "<label> <out dir>" line per finished arm
trap 'echo $? > "$M"' EXIT
until [ -e $Q/chain-pb1.done ]; do sleep 30; done
for t in 1 2 3; do
  ARMS=; for a in $ALL; do grep -q "^${a%%:*} " $A || ARMS="$ARMS $a"; done
  [ -n "$ARMS" ] || break
  if [ "$(echo $ARMS | wc -w)" = 2 ]; then BUDGET=570; else BUDGET=300; fi
  SPEC=$D/job3-$STEP-$t.spec
  # written anew each time: job 624 (step c3) ran a spec left from an earlier launch, with the old head as its after arm
  printf '%s\n' "ID=audioref-t1717-pair-$STEP-$t" TASK=t1717 "CONFIG=audioref-t1717-pair-$STEP-$t" "TIMEOUT=$((BUDGET + 30))" \
    WORKDIR=$Q ENV=/home/smarton/fasth3/tt-metal/tt-project/t636/env636.yaml "CMD=bash $D/run1717c.sh $BUDGET $PLAN$ARMS" > $SPEC
  P=$(readlink -f $Q/out/last)
  chain_job $STEP.$t $D/blx04-submit.sh $SPEC || true
  echo "try $t ($ARMS ): job ${CHAIN_JOB_ID:-none} exit ${CHAIN_JOB_EXIT:-none}"
  O=$(readlink -f $Q/out/last)
  if [ "$O" != "$P" ]; then
    for a in $ARMS; do L=${a%%:*}; [ -e $O/$L/done ] && echo "$L $O" >> $A; done
    [ -s $O/rows.md ] && { echo "# job ${CHAIN_JOB_ID:-none}, $O"; cat $O/rows.md; } >> $Q/rows-$STEP.md
  fi
  [ "${CHAIN_JOB_EXIT:-}" = 7 ] || break
done
[ "$(grep -c . $A)" = 2 ]
