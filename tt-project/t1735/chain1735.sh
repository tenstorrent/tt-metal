#!/bin/bash
# Task 1735 chain on blx04: bash chain1735.sh <chain name> <step>... ; a step is <label>:<mode>:<plan>[:<body script>]
# Each step: up to 4 broker jobs while the body says 7 (stopped or out of time: the next job goes on where it ended).
# After each job the hook after1735.sh <label> runs if it is there (copies rows and sound to the CPU host).
# Ends by writing <chain name>.done with 0 (every step ran whole) or the first failing code.
set -o pipefail
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
Q=/home/smarton/fasth3/data/t1735; D=$Q/job; NAME=${1:?chain name}; shift
M=$Q/$NAME.done; rm -f "$M"; CHAIN_STATE=$Q/$NAME.state; CHAIN_LOG=$Q/chain.log; CHAIN_SSH=
CHAIN_BOX=blx04; CHAIN_TASK=1735
CHAIN_SUBMIT_WAIT=60; CHAIN_SUBMIT_TRIES=150
R=0; trap 'echo $R > "$M"' EXIT
for step in "$@"; do
  IFS=: read -r L MODE PLAN BODY <<< "$step"; BODY=${BODY:-run1735.sh}; ok=6
  for t in 1 2 3 4; do
    SPEC=$D/job-$L-$t.spec
    printf '%s\n' "ID=voice-t1735-$L-$t" TASK=t1735 "CONFIG=voice-t1735-$L-$t" TIMEOUT=600 WORKDIR=$Q \
      ENV=/home/smarton/fasth3/tt-metal/tt-project/t1735/env1735.yaml "CMD=bash $D/$BODY 570 $L $MODE $PLAN" \
      "# blx04 reason: the reference-route files of LightX2V and ErosMax are on the project host only among the dev boxes, and f201 is held by the serving project's proof tonight." > $SPEC
    chain_job $L.$t $D/blx04-submit.sh $SPEC || true
    echo "$(TZ=America/Los_Angeles date '+%H:%M:%S PST') $L try $t: job ${CHAIN_JOB_ID:-none} exit ${CHAIN_JOB_EXIT:-none}" | tee -a $Q/chain-steps.log
    [ -x $D/after1735.sh ] && { timeout 240 $D/after1735.sh $L >> $Q/after.log 2>&1 || echo "after1735 $L rc $?" >> $Q/after.log; }
    ok=${CHAIN_JOB_EXIT:-6}
    [ "$ok" = 7 ] || break
  done
  [ "$ok" = 0 ] || { [ $R != 0 ] || R=$ok; echo "$L ended with $ok" >> $Q/chain-steps.log; }
done
exit $R
