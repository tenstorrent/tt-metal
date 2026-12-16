#!/bin/bash
# Task 1952 chain on the project host: bash chain1952b.sh <name> <label>:<build|run>:<card-file arms or ->:<hybrid arms or ->:<tries> ...
# A step is a label; it is sent again (the driver goes on after its saved clips or tensors) while its job ends with 7
# (stopped or out of time), at most <tries> times. Jobs go through the blx04 broker by blx04-submit.sh, one at a time,
# each ending by itself inside 600 s. A step after a step that did not end with 0 is not sent.
# Gate (message id 6516, 'use blx04 only when c21u08 is busy'): a job is sent only while the yyz2-c21u08 broker has a
# job running or queued, or once the file $Q/blx04-ok exists (the coordinator's word that blx04 has serving's reload fix).
set -o pipefail
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
NAME=${1:?name}; shift
Q=/home/smarton/fasth3/data/t1952; D=$Q/job
M=$Q/$NAME.done; rm -f "$M"
CHAIN_STATE=$Q/$NAME.state; CHAIN_LOG=$Q/chain-blx.log; CHAIN_SSH=
CHAIN_BOX=blx04; CHAIN_TASK=1952
CHAIN_SUBMIT_WAIT=30; CHAIN_SUBMIT_TRIES=600
WHY="the card's ref2va weights (40 G) do not fit above the 150 G floor of /mnt/raid on yyz2-c21u08, so this one arm's job runs on blx04 (task 1952)"
gate() {  # 0 once a send is allowed; 1 after 3 h of waiting
  local i s
  for i in $(seq 1 180); do
    [ -e $Q/blx04-ok ] && return 0
    s=$(timeout 30 ssh -o BatchMode=yes -o ConnectTimeout=12 yyz2-c21u08 "tt-device-mcp status 1" 2> /dev/null | sed -n '/^RUNNING/,/^RECENT/p')
    echo "$s" | grep -qE '^ +[0-9]+ ' && return 0
    [ $i = 1 ] && echo "$(TZ=America/Los_Angeles date '+%H:%M:%S PST') gate: the yyz2-c21u08 broker is idle or does not answer; waiting" >> $Q/chain-blx-steps.log
    sleep 60
  done
  return 1
}
R=0; trap 'echo $R > "$M"' EXIT
for step in "$@"; do
  IFS=: read -r L MODE RARMS AARMS TRIES <<< "$step"
  [ $R = 0 ] || { echo "$L not sent: an earlier step ended with $R" | tee -a $Q/chain-blx-steps.log; continue; }
  ok=6
  for t in $(seq 1 "$TRIES"); do
    gate || { ok=75; echo "$L try $t: the gate stayed closed for 3 h" | tee -a $Q/chain-blx-steps.log; break; }
    SPEC=$D/job-$L-$t.spec
    printf '%s\n' "ID=momo-t1952-$L-$t" TASK=t1952 "CONFIG=momo-t1952-$L-$t" TIMEOUT=600 WORKDIR=$Q ENV=$D/env1952.yaml \
      "CMD=bash $D/run1952b.sh 570 $L $MODE $RARMS $AARMS" \
      "# blx04 reason: $WHY" > $SPEC
    chain_job $L.$t $D/blx04-submit.sh $SPEC || true
    echo "$(TZ=America/Los_Angeles date '+%H:%M:%S PST') $L try $t: job ${CHAIN_JOB_ID:-none} exit ${CHAIN_JOB_EXIT:-none}" | tee -a $Q/chain-blx-steps.log
    ok=${CHAIN_JOB_EXIT:-6}
    [ "$ok" = 7 ] || break
  done
  [ "$ok" = 0 ] || { R=$ok; echo "$L ended with $ok" | tee -a $Q/chain-blx-steps.log; }
done
exit $R
