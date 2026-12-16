#!/bin/bash
# Task 2001: the blx04 broker jobs of the mallow scene, one at a time, each through chain_job (the job id is kept in a state file).
# Job 1: ErosMax fast with the second-pass sound (fixed) and with the first pass's (bad) from one load and one noise, then old 10Eros.
# Job 2: LightX2V 4 and HyperFlow 8. Job 3: full H3 at 50 steps. All seed 42, 10 s, 1344x768, the same picture at both ends.
set -o pipefail
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
Q=/home/smarton/fasth3/data/t2001; D=$Q/job; TTP=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp
CHAIN_SSH=; CHAIN_BOX=blx04; CHAIN_TASK=2001; CHAIN_LOG=$Q/chain.log
CHAIN_SUBMIT_WAIT=30; CHAIN_SUBMIT_TRIES=600
export FASTH3_BLX04_DUE=13:30 FASTH3_BLX04_TASK=2001
have() { local f; for f in "$@"; do [ -e $Q/out/$f.json ] || return 1; done; }
send() {  # <label> <reason> <needed clips, comma list> <stage>...
  local L=$1 REASON=$2 NEED=${3//,/ } ok=6 t; shift 3
  have $NEED && { echo "$L: clips are there" | tee -a $Q/chain-steps.log; return 0; }
  export FASTH3_BLX04_REASON="$REASON"
  for t in 1 2 3; do
    local SPEC=$D/job-$L-$t.spec; CHAIN_STATE=$Q/$L.state
    printf '%s\n' "ID=mallow-t2001-$L-$t" TASK=t2001 "CONFIG=mallow-t2001-$L-$t" TIMEOUT=600 WORKDIR=$Q ENV=$D/env2001.yaml \
      "CMD=bash $D/run2001.sh 570 $L $*" "# blx04 reason: $REASON" "# blx04 due: 13:30" > $SPEC
    chain_job $L.$t $D/blx04-submit.sh $SPEC || true
    ok=${CHAIN_JOB_EXIT:-6}
    echo "$(TZ=America/Los_Angeles date +%H:%M:%S) PST $L try $t: job ${CHAIN_JOB_ID:-none} exit $ok" | tee -a $Q/chain-steps.log
    $TTP note "t2001 blx04 job $L try $t: broker job ${CHAIN_JOB_ID:-none} exit $ok ($(ls $Q/out/*/done-*.json 2>/dev/null | wc -l) of 6 clips saved so far)" >/dev/null 2>&1 || true
    { [ "$ok" = 7 ] && ! have $NEED; } || break
  done
  return 0
}
R="the ErosMax and old 10Eros files, task 1990's fix tree and kit and task 1981's reader are on blx04 only."
send J1 "$R" v1t/done-fixed-s42,v1t/done-bad-s42,q7a/done-q4-s42 v1t:fixed,bad:42 q7a:q4:42
send J2 "$R The served tree's build 91b739f8f40b and the folded adapter weights are on blx04 only." lx/done-lx4-s42,hf/done-hf8-s42 lx:lx4:42 hf:hf8:42
send J3 "$R The served tree's build 91b739f8f40b is on blx04 only." base/done-full50-s42 base:full50:42
echo "$(TZ=America/Los_Angeles date +%H:%M:%S) PST chain end" | tee -a $Q/chain-steps.log
touch $Q/chain.done
