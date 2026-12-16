#!/bin/bash
# Task 1981: the two blx04 broker jobs, one at a time, each through chain_job (the job id is kept in a state file).
# Job B: ErosMax fast (and one pass 4) seed 44, then one old 10Eros clip seed 44. Job A: full H3, 50 steps, seed 44 (42 if time).
set -o pipefail
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
Q=/home/smarton/fasth3/data/t1981; D=$Q/job; TTP=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp
CHAIN_SSH=; CHAIN_BOX=blx04; CHAIN_TASK=1981; CHAIN_LOG=$Q/chain.log
CHAIN_SUBMIT_WAIT=30; CHAIN_SUBMIT_TRIES=600
export FASTH3_BLX04_DUE=10:15 FASTH3_BLX04_TASK=1981
have() { local f; for f in "$@"; do [ -e $Q/out/$f.json ] || return 1; done; }
send() {  # <label> <reason> <needed clips, comma list> <stage>...
  local L=$1 REASON=$2 NEED=${3//,/ } ok=6 t; shift 3
  export FASTH3_BLX04_REASON="$REASON"
  for t in 1 2; do
    local SPEC=$D/job-$L-$t.spec; CHAIN_STATE=$Q/$L.state
    printf '%s\n' "ID=audio-t1981-$L-$t" TASK=t1981 "CONFIG=audio-t1981-$L-$t" TIMEOUT=600 WORKDIR=$Q ENV=$D/env1981.yaml \
      "CMD=bash $D/run1981.sh 570 $L $*" "# blx04 reason: $REASON" "# blx04 due: 10:15" > $SPEC
    chain_job $L.$t $D/blx04-submit.sh $SPEC || true
    ok=${CHAIN_JOB_EXIT:-6}
    echo "$(TZ=America/Los_Angeles date +%H:%M:%S) PST $L try $t: job ${CHAIN_JOB_ID:-none} exit $ok" | tee -a $Q/chain-steps.log
    $TTP note "t1981 blx04 job $L try $t: broker job ${CHAIN_JOB_ID:-none} exit $ok ($(ls $Q/out/*/done-*.json 2>/dev/null | wc -l) clips saved so far)" >/dev/null 2>&1 || true
    { [ "$ok" = 7 ] && ! have $NEED; } || break
  done
  return 0
}
send B "the ErosMax and old 10Eros files are only on blx04" v1t/done-p31-s44,q7a/done-q4-s44 v1t:p31,p4:44 q7a:q4:44
send A "the served tree's build 91b739f8f40b is only on blx04 (yyz2-c21u08 holds builds a29b7b89691c and f1d42f712847) and the three recipes share one tree and box" base/done-full50-s44 base:full50:44,42
echo "$(TZ=America/Los_Angeles date +%H:%M:%S) PST chain end" | tee -a $Q/chain-steps.log
touch $Q/chain.done
