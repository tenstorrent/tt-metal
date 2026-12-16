#!/bin/bash
# Task 2010: the blx04 broker jobs of the HyperFlow-against-ErosMax forward timing, one at a time, each through chain_job.
# Job J1: HyperFlow as served (hf8), ErosMax v1t one pass of 4 as served (p4), HyperFlow with ErosMax's fidelity and pin env (hfx).
# Job J2: ErosMax v1t with the tree's plain defaults (v1p) beside ErosMax as served again (v1t), other seeds.
set -o pipefail
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
Q=/home/smarton/fasth3/data/t2010; D=$Q/job; TTP=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp
CHAIN_SSH=; CHAIN_BOX=blx04; CHAIN_TASK=2010; CHAIN_LOG=$Q/chain.log
CHAIN_SUBMIT_WAIT=30; CHAIN_SUBMIT_TRIES=600
export FASTH3_BLX04_DUE=15:30 FASTH3_BLX04_TASK=2010
have() { local f; for f in "$@"; do [ -e $Q/out/$f.json ] || return 1; done; }
send() {  # <label> <reason> <needed clips, comma list> <stage>...
  local L=$1 REASON=$2 NEED=${3//,/ } ok=6 t; shift 3
  have $NEED && { echo "$L: clips are there" | tee -a $Q/chain-steps.log; return 0; }
  export FASTH3_BLX04_REASON="$REASON"
  for t in 1 2; do
    local SPEC=$D/job-$L-$t.spec; CHAIN_STATE=$Q/$L.state
    printf '%s\n' "ID=steptimes-t2010-$L-$t" TASK=t2010 "CONFIG=steptimes-t2010-$L-$t" TIMEOUT=600 WORKDIR=$Q ENV=$D/env2010.yaml \
      "CMD=bash $D/run2010.sh 570 $L $*" "# blx04 reason: $REASON" "# blx04 due: 15:30" > $SPEC
    chain_job $L.$t $D/blx04-submit.sh $SPEC || true
    ok=${CHAIN_JOB_EXIT:-6}
    echo "$(TZ=America/Los_Angeles date +%H:%M:%S) PST $L try $t: job ${CHAIN_JOB_ID:-none} exit $ok" | tee -a $Q/chain-steps.log
    $TTP note "t2010 blx04 job $L try $t: broker job ${CHAIN_JOB_ID:-none} exit $ok" >/dev/null 2>&1 || true
    { [ "$ok" = 7 ] && ! have $NEED; } || break
  done
  return 0
}
R="both models' weights and warm caches are on the project host today; the ErosMax lane on the broker box is not ready (disk rule)"
send J1 "$R" hf/done-hf-hf8-s43,v1t/done-v1t-p4-s43,hfx/done-hfx-hf8-s43 hf:hf8:42,43,44,45 v1t:p4:42,43,44,45 hfx:hf8:42,43,44
send J2 "$R" v1p/done-v1p-p4-s47,v1t/done-v1t-p4-s47 v1p:p4:46,47,48,49 v1t:p4:46,47,48,49
echo "$(TZ=America/Los_Angeles date +%H:%M:%S) PST chain end" | tee -a $Q/chain-steps.log
touch $Q/chain.done
