#!/bin/bash
# Task 2028: the blx04 broker jobs of the mallow set on Harry's clip, one at a time, each through chain_job (the job id is kept in a state file).
# It first waits for the prompt (ltx-rt-mac's text, copied by the owner's agent) and takes it as the generation prompt only.
# Job 1: old 10Eros, LightX2V 4 and HyperFlow 8. Job 2: HyperFlow Flash and full H3 at 50 steps.
# Job 3 (only with the file $Q/pair-at-blx04): the ErosMax fast pair, when the lane box yyz2-c21u08 could not render it.
# All seed 42, 5 s (124 frames), 1344x768, Harry's first and last frames, sound kept.
set -o pipefail
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
Q=/home/smarton/fasth3/data/t2028; D=$Q/job; TTP=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp
SRC=/home/smarton/relayer-momo/mallow/src/harry/prompt.txt
CHAIN_SSH=; CHAIN_BOX=blx04; CHAIN_TASK=2028; CHAIN_LOG=$Q/chain.log
CHAIN_SUBMIT_WAIT=30; CHAIN_SUBMIT_TRIES=600
export FASTH3_BLX04_DUE=17:30 FASTH3_BLX04_TASK=2028
n=0; until [ -s $SRC ]; do n=$((n + 1)); [ $n -le 720 ] || { echo "no prompt after 2 h" | tee -a $Q/chain-steps.log; exit 3; }; sleep 10; done
[ -s $Q/in/prompt.txt ] || cp $SRC $Q/in/prompt.txt
echo "$(TZ=America/Los_Angeles date +%H:%M:%S) PST prompt is there ($(wc -c < $Q/in/prompt.txt) bytes)" | tee -a $Q/chain-steps.log
have() { local f; for f in "$@"; do [ -e $Q/out/$f.json ] || return 1; done; }
send() {  # <label> <reason> <needed clips, comma list> <stage>...
  local L=$1 REASON=$2 NEED=${3//,/ } ok=6 t; shift 3
  have $NEED && { echo "$L: clips are there" | tee -a $Q/chain-steps.log; return 0; }
  export FASTH3_BLX04_REASON="$REASON"
  for t in 1 2 3; do
    local SPEC=$D/job-$L-$t.spec; CHAIN_STATE=$Q/$L.state
    printf '%s\n' "ID=mallow-t2028-$L-$t" TASK=t2028 "CONFIG=mallow-t2028-$L-$t" TIMEOUT=600 WORKDIR=$Q ENV=$D/env2028.yaml \
      "CMD=bash $D/run2028.sh 570 $L $*" "# blx04 reason: $REASON" "# blx04 due: 17:30" > $SPEC
    chain_job $L.$t $D/blx04-submit.sh $SPEC || true
    ok=${CHAIN_JOB_EXIT:-6}
    echo "$(TZ=America/Los_Angeles date +%H:%M:%S) PST $L try $t: job ${CHAIN_JOB_ID:-none} exit $ok" | tee -a $Q/chain-steps.log
    $TTP note "t2028 blx04 job $L try $t: broker job ${CHAIN_JOB_ID:-none} exit $ok (clips saved at blx04 so far: $(ls $Q/out/*/done-*.json 2>/dev/null | wc -l))" >/dev/null 2>&1 || true
    { [ "$ok" = 7 ] && ! have $NEED; } || break
  done
  return 0
}
R="the LightX2V, HyperFlow, full H3, HyperFlow-Flash and old 10Eros weights are staged only at blx04 (the yyz2-c21u08 lane holds ErosMax only), and the owner's agent ordered both boxes for this set."
send J1 "$R" q7a/done-q4-s42,lx/done-lx4-s42,hf/done-hf8-s42 q7a:q4:42 lx:lx4:42 hf:hf8:42
send J2 "$R" fl/done-fl6-s42,base/done-full50-s42 fl:fl6:42 base:full50:42
[ ! -e $Q/pair-at-blx04 ] || send J3 "$(cat $Q/pair-at-blx04)" v1t/done-fixed-s42,v1t/done-bad-s42 v1t:fixed,bad:42
echo "$(TZ=America/Los_Angeles date +%H:%M:%S) PST chain end" | tee -a $Q/chain-steps.log
touch $Q/chain.done
