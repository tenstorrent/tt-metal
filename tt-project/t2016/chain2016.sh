#!/bin/bash
# Task 2016: one blx04 broker job (M1) through chain_job (its job id is kept in a state file): Mystic 0.25 fuse two-pass 8 + 3 LCM
# on the ltx-rt tip c24324150f4f, momo seed 42, arms default and off from the same noise, one model load. The job's own log
# carries, per clip, the pipeline's stage lines and one T2016PROOF line. Nothing is sent a second time: a job already recorded
# in its state file is adopted or skipped by chain_job. From task 1990's chain1990h.sh.
set -o pipefail
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
Q=/home/smarton/fasth3/data/t2016; D=$Q/job; TTP=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp
CHAIN_SSH=; CHAIN_BOX=blx04; CHAIN_TASK=2016; CHAIN_LOG=$Q/chain.log
CHAIN_SUBMIT_WAIT=30; CHAIN_SUBMIT_TRIES=600
rm -f $Q/chain.done
L=M1; STAGES="my:momo.default.42,momo.off.42"; DUE=17:00
REASON="the routes to yyz2-c21u08, f201 and f202 are down since 13:37 PST 12-16 and the Mystic weights and task 1990's kit are on blx04 (task 2016: Mystic two-pass 8+3 LCM on the ltx-rt tip, two arms, same noise)"
export FASTH3_BLX04_TASK=2016 FASTH3_BLX04_DUE=$DUE FASTH3_BLX04_REASON="$REASON"
SPEC=$D/job-$L-1.spec; CHAIN_STATE=$Q/$L.state
printf '%s\n' "ID=audio-t2016-$L-1" TASK=t2016 "CONFIG=audio-t2016-$L-1" TIMEOUT=560 WORKDIR=$Q ENV=$D/env2016.yaml \
  "CMD=bash $D/run2016.sh 540 $L $STAGES" "# blx04 reason: $REASON" "# blx04 due: $DUE" > $SPEC
chain_job $L.1 $D/blx04-submit.sh $SPEC || true
ok=${CHAIN_JOB_EXIT:-6}
echo "$(TZ=America/Los_Angeles date +%H:%M:%S) PST $L try 1: job ${CHAIN_JOB_ID:-none} exit $ok" | tee -a $Q/chain-steps.log
$TTP note "t2016 blx04 job $L: broker job ${CHAIN_JOB_ID:-none} exit $ok ($(ls $Q/out/my/done-*.json 2>/dev/null | wc -l) clips saved, proof lines in $Q/out/my/proof.txt)" >/dev/null 2>&1 || true
echo "$(TZ=America/Los_Angeles date +%H:%M:%S) PST chain end" | tee -a $Q/chain-steps.log
touch $Q/chain.done
