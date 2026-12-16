#!/bin/bash
# Task 1990: blx04 broker jobs H1 then H2, one after another, each through chain_job (its job id is kept in a state file).
# H1: LightX2V 4, HyperFlow 8 (one clip each, momo seed 42). H2: Mystic two-pass 8+3 (arms md, mo, mb, same noise), old 10Eros.
# Each job's own log carries, per clip, the pipeline's stage lines and one T1990PROOF line. Nothing is sent a second time:
# a job already recorded in its state file is adopted or skipped by chain_job.
# Optional: T1990_DUE_H1 / T1990_DUE_H2 = HH:MM (home zone), else 30 and 55 minutes from now.
set -o pipefail
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
Q=/home/smarton/fasth3/data/t1990; D=$Q/job; TTP=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp
CHAIN_SSH=; CHAIN_BOX=blx04; CHAIN_TASK=1990; CHAIN_LOG=$Q/chain.log
CHAIN_SUBMIT_WAIT=30; CHAIN_SUBMIT_TRIES=600
export FASTH3_BLX04_TASK=1990
rm -f $Q/chain.done
DUE_H1=${T1990_DUE_H1:-$(TZ=America/Los_Angeles date -d '+30 min' +%H:%M)}
DUE_H2=${T1990_DUE_H2:-$(TZ=America/Los_Angeles date -d '+55 min' +%H:%M)}
for L in H1 H2; do
  case $L in
    H1) STAGES="lx:momo.lx.42 hf:momo.hf.42"; DUE=$DUE_H1
        REASON="which stages run and which latents the sound comes from, LightX2V 4, HyperFlow 8 (task 1990): their weights and caches are on blx04 only" ;;
    H2) STAGES="my:momo.md.42,momo.mo.42,momo.mb.42 eo:momo.eo.42"; DUE=$DUE_H2
        REASON="which stages run and which latents the sound comes from, Mystic two-pass 8+3 (three arms, same noise) and old 10Eros (task 1990): their weights and caches are on blx04 only" ;;
  esac
  export FASTH3_BLX04_DUE=$DUE FASTH3_BLX04_REASON="$REASON"
  SPEC=$D/job-$L-1.spec; CHAIN_STATE=$Q/$L.state
  printf '%s\n' "ID=audio-t1990-$L-1" TASK=t1990 "CONFIG=audio-t1990-$L-1" TIMEOUT=560 WORKDIR=$Q ENV=$D/env1990d.yaml \
    "CMD=bash $D/run1990h.sh 540 $L $STAGES" "# blx04 reason: $REASON" "# blx04 due: $DUE" > $SPEC
  chain_job $L.1 $D/blx04-submit.sh $SPEC || true
  ok=${CHAIN_JOB_EXIT:-6}
  echo "$(TZ=America/Los_Angeles date +%H:%M:%S) PST $L try 1: job ${CHAIN_JOB_ID:-none} exit $ok" | tee -a $Q/chain-steps.log
  $TTP note "t1990 blx04 job $L: broker job ${CHAIN_JOB_ID:-none} exit $ok ($(ls $Q/out/h-*/done-*.json 2>/dev/null | wc -l) clips saved, proof lines in $Q/out/h-*/proof.txt)" >/dev/null 2>&1 || true
done
echo "$(TZ=America/Los_Angeles date +%H:%M:%S) PST chain end" | tee -a $Q/chain-steps.log
touch $Q/chain.done
