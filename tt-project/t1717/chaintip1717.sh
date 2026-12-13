#!/bin/bash
# Task 1717 tip job chain (coordinator update 19:25 PST 12-12): runtip1717.sh on blx04's broker, one FastH3 job at a
# time, preemptable, 600 s at most. A job cut short (exit 7: a user job took the device, or the first job's kernel
# compiles for the new build ate its time) is followed by another, at most 3; the first job that ends whole is judged
# by tipverdict1717.py (off the device), which writes /home/smarton/fasth3/data/tipjobs/<landed sha>.md.
# blx04 reason: build 7521c0d87053 and the twin clips of job 658 are on blx04; a build is over the guest boxes' copy limit.
# Launch: ttp detach chaintip1717 --idle-ok "waits on the blx04 broker" -- bash /home/smarton/fasth3/data/t1717/job/chaintip1717.sh
set -o pipefail
D=/home/smarton/fasth3/data/t1717/job; Q=/home/smarton/fasth3/data/t1717; STEP=tip
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
M=$Q/chain-$STEP.done; rm -f "$M"; CHAIN_STATE=$Q/chain-$STEP.state; CHAIN_LOG=$Q/chain.log; CHAIN_SSH=
CHAIN_BOX=blx04; CHAIN_TASK=1717
CHAIN_SUBMIT_WAIT=60; CHAIN_SUBMIT_TRIES=150
R=1; trap 'echo $R > "$M"' EXIT
mkdir -p $Q/tmp; [ -e $Q/tmp/tip-chain-start ] || touch $Q/tmp/tip-chain-start
for t in 1 2 3; do
  SPEC=$D/jobtip-$t.spec
  printf '%s\n' "ID=audioref-t1717-tip-$t" TASK=t1717 "CONFIG=audioref-t1717-tip-$t" TIMEOUT=600 WORKDIR=$Q \
    ENV=/home/smarton/fasth3/tt-metal/tt-project/t636/env636.yaml "CMD=bash $D/runtip1717.sh 570" \
    "# blx04 reason: build 7521c0d87053 and the twin clips of job 658 are on blx04; a build is over the guest boxes' copy limit" > $SPEC
  P=$(readlink -f $Q/out/last)
  chain_job $STEP.$t $D/blx04-submit-tip.sh $SPEC || true
  echo "try $t: job ${CHAIN_JOB_ID:-none} exit ${CHAIN_JOB_EXIT:-none}"
  O=$(readlink -f $Q/out/last)
  if [ "$O" != "$P" ]; then
    [ -s $O/rows.md ] && { echo "# job ${CHAIN_JOB_ID:-none}, $O"; cat $O/rows.md; } >> $Q/rows-$STEP.md
    if [ "${CHAIN_JOB_EXIT:-}" = 0 ] && [ -e $O/tip/done ]; then
      python3 $D/tipverdict1717.py $O/tip "${CHAIN_JOB_ID:-none}" > $Q/tip-verdict.txt 2>&1; R=$?
      tail -n 3 $Q/tip-verdict.txt; break
    fi
  fi
  [ "${CHAIN_JOB_EXIT:-}" = 7 ] || { R=6; break; }
done
exit $R
