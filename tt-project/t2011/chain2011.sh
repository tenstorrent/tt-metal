#!/bin/bash
# Task 2011: sends the jobs of one stage of the Flash sparse schedule test to blx04's broker, one at a time, and
# sends the next one while the stage is not done (a job renders as many cells as fit in its 600 s).
# usage: chain2011.sh <stage> <cells...>     e.g. chain2011.sh pilot D:42 M234:42 N:42 NE:42
set -o pipefail
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
STAGE=${1:?stage}; shift; CELLS="$*"
S=/home/smarton/fasth3/tt-metal/tt-project/t2011
Q=/home/smarton/fasth3/data/t2011; D=$Q/job; TTP=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp
DUE=${T2011_DUE:-16:00}
CHAIN_SSH=; CHAIN_BOX=blx04; CHAIN_TASK=2011; CHAIN_LOG=$Q/chain.log
CHAIN_SUBMIT_WAIT=30; CHAIN_SUBMIT_TRIES=600
REASON="the voice form's weights and cache (ref2va_bf16) are only on blx04: yyz2-c21u08 and f201 hold fl2va_bf16 only, f201 is held by a live stream and /mnt/raid on yyz2-c21u08 is near its 200 G floor (checked 15:18 PST 12-16); rows promised in chat for $DUE PST"
export FASTH3_BLX04_DUE=$DUE FASTH3_BLX04_TASK=2011 FASTH3_BLX04_REASON="$REASON"
mkdir -p $D $Q/out
cp -f $S/blx04-submit.sh $S/job2011.sh $S/env2011.yaml $S/drive2011.py $D/
rm -f $Q/chain-$STAGE.done
echo $$ > $Q/chain-$STAGE.pid
CHAIN_STATE=$Q/$STAGE.state
for t in 1 2 3 4; do
  [ -e $Q/out/done-$STAGE ] && break
  SPEC=$D/job-$STAGE-$t.spec
  printf '%s\n' "ID=flashsparse-t2011-$STAGE-$t" TASK=t2011 "CONFIG=flashsparse-t2011-$STAGE-$t" TIMEOUT=600 WORKDIR=$Q \
    ENV=$D/env2011.yaml "CMD=bash $D/job2011.sh 570 $STAGE $CELLS" "# blx04 reason: $REASON" "# blx04 due: $DUE" > $SPEC
  chain_job $STAGE.$t $D/blx04-submit.sh $SPEC || true
  ok=${CHAIN_JOB_EXIT:-6}
  echo "$(TZ=America/Los_Angeles date +%H:%M:%S) PST $STAGE try $t: job ${CHAIN_JOB_ID:-none} exit $ok" | tee -a $Q/chain-steps.log
  $TTP note "t2011 blx04 job $STAGE try $t: broker job ${CHAIN_JOB_ID:-none} exit $ok" >/dev/null 2>&1 || true
  # 7: the job ended at its time limit or was preempted with cells left: the next job goes on from the files
  [ "$ok" = 7 ] || break
done
touch $Q/chain-$STAGE.done
