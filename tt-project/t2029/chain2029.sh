#!/bin/bash
# Task 2029: sends the jobs of one stage of the N-E4 arm of the Flash sparse schedule to blx04's broker, one at a
# time, and sends the next one while the stage is not done (a job renders as many cells as fit in its 600 s).
# usage: chain2029.sh <stage> <cells...>     e.g. chain2029.sh ne4 D:52 NE4:52 D:52 NE4:52
set -o pipefail
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
STAGE=${1:?stage}; shift; CELLS="$*"
S=/home/smarton/fasth3/tt-metal/tt-project/t2029
Q=/home/smarton/fasth3/data/t2029; D=$Q/job; TTP=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp
DUE=${T2029_DUE:-19:00}
CHAIN_SSH=; CHAIN_BOX=blx04; CHAIN_TASK=2029; CHAIN_LOG=$Q/chain.log
CHAIN_SUBMIT_WAIT=30; CHAIN_SUBMIT_TRIES=600
REASON="task 2011's kit, saved inputs and dense clips of jobs 228 and 236 are on blx04, and the voice form's weights and cache (ref2va_bf16) are only there, so the row needs no copy; rows promised in chat for $DUE PST"
[ "$STAGE" != key ] || REASON="the reference job's weights (26.0 GiB) and the ref2va cache leaf (37.3 GiB) are only on blx04, a copy to the lane runs at about 1 MB/s; the key's landing is promised in chat for $DUE PST"
export FASTH3_BLX04_DUE=$DUE FASTH3_BLX04_TASK=2029 FASTH3_BLX04_REASON="$REASON"
mkdir -p $D $Q/out-$STAGE
cp -f $S/blx04-submit.sh $S/job2029.sh $S/env2029.yaml $S/drive2029.py $S/drive2029k.py $D/
# the driver's bindings record reads the job script and the env file under task 2011's names
cp -f $S/job2029.sh $D/job2011.sh; cp -f $S/env2029.yaml $D/env2011.yaml
rm -f $Q/chain-$STAGE.done
echo $$ > $Q/chain-$STAGE.pid
CHAIN_STATE=$Q/$STAGE.state
for t in 1 2 3 4; do
  [ -e $Q/out-$STAGE/done-$STAGE ] && break
  SPEC=$D/job-$STAGE-$t.spec
  printf '%s\n' "ID=flashne4-t2029-$STAGE-$t" TASK=t2029 "CONFIG=flashne4-t2029-$STAGE-$t" TIMEOUT=600 WORKDIR=$Q \
    ENV=$D/env2029.yaml "CMD=bash $D/job2029.sh 570 $STAGE $CELLS" "# blx04 reason: $REASON" "# blx04 due: $DUE" > $SPEC
  chain_job $STAGE.$t $D/blx04-submit.sh $SPEC || true
  ok=${CHAIN_JOB_EXIT:-6}
  echo "$(TZ=America/Los_Angeles date +%H:%M:%S) PST $STAGE try $t: job ${CHAIN_JOB_ID:-none} exit $ok" | tee -a $Q/chain-steps.log
  $TTP note "t2029 blx04 job $STAGE try $t: broker job ${CHAIN_JOB_ID:-none} exit $ok" >/dev/null 2>&1 || true
  # 7: the job ended at its time limit or was preempted with cells left: the next job goes on from the files
  [ "$ok" = 7 ] || break
done
touch $Q/chain-$STAGE.done
