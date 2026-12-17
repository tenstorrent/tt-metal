#!/bin/bash
# Task 2049: sends the jobs of one stage of the Flash small-first-forward pair to blx04's broker, one at a time, and
# sends the next one while the stage is not done (a job renders as many cells as fit in its 600 s). At most 4 jobs.
# usage: chain2049.sh <stage> <cells...>     e.g. chain2049.sh pair D:52 S:52 D:42 S:42 D:43 S:43 D:44 S:44
set -o pipefail
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
STAGE=${1:?stage}; shift; CELLS="$*"
[ -n "$CELLS" ] || { echo "chain2049: no cells"; exit 2; }
S=/home/smarton/fasth3/tt-metal/tt-project/t2049
Q=/home/smarton/fasth3/data/t2049; D=$Q/job; TTP=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp
# The promised time is optional for blx04's check (harness/bin/fasth3-blx04-last-resort: a submit with none waits
# behind every waiting task that has one, and a value that is not HH:MM counts as none), so it is checked here.
DUE=${T2049_DUE:-23:30}
[[ $DUE =~ ^([01]?[0-9]|2[0-3]):[0-5][0-9]$ ]] || { echo "chain2049: T2049_DUE is HH:MM, got '$DUE'"; exit 2; }
CHAIN_SSH=; CHAIN_BOX=blx04; CHAIN_TASK=2049; CHAIN_LOG=$Q/chain.log
CHAIN_SUBMIT_WAIT=30; CHAIN_SUBMIT_TRIES=600
REASON="the voice form's weights (ref2va_bf16, 27.9 GB), its cache and the voice inputs are only on blx04; the lane yyz2-c21u08 has 65 G above its /mnt/raid floor, not room for them; one FastH3 job at a time"
export FASTH3_BLX04_DUE=$DUE FASTH3_BLX04_TASK=2049 FASTH3_BLX04_REASON="$REASON"
# What job2049.sh would refuse on the box is refused here first: no broker job is spent on it.
W=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t2049
for f in /home/smarton/fasth3/data/builds/91b739f8f40b/build_Release/lib /home/smarton/fasth3/data/t1104/ref/upscaler.safetensors /home/smarton/fasth3/data/t2029/unset.inc; do
  [ -e $f ] || { echo "chain2049: missing $f, nothing submitted"; exit 3; }
done
dirty=$(git -C $W status --porcelain -- models 2>&1) || { echo "chain2049: cannot read the tree $W: $dirty"; exit 4; }
[ -z "$dirty" ] || { echo "chain2049: the tree $W has uncommitted changes under models; commit them first, nothing submitted:"; echo "$dirty" | head -n 5; exit 4; }
mkdir -p $D $Q/out-$STAGE
# (the driver's bindings record reads job2049.sh, env2049.yaml and blx04-submit.sh from $D under these names)
cp -f $S/blx04-submit.sh $S/job2049.sh $S/env2049.yaml $S/drive2049.py $D/ || { echo "chain2049: cannot copy the kit to $D"; exit 3; }
chmod +x $D/blx04-submit.sh $D/job2049.sh
rm -f $Q/chain-$STAGE.done
echo $$ > $Q/chain-$STAGE.pid
CHAIN_STATE=$Q/$STAGE.state
for t in $(seq 1 ${T2049_MAX_JOBS:-4}); do  # T2049_MAX_JOBS=1: a job cut short is not followed by another (the coordinator caps the device jobs)
  [ -e $Q/out-$STAGE/done-$STAGE ] && break
  SPEC=$D/job-$STAGE-$t.spec
  printf '%s\n' "ID=flashsmall-t2049-$STAGE-$t" TASK=t2049 "CONFIG=flashsmall-t2049-$STAGE-$t" TIMEOUT=600 WORKDIR=$Q \
    ENV=$D/env2049.yaml "CMD=bash $D/job2049.sh 570 $STAGE $CELLS" "# blx04 reason: $REASON" "# blx04 due: $DUE" > $SPEC
  chain_job $STAGE.$t $D/blx04-submit.sh $SPEC || true
  ok=${CHAIN_JOB_EXIT:-6}
  echo "$(TZ=America/Los_Angeles date +%H:%M:%S) PST $STAGE try $t: job ${CHAIN_JOB_ID:-none} exit $ok" | tee -a $Q/chain-steps.log
  $TTP note "t2049 blx04 job $STAGE try $t: broker job ${CHAIN_JOB_ID:-none} exit $ok" >/dev/null 2>&1 || true
  # 7: the job ended at its time limit or was preempted with cells left: the next job goes on from the files
  [ "$ok" = 7 ] || break
done
touch $Q/chain-$STAGE.done
