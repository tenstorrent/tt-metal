#!/bin/bash
# Task 2052: sends the jobs of one cell (voice or pics) of the balanced-pins pair to blx04's broker, one at a time, and
# sends the next one while the cell is not done (a job renders as many clips as fit in its 600 s). At most 4 jobs.
# usage: chain2052.sh <cell voice|pics> <arm order, e.g. served,pins> [seeds]
set -o pipefail
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
CELL=${1:?cell}; ORDER=${2:?arms}; SEEDS=${3:-42,43,44,52}; STAGE=pair
S=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t2052/tt-project/t2052
Q=/home/smarton/fasth3/data/t2052; D=$Q/job; TTP=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp
DUE=${T2052_DUE:-23:30}
[[ $DUE =~ ^([01]?[0-9]|2[0-3]):[0-5][0-9]$ ]] || { echo "chain2052: T2052_DUE is HH:MM, got '$DUE'"; exit 2; }
CHAIN_SSH=; CHAIN_BOX=blx04; CHAIN_TASK=2052; CHAIN_LOG=$Q/chain.log
CHAIN_SUBMIT_WAIT=30; CHAIN_SUBMIT_TRIES=600
REASON="the Flash reference weights (ref2va_bf16, 27.9 GB plus a 62 GiB cache) and the voice and picture inputs are only on blx04; yyz2-c21u08 has no room for them above its 200 G floor; one FastH3 job at a time"
export FASTH3_BLX04_DUE=$DUE FASTH3_BLX04_TASK=2052 FASTH3_BLX04_REASON="$REASON"
W=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t2052
for f in /home/smarton/fasth3/data/builds/91b739f8f40b/build_Release/lib /home/smarton/fasth3/data/t2029/unset.inc $Q/in/$CELL; do
  [ -e $f ] || { echo "chain2052: missing $f, nothing submitted"; exit 3; }
done
dirty=$(git -C $W status --porcelain -- models 2>&1) || { echo "chain2052: cannot read the tree $W: $dirty"; exit 4; }
[ -z "$dirty" ] || { echo "chain2052: the tree $W has uncommitted changes under models, nothing submitted:"; echo "$dirty" | head -n 5; exit 4; }
mkdir -p $D $Q/out-$STAGE $Q/cwd $Q/tmp
cp -f $S/blx04-submit.sh $S/job2052.sh $S/env2052.yaml $S/drive2052.py $D/ || { echo "chain2052: cannot copy the kit to $D"; exit 3; }
chmod +x $D/blx04-submit.sh $D/job2052.sh
echo $$ > $Q/chain-$CELL.pid
CHAIN_STATE=$Q/$CELL.state
for t in 1 2 3 4; do
  [ -e $Q/out-$STAGE/$CELL-served/done ] && [ -e $Q/out-$STAGE/$CELL-pins/done ] && break
  SPEC=$D/job-$CELL-$t.spec
  printf '%s\n' "ID=flashpins-t2052-$CELL-$t" TASK=t2052 "CONFIG=flashpins-t2052-$CELL-$t" TIMEOUT=600 WORKDIR=$Q \
    ENV=$D/env2052.yaml "CMD=bash $D/job2052.sh 570 $STAGE $CELL $ORDER $SEEDS" "# blx04 reason: $REASON" "# blx04 due: $DUE" > $SPEC
  chain_job $CELL.$t $D/blx04-submit.sh $SPEC || true
  ok=${CHAIN_JOB_EXIT:-6}
  echo "$(TZ=America/Los_Angeles date +%H:%M:%S) PST $CELL try $t: job ${CHAIN_JOB_ID:-none} exit $ok" | tee -a $Q/chain-steps.log
  $TTP note "t2052 blx04 job $CELL try $t: broker job ${CHAIN_JOB_ID:-none} exit $ok" >/dev/null 2>&1 || true
  [ "$ok" = 7 ] || break
done
touch $Q/chain-$CELL.done
