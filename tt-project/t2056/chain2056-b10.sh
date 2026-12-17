#!/bin/bash
# Task 2056: sends the Flash voice + picture overlap pair to blx04's broker, one job at a time, and sends the same job
# again while seeds are left (a job renders as many clips as fit in its 600 s). At most 3 jobs.
# usage: chain2056.sh
set -o pipefail
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
S=/home/smarton/fasth3/tt-metal/tt-project/t2056
Q=/home/smarton/fasth3/data/t2056; D=$Q/job; O=$Q/out/flash-b10; TTP=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp
DUE=${T2056_DUE:-02:00}
[[ $DUE =~ ^([01]?[0-9]|2[0-3]):[0-5][0-9]$ ]] || { echo "chain2056: T2056_DUE is HH:MM, got '$DUE'"; exit 2; }
CHAIN_SSH=; CHAIN_BOX=blx04; CHAIN_TASK=2056; CHAIN_LOG=$Q/chain.log
CHAIN_SUBMIT_WAIT=30; CHAIN_SUBMIT_TRIES=600
REASON="a model whose weights and warm caches are staged only on blx04 runs there, since no weights are copied to the lane (Flash ref2va_bf16 and its reference cache); one FastH3 job at a time, users first"
export FASTH3_BLX04_DUE=$DUE FASTH3_BLX04_TASK=2056 FASTH3_BLX04_REASON="$REASON"
for f in /home/smarton/fasth3/data/builds/91b739f8f40b/build_Release/lib /home/smarton/fasth3/data/t2029/unset.inc $Q/in/flash \
  $Q/tree-0f426385c2fe/COMMIT; do
  [ -e $f ] || { echo "chain2056: missing $f, nothing submitted"; exit 3; }
done
mkdir -p $D $O $Q/cwd $Q/tmp
cp -f $S/blx04-submit.sh $S/job2056-b10.sh $S/env2056.yaml $S/drive2056.py $S/fasth3_ab.py $D/ || { echo "chain2056: cannot copy the kit to $D"; exit 3; }
chmod +x $D/blx04-submit.sh $D/job2056-b10.sh
echo $$ > $Q/chain-flash-b10.pid
CHAIN_STATE=$Q/flash-b10.state
for t in 1 2 3; do
  [ -e $O/complete ] && break
  SPEC=$D/job-flashb10-$t.spec
  printf '%s\n' "ID=overlap-t2056-flashb10-$t" TASK=t2056 "CONFIG=overlap-t2056-flashb10-$t" TIMEOUT=600 WORKDIR=$Q \
    ENV=$D/env2056.yaml "CMD=bash $D/job2056-b10.sh 570" "# blx04 reason: $REASON" "# blx04 due: $DUE" > $SPEC
  chain_job flashb10.$t $D/blx04-submit.sh $SPEC || true
  ok=${CHAIN_JOB_EXIT:-6}
  echo "$(TZ=America/Los_Angeles date +%H:%M:%S) PST flash-b10 try $t: job ${CHAIN_JOB_ID:-none} exit $ok" | tee -a $Q/chain-steps.log
  $TTP note "t2056 blx04 job flash-b10 try $t: broker job ${CHAIN_JOB_ID:-none} exit $ok" >/dev/null 2>&1 || true
  [ "$ok" = 7 ] || break
done
touch $Q/chain-flash-b10.done
