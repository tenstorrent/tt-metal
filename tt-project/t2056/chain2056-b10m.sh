#!/bin/bash
# Task 2056: sends the 10-at-once overlap job of LightX2V (lx) and HyperFlow (hf) to blx04's broker, one job at a time,
# and sends the same job again while an arm is left (exit 7). At most 3 jobs a model. blx04 only because the lane
# yyz2-c21u08 is down (its broker held the device 12-17 01:35 PST, then no ssh banner).
# usage: chain2056-b10m.sh <lx|hf>...
set -o pipefail
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
S=/home/smarton/fasth3/tt-metal/tt-project/t2056
Q=/home/smarton/fasth3/data/t2056; D=$Q/job; TTP=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp
SRC=/home/smarton/fasth3/data/t1912/in
DUE=${T2056_DUE:-03:00}
[[ $DUE =~ ^([01]?[0-9]|2[0-3]):[0-5][0-9]$ ]] || { echo "chain2056: T2056_DUE is HH:MM, got '$DUE'"; exit 2; }
[ $# -ge 1 ] || { echo "chain2056-b10m: no model"; exit 2; }
for m in "$@"; do case $m in lx | hf) ;; *) echo "chain2056-b10m: model '$m' is not lx or hf"; exit 2 ;; esac; done
CHAIN_SSH=; CHAIN_BOX=blx04; CHAIN_TASK=2056; CHAIN_LOG=$Q/chain.log
CHAIN_SUBMIT_WAIT=30; CHAIN_SUBMIT_TRIES=600
REASON="the lane yyz2-c21u08 is down (its broker held the device 12-17 01:35 PST for device recovery, chip(s) left PCIe bus; from 01:36 PST the box gives no ssh banner), so its job goes to blx04's broker (coordinator update 00:03 PST); one FastH3 job at a time, users first"
export FASTH3_BLX04_DUE=$DUE FASTH3_BLX04_TASK=2056 FASTH3_BLX04_REASON="$REASON"
for f in /home/smarton/fasth3/data/builds/91b739f8f40b/build_Release/lib /home/smarton/fasth3/data/t2029/unset.inc $SRC/home.png \
  $SRC/prompt.txt $Q/tree-0f426385c2fe/COMMIT; do
  [ -e $f ] || { echo "chain2056-b10m: missing $f, nothing submitted"; exit 3; }
done
mkdir -p $D $Q/in/start $Q/cwd $Q/tmp
cp -f $SRC/home.png $SRC/prompt.txt $Q/in/start/ || { echo "chain2056-b10m: cannot copy the inputs"; exit 3; }
cp -f $S/blx04-submit.sh $S/job2056-b10m.sh $S/env2056.yaml $S/drive2056.py $S/fasth3_ab.py $D/ || { echo "chain2056-b10m: cannot copy the kit to $D"; exit 3; }
chmod +x $D/blx04-submit.sh $D/job2056-b10m.sh
rc=0
for m in "$@"; do
  O=$Q/out/$m-b10; mkdir -p $O
  CHAIN_STATE=$Q/$m-b10.state
  for t in 1 2 3; do
    [ -e $O/complete ] && break
    SPEC=$D/job-${m}b10-$t.spec
    printf '%s\n' "ID=overlap-t2056-${m}b10-$t" TASK=t2056 "CONFIG=overlap-t2056-${m}b10-$t" TIMEOUT=600 WORKDIR=$Q \
      ENV=$D/env2056.yaml "CMD=bash $D/job2056-b10m.sh $m 570" "# blx04 reason: $REASON" "# blx04 due: $DUE" > $SPEC
    chain_job ${m}b10.$t $D/blx04-submit.sh $SPEC || true
    ok=${CHAIN_JOB_EXIT:-6}
    echo "$(TZ=America/Los_Angeles date +%H:%M:%S) PST $m-b10 try $t: job ${CHAIN_JOB_ID:-none} exit $ok" | tee -a $Q/chain-steps.log
    $TTP note "t2056 blx04 job $m-b10 try $t: broker job ${CHAIN_JOB_ID:-none} exit $ok" >/dev/null 2>&1 || true
    [ "$ok" = 7 ] || break
  done
  [ -e $O/complete ] || { echo "$m-b10 is not complete: the chain stops here"; rc=6; break; }
done
touch $Q/chain-b10m.done
exit $rc
