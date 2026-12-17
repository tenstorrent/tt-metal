#!/bin/bash
# Task 2076: the chain of blx04 broker jobs for the per-forward sound dumps of the dense arm and the C2S coarse-only arm
# of HyperFlow-Flash (job2076.sh; one config, dump1; dump0 = the same untraced, only if asked with T2076_CONFIGS).
# At most 570 s in a 600 s broker limit; a job that ends with 7 is sent again (an arm on disk is skipped).
# From tt-project/t2069/chain2069.sh.
# Launch (from the project root): ttp detach chain2076 --idle-ok "waits on the blx04 broker" -- bash <this file>
set -o pipefail
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
S=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
Q=/home/smarton/fasth3/data/t2076; D=$Q/kit; H=/home/smarton/fasth3/tt-metal/tt-project/harness/bin; TTP=$H/ttp
DUE=${T2076_DUE:-14:30}
[[ $DUE =~ ^([01]?[0-9]|2[0-3]):[0-5][0-9]$ ]] || { echo "chain2076: T2076_DUE is HH:MM, got '$DUE'"; exit 2; }
CONFIGS=${T2076_CONFIGS:-dump1}
CHAIN_SSH=; CHAIN_BOX=blx04; CHAIN_TASK=2076; CHAIN_LOG=$Q/chain2076.log
CHAIN_SUBMIT_WAIT=30; CHAIN_SUBMIT_TRIES=600
REASON="the hedgehog packet, the Flash weights and the built C2S tree of job 432 are on the project host only, and the job is a few minutes."
export FASTH3_BLX04_DUE=$DUE FASTH3_BLX04_TASK=2076 FASTH3_BLX04_REASON="$REASON"
KIT="blx04-submit.sh job2076.sh env2076.yaml drive2076.py"
TREE=/home/smarton/fasth3/data/t2069/tree-2e7c94ca15d4; K69=/home/smarton/fasth3/data/t2069/kit
for f in $KIT; do [ -e $S/$f ] || { echo "chain2076: missing $S/$f, nothing submitted"; exit 3; }; done
for f in $TREE/pytest.ini $TREE/TREE_COMMIT /home/smarton/fasth3/data/t2058/dit_ours/minimax-h3 \
         /home/smarton/fasth3/data/builds/91b739f8f40b/build_Release/lib $K69/drive2069.py $K69/fasth3_ab.py; do
  [ -e $f ] || { echo "chain2076: missing $f, nothing submitted"; exit 3; }
done
[ -e $Q/chain2076.pid ] && [ "$(cat $Q/chain2076.pid)" != $$ ] && kill -0 "$(cat $Q/chain2076.pid)" 2>/dev/null \
  && { echo "chain2076: another chain2076 still runs (pid $(cat $Q/chain2076.pid)), nothing submitted"; exit 3; }
mkdir -p $D $Q/out $Q/cwd $Q/tmp
for f in $KIT; do   # a running job may be reading the old file: put the new one in place by rename
  cmp -s $S/$f $D/$f || { cp -f $S/$f $D/$f.new.$$ && chmod --reference=$S/$f $D/$f.new.$$ && mv -f $D/$f.new.$$ $D/$f; } \
    || { echo "chain2076: copy of $f to $D failed, nothing submitted"; exit 3; }
done
for f in drive2069.py fasth3_ab.py; do   # my own copies of task 2069's clip flow and its helper: taken once, then fixed
  [ -e $D/$f ] || { cp -f $K69/$f $D/$f.new.$$ && mv -f $D/$f.new.$$ $D/$f; } || { echo "chain2076: copy of $f failed"; exit 3; }
done
sha256sum $D/drive2069.py $D/drive2076.py $D/job2076.sh > $D/KIT.sha256
chmod +x $D/blx04-submit.sh $D/job2076.sh
echo $$ > $Q/chain2076.pid
CHAIN_STATE=$Q/chain2076.state
ENVF=$D/env2076.yaml; MAX=4

for CONFIG in $CONFIGS; do
  O=$Q/out/$CONFIG
  CMD="bash $D/job2076.sh $CONFIG 570"
  for t in $(seq 1 $MAX); do
    [ -e $O/complete-$CONFIG ] && break
    [ -e $O/failed-$CONFIG ] && break
    SPEC=$D/job-$CONFIG-$t.spec
    printf '%s\n' "ID=c2s-t2076-$CONFIG-$t" TASK=t2076 "CONFIG=c2s-t2076-$CONFIG-$t" TIMEOUT=600 WORKDIR=$Q \
      ENV=$ENVF "CMD=$CMD" "# blx04 reason: $REASON" "# blx04 due: $DUE" > $SPEC.new && mv -f $SPEC.new $SPEC
    chain_job $CONFIG.$t $D/blx04-submit.sh $SPEC || true
    ok=${CHAIN_JOB_EXIT:-6}
    rows=$(ls $O/*-s42.json 2>/dev/null | wc -l); metas=$(ls $O/dump/*/meta.json 2>/dev/null | wc -l)
    echo "$(TZ=America/Los_Angeles date +%H:%M:%S) PST $CONFIG try $t: job ${CHAIN_JOB_ID:-none} exit $ok, $rows rows and $metas dump folders on disk in $O" | tee -a $Q/chain2076-steps.log
    $TTP note "t2076 blx04 job $CONFIG try $t: broker job ${CHAIN_JOB_ID:-none} exit $ok, $rows arm rows and $metas dump folders (control, coarse, audio4; seed 42) on disk in $O" >/dev/null 2>&1 || true
    [ "$ok" = 7 ] || break
  done
done
touch $Q/chain2076.done
