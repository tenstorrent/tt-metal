#!/bin/bash
# Task 2069: the chain of blx04 broker jobs for the C2S pair on HyperFlow-Flash, first + last picture with a voice.
# One config, coarse1: arm control and arm coarse (MINIMAX_H3_FLASH_C2S=coarse) in one job (job2069.sh), one model load,
# 10 s 1344x768, seed 42 (seed 41 untimed), each clip an MP4 with sound. At most 570 s in a 600 s broker limit; a job
# that ends with 7 is sent again (a clip on disk is skipped). From tt-project/t2058/chain2064.sh.
# Launch (from the worktree root): ttp detach chain2069 --idle-ok "waits on the blx04 broker" -- bash <this file>
set -o pipefail
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
S=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
Q=/home/smarton/fasth3/data/t2069; D=$Q/kit; H=/home/smarton/fasth3/tt-metal/tt-project/harness/bin; TTP=$H/ttp
DUE=${T2069_DUE:-12:45}
[[ $DUE =~ ^([01]?[0-9]|2[0-3]):[0-5][0-9]$ ]] || { echo "chain2069: T2069_DUE is HH:MM, got '$DUE'"; exit 2; }
CONFIGS=${T2069_CONFIGS:-coarse1}
CHAIN_SSH=; CHAIN_BOX=blx04; CHAIN_TASK=2069; CHAIN_LOG=$Q/chain2069.log
CHAIN_SUBMIT_WAIT=30; CHAIN_SUBMIT_TRIES=600
REASON="the matched control of task 2064, the Flash Ref2VA weights and the warm kernel caches are on the project host, both arms of the pair run in one job on that box, and the order asks for file paths there."
export FASTH3_BLX04_DUE=$DUE FASTH3_BLX04_TASK=2069 FASTH3_BLX04_REASON="$REASON"
KIT="blx04-submit.sh job2069.sh env2069.yaml drive2069.py fasth3_ab.py prof2069.py"
TREE=$Q/tree-${T2069_TREE:-237ff7bee8f8}  # T2069_TREE: another staged commit (12 characters)
for f in $KIT; do [ -e $S/$f ] || { echo "chain2069: missing $S/$f, nothing submitted"; exit 3; }; done
for f in $TREE/pytest.ini $TREE/TREE_COMMIT /home/smarton/fasth3/data/t2058/dit_ours/minimax-h3 \
         /home/smarton/fasth3/data/builds/91b739f8f40b/build_Release/lib; do
  [ -e $f ] || { echo "chain2069: missing $f, nothing submitted (the tree: stage-tree.sh ${TREE##*tree-})"; exit 3; }
done
[ -e $Q/chain2069.pid ] && [ "$(cat $Q/chain2069.pid)" != $$ ] && kill -0 "$(cat $Q/chain2069.pid)" 2>/dev/null \
  && { echo "chain2069: another chain2069 still runs (pid $(cat $Q/chain2069.pid)), nothing submitted"; exit 3; }
mkdir -p $D $Q/out $Q/cwd $Q/tmp
for f in $KIT; do   # a running job may be reading the old file: put the new one in place by rename
  cmp -s $S/$f $D/$f || { cp -f $S/$f $D/$f.new.$$ && chmod --reference=$S/$f $D/$f.new.$$ && mv -f $D/$f.new.$$ $D/$f; } \
    || { echo "chain2069: copy of $f to $D failed, nothing submitted"; exit 3; }
done
chmod +x $D/blx04-submit.sh $D/job2069.sh
echo $$ > $Q/chain2069.pid
CHAIN_STATE=$Q/chain2069.state
ENVF=$D/env2069.yaml; MAX=6

for CONFIG in $CONFIGS; do
  O=$Q/out/$CONFIG
  CMD="bash $D/job2069.sh $CONFIG 570 ${TREE##*tree-}"
  for t in $(seq 1 $MAX); do
    [ -e $O/complete-$CONFIG ] && break
    [ -e $O/failed-$CONFIG ] && break
    SPEC=$D/job-$CONFIG-$t.spec
    printf '%s\n' "ID=c2s-t2069-$CONFIG-$t" TASK=t2069 "CONFIG=c2s-t2069-$CONFIG-$t" TIMEOUT=600 WORKDIR=$Q \
      ENV=$ENVF "CMD=$CMD" "# blx04 reason: $REASON" "# blx04 due: $DUE" > $SPEC.new && mv -f $SPEC.new $SPEC
    chain_job $CONFIG.$t $D/blx04-submit.sh $SPEC || true
    ok=${CHAIN_JOB_EXIT:-6}
    rows=$(ls $O/*-s4[0-9].json 2>/dev/null | wc -l); clips=$(ls $O/*-s4[0-9].mp4 2>/dev/null | wc -l)
    echo "$(TZ=America/Los_Angeles date +%H:%M:%S) PST $CONFIG try $t: job ${CHAIN_JOB_ID:-none} exit $ok, $rows rows and $clips MP4s on disk in $O" | tee -a $Q/chain2069-steps.log
    $TTP note "t2069 blx04 job $CONFIG try $t: broker job ${CHAIN_JOB_ID:-none} exit $ok, $rows rows and $clips MP4s on disk in $O" >/dev/null 2>&1 || true
    $TTP progress report result --key "t2069-$CONFIG-$t" "broker job ${CHAIN_JOB_ID:-none} of $CONFIG ended with exit $ok: $rows rows and $clips MP4s on disk in $O" >/dev/null 2>&1 || true
    [ "$ok" = 7 ] || break
  done
done
touch $Q/chain2069.done
