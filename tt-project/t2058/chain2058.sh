#!/bin/bash
# Task 2058: the chain of blx04 broker jobs of the matched Sol A/B. One job = one arm and one phase (job2058.sh).
# Order: the 4 s pilots of every arm first, then the 10 s tracker cases. A job that ends with 7 is sent again.
# Launch: ttp detach chain2058 --idle-ok "waits on the blx04 broker" -- bash <this file>
set -o pipefail
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
S=/home/smarton/fasth3/tt-metal/tt-project/t2058
Q=/home/smarton/fasth3/data/t2058; D=$Q/job; TTP=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp
DUE=${T2058_DUE:-07:15}
[[ $DUE =~ ^([01]?[0-9]|2[0-3]):[0-5][0-9]$ ]] || { echo "chain2058: T2058_DUE is HH:MM, got '$DUE'"; exit 2; }
ARMS=${T2058_ARMS:-"hfs ofc ofd hfd hhs ohc ohd ohk hhd"}
PHASES=${T2058_PHASES:-"p4 p10"}
CHAIN_SSH=; CHAIN_BOX=blx04; CHAIN_TASK=2058; CHAIN_LOG=$Q/chain.log
CHAIN_SUBMIT_WAIT=30; CHAIN_SUBMIT_TRIES=600
REASON="the build of Parshwa's tree and both stacks' weights and caches are on blx04 only (no weight or cache copy goes from the project host to the lane), and all arms of the A/B must run on one box"
export FASTH3_BLX04_DUE=$DUE FASTH3_BLX04_TASK=2058 FASTH3_BLX04_REASON="$REASON"
for f in $S/blx04-submit.sh $S/job2058.sh $S/env2058-his.yaml $S/env2058-ours.yaml $S/drive2058.py $S/fasth3_ab.py $S/cases1762t.json \
  $Q/tree-a1a797985f28/pytest.ini $Q/tree-0f426385c2fe/pytest.ini $Q/dit_his/minimax-h3 $Q/dit_ours/minimax-h3; do
  [ -e $f ] || { echo "chain2058: missing $f, nothing submitted"; exit 3; }
done
mkdir -p $D $Q/out $Q/cwd $Q/tmp
cp -f $S/blx04-submit.sh $S/job2058.sh $S/env2058-his.yaml $S/env2058-ours.yaml $S/drive2058.py $S/fasth3_ab.py $S/cases1762t.json $D/ \
  || { echo "chain2058: copy to $D failed, nothing submitted"; exit 3; }
chmod +x $D/blx04-submit.sh $D/job2058.sh
echo $$ > $Q/chain.pid
CHAIN_STATE=$Q/chain.state
for PHASE in $PHASES; do
  for ARM in $ARMS; do
    O=$Q/out/$ARM
    case $ARM in h*) ENVF=$D/env2058-his.yaml;; *) ENVF=$D/env2058-ours.yaml;; esac
    for t in 1 2 3 4 5 6; do
      [ -e $O/complete-$PHASE ] && break
      [ -e $O/failed-$PHASE ] && break
      SPEC=$D/job-$ARM-$PHASE-$t.spec
      printf '%s\n' "ID=sol-t2058-$ARM-$PHASE-$t" TASK=t2058 "CONFIG=sol-t2058-$ARM-$PHASE-$t" TIMEOUT=600 WORKDIR=$Q \
        ENV=$ENVF "CMD=bash $D/job2058.sh $ARM $PHASE 570" "# blx04 reason: $REASON" "# blx04 due: $DUE" > $SPEC
      chain_job $ARM.$PHASE.$t $D/blx04-submit.sh $SPEC || true
      ok=${CHAIN_JOB_EXIT:-6}
      rows=$(ls $O/$ARM-*.json 2>/dev/null | wc -l)
      echo "$(TZ=America/Los_Angeles date +%H:%M:%S) PST $ARM $PHASE try $t: job ${CHAIN_JOB_ID:-none} exit $ok, $rows clips on disk" | tee -a $Q/chain-steps.log
      $TTP note "t2058 blx04 job $ARM $PHASE try $t: broker job ${CHAIN_JOB_ID:-none} exit $ok, $rows clips of this arm on disk" >/dev/null 2>&1 || true
      [ "$ok" = 7 ] || break
    done
  done
done
touch $Q/chain.done
