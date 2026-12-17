#!/bin/bash
# Task 2065: the chain of blx04 broker jobs of the sinks pair (job2065.sh): st, se, bt, be, one job each.
# A job that ends with 7 is sent again into a fresh try folder (at most 3 tries a phase).
# Launch: ttp detach chain2065 --idle-ok "waits on the blx04 broker" -- bash <this file>
set -o pipefail
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
S=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t2065/tt-project/t2065
Q=/home/smarton/fasth3/data/t2065; D=$Q/job; H=/home/smarton/fasth3/tt-metal/tt-project/harness/bin; TTP=$H/ttp
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
DUE=${T2065_DUE:-07:30}
[[ $DUE =~ ^([01]?[0-9]|2[0-3]):[0-5][0-9]$ ]] || { echo "chain2065: T2065_DUE is HH:MM, got '$DUE'"; exit 2; }
STEPS=${T2065_STEPS:-"st se bt be"}
CHAIN_SSH=; CHAIN_BOX=blx04; CHAIN_TASK=2065; CHAIN_LOG=$Q/chain.log
CHAIN_SUBMIT_WAIT=30; CHAIN_SUBMIT_TRIES=600
REASON="the start noise, pictures, weights and kernel caches of task 2058's arms are on the project host only (no weight or cache copies go to the lane), and the route to yyz2-c21u08 has been down since about 03:06 PST 12-17"
export FASTH3_BLX04_DUE=$DUE FASTH3_BLX04_TASK=2065 FASTH3_BLX04_REASON="$REASON"
KIT="blx04-submit.sh job2065.sh env2065.yaml drive2065.py fasth3_ab.py cases1762t.json rows2065.py"
for f in $KIT; do [ -e $S/$f ] || { echo "chain2065: missing $S/$f, nothing submitted"; exit 3; }; done
for f in $Q/tree-11f4a10239ba/pytest.ini $Q/dit_ours/minimax-h3; do
  [ -e $f ] || { echo "chain2065: missing $f, nothing submitted"; exit 3; }
done
mkdir -p $D $Q/out $Q/cwd $Q/tmp
for f in $KIT; do   # a running job may be reading the old file: put the new one in place by rename
  cmp -s $S/$f $D/$f || { cp -f $S/$f $D/$f.new.$$ && chmod --reference=$S/$f $D/$f.new.$$ && mv -f $D/$f.new.$$ $D/$f; } \
    || { echo "chain2065: copy of $f to $D failed, nothing submitted"; exit 3; }
done
chmod +x $D/blx04-submit.sh $D/job2065.sh
echo $$ > $Q/chain.pid
CHAIN_STATE=$Q/chain.state
rm -f $Q/chain.done
for PHASE in $STEPS; do
  for t in 1 2 3; do
    [ -e $Q/out/complete-$PHASE ] && break
    [ -e $Q/out/failed-$PHASE ] && break
    SPEC=$D/job-$PHASE-$t.spec
    printf '%s\n' "ID=sol-t2065-$PHASE-$t" TASK=t2065 "CONFIG=sol-t2065-$PHASE-$t" TIMEOUT=600 WORKDIR=$Q \
      ENV=$D/env2065.yaml "CMD=bash $D/job2065.sh $PHASE 570" "# blx04 reason: $REASON" "# blx04 due: $DUE" > $SPEC.new && mv -f $SPEC.new $SPEC
    chain_job $PHASE.$t $D/blx04-submit.sh $SPEC || true
    ok=${CHAIN_JOB_EXIT:-6}
    echo "$(TZ=America/Los_Angeles date +%H:%M:%S) PST $PHASE try $t: job ${CHAIN_JOB_ID:-none} exit $ok" | tee -a $Q/chain-steps.log
    $TTP note "t2065 blx04 job $PHASE try $t: broker job ${CHAIN_JOB_ID:-none} exit $ok" >/dev/null 2>&1 || true
    [ "$ok" = 0 ] || [ "$ok" = 7 ] || break
  done
  if [ $PHASE = st ] && [ -e $Q/out/complete-st ] && [ ! -e $Q/sent-first ]; then
    line=$($PY $D/rows2065.py st --first 2>/dev/null)
    [ -n "$line" ] && $TTP note "$line" >/dev/null 2>&1 && touch $Q/sent-first
  fi
done
touch $Q/chain.done
echo "$(TZ=America/Los_Angeles date +%H:%M:%S) PST chain2065 ended" | tee -a $Q/chain-steps.log
