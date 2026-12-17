#!/bin/bash
# Task 2064 (the two modes task 2058 left open): the chain of blx04 broker jobs on the voice scene, Flash 6 forwards,
# 10 s 1344x768, seeds 42-44 (seed 41 untimed). One job = one arm and one phase (job2058.sh), at most 570 s in a 600 s
# broker limit; a job that ends with 7 is sent again (the proxy's cold ref2va build takes several).
# Arms: hvs = the proxy with server change 5712's six switches, ovc = ours with his Sol settings, ovd = ours as served.
# Phases: vr = picture references (Ref2VA), vv = first + last with a voice (ours only; the proxy's tree has no anchored
# reference picture), vt = the text twin, vb = the text twin and the first + last twin.
# 10 at once (update of 06:20 PST): T2064_STEPS="bf:br bf:bw", both arms (as served, his Sol settings) in each job.
# Launch: ttp detach chain2064 --idle-ok "waits on the blx04 broker" -- bash <this file>
set -o pipefail
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
S=/home/smarton/fasth3/tt-metal/tt-project/t2058
Q=/home/smarton/fasth3/data/t2058; D=$Q/job; H=/home/smarton/fasth3/tt-metal/tt-project/harness/bin; TTP=$H/ttp
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
DUE=${T2064_DUE:-09:30}
[[ $DUE =~ ^([01]?[0-9]|2[0-3]):[0-5][0-9]$ ]] || { echo "chain2064: T2064_DUE is HH:MM, got '$DUE'"; exit 2; }
STEPS=${T2064_STEPS:-"ovc:vr ovd:vr ovc:vv ovd:vv hvs:vr hvs:vt ovc:vb ovd:vb"}
CHAIN_SSH=; CHAIN_BOX=blx04; CHAIN_TASK=2064; CHAIN_LOG=$Q/chain2064.log
CHAIN_SUBMIT_WAIT=30; CHAIN_SUBMIT_TRIES=600
REASON="the proxy's tree, both builds and both stacks' weights and caches are on blx04 only (no weight or cache copy goes from the project host to a lane), and all arms of the A/B must run on one box"
export FASTH3_BLX04_DUE=$DUE FASTH3_BLX04_TASK=2064 FASTH3_BLX04_REASON="$REASON"
KIT="blx04-submit.sh job2058.sh env2058-his.yaml env2058-ours.yaml drive2058.py fasth3_ab.py cases1762t.json cases2064.json pair2058.py rows2064.py b10rows2058.py"
for f in $KIT; do [ -e $S/$f ] || { echo "chain2064: missing $S/$f, nothing submitted"; exit 3; }; done
for f in $Q/tree-a1a797985f28/pytest.ini $Q/tree-0f426385c2fe/pytest.ini $Q/dit_his/minimax-h3 $Q/dit_ours/minimax-h3; do
  [ -e $f ] || { echo "chain2064: missing $f, nothing submitted"; exit 3; }
done
[ -e $Q/chain.pid ] && kill -0 "$(cat $Q/chain.pid)" 2>/dev/null && { echo "chain2064: task 2058's chain still runs, nothing submitted"; exit 3; }
mkdir -p $D $Q/out $Q/cwd $Q/tmp
for f in $KIT; do   # a running job may be reading the old file: put the new one in place by rename
  cmp -s $S/$f $D/$f || { cp -f $S/$f $D/$f.new.$$ && chmod --reference=$S/$f $D/$f.new.$$ && mv -f $D/$f.new.$$ $D/$f; } \
    || { echo "chain2064: copy of $f to $D failed, nothing submitted"; exit 3; }
done
chmod +x $D/blx04-submit.sh $D/job2058.sh
echo $$ > $Q/chain2064.pid
CHAIN_STATE=$Q/chain2064.state

after_job() {   # host CPUs only, in the background: the seconds rows of the arm and the pair folders of a complete phase
  local ARM=$1 PHASE=$2 line tok n kinds k arms
  [ -e $Q/out/$ARM/complete-$PHASE ] || return 0
  case $PHASE in br|bw)   # 10 at once: one line per arm of the job, beside the single-clip row
    line=$($PY $D/b10rows2058.py $ARM $PHASE 2>/dev/null | tr '\n' '|' | sed 's/|$//; s/|/ || /g')
    [ -n "$line" ] && $TTP note "ROWS t2064 10 at once ($ARM $PHASE, blx04, voice scene, ours only; the proxy at 10 at once: not measured) $line" >/dev/null 2>&1
    return 0;;
  esac
  line=$($PY $D/rows2064.py --arm $ARM 2>/dev/null | tr '\n' '|' | sed 's/|$//; s/|/ || /g')
  [ -n "$line" ] && [ "$line" != "$(cat $Q/sent2064-$ARM-$PHASE 2>/dev/null)" ] \
    && $TTP note "ROWS t2064 ($ARM $PHASE, blx04, 10 s 1344x768 Flash 6 fwd, voice scene; proxy rows: Console deployed identity unverified) $line" >/dev/null 2>&1 \
    && echo "$line" > $Q/sent2064-$ARM-$PHASE
  case $PHASE in vr) kinds=r;; vv) kinds=v;; vt) kinds=t;; vb) kinds="t e";; esac
  for k in $kinds; do
    [ $k = v ] || [ $k = e ] && arms=ovd,ovc || arms=hvs,ovc,ovd
    for s in 42 43 44; do
      tok=vo-n243-$k-s$s
      n=$(ls $Q/out/{hvs,ovc,ovd}/*-$tok.json 2>/dev/null | wc -l)
      [ $n -ge 2 ] && [ "$n" != "$(cat $Q/pair-$tok.n 2>/dev/null)" ] || continue
      flock $Q/pair2064.lock $H/fasth3-cpu $PY $D/pair2058.py $tok --arms $arms >> $Q/pair2064.log 2>&1 && echo $n > $Q/pair-$tok.n
    done
  done
}

for STEP in $STEPS; do
  ARM=${STEP%%:*}; PHASE=${STEP##*:}
  O=$Q/out/$ARM
  case $ARM in h*) ENVF=$D/env2058-his.yaml; MAX=14;; *) ENVF=$D/env2058-ours.yaml; MAX=6;; esac
  CMD="bash $D/job2058.sh $ARM $PHASE 570"; GLOB="$O/$ARM-*.json"
  for t in $(seq 1 $MAX); do
    [ -e $O/complete-$PHASE ] && break
    [ -e $O/failed-$PHASE ] && break
    SPEC=$D/job-$ARM-$PHASE-$t.spec
    printf '%s\n' "ID=sol-t2064-$ARM-$PHASE-$t" TASK=t2064 "CONFIG=sol-t2064-$ARM-$PHASE-$t" TIMEOUT=600 WORKDIR=$Q \
      ENV=$ENVF "CMD=$CMD" "# blx04 reason: $REASON" "# blx04 due: $DUE" > $SPEC.new && mv -f $SPEC.new $SPEC
    chain_job $ARM.$PHASE.$t $D/blx04-submit.sh $SPEC || true
    ok=${CHAIN_JOB_EXIT:-6}
    rows=$(ls $GLOB 2>/dev/null | wc -l)
    echo "$(TZ=America/Los_Angeles date +%H:%M:%S) PST $ARM $PHASE try $t: job ${CHAIN_JOB_ID:-none} exit $ok, $rows clips on disk" | tee -a $Q/chain2064-steps.log
    $TTP note "t2064 blx04 job $ARM $PHASE try $t: broker job ${CHAIN_JOB_ID:-none} exit $ok, $rows clips of this arm on disk" >/dev/null 2>&1 || true
    $TTP progress report result --key "t2064-$ARM-$PHASE-$t" "broker job ${CHAIN_JOB_ID:-none} of $ARM $PHASE ended with exit $ok: $rows clips of this arm on disk" >/dev/null 2>&1 || true
    after_job $ARM $PHASE &
    [ "$ok" = 7 ] || break
  done
done
wait
touch $Q/chain2064.done
